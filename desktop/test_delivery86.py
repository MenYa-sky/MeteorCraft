"""Regression coverage for the 8.6 source and delivery safeguards."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import ImageCms
import tifffile

import delivery
import meteor_icrs
import real_export
from processing import fresh, selected, stamp, verify
from processing_worker import describe


class DeliverySafety(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory(prefix="delivery86-"))
        self.folder = Path(temp)
        self.ctx = SimpleNamespace(out=self.folder,job=self.folder,verify=verify,selected=selected,
                                   progress=lambda _: None,check=lambda: None,describe=describe,
                                   output_space=lambda _: None,space=lambda _: None,cancelled=lambda: False)
        self.size = (128,96)
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        self.rgb = np.full((96,128,3),16000,np.uint16)
        for name in ("base","source"):
            tifffile.imwrite(self.folder/(name+".tif"),self.rgb,photometric="rgb",iccprofile=icc,metadata=None)
        target = self.folder/"target-sky.tif"
        cloud = np.full((96,128),255,np.uint8)
        cloud[:,42:66] = 0
        tifffile.imwrite(target,cloud,metadata=None)
        doc = self.doc = fresh()
        doc["base"] = dict(describe(self.folder/"base.tif"),origin="external")
        doc["sky"] = dict(describe(target),target=doc["base"]["stamp"],confirmed=True,tiff=describe(target))
        doc["output"].update(preset=4,include=["layerOnly"])
        doc["merge"] = dict(method="icrs",sky_stamp=doc["sky"]["stamp"])
        source = self.folder/"source.tif"
        region = dict(source_signature=stamp(source),polygon_px=[[0,0],[127,0],[127,47],[0,47]])
        self.row = dict(describe(source),id="photo",role="meteor",enabled=True,content_role="mixed",
                        expansion=0,feather=0,calibration_sky_region=region,candidates=[])
        from source_sky import fit_region
        _, evidence = fit_region(self.row,source)
        self.row["alignment"] = dict(method="icrs",target=doc["base"]["stamp"],source=stamp(source),
                                     reference=["icrs"],camera=dict(source_astrometry=evidence))
        doc["photos"] = [self.row]
        self.enterContext(patch.object(meteor_icrs,"bound",return_value=(None,{"stamp":["icrs"]})))
        from export_meteors import RelativeMapping
        self.enterContext(patch.object(meteor_icrs,"Mapping",side_effect=lambda *args:
            RelativeMapping(np.eye(3),args[-1],1,np.zeros(2))))

    def add(self, name, top=20, landing=(0,0)):
        polygon=[[15,top],[30,top],[30,top+5],[15,top+5]]
        self.row["candidates"].append(dict(id=name,polygon=polygon,state=1,landing=landing))

    def test_detail_keeps_source_sky_on_zoom(self):
        from high_detail_meteors import MeteorDetail
        import export_meteors
        self.add("clear")
        base = self.doc["base"]
        self.doc["merge"].update(path=base["path"],stamp=base["stamp"],layer=base,
                                 ranges=[dict(id="photo/clear")])
        with patch.object(meteor_icrs,"bound",return_value=(None,dict(base,stamp=["icrs"]))):
            view = MeteorDetail(self.doc,self.ctx,self.size,True)
        self.assertEqual(len(view.entries),1)
        with patch.object(export_meteors,"_aligned",wraps=export_meteors._aligned) as sample:
            layer = view._relative(np.zeros((32,32,4),np.uint16),(8,8,40,40),
                                   tifffile.imread(self.doc["sky"]["path"]))
        self.assertIsNotNone(sample.call_args.args[-1])
        self.assertIs(sample.call_args.args[-1],view.entries[0][-1][-1])
        self.assertGreater(layer[14,12,3],0)

    def test_source_and_target_are_independent(self):
        self.add("clear")
        self.add("cloud",landing=(30,0))
        self.add("ground",top=56)
        self.add("outside",landing=(150,0))
        delivery.inspect(self.doc,self.ctx)
        report = self.doc["export_check"]
        states = {r["id"]:r.get("skipped") for r in report["ranges"]}
        self.assertEqual(states,{"photo/clear":None,"photo/cloud":"blocked",
                                 "photo/ground":"source_sky","photo/outside":"outside"})
        self.assertTrue(report["diagnostics"])
        with self.assertRaisesRegex(ValueError,"无法交付"):
            delivery.prepare(self.doc,self.ctx)
        self.assertFalse((self.folder/"target-meteors").exists())
        for candidate in self.row["candidates"][1:]:
            candidate["state"]=2
        with patch("export_grid.render_base",side_effect=AssertionError("意外准备了底图")):
            layers = delivery.prepare(self.doc,self.ctx)
        self.assertEqual(set(layers),{"layer","mask"})
        alpha = tifffile.imread(layers["mask"]["path"])
        self.assertTrue(np.array_equal(alpha,tifffile.imread(layers["layer"]["path"])[...,3]))
        self.assertGreater(alpha[22,20],0)
        self.assertEqual(alpha[:,42:66].max(),0)
        self.assertEqual(alpha[48:].max(),0)

    def test_expansion_and_changed_binding(self):
        self.add("edge",top=40)
        delivery.inspect(self.doc,self.ctx)
        self.assertNotIn("skipped",self.doc["export_check"]["ranges"][0])
        self.row["expansion"]=6
        delivery.inspect(self.doc,self.ctx)
        self.assertEqual(self.doc["export_check"]["ranges"][0]["skipped"],"source_sky")
        self.row["expansion"]=0
        self.row["calibration_sky_region"]=dict(self.row["calibration_sky_region"],
                                               polygon_px=[[0,0],[127,0],[127,75],[0,75]])
        delivery.inspect(self.doc,self.ctx)
        self.assertIn("未绑定",self.doc["export_check"]["ranges"][0]["warning"])

    def test_clipping_token_and_stale_display(self):
        self.add("clipped",landing=(-18,0))
        delivery.inspect(self.doc,self.ctx)
        report = self.doc["export_check"]
        token = report["confirmation"]
        self.assertTrue(token)
        self.assertEqual(report["ranges"][0]["canvas_status"],"clipped")
        with self.assertRaisesRegex(ValueError,"逐项确认"):
            delivery.prepare(self.doc,self.ctx,True)
        self.doc["bits"] = 8
        self.assertIsNone(real_export.current_check(self.doc))
        self.assertEqual(real_export.issue(None,{"projection":{"canvas_status":"inside"}}),"待检查")
        with self.assertRaisesRegex(ValueError,"逐项确认"):
            delivery.prepare(self.doc,self.ctx,token)
        self.assertNotEqual(token,self.doc["export_check"]["confirmation"])
        ranges=[]
        delivery.prepare(self.doc,self.ctx,self.doc["export_check"]["confirmation"],ranges=ranges)
        self.assertEqual(ranges,self.doc["export_check"]["ranges"])

    def test_first_release_package_manifest(self):
        import project_transfer
        old = self.folder/"early.mcproj"
        with ZipFile(old,"x") as archive:
            archive.writestr("manifest.json",json.dumps(dict(project_transfer._MANIFEST,app_version="1.1.3")))
            archive.writestr("project.json",json.dumps(dict(schema_version=1,sources=[])))
        before = old.read_bytes()
        with project_transfer._open(old) as (_, project):
            self.assertEqual(project["schema_version"],1)
        self.assertEqual(old.read_bytes(),before)

    def test_aligned_ha_can_export_without_fusion(self):
        path = self.folder/"narrow.tif"
        mono = np.full((96,128),49000,np.uint16)
        tifffile.imwrite(path,mono,photometric="minisblack",metadata=None)
        row = dict(describe(path),id="ha",role="ha",enabled=True,ha_mode="identity")
        self.doc["photos"]=[row]
        self.doc["output"].update(include=["separateHa"],scale=0)
        from ha_registration import model_key
        key = model_key(self.doc,row)
        models = {key:dict(model_key=key,ratio=1.,model={"kind":"identity"})}
        with self.assertRaisesRegex(ValueError,"请先完成当前底图"):
            delivery.prepare(self.doc,self.ctx)
        with patch("export_grid.render_base",side_effect=AssertionError("意外准备了底图")):
            layers = delivery.prepare(self.doc,self.ctx,ha_models=models)
        self.assertIsNone(self.doc["ha"])
        aligned = tifffile.imread(layers["ha-aligned-001"]["path"])
        self.assertEqual(aligned.shape,(24,32))
        self.assertTrue(np.all(aligned==49000))


if __name__ == "__main__":
    unittest.main()

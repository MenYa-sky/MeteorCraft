"""8.3 classification, proof state, geometry and screen-size invariants."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import material_classification
import panorama_detail
import ha_live
import model
import output_preview
import processing


class Regressions(unittest.TestCase):
    def test_boundary(self):
        h,w = 256,80
        y,x = np.indices((h,w),dtype=np.float32)
        layer = np.zeros((h*4,w*4,4),np.uint16)
        layer[...,3] = 65535
        layer[511,:,:3] = 65535
        full = np.zeros((h,w,4),np.uint16)
        full[...,3] = 65535
        band = full.copy()
        panorama_detail.integrate_cpu(full,(0,layer),x,y,False)
        for start in (0,128):
            top,bottom = max(0,start-1),min(h,start+129)
            panorama_detail.integrate_cpu(band[top:bottom],(0,layer),x[top:bottom],y[top:bottom],
                                   False,start=start-top,stop=start-top+128)
        self.assertEqual(band[127,15,0],16384)
        np.testing.assert_array_equal(full,band)

    def test_classification(self):
        row = dict(role="meteor",content_role="sky",id="a",enabled=True)
        peer = dict(role="meteor",group=dict(anchor_id="a"),alignment=dict(method="relative"))
        d = dict(processing.fresh(),photos=[row,peer],merge=True,export=True,export_check=True)
        before = deepcopy(d)
        material_classification.confirm(d,row,"sky")
        self.assertEqual(d["merge"],before["merge"])
        material_classification.confirm(d,row,"ground")
        self.assertFalse(any(d[k] for k in ("merge","export","export_check")))
        self.assertNotIn("alignment",peer)
        material_classification.confirm(d,row,"mixed")
        material_classification.confirm(d,row,"sky")
        self.assertTrue(row["sky_edge_exclusion_required"])

    def test_default_cards(self):
        session = model.Session()
        session.init_state()
        for w,h,width in [(1280,720,99),(1366,768,117),(1536,864,132),(1920,1080,156)]:
            self.assertEqual(session.card_width(w,h),width)
        session.thumbnail_width=148
        self.assertEqual(session.card_width(1280,720),148)

    def test_base_visibility(self):
        d = dict(processing.fresh(),base=dict(path="base"),photos=[dict(role="ha",enabled=True)],
                 ha=dict(path="blend",emission="signal"))
        host = SimpleNamespace(view=[0,0,3],ha_base_visible=False,doc=d)
        self.assertEqual(ha_live.canvas_paths(host,()),("signal",))
        host.ha_base_visible=True
        self.assertEqual(ha_live.canvas_paths(host,()),("blend",))
        self.assertEqual(d["ha"]["path"],"blend")

    def test_proof_binding(self):
        doc=processing.fresh()
        with TemporaryDirectory() as directory:
            path=Path(directory)/"test.tif"
            path.write_bytes(b"first")
            row=dict(path=str(path),stamp=processing.stamp(path),signature=output_preview.check_signature(doc))
            host=SimpleNamespace(doc=doc,output_proof=row)
            self.assertEqual(output_preview.current(host),row)
            doc["output"]["background"]=False
            self.assertIsNone(output_preview.current(host))
            row["signature"]=output_preview.check_signature(doc)
            path.write_bytes(b"second")
            self.assertIsNone(output_preview.current(host))

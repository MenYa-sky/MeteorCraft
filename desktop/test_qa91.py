"""8.4 layout-independent invariants for legacy packages and DPI transitions."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import processing as proc
import project_transfer
from viewport import Viewport


class Acceptance(unittest.TestCase):
    def test_camera_roundtrip(self):
        c=SimpleNamespace(camera_dpr=1.,devicePixelRatioF=Mock(),views={'file':1},
            panorama=SimpleNamespace(frame_camera=[1.5,12,-24]),
            keep_camera=(2,20,-10,960),cams={'file':[0,0,0],'a':[2,22,-9],'b':[1,5,-8]})
        for ratio in (1.25,1.5,1.75,2.,1.):
            c.devicePixelRatioF.return_value=ratio
            Viewport.sync_dpi(c)
            for cam,original in [(c.cams['a'],[2,22,-9]),(c.cams['b'],[1,5,-8]),
                                 (c.keep_camera[:3],[2,20,-10]),(c.panorama.frame_camera,[1.5,12,-24])]:
                for v,expected in zip(cam,original):self.assertAlmostEqual(v*ratio,expected)
            self.assertEqual(c.cams['file'],[0,0,0])
            self.assertEqual(c.keep_camera[-1],960)
            self.assertFalse(c.views)

    def test_offline_geometry_signatures(self):
        with TemporaryDirectory() as root:
            root=Path(root)
            path=root/'original.tif'
            path.write_bytes(b'stamp test')
            stamp=proc.stamp(path)
            old=str(root/'offline'/path.name)
            signature=[old,*stamp[1:]]
            record=dict(image=old,image_signature=signature,size=[4000,6000],
                        stitch_geometry=dict(sources=[signature]))
            project=dict(reference=old,sources=[dict(id='a',path=old,usage='base')],
                         meteorcraft_ui=dict(selected_reference=record))
            rows=project_transfer._material_rows(project,root,[])
            for role in ('pano','base'):
                _,source,layer=rows[role][old]
                self.assertTrue(project_transfer._matches_source(path,source,layer,proc,old,root))
                for bad in ([old,stamp[1]+1,stamp[2]],[old,stamp[1],stamp[2]+1],stamp):
                    self.assertFalse(project_transfer._matches_source(path,dict(source,image_signature=bad),layer,proc,old,root))
            self.assertEqual(rows['base'][old][1]['image_size'],[4000,6000])

    def test_legacy_group_and_review(self):
        from hashlib import sha256
        with TemporaryDirectory() as root:
            root=Path(root)
            file=root/'a.tif'
            file.write_bytes(b'signed original')
            stamp=proc.stamp(file)
            old=str(root/'old'/file.name)
            source=dict(id='a',path=old,usage='meteor',manual_selection_signature=[old,*stamp[1:]],group_id='g')
            project=dict(sources=[source],groups=[dict(id='g',anchor_id='a')])
            photo=dict(path=str(file),stamp=stamp,role='meteor',legacy_id='a',legacy_relinked=True,
                       legacy_key=sha256(old.encode()).hexdigest())
            doc=dict(photos=[photo],package=dict(offline=[]))
            project_transfer._rebind_copy(project,doc,root,proc,[])
            self.assertEqual(project['sources'],[dict(source,path=str(file),manual_selection_signature=stamp)])
            self.assertEqual(project['groups'][0]['anchor_id'],'a')
            older=dict(sources=[source])
            project_transfer._rebind_copy(older,dict(doc,photos=[{k:v for k,v in photo.items() if k!='legacy_key'}]),root,proc,[])
            self.assertEqual(older['sources'],project['sources'])
            photo["legacy_key"]=sha256(str(file).encode()).hexdigest()
            project_transfer._rebind_copy(project,doc,root,proc,[])
            self.assertEqual(len(project['sources']),1)

"""Regressions for device limits, adopted panorama detail and Hα validation."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from preferences import worker_limit
from pano_view import PanoramaInteraction
from high_detail import DetailCache
from ha_native import _fine_residual
from ha_live import failures
from ha_registration import draft_key
from processing import fresh


class Feedback(TestCase):
    def test_eco(self):
        self.assertEqual(worker_limit(dict(performance_mode="eco")),1)

    @patch("ctypes.windll.kernel32.GlobalMemoryStatusEx")
    @patch("os.cpu_count",return_value=28)
    def test_thread_and_memory_reserve(self,cpu,memory):
        def report(pointer):
            pointer._obj[2]=free
            return 1
        memory.side_effect=report
        free=32<<30
        self.assertEqual(worker_limit(dict(performance_mode="auto")),8)
        self.assertEqual(worker_limit(dict(performance_mode="custom",max_workers=32)),27)
        free=3<<30
        self.assertEqual(worker_limit(dict(performance_mode="auto")),2)
        cpu.return_value=1
        self.assertEqual(worker_limit(dict(performance_mode="auto")),1)

    def test_all_visible_tiles_at_348_percent(self):
        path=Path('overview.tif')
        loader=SimpleNamespace(source=SimpleNamespace(path=path),loading=False,problem=None)
        canvas=SimpleNamespace(devicePixelRatioF=lambda:1,height=lambda:1026,
            dimensions=lambda key:(1600,1600),geometry_for=lambda key:(-1900,-2300,3.48,0,0,0,1894))
        view=SimpleNamespace(host=SimpleNamespace(task=None),_context=lambda:True,changing=False,
            canvas=canvas,record=dict(path=str(path),width=1600,height=1600,native=[22375]*2),levels=[],level=0,
            detail_loader=loader,display_path=path,key="file",detail_cache=DetailCache(),failed_levels={},detail_jobs=1,
            detail_maximum=None,active=None,_detail_mapping=lambda:(1600/22375,1600/22375,0,0))
        boxes=PanoramaInteraction._detail_boxes(view)
        self.assertGreater(len(boxes),0)
        for x in (0,947,1893):
            for y in (0,513,1025):
                a,b=(x+1900)/3.48*22375/1600,(y+2300)/3.48*22375/1600
                self.assertTrue(any(l<=a<r and t<=b<bottom for l,t,r,bottom in boxes))

    def test_adopted_base_does_not_follow_unadopted_draft(self):
        base=dict(path='used.tif')
        host=SimpleNamespace(page=2,view={2:1},tool=None,mask=False,holding=False,wipe=False,
            doc=dict(base=dict(path="used.tif",origin="pano",adopted_pano=base,adopted_preview=True),
                     pano=dict(path="draft.tif")))
        canvas=SimpleNamespace(file_path=None)
        view=SimpleNamespace(host=host,canvas=canvas,adopted=True,composite=None,comparison=False,
                             meteors=None,proof=None,external_record=None,display_path=Path("used.tif"))
        self.assertIs(PanoramaInteraction._context(view),base)
        view.display_path=Path("draft.tif")
        self.assertIsNone(PanoramaInteraction._context(view))
        view.display_path=Path("used.tif")
        host.wipe=True
        self.assertIs(PanoramaInteraction._context(view),base)

    def test_residual_keeps_unmeasured_regions(self):
        xy=np.mgrid[0:120:10,0:120:10].reshape(2,-1).T.astype(float)
        forward=_fine_residual(lambda p:p,xy,xy+[1,-2],(600,600))
        np.testing.assert_allclose(forward(np.array([[40.,60.],[400.,420.]])),[[41.,58.],[400.,420.]])

    def test_failure_belongs_to_specific_base(self):
        doc=fresh()
        doc.update(base=dict(stamp=['a',4,5]))
        partial=dict(draft_key=draft_key(doc),failures={'one':'failed'},info={})
        host=SimpleNamespace(doc=doc,_ha_live=SimpleNamespace(partial=partial))
        self.assertEqual(failures(host),partial['failures'])
        doc['base']['stamp'][0]='b'
        self.assertEqual(failures(host),{})

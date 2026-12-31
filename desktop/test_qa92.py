"""Phase 8.5. Run with the v1.3.1 checkout on PYTHONPATH."""
from types import SimpleNamespace
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
import processing
import task_center


class Acceptance85(unittest.TestCase):
    def test_progress(self):
        for status,percent in [('0%  ·  读取信息 40/40',0),('52%  ·  缩略图 40/40  ·  内容分类 2/40',52),
                               ('99%  ·  内容分类 40/40',99),('生成缩略图 12/40',30)]:
            self.assertEqual(task_center.percent(status),percent)
            self.assertNotIn('%',task_center.details(status))
        self.assertIsNone(task_center.percent('正在校验处理组件'))

    def test_no_stale_frame_retry(self):
        with TemporaryDirectory() as folder:
            job=Path(folder)/('a'*32)
            job.mkdir()
            doc=processing.fresh()
            processing.write_json(job/'request.json',dict(doc=doc,kind='frame',args=dict(values={'rotation':5})))
            with patch.object(task_center,'WORK',Path(folder)):
                self.assertIsNone(task_center.retryable(dict(kind='frame',state='失败',id=job.name),doc))

    def test_discrete_seam_and_holes(self):
        import panorama_source
        ctx=SimpleNamespace(check=lambda:None)
        alpha=np.array([[65535,65535,0],[0,65535,0]],np.uint16)
        mc=np.array([[0,2,-1],[-1,2,-1]],np.int32)
        mx=np.array([[-.7,0,.85,1.6,2.6]],np.float32)
        my=np.zeros_like(mx)
        output=np.array([[1,65535,65535,300,0]],np.uint16)
        spec=dict(target=dict(size=[5,1]))
        labels=panorama_source.ownership(dict(mc=mc),alpha,spec,ctx,{0:(mx,my)},output)
        self.assertEqual(labels.tolist(),[[1,1,3,3,0]])
        self.assertEqual(mc[0,0],0)
        mask=np.ones((20,20),np.uint8)
        mask[4:16,4:16]=0
        self.assertEqual(len(panorama_source._coverage_outline(mask)),2)

    def test_zero_contribution_remains_located(self):
        from real_source import _located
        self.assertTrue(_located(dict(located=True,outlines=[],pixels=0)))
        self.assertFalse(_located(None))

    def test_component_binding_rejects_changes(self):
        import app_runtime
        import hashlib
        with TemporaryDirectory() as folder:
            engine=Path(folder)/'engine'
            engine.mkdir()
            file=engine/'sample'
            receipt=dict(revision='ok',files={'sample':hashlib.sha256(b'good').hexdigest()})
            (engine.parent/'engine.json').write_text(json.dumps(receipt),'utf8')
            with patch.object(app_runtime,'BUNDLE',engine),patch.object(app_runtime,'engine_path',return_value=engine):
                for revision,data in [('ok',None),('ok',b'altered'),('wrong',b'good')]:
                    if data:file.write_bytes(data)
                    with self.assertRaises(ValueError):
                        app_runtime.bind(engine,revision,verified=lambda:self.fail('invalid engine verified'))

    def test_proxy_discard_rejects_late_reply(self):
        from pano_view import PanoramaInteraction
        h=SimpleNamespace(task=None,refresh=lambda:None)
        state=SimpleNamespace(host=h,revision=5,changing=True,record={'framing':{'zoom':1.1}},
            pending={'proxy':object()},proxy_timer=SimpleNamespace(stop=lambda:None))
        PanoramaInteraction.discard(state)
        self.assertFalse(state.changing)
        self.assertEqual(state.draft,{'zoom':1.1})
        self.assertNotIn('proxy',state.pending)
        self.assertEqual(state.revision,6)


if __name__=='__main__':
    unittest.main()

"""Offscreen control, residency and commit checks using the packaged workbench."""
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'dist'/'MeteorCraft-1.4.0-win64'/'payload'
sys.path.insert(0, str(ROOT/'desktop'))
from verify_combo85 import CASES
SUITE=ROOT/'artifacts/stars87/final/srgb'
from verify_full82 import configure, digest
sys.path.insert(0, str(BUNDLE/'desktop'))


def run(source):
    name = 'ui-'+uuid4().hex[:10]
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    configure(ROOT/'.cache'/'stars87'/name)
    directory = SUITE/name
    directory.mkdir()
    from PyQt6.QtWidgets import QSlider
    from PyQt6.QtTest import QTest
    from main import application
    from workbench import ProcessingWindow
    import real_source, processing, project_session, task_center
    assert processing.ROOT == BUNDLE and os.environ['QT_QPA_PLATFORM']=='offscreen'
    task_center.RECORDS = directory/'tasks'
    project_session.HOME = directory/'recovery'
    app = application()
    h = ProcessingWindow()
    c = h.canvas
    controller = c.panorama
    h.confirm_leave = lambda: True
    h.resize(1920,1080)
    h.show()
    def wait(fn, timeout=50):
        end = time.monotonic()+timeout
        while not fn():
            QTest.qWait(30)
            if time.monotonic()>end:
                raise TimeoutError((h.status, h.last_error, c.last_error, h.toast))
    def ready():
        wait(lambda: controller._context() and c.loader.source and
             not c.loader.loading and not controller.origin.loading and not h.task)
        assert not c.last_error, c.last_error
    def controls(values):
        h.panel=1
        h.refresh()
        QTest.qWait(100)
        sliders = {v.accessibleName():v for v in h.right.findChildren(QSlider)}
        down = sliders['画面旋转']
        down.setSliderDown(True)
        for key,title,*_ in real_source.FRAME_FIELDS:
            if key in values:
                sliders[title].setValue(round(values[key]*(100 if key=='zoom' else 10)))
                QTest.qWait(9)
        wait(lambda: controller.rendered_revision == controller.revision and controller.proxy)
        assert not controller.gpu_failed and controller.gpu_frames
        return down

    try:
        doc=json.loads(source.read_bytes())
        processing.validate(doc)
        if '--stitch' in sys.argv:
            from verify_icc86 import job
            from tiles import TiffSource
            doc=job(processing,'stitch',dict(doc,pano=None))
            assert TiffSource(Path(doc['pano']['path'])).framing_overview.detail
            print('native detail',doc['pano']['native'],flush=True)
            h.replace_document(doc)
            h.go(1)
            ready()
            QTest.qWait(550)
            assert ((c.loader.source.uid,'framing'),'panorama_detail') in c.gpu.textures
            button=controls(CASES['tight'])
            button.setSliderDown(False)
            wait(lambda:not h.task and not controller.changing)
            assert not h.last_error,h.last_error
            ready()
            import tifffile,numpy as np
            actual=tifffile.imread(h.doc['pano']['path'])
            previous=tifffile.imread(source.parent.parent/'checked/tight/overview.tif')
            same=np.array_equal(actual,previous)
            assert same and not c.gpu.warp and controller.gpu_frames
            result=dict(native=h.doc['pano']['native'],gpu_frames=controller.gpu_frames,
                        warp=c.gpu.warp,same_replay=same,path=h.doc['pano']['path'])
            (directory/'stitch.json').write_text(json.dumps(result,indent=2),encoding='utf8')
            print(name,result,flush=True)
            return
        h.replace_document(doc)
        h.go(1)
        ready()
        QTest.qWait(600)
        src=controller.origin.source
        key=((src.uid,'framing'),'panorama_detail')
        assert src.framing_overview.detail and key in c.gpu.textures
        before=c.gpu.uploads
        start=controller.gpu_frames
        button=controls(CASES['keep'])
        original=button.value()
        for value in range(original+25,original-1,-1):
            button.setValue(value)
            QTest.qWait(18)
        wait(lambda:controller.rendered_revision == controller.revision and controller.proxy)
        frames=controller.gpu_frames-start
        print('drag',frames,c.gpu.uploads-before,controller.cpu_frames,flush=True)
        assert frames>=5 and not controller.gpu_failed and not controller.cpu_frames
        assert c.gpu.uploads==before
        button.setSliderDown(False)
        wait(lambda:not h.task and not controller.changing)
        assert not h.last_error,h.last_error
        ready()
        pano=h.doc['pano']
        ref=SUITE/'checked/keep'
        assert controller.origin.source is src
        assert digest(Path(pano['geometry']))==digest(ref/'geometry.mcs')
        import tifffile,numpy as np
        assert np.array_equal(tifffile.imread(pano['path']),tifffile.imread(ref/'overview.tif'))
        result=dict(frames=frames,warp=c.gpu.warp,canvas=[c.width(),c.height()],dpr=c.devicePixelRatioF(),
                    reused=True,steady_uploads=0,matching_pixels=True)
        (directory/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        print(name,result,flush=True)
    finally:
        if h.task:
            h.cancel()
            wait(lambda:not h.task)
        h.close()


if __name__=='__main__':
    run((SUITE.parent/'adobe' if '--stitch' in sys.argv else SUITE)/'tight/input.json')

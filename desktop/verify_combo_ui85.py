"""Offscreen control, commit and reopen checks using the packaged workbench."""
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'dist'/'MeteorCraft-1.4.0-win64'/'payload'
sys.path.insert(0, str(ROOT/'desktop'))
from verify_combo85 import SUITE, CASES
from verify_full82 import configure, digest
sys.path.insert(0, str(BUNDLE/'desktop'))


def run(source):
    name = 'ui-'+uuid4().hex[:10]
    configure(ROOT/'.cache'/'combo85'/name)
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
        h.load_copy(source)
        h.go(1)
        ready()
        print(name,c.width(),c.height(),c.devicePixelRatioF(),flush=True)
        result={}
        if '--guard' in sys.argv:
            # Simulate the late reply from the last nonzero draft after a reset.
            h.doc=processing.adopted_doc(h.doc)
            h.refresh()
            ready()
            controller.bind(h.doc['pano'])
            controller.edit(dict(yaw=4),active=True)
            old=(controller.identity,"proxy",controller.revision,dict(kind='geometry'))
            controller.edit(dict(yaw=0),active=True)
            controller._proxy()
            controller._apply(old,dict(spec={}))
            assert controller.proxy is None
            controller.commit()
            assert not controller.changing
            result.update(reset=True)
        for key,values in ([] if '--guard' in sys.argv else CASES.items()):
            entry, = (SUITE/'records').glob('fast-'+key+'-*.json')
            record=json.loads(entry.read_bytes())
            button=controls(values)
            assert controller.proxy['spec']==record['spec'],key
            bounds = controller.proxy['content']
            button.setSliderDown(False)
            if key == 'keep':
                h.save_project(path=directory/'draft.mcproj')
            elif key == 'reverse':
                h.go(4)
                assert not h.task and controller.changing
                assert controller.commit()
            else:
                assert controller.commit()
                if key == 'tight':h.save_project(path=directory/'running.mcproj')
            wait(lambda:not h.task and not controller.changing)
            assert not h.last_error,h.last_error
            if key == 'reverse':
                assert h.page==4
                h.go(1)
            ready()
            pano=h.doc['pano']
            assert digest(Path(pano['geometry']))==record['geometry']
            assert digest(Path(pano['path']))==record['preview_sha256']
            assert list(c.loader.source.content)==bounds
            if key in ('keep','tight'):
                wait(lambda:not h.saving)
                file = directory/('draft.mcproj' if key=='keep' else 'running.mcproj')
                assert file.is_file(),h.status
                h.load_copy(file)
                assert h.doc['pano']['framing']==pano['framing']
                assert digest(Path(h.doc['pano']['geometry']))==record['geometry']
                h.go(1)
                ready()
            result[key]=dict(content=bounds,native=pano['native'],frames=controller.gpu_frames)
            print(key,result[key],flush=True)
        # An impossible projection must not overwrite the previous composition.
        before = h.doc['pano']['stamp']
        controller.edit(dict(CASES['keep'],pitch=20,roll=25,rotation=27,yaw=15),active=True)
        wait(lambda:'极点' in str(h.toast))
        assert controller.proxy is None
        controller.commit()
        wait(lambda:not h.task)
        assert '极点' in h.last_error and h.doc['pano']['stamp']==before,h.status
        result.update(pole_guard=True,warp=c.gpu.warp,dpr=c.devicePixelRatioF(),
                      canvas=[c.width(),c.height()])
        (directory/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        print('passed',name,flush=True)
    finally:
        if h.task:
            h.cancel()
            wait(lambda:not h.task)
        h.close()


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(strict=True))

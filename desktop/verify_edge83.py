"""Windows background acceptance with the two real Gemini plates, no project mutation."""
import argparse
from copy import deepcopy
from pathlib import Path
import json
import os
import time

parser = argparse.ArgumentParser()
parser.add_argument("base", type=Path)
parser.add_argument("source", type=Path)
parser.add_argument("--sky", type=Path, help="Replay an existing, matching 8-bit review matte")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
os.environ["QT_QPA_PLATFORM"] = "windows"
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
import numpy as np
import tifffile
from main import application
import processing as proc
import project_session
import task_center
from workbench import ProcessingWindow


def run(kind, **options):
    start = time.monotonic()
    w.submit(kind, **options)
    assert w.task
    while w.task:
        QTest.qWait(40)
        assert time.monotonic() - start < 150, (kind, w.status)
    assert not w.last_error, w.last_error
    print(kind, round(time.monotonic()-start, 2), w.status, flush=True)
    proc.validate(deepcopy(w.doc))


def track():
    return proc.selected(w.doc, 'meteor')[0]['candidates'][0]


def check_layer(layer, mask):
    alpha = tifffile.imread(layer)[..., 3]
    assert np.array_equal(tifffile.imread(mask), alpha)
    return int(np.count_nonzero(alpha))


def inspect_canvas(name):
    start = time.monotonic()
    while any(loader.loading for loader in w.canvas.loaders.values()):
        QTest.qWait(25)
        assert time.monotonic() - start < 25
    w.canvas.locate('file')
    w.canvas.locate('result')
    QTest.qWait(700)
    assert not w.canvas.last_error
    assert w.canvas.gpu.read().save(str(folder/name))


def test():
    before = [proc.stamp(p) for p in (args.base, args.source)]
    run('scan', role='base', paths=[str(args.base)])
    run('scan', role='meteor', paths=[str(args.source)])
    run('classify', ids=[proc.selected(w.doc, 'meteor')[0]['id']])
    run('detect')
    assert len(proc.selected(w.doc, 'meteor')[0]['candidates']) == 1
    track()['state'] = 1
    w.go(3)
    run('sky', **(dict(path=str(args.sky)) if args.sky else {}))
    w.accept_sky()
    run('sphere')
    w.mode(1)
    result = track()['projection']
    print(result.get('check'), result.get('sky_fraction'), flush=True)
    assert result['check']['status'] == 'corrected'
    assert result['check']['p95'] <= 3 and result['check']['cross_px'] <= 3
    assert result['sky_fraction'] > .8 and not result.get('sky_warning')
    original = deepcopy(track())
    row = proc.selected(w.doc, 'meteor')[0]
    w.panel = 2
    w.refresh()
    QTest.qWait(500)
    inspect_canvas('双画布.png')
    assert w.right.grab().save(str(folder/'局部核对.png'))
    # Edit both the polygon and the manual offset, then undo in the real window.
    points = deepcopy(original['polygon'])
    points[0][0] += .25
    delta = [-.045*row['width'], -.06*row['height']]
    run('meteor_reproject', uid=row['id'], cid=track()['id'], polygon=points, landing=delta)
    assert track()['landing'] == delta
    projected = track()['projection']
    assert projected['check']['status'] == 'corrected' and projected.get('sky_warning')
    from real_export import issue
    assert issue(None, track()) == '落点待核对'
    w.panel = 2
    w.refresh()
    QTest.qWait(200)
    assert w.right.grab().save(str(folder/'异常提醒.png'))
    w.undo()
    assert track() == original
    run('merge')
    inspect_canvas('合成结果.png')
    merge = w.doc['merge']
    visible = check_layer(proc.verify(merge['layer']), proc.verify(merge['mask']))
    assert visible == merge['visible_pixels'] and visible > 100
    assert track()['projection'] == original['projection']
    mask = tifffile.imread(proc.verify(merge['mask']))
    matte = tifffile.imread(proc.verify(w.doc['sky']['tiff']))
    assert not mask[matte == 0].any()
    y,x = np.nonzero(mask)
    center = np.array([x.mean(),y.mean()])
    expected = np.mean(original['polygon'],axis=0)
    assert np.linalg.norm(center-expected) < row['width']*.02
    proc.write_json(folder/'merged.json', w.doc)
    w.doc['output'].update(scale=1,include=['meteors'])
    run('export')
    export = w.doc['export']
    dest = Path(export['directory'])
    count = check_layer(dest/'layer.tif', dest/'mask.tif')
    assert count == export['visible_pixels'] and count > 0
    y,x = np.nonzero(tifffile.imread(dest/'mask.tif'))
    diff = float(np.linalg.norm(2*(np.array([x.mean(),y.mean()])+.5)-.5-center))
    assert diff < 5
    assert before == [proc.stamp(p) for p in (args.base, args.source)]
    summary = dict(edge=row['width'], check=original['projection']['check'], fraction=result['sky_fraction'],
                   warning=projected['sky_warning'],visible=visible,half=count,centroid_difference=diff,
                   output=str(dest),native=merge['layer']['path'])
    print(summary)
    proc.write_json(folder/'summary.json',summary)


with tifffile.TiffFile(args.base) as tif:
    folder = (args.output or proc.ROOT/'.cache/stage83')/str(tif.pages[0].imagewidth)
folder.mkdir(parents=True,exist_ok=True)
project_session.HOME = folder/'recovery'
task_center.RECORDS = folder/'tasks'
app = application()
import sys
import traceback
def fail(kind, error, tb):
    traceback.print_exception(kind, error, tb, file=sys.stdout)
    sys.stdout.flush()
    os._exit(2)
sys.excepthook = fail
w = ProcessingWindow()
w.preferences['auto_sky'] = False
w.confirm_leave = lambda: True
w.setWindowFlag(Qt.WindowType.Tool)
w.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
w.move(-18000,-18000)
w.resize(2050,1060)
w.show()
try:
    test()
finally:
    if w.task:
        w.cancel()
        while w.task:
            QTest.qWait(50)
    w.close()

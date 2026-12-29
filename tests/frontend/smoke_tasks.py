"""Native Qt task stop, validated checkpoint continuation and reopened history."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

parser = argparse.ArgumentParser()
parser.add_argument("--backend-root", type=Path, required=True)
parser.add_argument("--cache-root", type=Path, required=True)
args = parser.parse_args()
args.cache_root.mkdir(parents=True, exist_ok=True)
os.environ["METEOR_CONFIG_HOME"] = str(args.cache_root / "config")
os.environ["METEOR_CACHE_ROOT"] = str(args.cache_root / "runtime-cache")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import cv2
import numpy as np
import tifffile
from PIL import ImageCms
from meteorcraft_ui.qt_runtime import prepare_qt
from PyQt6 import QtCore, QtWidgets, QtTest
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application import calibration_actions, reference_actions
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from tests.frontend.qt_smoke import smoke_window
from tests.frontend.package_fixture import read_project, write_project

prepare_qt()
app = QtWidgets.QApplication([])
apply_theme(app)
session = ProjectSession(args.backend_root)
folder = args.cache_root / ("native-" + str(time.time_ns()))
folder.mkdir()
photo = folder / "trails.tif"
pixels = np.full((384, 512, 3), 2400, np.uint16)
cv2.line(pixels, (70, 90), (270, 140), (60000, 60000, 60000), 1)
cv2.line(pixels, (210, 250), (430, 175), (50000, 50000, 50000), 1)
icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
tifffile.imwrite(photo, pixels, photometric="rgb", iccprofile=icc)
original_hash = hashlib.sha256(photo.read_bytes()).hexdigest()
session.create("tasks-check", folder)
scan = session.scan_materials([photo])
session.apply_material_import(scan, "base", session.material_token)
session.apply_material_import(scan, "meteor", session.material_token)
session.set_material_role("trails", "sky")
session.save()
project_path = session.path
session.close()
from meteor_align.astrometry import model_class
from meteor_align.project import signature
Model = model_class()
from meteoralign.camera_calibration import CameraCalibrationProfile
from meteoralign.frame_astrometry import FramePose
profile = CameraCalibrationProfile(512, 384, "rectilinear", 255.5, 191.5, 576., 576.,
    residual_tps_affine_x=np.zeros(3), residual_tps_affine_y=np.zeros(3))
model = Model(512, 384,
    FramePose(icrs_to_camera=np.array([[0,1,0],[0,0,1],[1,0,0]], float)), profile)
payload = read_project(project_path)
manual = [[[66, 87], [270, 133], [275, 147], [66, 95]]]
source = payload["sources"][0]
source.update(astrometry={"image_signature": signature(photo), "payload": model.to_json_payload()},
              polygons=manual, expansion_px=3, feather_px=4, user_note="preserve original and automatic review")
write_project(project_path, payload)
reference = folder / "external.tif"
tifffile.imwrite(reference, np.full((384, 512, 3), 2200, np.uint16), photometric="rgb", iccprofile=icc)
model_file = folder / "external-model.json"
model_file.write_text(json.dumps(model.to_json_payload()), encoding="utf-8")
output = folder / "delivery"
output.mkdir()
sentinel = output / "existing.tif"
sentinel.write_bytes(b"existing user result must remain")
window = MainWindow()
controller = ProjectController(session, window)

results, messages = [], []
apply = session.apply_processing_result

def capture(request, result):
    result = apply(request, result)
    results.append(result)
    print(request['kind'], result.get('state'), result.get('message', ''), flush=True)
    return result

session.apply_processing_result = capture

def wait(predicate, seconds=180):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        QtTest.QTest.qWait(10)
    assert predicate(), 'Task did not settle'

def idle():
    wait(lambda: not (controller.busy or controller.tasks.running
                     or controller.meteors.running or controller.exports.pending))

with smoke_window(controller, idle=idle):
    assert controller.open_project(project_path)
    window.resize(1280, 800)
    window.show()
    record = reference_actions.inspect_image(session, reference)
    reference_actions.apply(session, calibration_actions.capture(session), record)
    captured = calibration_actions.capture(session)
    record, bound = reference_actions.inspect_model(session, captured, model_file)
    reference_actions.apply(session, captured, record, bound)
    session.set_export_settings({"output_directory": str(output), "background": False})
    session.save()

    # Only test scheduling is controlled: the real worker writes its real arrays,
    # then waits so the native Stop button can terminate it deterministically.
    # Production workers receive no delay flag or test hook.
    from meteor_align import runtime
    original_command = runtime.worker_command
    wrapper = '''import json,sys,time
from pathlib import Path
from scripts import meteorcraft_export_job as job
from meteor_align.local_checkpoint import LocalCheckpoint

write = LocalCheckpoint.write
def checkpoint_and_wait(self, *args):
    write(self, *args)
    job.report(50, 100, "检查点已保存")
    time.sleep(60)

LocalCheckpoint.due = lambda self, index, total: True
LocalCheckpoint.write = checkpoint_and_wait
job.run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2]))
'''

    def delayed_command(arguments):
        program, command = original_command(arguments)
        if arguments[0] == 'meteorcraft_export_job.py':
            return program, ['-u', '-c', wrapper, *arguments[1:]]
        return program, command

    runtime.worker_command = delayed_command
    original_progress = controller.tasks.progress
    stopped = []

    def progress(done, total, message, stopping=False):
        messages.append(message)
        original_progress(done, total, message, stopping)
        if '检查点已保存' in message and not stopped:
            stopped.append(True)
            # Exercise the same stop dispatcher used by both task surfaces.
            QtCore.QTimer.singleShot(0, window._tasks.stop_button.click)

    controller.tasks.progress = progress
    window.show_tasks()
    idle()
    assert controller.processing.start('export_run')
    idle()
    runtime.worker_command = original_command
    assert stopped and results[-1]['state'] == 'cancelled', results[-1]
    session.save()
    session.close()
    moved = folder / "moved" / "重命名.mcproj"
    moved.parent.mkdir()
    project_path = project_path.rename(moved)
    assert controller.open_project(project_path)
    session.set_export_settings({"output_directory": str(output), "background": False})
    controller.tasks.inspect()
    idle()
    row = next(r for r in controller.tasks.rows if r['kind'] == 'export_run')
    assert row['can_resume'], row
    window.grab().save(str(folder / 'tasks-stopped.png'))
    old_id = row['id']
    wait(lambda: not (controller.busy or controller.tasks.running) and any(
        item['id'] == old_id and item['can_resume'] for item in controller.tasks.rows))
    window.task_resume_requested.emit(old_id)
    assert controller.busy, 'The task resume action did not start the export.'
    idle()
    assert results[-1]['state'] == 'completed', results[-1]
    assert any('已恢复流星透明层 1/1' in message for message in messages), messages
    history = controller.tasks.store.records()
    resumed = next(r for r in history if r.get('resumed_from') == old_id)
    assert resumed['state'] == 'completed', resumed
    controller.tasks.inspect()
    idle()
    assert not any(r['can_resume'] for r in controller.tasks.rows), controller.tasks.rows
    session.save()
    window.grab().save(str(folder / 'tasks-completed.png'))
    window.resize(720, 800)
    app.processEvents()
    window.grab().save(str(folder / 'tasks-720.png'))
    session.close()
    assert controller.open_project(project_path)
    window.show_tasks()
    idle()
    assert any(r['id'] == resumed['id'] and r['state'] == 'completed' for r in controller.tasks.rows)
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == original_hash
    assert sentinel.read_bytes() == b"existing user result must remain"
    report = {'state': 'passed', 'real_stop': True, 'real_checkpoint_resume': True,
              'resumed_samples': '1/1', 'reopened_history': True, 'original_unchanged': True,
              'history': history, 'project': str(project_path)}
    (folder / 'task-recovery-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print('TASKS_SMOKE_OK', folder, flush=True)

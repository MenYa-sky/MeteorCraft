"""Native manual selection drawing, editing, undo and real TIFF output."""
import argparse
import copy
import hashlib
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
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from tests.frontend.qt_smoke import smoke_window
from tests.frontend.package_fixture import read_project, write_project
from external_reference_fixture import bind_external_reference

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
session.create("manual-check", folder)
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
manual = []
source = payload["sources"][0]
source.update(astrometry={"image_signature": signature(photo), "payload": model.to_json_payload()},
              polygons=manual, expansion_px=3, feather_px=4, user_note="preserve original and automatic review")
write_project(project_path, payload)
output = folder / "delivery"
output.mkdir()
sentinel = output / "existing.tif"
sentinel.write_bytes(b"existing user result must remain")
window = MainWindow()
controller = ProjectController(session, window)
results = []
apply = session.apply_processing_result


def capture(request, result):
    result = apply(request, result)
    results.append(result)
    print(request["kind"], result.get("state"), result.get("message", ""), flush=True)
    if result.get("state") == "completed" and result.get("changed"):
        session.save()
    return result


session.apply_processing_result = capture


def idle(seconds=180):
    deadline = time.monotonic() + seconds
    loop, timer = QtCore.QEventLoop(), QtCore.QTimer()
    quiet = [None]
    def poll():
        running = (controller.busy or controller.meteors.running
                   or controller.meteors.pending is not None or controller.exports.pending)
        now = time.monotonic()
        quiet[0] = None if running else (quiet[0] or now)
        if (quiet[0] and now - quiet[0] >= .1) or now >= deadline:
            loop.quit()
    timer.timeout.connect(poll)
    timer.start(15)
    loop.exec()
    timer.stop()
    assert not controller.busy and not controller.exports.pending and not controller.meteors.pending, "task did not settle"


def run(kind, settings=None):
    assert controller.processing.start(kind, purpose="meteor" if kind.startswith("meteor_") else "base", settings=settings)
    idle()
    result = next(r for r in reversed(results) if r.get("kind") == kind)
    assert result["state"] == "completed", {key: value for key, value in result.items() if key != "pixels"}
    return result


def validate_files(directory, count):
    paths = sorted(Path(directory).glob("*.tif"))
    assert len(paths) == count, paths
    sizes = []
    for path in paths:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            assert page.dtype == np.uint16
            assert int(page.tags["ResolutionUnit"].value) == 2
            for tag in ("XResolution", "YResolution"):
                numerator, denominator = page.tags[tag].value
                assert numerator / denominator == 300
            assert page.shape[2] == 4 and tuple(int(v) for v in page.extrasamples) == (2,)
            assert 34675 in page.tags
            sizes.append(page.shape[:2])
            data = page.asarray()
            assert np.any(data[:, :, 3] == 0) and np.any(data[:, :, 3] > 0)
    assert len(set(sizes)) == 1
    assert all(a >= b for a, b in zip(sorted(sizes[0], reverse=True), (512, 384)))
    return paths


def click_export():
    before = sum(r.get("kind") == "export_run" for r in results)
    assert window._export.action.isEnabled(), session.export_status
    window._export.action.click()
    idle()
    exports = [r for r in results if r.get("kind") == "export_run"]
    assert len(exports) == before + 1 and exports[-1]["state"] == "completed", exports


def polygon_points(view, vertices):
    from meteorcraft_ui.ui.manual import scene_point
    for point in vertices:
        QtTest.QTest.mouseClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton,
                               pos=view.mapFromScene(scene_point(view, point)))
    app.processEvents()


def edit_vertex(apply_changes):
    from meteorcraft_ui.ui.manual import scene_point
    from PyQt6 import QtGui
    errors = []
    def manipulate():
        dialog = window._meteors.manual_dialog
        try:
            assert dialog is not None and dialog.isVisible()
            view = dialog.image
            current = session.project["sources"][0]["polygons"][0][0]
            start = view.mapFromScene(scene_point(view, current))
            finish = view.mapFromScene(scene_point(view, [current[0] + 8, current[1] + 3]))
            QtTest.QTest.mousePress(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=start)
            move = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseMove, QtCore.QPointF(finish),
                                    QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier)
            app.sendEvent(view.viewport(), move)
            QtTest.QTest.mouseRelease(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=finish)
            dialog.grab().save(str(args.cache_root / "native-manual-editor.png"))
            (dialog.apply_button if apply_changes else dialog.cancel_button).click()
        except Exception as error:
            errors.append(error)
            if dialog is not None:
                dialog.reject()
    QtCore.QTimer.singleShot(30, manipulate)
    window._meteors.inspector.manual_modify.click()
    idle()
    if errors:
        raise errors[0]


with smoke_window(controller, idle=idle):
    window.show()
    assert controller.open_project(project_path)
    idle()
    bind_external_reference(session, folder, model, icc)
    run("meteor_detect")
    candidates = session.project["meteorcraft_ui"]["meteor_review"]["frames"]["trails"]["candidates"]
    assert candidates
    session.set_meteor_candidate_decisions("", "rejected")
    session.set_meteor_candidate_decision("trails", candidates[0]["id"], "accepted")
    run("meteor_adopt")
    original_review = copy.deepcopy(session.project["meteorcraft_ui"]["meteor_review"])
    original_reference = copy.deepcopy(session.project["meteorcraft_ui"]["selected_reference"])
    base_path = Path(session.project["reference"])
    base_hash = hashlib.sha256(base_path.read_bytes()).hexdigest()
    controller.exports.settings({"output_directory": str(output)})
    window._navigate("meteors")
    page = window._meteors
    page.set_view("source")
    page.select("trails")
    idle()
    page.inspector.manual_group.setChecked(True)
    idle()
    polygon_points(page.canvas.image, [[80, 80], [145, 80], [145, 130], [80, 130]])
    assert page.inspector.manual_close.isEnabled()
    page.inspector.manual_close.click()
    idle()
    assert len(session.project["sources"][0]["polygons"]) == 1
    first = copy.deepcopy(session.project["sources"][0]["polygons"])

    # Pending points block leaving/saving; Escape discards only that draft.
    polygon_points(page.canvas.image, [[210, 225], [300, 180]])
    window._navigate("settings")
    assert window.current_page == "meteors"
    assert not controller.save()
    QtTest.QTest.keyClick(page.canvas.image, QtCore.Qt.Key.Key_Escape)
    idle()
    assert session.project["sources"][0]["polygons"] == first
    polygon_points(page.canvas.image, [[210, 225], [300, 180], [320, 210], [220, 255]])
    page.inspector.manual_close.click()
    idle()
    assert len(session.project["sources"][0]["polygons"]) == 2
    page.inspector.manual_undo.click()
    idle()
    assert session.project["sources"][0]["polygons"] == first

    edit_vertex(True)
    edited = copy.deepcopy(session.project["sources"][0]["polygons"])
    assert edited != first, "native vertex drag did not change geometry"
    edit_vertex(False)
    assert session.project["sources"][0]["polygons"] == edited
    assert session.project["meteorcraft_ui"]["meteor_review"] == original_review
    assert session.project["meteorcraft_ui"]["selected_reference"] == original_reference
    assert session.meteor_status["valid_base"]
    assert hashlib.sha256(base_path.read_bytes()).hexdigest() == base_hash
    page.select("trails", "manual:0")
    idle()
    for view in ("aligned", "composite", "source"):
        page.set_view(view)
        idle()
        preview = next(r for r in reversed(results) if r.get("kind") == "meteor_preview")
        assert preview["state"] == "completed", {k: v for k, v in preview.items() if k != "pixels"}
    window.grab().save(str(args.cache_root / "native-manual-workspace.png"))

    window.open_export("B")
    idle()
    assert session.export_status["can_export"], session.export_status
    click_export()
    delivery = session.export_status["delivery"]
    paths = validate_files(delivery["delivery_directory"], 3)
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == original_hash
    assert sentinel.read_bytes() == b"existing user result must remain"
    assert controller.save()
    window._navigate("settings")
    controller.exports.reset()
    controller.meteors.reset()
    session.close()
    session.open(project_path)
    assert session.project["sources"][0]["polygons"] == edited
    assert session.project["meteorcraft_ui"]["meteor_review"] == original_review
    assert session.meteor_status["valid_base"]
    assert all(path.is_file() for path in paths)
print("PASS: native manual draw/close, vertex apply/cancel, undo, preserved base/auto, reopen and B delivery", flush=True)
print("fixture=" + str(project_path), flush=True)

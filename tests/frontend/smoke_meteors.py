"""Native Qt meteor workflow using tiny calibrated synthetic TIFFs only."""
import argparse
import faulthandler
import hashlib
import os
from pathlib import Path
import time

parser = argparse.ArgumentParser()
parser.add_argument("--backend-root", type=Path, required=True)
parser.add_argument("--cache-root", type=Path, required=True)
args = parser.parse_args()
args.cache_root.mkdir(parents=True, exist_ok=True)
trace = (args.cache_root / "native-meteor-stack.log").open("w", encoding="utf-8")
faulthandler.dump_traceback_later(20, repeat=True, file=trace)
os.environ["METEOR_CONFIG_HOME"] = str(args.cache_root / "config")
os.environ["METEOR_CACHE_ROOT"] = str(args.cache_root / "runtime-cache")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import cv2
import numpy as np
import tifffile
from PIL import ImageCms
from meteorcraft_ui.qt_runtime import prepare_qt
from PyQt6 import QtCore, QtWidgets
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
icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
hashes = {}
for name, trail in (("trails", True), ("empty", False)):
    pixels = np.full((384, 512, 3), 2400, np.uint16)
    if trail:
        cv2.line(pixels, (70, 90), (270, 140), (60000, 60000, 60000), 1)
        cv2.line(pixels, (210, 250), (430, 175), (50000, 50000, 50000), 1)
    photo = folder / (name + ".tif")
    tifffile.imwrite(photo, pixels, photometric="rgb", iccprofile=icc)
    hashes[str(photo)] = hashlib.sha256(photo.read_bytes()).hexdigest()
session.create("meteor-check", folder)
session.apply_material_import(session.scan_materials([folder / "trails.tif"]), "base", session.material_token)
session.apply_material_import(session.scan_materials([folder / "trails.tif", folder / "empty.tif"]),
                              "meteor", session.material_token)
for source in session.project["sources"]:
    session.set_material_role(source["id"], "sky")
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
manual = [[[10., 10.], [20., 10.], [20., 20.], [10., 20.]]]
for source in payload["sources"]:
    source["astrometry"] = {"image_signature": signature(folder / (source["id"] + ".tif")),
                             "payload": model.to_json_payload()}
    if source["id"] == "trails":
        source["polygons"] = manual
        source["user_note"] = "preserve existing manual selection"
write_project(project_path, payload)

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


def idle(seconds=100):
    deadline = time.monotonic() + seconds
    loop = QtCore.QEventLoop()
    timer = QtCore.QTimer()
    quiet_since = [None]
    def poll():
        running = (controller.busy or controller.meteors.running
                   or controller.meteors.pending is not None)
        now = time.monotonic()
        quiet_since[0] = None if running else (quiet_since[0] or now)
        # Automatic selection previews use zero-delay Qt timers. Let the event
        # queue settle before declaring the whole workflow idle.
        if (quiet_since[0] is not None and now - quiet_since[0] >= .1) or now >= deadline:
            loop.quit()
    timer.timeout.connect(poll)
    timer.start(15)
    loop.exec()
    timer.stop()
    if controller.busy or controller.meteors.pending:
        worker = controller.processing.worker
        print("TIMEOUT", controller.processing.request and controller.processing.request["kind"],
              "worker", worker is not None and worker.isRunning(),
              "result", getattr(worker, "result", {}).get("state") if getattr(worker, "result", None) else None,
              "pending", controller.meteors.pending, flush=True)
    assert not controller.busy and not controller.meteors.running and not controller.meteors.pending, "task timed out"


def run(kind, settings=None):
    assert controller.processing.start(kind, purpose="meteor" if kind.startswith("meteor_") else "base", settings=settings)
    idle()
    result = next(r for r in reversed(results) if r.get("kind") == kind)
    assert result["state"] == "completed", result
    return result


try:
    with smoke_window(controller, idle=idle):
        window.show()
        assert controller.open_project(project_path)
        idle()
        bind_external_reference(session, folder, model, icc)
        window._navigate("meteors")
        run("meteor_detect")
        window._meteors.open_review()
        idle()
        review = session.project["meteorcraft_ui"]["meteor_review"]
        candidates = review["frames"]["trails"]["candidates"]
        assert len(candidates) >= 2, review
        assert not review["frames"]["empty"]["candidates"]
        assert all(not c.get("applied") for c in candidates)
        first = candidates[0]["id"]
        window._meteors.select("trails", first)
        idle()
        window.meteor_batch_decision_requested.emit("", "rejected")
        idle()
        window.meteor_decision_requested.emit("trails", first, "accepted")
        idle()
        for view in ("source", "aligned", "composite"):
            window._meteors.set_view(view)
            idle()
            result = next(r for r in reversed(results) if r.get("kind") == "meteor_preview")
            assert result["state"] == "completed", result
            assert isinstance(result.get("pixels"), np.ndarray), result
        (app.activeModalWidget() or window).grab().save(str(args.cache_root / "native-meteor-review.png"))
        run("meteor_adopt")
        review = session.project["meteorcraft_ui"]["meteor_review"]
        assert sum(bool(c.get("applied")) for c in review["frames"]["trails"]["candidates"]) == 1
        assert session.project["sources"][0]["polygons"] == manual
        assert session.meteor_status["valid_base"]
        assert controller.save()
        session.close()
        session.open(project_path)
        assert session.meteor_status["valid_base"]
        assert session.project["meteorcraft_ui"]["meteor_review"]["status"] == "applied"
        assert session.project["sources"][0]["polygons"] == manual
        for name, digest in hashes.items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
finally:
    faulthandler.cancel_dump_traceback_later()
    trace.close()
print("PASS: real detection/review/keep/exclude/adoption/reopen; shared base and manual selection preserved", flush=True)
print("fixture=" + str(project_path), flush=True)

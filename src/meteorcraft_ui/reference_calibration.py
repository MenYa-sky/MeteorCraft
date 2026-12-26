"""Solve the selected external single-frame reference using current catalog gates."""

from meteor_align.i18n import tr
import json
import os

import cv2
import numpy as np
import tifffile
from PyQt5 import QtWidgets

from .application import calibration_actions as calibration, reference_actions
from .application.panorama import signatures_current
from .backend.preparation import _contained_path, _file_identity, _json, mapping
from .ui.dialogs import SolverSettingsDialog


def _external(project):
    selected = mapping(mapping(project.get(reference_actions.META)).get(reference_actions.FIELD))
    model = mapping(project.get("reference_astrometry"))
    if (selected.get("flavor") != "external" or not project.get("reference")
            or selected.get("image") != project["reference"]
            or model.get("kind") in ("native_panorama_v1", "relative_panorama_target_v1")):
        raise ValueError(tr("请选择单张直线投影的外部共同底图。"))
    return selected


def _destination(session, captured):
    selected = _external(captured[2])
    image = selected["image"]
    identity = _file_identity(image)
    record = reference_actions.inspect_image(session, image)
    if record["image_signature"] != selected.get("image_signature") or record["size"] != selected.get("size"):
        raise ValueError(tr("共同底图文件已变化，请重新选择。"))
    with tifffile.TiffFile(image) as tiff:
        page = tiff.pages[0]
        if page.shape[2] != 3:
            raise ValueError(tr("自动定位需要单张三通道 RGB TIFF。带透明通道的底图可导入已有天球模型。"))
        try:
            description = json.loads(page.description or "{}")
        except ValueError:
            description = {}
        if mapping(description).get("producer") == "meteor_align_local_v1":
            raise ValueError(tr("此 TIFF 来自全景拼接，请使用成品对应的画布坐标。"))
    if _file_identity(image) != identity:
        raise ValueError(tr("共同底图在检查时发生变化。"))
    return record, identity


def _verify_quality(catalog, model, payload, settings):
    pairs = payload.get("fit_pairs", [])
    if not isinstance(pairs, list) or not pairs or any(
        not isinstance(pair, dict) or set(pair) != {"hip", "pixel", "icrs_deg", "heldout"} for pair in pairs
    ):
        raise ValueError(tr("共同底图缺少独立保留星记录。"))
    hips = [pair["hip"] for pair in pairs]
    heldout = np.asarray([pair["heldout"] is True for pair in pairs])
    if (any(type(hip) is not int or hip <= 0 for hip in hips)
            or any(type(pair["heldout"]) is not bool for pair in pairs)
            or len(set(hips)) != len(hips)
            or not np.array_equal(heldout, np.asarray(hips) % 4 == 0)
            or np.count_nonzero(heldout) < 12 or np.count_nonzero(~heldout) < 30):
        raise ValueError(tr("共同底图缺少足量且独立的拟合星或保留星。"))
    size = np.asarray((model.image_width_px, model.image_height_px))
    pixels = np.asarray([pair["pixel"] for pair in pairs], dtype=float)
    sky = np.asarray([pair["icrs_deg"] for pair in pairs], dtype=float)
    if (pixels.shape != (len(pairs), 2) or sky.shape != pixels.shape or not np.isfinite(pixels).all()
            or not np.isfinite(sky).all() or np.any(pixels < 0) or np.any(pixels >= size)
            or len(set(map(tuple, pixels))) != len(pixels)):
        raise ValueError(tr("共同底图的星表对应或像素位置无效。"))
    coverage = cv2.contourArea(cv2.convexHull((pixels / size).astype(np.float32)))
    if coverage < .15:
        raise ValueError(tr("共同底图的星表对应覆盖过于集中。"))
    errors = np.linalg.norm(model.sky_to_pixel_points(sky[heldout]) - pixels[heldout], axis=1)
    metrics = dict(matched=len(pairs), fit=int((~heldout).sum()), heldout=int(heldout.sum()),
                   median_px=float(np.median(errors)), p95_px=float(np.percentile(errors, 95)),
                   max_px=float(errors.max()), coverage_fraction=coverage)
    if catalog.nominal_horizontal_fov(settings) > catalog.WIDE_FOV_DEG:
        quadrants, required = catalog.wide_edge_support(pixels[heldout], size)
        metrics.update(edge_holdout_quadrants=quadrants, edge_expected_quadrants=required)
    if failure := catalog._holdout_failure(metrics, errors):
        raise failure
    return metrics


def solve_reference(session, captured, supplied, progress, cancelled):
    files = calibration.check_current(session, captured)
    if cancelled():
        raise InterruptedError(tr("共同底图定位已停止。"))
    record, identity = _destination(session, captured)
    path = record["image"]
    backend = session._backend
    preparation = backend.preparation
    catalog = preparation.catalog
    settings = catalog.validate_settings({**supplied, "independent": False, "batch_neighbors": False,
                                          "reuse_existing": False, "blind_enabled": True})
    artifact = preparation._output({"kind": "reference-solve", "files_dir": files})
    result = []

    def receive(index, model, row):
        result.append((index, model, row))

    project = {"reference": path, "sources": []}
    report = catalog.run_catalog_job(project, settings, artifact, receive, progress, cancelled)
    if cancelled() or report["status"] == "cancelled":
        raise InterruptedError(tr("共同底图定位已停止。"))
    if report["status"] != "completed" or len(result) != 1:
        raise ValueError(tr("{v0}\n诊断目录 {artifact}", v0=report.get('reason') or tr('共同底图定位未通过。'), artifact=artifact))
    index, candidate, row = result[0]
    if (index != -1 or row.get("id") != "reference" or row.get("status") != "solved"
            or not isinstance(candidate, dict) or candidate.get("image_signature") != record["image_signature"]):
        raise ValueError(tr("共同底图定位未生成匹配的模型。"))
    origin = _contained_path(artifact, candidate["origin"])
    if origin.suffix.lower() != ".json" or origin.stat().st_size > 8_000_000:
        raise ValueError(tr("共同底图模型格式无效。"))
    origin_signature = backend.signature(origin)
    verified = preparation.astrometry.inspect_model(origin, path)
    if (verified["image_signature"] != record["image_signature"] or verified["payload"] != candidate["payload"]
            or verified["report"]["projection"] != "rectilinear" or verified["report"]["size"] != record["size"]
            or mapping(verified["payload"].get("source_image")).get("path") != path):
        raise ValueError(tr("模型、尺寸或投影与共同底图不匹配。"))
    model = preparation.astrometry.bound_model(verified, path)
    metrics = _verify_quality(catalog, model, verified["payload"], settings)
    deps = [origin_signature]
    if cancelled():
        raise InterruptedError(tr("共同底图定位已停止。"))
    if _file_identity(path) != identity or not signatures_current([record["image_signature"], *deps], backend.signature):
        raise ValueError(tr("共同底图或模型在验证期间发生变化。"))
    terminal = _contained_path(artifact, "solve-result.json")
    if _json(terminal) != report:
        raise ValueError(tr("共同底图定位的任务记录已变化。"))
    return {**record, "dependencies": deps}, {**verified, "validation": metrics, "solver_settings": settings}


def install(controller):
    actions = controller.reference_actions
    session = controller.session

    def run():
        captured = actions._capture()
        if captured is None or controller.window._meteors.block_manual_draft():
            return
        try:
            selected = _external(captured[2])
            snapshot = {**captured[2], "sources": [{"path": selected["image"], "content_role": "sky"}]}
            previous = mapping(mapping(captured[2].get("reference_astrometry")).get("solver_settings"))
            settings = session._backend.preparation._settings(snapshot, previous, lambda: False)["settings"]
        except Exception as error:
            controller.window.show_error(str(error))
            return

        controller.busy = True
        try:
            dialog = SolverSettingsDialog(settings, controller.window)
            actions.reference_dialog = dialog
            try:
                supplied = dialog.result_settings() if dialog.exec_() == QtWidgets.QDialog.Accepted else None
            finally:
                actions.reference_dialog = None
                dialog.deleteLater()
        finally:
            controller.busy = False
        if supplied is not None:
            actions._start(captured, tr("正在自动定位共同底图…"),
                           lambda cancelled: solve_reference(session, captured, supplied, actions.progress.emit, cancelled),
                           lambda result: actions._apply(captured, *result))
        controller.processing.flush_pending()

    button = controller.window._panorama.calibrate_reference
    button.clicked.connect(run)

    def update():
        try:
            _external(session.project or {})
        except ValueError:
            button.hide()
        else:
            button.show()
        button.setEnabled(not controller.busy)

    controller.window.settings_project_busy_changed.connect(update)
    return update

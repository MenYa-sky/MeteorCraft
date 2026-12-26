"""Check a frozen imported model against a fresh fit of the current sky region."""

from meteor_align.i18n import tr
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np


_SOLVER_CACHE_BYTES = 32 * 1024 * 1024


def _local_solution(modules, path, mask, settings, cancelled):
    storage = modules["storage"]
    root = storage.cache_dir("regional-model-import")
    # The solver writes only JSON here: an independently fit temporary model and its diagnostics.
    # The held-out observations are captured in memory before the directory is removed.
    parent = root / uuid4().hex
    with storage.reserve_cache(parent, _SOLVER_CACHE_BYTES):
        parent.mkdir()
        try:
            with TemporaryDirectory(dir=parent) as attempt:
                solver = modules["catalog_solver"].CatalogSolver(settings, cancelled=cancelled)
                solver.sky_mask = mask
                result, _ = solver.solve(path, Path(attempt) / "independent")
                return result
        finally:
            parent.rmdir()


def _validation(model, pairs, mask, catalog, region, settings):
    # These observations come only from the fresh solver, whose search and
    # matching receive no data from the imported payload.
    hips = [pair["hip"] for pair in pairs]
    pixels = np.asarray([pair["pixel"] for pair in pairs], dtype=float).reshape(-1, 2)
    sky = np.asarray([pair["icrs_deg"] for pair in pairs], dtype=float).reshape(-1, 2)
    heldout = np.asarray([pair["heldout"] for pair in pairs], dtype=bool)
    size = (model.image_width_px, model.image_height_px)
    if (len(set(hips)) != len(hips) or len(set(map(tuple, pixels))) != len(pixels)
            or not np.array_equal(heldout, np.asarray(hips, dtype=int) % 4 == 0)
            or not np.isfinite(sky).all() or not region.region_contains(pixels, size, mask).all()
            or np.count_nonzero(~heldout) < 30 or np.count_nonzero(heldout) < 12):
        raise ValueError(tr("当前天空区域的独立星表对应不足，无法验证导入模型。"))
    coverage = cv2.contourArea(cv2.convexHull((pixels / size).astype(np.float32)))
    sky_fraction = float(mask.mean())
    if coverage < .03 or coverage / max(sky_fraction, 1e-9) < .3:
        raise ValueError(tr("当前天空区域的星点分布不足，无法验证导入模型。"))
    predicted = model.sky_to_pixel_points(sky[heldout])
    errors = np.linalg.norm(predicted - pixels[heldout], axis=1)
    if not np.isfinite(errors).all():
        raise ValueError(tr("导入模型无法映射全部独立留出星。"))
    metrics = dict(matched=len(pairs), fit=int((~heldout).sum()), heldout=int(heldout.sum()),
                   median_px=float(np.median(errors)), p95_px=float(np.percentile(errors, 95)),
                   max_px=float(errors.max()), coverage_fraction=coverage,
                   scope="independent catalog check on current calibration sky region")
    if catalog.nominal_horizontal_fov(settings) > catalog.WIDE_FOV_DEG:
        quadrants, required = catalog.wide_edge_support(pixels[heldout], size, mask)
        metrics.update(edge_holdout_quadrants=quadrants, edge_expected_quadrants=required)
    if failure := catalog._holdout_failure(metrics, errors):
        raise failure
    return metrics


def validate_import(backend, source, record, settings, cancelled):
    modules = backend._verified_imports(("astrometry", "catalog_solver", "sky_region", "storage"))
    astrometry = modules["astrometry"]
    catalog = modules["catalog_solver"]
    region = modules["sky_region"]
    if cancelled():
        raise InterruptedError(tr("已停止模型验证。"))
    path = source["path"]
    model = astrometry.bound_model(record, path)
    try:
        settings = catalog.validate_settings(settings)
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(tr("请核对自动定位的焦距、画幅和拍摄日期。{error}", error=error)) from error
    region_input = source.get("calibration_sky_region")
    mask, evidence = region.make_sky_region(path, region_input, allow_recovery=True)
    if cancelled():
        raise InterruptedError(tr("已停止模型验证。"))
    if evidence["source_signature"] != record["image_signature"]:
        raise ValueError(tr("生成定位天空区域期间照片已变化。"))
    try:
        local = _local_solution(modules, path, mask, settings, cancelled)
    except catalog.CatalogSolveFailure as error:
        raise ValueError(tr("当前区域独立定位未通过：{error}。请核对拍摄参数、天区或重新圈定天空。", error=error)) from error
    if cancelled():
        raise InterruptedError(tr("已停止模型验证。"))
    if local["image_signature"] != record["image_signature"]:
        raise ValueError(tr("独立定位期间照片已变化。"))
    metrics = _validation(model, local["payload"]["fit_pairs"], mask, catalog, region, settings)
    return {**record, "region_input": region_input, "sky_region": evidence, "validation": metrics}

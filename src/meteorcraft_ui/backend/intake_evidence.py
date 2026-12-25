"""Use independent star-catalog evidence to resolve an uncertain intake classification."""

from meteor_align.i18n import tr
from hashlib import sha256
import json
import math

import numpy as np


def _finite(value, default):
    return value if type(value) in (int, float) and math.isfinite(value) else default


def _candidate(source, suggestion):
    if (source.get("content_role") != "unclassified" or source.get("role_confirmed_by") == "user"
            or suggestion.get("requires_review") or suggestion.get("error") or suggestion.get("model_error")):
        return None
    segmentation = suggestion.get("segmentation")
    if not isinstance(segmentation, dict) or segmentation.get("error"):
        return None
    sky, ground, uncertain = (_finite(segmentation.get(name), -1)
                              for name in ("sky_fraction", "ground_fraction", "uncertain_fraction"))
    if (not .005 < sky <= 1 or not 0 <= ground <= 1 or not -1e-12 <= uncertain < .15
            or not math.isclose(sky + ground + uncertain, 1, abs_tol=.005)):
        return None
    mixed = ground > .005
    if not (mixed or sky > .97 and ground < .005):
        return None
    regional = (mixed or bool(source.get("sky_edge_exclusion_required"))
                or bool(suggestion.get("sky_edge_exclusion_suggested"))
                or source.get("calibration_sky_region") is not None)
    return {**source, "content_role": "mixed" if mixed else "sky",
            "sky_edge_exclusion_required": regional, "role_confirmed_by": "automatic_star_validation"}


def _verify(backend, candidate, record, settings):
    backend._check_model(candidate, record, require_rectilinear=True)
    validation = record.get("validation")
    if not isinstance(validation, dict):
        raise ValueError(tr("缺少独立保留星证据。"))
    fit = _finite(validation.get("fit"), 0)
    heldout = _finite(validation.get("heldout"), 0)
    p95 = _finite(validation.get("p95_px"), -1)
    maximum = _finite(validation.get("max_px"), -1)
    coverage = _finite(validation.get("coverage_fraction"), 0)
    regional = bool(candidate["sky_edge_exclusion_required"])
    if (fit < 30 or heldout < 12 or not 0 <= p95 <= maximum or coverage < (.03 if regional else .15)
            or regional and _finite(validation.get("coverage_relative_to_sky"), 0) < .3):
        raise ValueError(tr("独立保留星或天空覆盖证据不足。"))
    if backend.catalog.nominal_horizontal_fov(settings) > backend.catalog.WIDE_FOV_DEG:
        expected = validation.get("edge_expected_quadrants")
        counts = validation.get("edge_holdout_quadrants")
        if (not isinstance(expected, list) or not expected
                or not all(type(i) is int and 0 <= i < 4 for i in expected)
                or not isinstance(counts, list) or len(counts) != 4
                or not all(type(value) is int and value >= 0 for value in counts)):
            raise ValueError(tr("缺少广角边缘独立保留星覆盖证据。"))
    failure = backend.catalog._holdout_failure(validation, np.asarray((p95, maximum)))
    if failure is not None:
        raise failure


def _fail(suggestion, prior, key, reason):
    suggestion["intake_catalog_failures"] = {**prior, key: str(reason)}
    suggestion["reason"] += tr("；星表复核未通过，保留待确认（{reason}）", reason=reason)


def _cancel(cancelled):
    if cancelled():
        raise InterruptedError(tr("已停止星表复核。"))


def review_candidate(backend, snapshot, request, source, suggestion, previous, output, index,
                     progress, cancelled, verify_origin):
    """Return validated fields for one row. All provisional changes stay local."""
    previous = previous if isinstance(previous, dict) else {}
    prior = previous.get("intake_catalog_failures")
    prior = prior.copy() if isinstance(prior, dict) and previous.get("image_signature") == suggestion["image_signature"] else {}
    if prior:
        suggestion["intake_catalog_failures"] = prior
    candidate = _candidate(source, suggestion)
    if candidate is None:
        return {}
    _cancel(cancelled)
    configured = backend._settings({**snapshot, "sources": [candidate]}, request["settings"], cancelled)
    if configured["missing"]:
        return {}
    try:
        settings = backend.catalog.validate_settings(configured["settings"])
    except (KeyError, TypeError, ValueError):
        return {}
    inputs = ["intake-catalog-review-v1", suggestion["image_signature"], candidate["content_role"],
              candidate["sky_edge_exclusion_required"], candidate.get("calibration_sky_region"), settings,
              backend.catalog.WIDE_ASSOCIATION_VERSION]
    key = sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()
    if key in prior:
        _fail(suggestion, prior, key, prior[key])
        return {}
    progress(tr("正在用星表复核不确定素材，不需要输入精确坐标…"))
    try:
        with backend.storage.cache_task():
            mask, region = (backend.region.make_sky_region(candidate["path"],
                            candidate.get("calibration_sky_region"), allow_recovery=False)
                            if candidate["sky_edge_exclusion_required"] else (None, None))
            _cancel(cancelled)
            solver = backend.catalog.CatalogSolver(settings, lambda _message: None, cancelled)
            solver.sky_mask = mask
            solver.region_input = candidate.get("calibration_sky_region")
            record, _ = solver.solve(candidate["path"], output / f"intake-{index:04d}")
            if region is not None:
                record["sky_region"] = region
            _cancel(cancelled)
            _verify(backend, candidate, record, settings)
            verify_origin(output, record)
    except InterruptedError:
        raise
    except Exception as error:
        _cancel(cancelled)
        _fail(suggestion, prior, key, error)
        return {}

    _cancel(cancelled)
    if backend.project.signature(source["path"]) != suggestion["image_signature"]:
        raise ValueError(tr("星表复核期间原图已变化。"))
    role = candidate["content_role"]
    suggestion.update(suggested_role=role, confidence="中",
                      reason=suggestion["reason"] + tr("；独立保留星通过，已核验含天空。"))
    validation = record["validation"]
    return {"content_role": role, "role_confirmed_by": candidate["role_confirmed_by"],
            "sky_edge_exclusion_required": candidate["sky_edge_exclusion_required"],
            "astrometry": record,
            "last_catalog_solve": {"id": source["id"], "status": "solved",
                                   "method": "导入分类星表复核", "validation": validation}}

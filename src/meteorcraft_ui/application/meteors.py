"""Persist the meteor review separately from base geometry and manual regions."""

from meteor_align.i18n import tr
import copy

from ..backend.preparation import mapping
from .manual import manual_index

METEOR_KINDS = ("meteor_detect", "meteor_adopt", "meteor_preview")
DECISIONS = ("pending", "accepted", "rejected")
_FIELD = "meteor_review"
_META = "meteorcraft_ui"
_VERSION = 1


def review_for(project):
    return mapping(mapping(project.get(_META)).get(_FIELD))


def with_review(project, review):
    metadata = mapping(project.get(_META))
    stale = {**mapping(metadata.get("material_stale")), "meteor": review.get("status") != "applied"}
    return {**project, _META: {**metadata, "material_stale": stale, _FIELD: copy.deepcopy(review)}}


def selection_parameters(source, patch=None):
    values = {"expansion_px": source.get("expansion_px", 0), "feather_px": source.get("feather_px", 12)}
    for name, value in (patch or {}).items():
        limit = {"expansion_px": 200, "feather_px": 500}.get(name)
        if (
            limit is None or type(value) not in (float, int) or not 0 <= value <= limit
            or (name == "expansion_px" and type(value) is not int)
        ):
            raise ValueError(tr("外扩须为 0–200 的整数，羽化须在 0–500 范围内。"))
        values[name] = value
    return values


def base_record(project, backend):
    """The imported ICRS model used by the celestial detection and adoption jobs."""
    from .reference_actions import selected_base
    return selected_base(project, backend) if project.get("reference_astrometry") else None


def review_binding(project, backend):
    reference = base_record(project, backend)
    sources = []
    for item in project["sources"]:
        if not backend.enabled(item, "meteor"):
            continue
        try:
            identity = backend.signature(item["path"])
        except (OSError, ValueError):
            identity = None
        sources.append([
            item.get(key) for key in (
                "id", "path", "content_role", "sky_edge_exclusion_required",
                "calibration_sky_region", "astrometry",
            )
        ] + [identity])
    # Keep the signed inputs themselves so the package can rebind embedded
    # models along with their review. External source signatures stay exact.
    return copy.deepcopy([reference, sources, project.get("catalog_solver_settings")])


def review_status(project, backend):
    review = review_for(project)
    valid_base = base_record(project, backend) is not None
    enabled = [source["id"] for source in project["sources"] if backend.enabled(source, "meteor")]
    selected = mapping(mapping(project.get(_META)).get("selected_reference"))
    if selected.get("flavor") == "external" and not project.get("reference_astrometry"):
        from .reference_actions import selected_base
        valid_base = selected_base(project, backend) is not None
        reason = (tr("请重新选择有效的外部全景 TIFF。") if not valid_base else
                  tr("请导入参与流星检测的素材。") if not enabled else "")
        return dict(valid_base=valid_base, can_detect=valid_base and bool(enabled), can_adopt=False,
                    reason=reason, blocked_reason=reason)
    reason = ""
    if not valid_base:
        reference = mapping(project.get("reference_astrometry"))
        reason = (tr("相对底图的流星后置对齐尚未接入。") if reference.get("kind") == "relative_panorama_target_v1"
                  else tr("请先采用当前全景或为外部共同底图导入模型。"))
    elif not enabled:
        reason = tr("没有参与流星检测的素材。")
    elif review.get("status") != "ready":
        if review.get("status") == "stale":
            reason = review.get("reason", "当前流星结果已失效，请重新检测。")
        elif review.get("status") == "applied":
            reason = tr("已采用当前流星选区。")
        else:
            reason = tr("请先完成流星候选检测。")
    else:
        frames = mapping(review.get("frames"))
        for source_id in enabled:
            frame = mapping(frames.get(source_id))
            if frame.get("status") not in ("candidates", "none"):
                reason = tr("有参与素材未完成检测，请重试或在素材页关闭其流星参与。")
                break
            if any(
                c.get("status") not in ("accepted", "rejected")
                for c in frame.get("candidates", [])
            ):
                reason = tr("请先逐项保留或排除候选。")
                break
            if any(
                c.get("status") == "accepted" and (not c.get("mapped_polygon") or frame.get("alignment_error"))
                for c in frame.get("candidates", [])
            ):
                reason = tr("保留的候选缺少可靠定位，请重新定位或排除该候选。")
                break
    return dict(valid_base=valid_base, can_detect=valid_base and bool(enabled),
                can_adopt=not reason, reason=reason, blocked_reason=reason)


def check_saved_meteors(project, path, backend):
    review = review_for(project)
    if not review:
        return project
    if not _valid_review(review):
        return with_review(project, {"version": _VERSION, "status": "stale", "frames": {},
                                     "reason": tr("候选记录无效，请重新检测。")})
    if review["status"] == "stale":
        return project
    enabled = {source["id"] for source in project["sources"] if backend.enabled(source, "meteor")}
    if (
        enabled == set(review["frames"]) and base_record(project, backend) is not None
        and review.get("binding") == review_binding(project, backend)
    ):
        return project
    stale = {**review, "status": "stale", "reason": tr("底图、定位或流星素材已变化，请重新检测。")}
    return with_review(project, clear_applied(stale))


def _valid_review(review):
    frames = review.get("frames")
    if (review.get("version") != _VERSION or not isinstance(frames, dict)
            or review.get("status") not in ("ready", "applied", "stale")):
        return False
    applied = review["status"] == "applied"
    for frame in frames.values():
        if not isinstance(frame, dict) or frame.get("status") not in ("candidates", "none", "failed", "skipped"):
            return False
        candidates = frame.get("candidates")
        if not isinstance(candidates, list) or bool(candidates) != (frame["status"] == "candidates"):
            return False
        if applied and frame["status"] not in ("candidates", "none"):
            return False
        ids = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                return False
            key, status = candidate.get("id"), candidate.get("status")
            if (
                not isinstance(key, str) or not key or key in ids or status not in DECISIONS
                or not _valid_polygon(candidate.get("polygon"))
                or ("mapped_polygon" in candidate and not _valid_polygon(candidate["mapped_polygon"]))
                or type(candidate.get("applied")) is not bool
                or candidate["applied"] != (applied and status == "accepted")
                or (applied and status == "pending")
                or (candidate["applied"] and (not candidate.get("mapped_polygon")
                                               or not isinstance(frame.get("astrometry"), dict)))
            ):
                return False
            ids.add(key)
        try:
            selection_parameters(frame, {name: frame[name] for name in ("expansion_px", "feather_px")})
        except (TypeError, ValueError, KeyError):
            return False
    return True


def _valid_polygon(points):
    return isinstance(points, list) and len(points) >= 3 and all(
        isinstance(point, list) and len(point) == 2
        and all(type(value) in (int, float) and -1e16 < value < 1e16 for value in point)
        for point in points
    )


def clear_applied(review):
    return {
        **review,
        "frames": {key: {**frame, "candidates": [
            {**c, "applied": False} for c in frame.get("candidates", []) if isinstance(c, dict)
        ]} for key, frame in mapping(review.get("frames")).items()
         if isinstance(frame, dict) and isinstance(frame.get("candidates"), list)},
    }


def preview_options(settings):
    view = settings.get("view")
    source_id = settings.get("source_id")
    candidate_id = settings.get("candidate_id") or ""
    if view not in ("source", "aligned", "composite") or not isinstance(source_id, str) or not source_id:
        raise ValueError(tr("请选择素材和有效的流星查看视图。"))
    if not isinstance(candidate_id, str):
        raise ValueError(tr("流星候选编号无效。"))
    manual_index(candidate_id)
    return dict(source_id=source_id, candidate_id=candidate_id, view=view)

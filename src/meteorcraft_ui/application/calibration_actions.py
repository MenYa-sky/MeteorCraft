"""Project-scoped actions for reviewing and restoring single-frame calibration."""

from meteor_align.i18n import tr
from copy import deepcopy
import json
import os
from pathlib import Path
from uuid import uuid4

from ..backend.preparation import _plain_path, mapping, material_role
from .manual import validate_polygon
from .preparation import changed_purposes
from .project_package import read_document
from .recovery import project_signature
from .session import ProjectError
from .regional_model_validation import validate_import


def capture(session):
    with session._mutex:
        active = session._active
        if active is None:
            raise ProjectError(tr("请先打开或新建工程。"))
        return active.material_token, active.path, deepcopy(active.loaded)


def _check_current(session, captured):
    token, path, project = captured
    active = session._active
    if (active is None or active.material_token is not token or active.path != path
            or active.loaded != project or project_signature(path) != active.signature):
        raise ProjectError(tr("工程已变化，请重新开始。"))
    return active


def check_current(session, captured):
    """Return the current workspace after checking the captured project."""
    with session._mutex:
        return _check_current(session, captured).files_dir


def _source(captured, source_id):
    for source in captured[2]["sources"]:
        if source["id"] == source_id:
            return source
    raise ProjectError(tr("找不到所选素材。"))


def _participates(backend, source):
    return any(backend.enabled(source, purpose) for purpose in ("base", "meteor"))


def can_import_model(source):
    return material_role(source) in ("sky", "mixed")


def _requires_regional_validation(source):
    return (material_role(source) == "mixed" or bool(source.get("sky_edge_exclusion_required"))
            or source.get("calibration_sky_region") is not None)


def read_region_editor(session, captured, source_id):
    source = _source(captured, source_id)
    if material_role(source) == "ground":
        raise ProjectError(tr("纯地景照片没有可用于定位的天空区域。"))
    backend = session._backend
    path = source["path"]
    signature = backend.signature(path)
    scan = backend.scan_materials([path])
    if scan["issues"]:
        raise ProjectError(scan["issues"][0]["reason"])
    size = scan["items"][0]
    width, height = size["width"], size["height"]
    pixels = backend.read_material_preview(path)
    if backend.signature(path) != signature:
        raise ProjectError(tr("读取期间原图已变化，请重新打开编辑。"))
    current = mapping(source.get("calibration_sky_region"))
    top = min(height - 1, height * .15)
    right = width - 1
    polygon = [[0, 0], [right, 0], [right, top], [right * .75, top],
               [right * .5, top], [right * .25, top], [0, top]]
    warning = tr("初始轮廓须按照片内容调整。")
    if current.get("source_signature") == signature:
        try:
            polygon = validate_polygon(current["polygon_px"], (width, height))
            warning = ""
        except (KeyError, ValueError):
            warning = tr("旧区域无效，请重新圈定。")
    elif current:
        warning = tr("旧区域对应的照片已变化，请重新圈定。")
    return signature, (width, height), polygon, pixels, warning


def validate_region(session, captured, source_id, signature, size, polygon):
    source = _source(captured, source_id)
    if material_role(source) == "ground":
        raise ProjectError(tr("纯地景照片没有可用于定位的天空区域。"))
    backend = session._backend
    region = backend._verified_imports(("sky_region",))["sky_region"]
    record = {"source_signature": signature, "polygon_px": validate_polygon(polygon, size)}
    region.make_sky_region(source["path"], record)
    new_role = "mixed" if material_role(source) == "unclassified" else source["content_role"]
    updates = {"calibration_sky_region": record, "content_role": new_role,
               "role_confirmed_by": "user", "sky_edge_exclusion_required": True}
    remove = ()
    if any(source.get(key) != updates[key] for key in
           ("calibration_sky_region", "content_role", "sky_edge_exclusion_required")):
        updates["status"] = "待对齐"
        remove = ("astrometry", "last_catalog_solve")
    return {source_id: (updates, remove, signature)}


def read_model_candidate(session, captured, source_id, path, cancelled):
    source = _source(captured, source_id)
    if not can_import_model(source):
        raise ProjectError(tr("请先确认照片为天空或混合。"))
    backend = session._backend
    astrometry = backend._verified_imports(("astrometry",))["astrometry"]
    record = astrometry.inspect_model(path, source["path"])
    # Reject non-JSON numbers before presenting or storing the frozen payload.
    json.dumps(record, allow_nan=False)
    if _requires_regional_validation(source):
        if material_role(source) == "sky" and not source.get("sky_edge_exclusion_required"):
            raise ProjectError(tr("此天空照片的排除区域尚未确认，请先编辑并保存定位天空区域。"))
        project = {**captured[2], "sources": [source]}
        settings = backend.preparation._settings(project, {}, cancelled)
        return record, settings["settings"], settings["missing"]
    backend.preparation._check_model(source, record)
    return record, None, []


def validate_regional_model(session, captured, source_id, record, settings, cancelled):
    source = _source(captured, source_id)
    if not can_import_model(source) or not _requires_regional_validation(source):
        raise ProjectError(tr("当前素材不适用区域模型验证。"))
    backend = session._backend
    validated = validate_import(backend, source, record, settings, cancelled)
    backend.preparation._check_model(source, validated)
    json.dumps(validated, allow_nan=False)
    return validated


def read_single_model(session, captured, source_id, path):
    record, settings, missing = read_model_candidate(session, captured, source_id, path, lambda: False)
    if missing:
        raise ProjectError(tr("请先补全焦距、画幅和拍摄日期。"))
    if settings is not None:
        return validate_regional_model(session, captured, source_id, record, settings, lambda: False)
    return record


def imported_model_patch(source_id, record):
    updates = {"astrometry": record, "last_catalog_solve": {
        "id": source_id, "status": "imported", "reason": tr("已人工确认模型归属。")}}
    return {source_id: (updates, (), record["image_signature"])}


def reuse_models(session, captured, path, include_roles, cancelled):
    backend = session._backend
    path = Path(path).resolve(strict=True)
    if path == captured[1]:
        raise ProjectError(tr("请选择另一个工程。"))
    files = check_current(session, captured)
    astrometry = backend._verified_imports(("astrometry",))["astrometry"]
    previous = backend.load_document(read_document(path), path.parent)
    by_path = {}
    for source in previous["sources"]:
        by_path.setdefault(Path(source["path"]), []).append(source)
    patches, rows = {}, []
    for source in captured[2]["sources"]:
        if cancelled():
            break
        if not _participates(backend, source):
            continue
        source_id = source["id"]
        if material_role(source) == "ground":
            continue
        try:
            signature = backend.signature(source["path"])
            options = [item for item in by_path.get(Path(source["path"]), [])
                       if astrometry.model_current(mapping(item.get("astrometry")), source["path"])]
            if len(options) != 1:
                raise ValueError(tr("旧工程中没有唯一且签名有效的同路径模型。"))
            prior = options[0]
            updates = {}
            if (include_roles and material_role(source) == "unclassified"
                    and source.get("role_confirmed_by") != "user" and material_role(prior) in ("sky", "mixed")):
                updates.update(content_role=prior["content_role"], role_confirmed_by="reused_project")
                if prior.get("sky_edge_exclusion_required"):
                    updates["sky_edge_exclusion_required"] = True
            effective = {**source, **updates}
            if material_role(effective) not in ("sky", "mixed"):
                raise ValueError(tr("请先确认素材分类，或随模型复用已有分类。"))
            effective["content_role"] = material_role(effective)
            if updates:
                backend.preparation._check_model(effective, prior["astrometry"])
            try:
                backend.preparation._check_model(effective, source.get("astrometry"))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                record = deepcopy(prior["astrometry"])
                backend.preparation._check_model(effective, record)
                # A model can be reopened from this payload even if its old JSON is moved.
                record["reused_from_project"] = str(path)
                origin = record.get("origin") or str(path)
                if origin.startswith("files/"):
                    models = _plain_path(files / "models")
                    models.mkdir(exist_ok=True)
                    model_path = models / (uuid4().hex + ".json")
                    backend.save(model_path, record["payload"])
                    record["origin"] = str(model_path)
                else:
                    record["origin"] = str((path.parent / origin).resolve())
                json.dumps(record, allow_nan=False)
                updates["astrometry"] = record
                updates["last_catalog_solve"] = {
                    "id": source_id, "status": "reused", "reason": tr("已复用同一照片的工程定位。")}
                state = tr("已复用定位")
            else:
                state = tr("保留当前有效定位")
                if updates:
                    state += tr("，已补分类")
            if updates:
                patches[source_id] = (updates, (), signature)
            rows.append((source_id, state))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            rows.append((source_id, str(error)))
    return patches, rows


def apply_patches(session, captured, patches):
    """Publish a validated set to both session copies or leave both intact."""
    backend = session._backend
    with session._mutex:
        active = _check_current(session, captured)
        originals, loaded = [], []
        stale = set()
        for original, source in zip(active.original["sources"], active.loaded["sources"]):
            patch = patches.get(source["id"])
            if patch is not None:
                updates, remove, expected_signature = patch
                if backend.signature(source["path"]) != expected_signature:
                    raise ProjectError(tr("原图已变化，请重新检查校准。"))
                before = source
                if remove and "calibration_sky_region" in updates:
                    original = session._without_old_reference(original)
                    source = session._without_old_reference(source)
                original = {**{key: value for key, value in original.items() if key not in remove},
                            **deepcopy(updates)}
                source = {**{key: value for key, value in source.items() if key not in remove},
                          **deepcopy(updates)}
                stale.update(changed_purposes(before, source, backend))
            originals.append(original)
            loaded.append(source)
        if originals != active.original["sources"] or loaded != active.loaded["sources"]:
            session._replace_material_sources(active, originals, loaded, stale)
            return True
        return False


def model_report(record):
    report = mapping(record.get("report"))
    lines = []
    if report:
        lines.extend((tr("投影 · {v0}", v0=report.get('projection', '未记录')),
                      tr("尺寸 · {v0}", v0=report.get('size', '未记录')),
                      tr("有效检查点 · {v0}/{v1}", v0=report.get('valid_samples', '—'), v1=report.get('total_samples', '—'))))
        error = report.get("roundtrip_max_px")
        if isinstance(error, (float, int)):
            lines.append(tr("往返最大误差 · {error:.4f} 像素", error=error))
    validation = mapping(record.get("validation"))
    if validation:
        lines.append(tr("保留星 {v0} 颗", v0=validation.get('heldout', '—')))
        for field, title in (("median_px", tr("保留星中位误差")), ("p95_px", tr("保留星 P95")), ("max_px", tr("保留星最大误差"))):
            if isinstance(error := validation.get(field), (float, int)):
                lines.append(tr("{title} · {error:.2f} 像素", title=title, error=error))
    if record.get("origin"):
        lines.append(tr("模型来源 · {v0}", v0=record['origin']))
    if record.get("reused_from_project"):
        lines.append(tr("复用工程 · {v0}", v0=record['reused_from_project']))
    return "\n".join(lines)


def details(session, captured, source_id):
    backend = session._backend
    astrometry = backend._verified_imports(("astrometry",))["astrometry"]
    project = captured[2]
    entries = [("共同底图", {"path": project.get("reference"), "astrometry": project.get("reference_astrometry")})]
    if source_id is not None:
        entries.append((source_id, _source(captured, source_id)))
    sections = []
    for title, source in entries:
        record = mapping(source.get("astrometry"))
        if not record:
            sections.append(tr("{title} · 无定位记录", title=title))
            continue
        try:
            if title == "共同底图":
                astrometry.bound_model(record, source["path"])
            else:
                backend.preparation._check_model({**source, "content_role": material_role(source)}, record)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            status = str(error)
        else:
            status = tr("绑定有效")
        if record.get("kind") == "native_panorama_v1":
            status += tr(" · 内部全景立体投影，坐标随构图保存")
        sections.append("\n".join(filter(None, (f"{title} · {status}", model_report(record)))))
    sections.append(tr("双向往返误差用于检查数值一致性。实际叠加效果仍需检查。"))
    return "\n\n".join(sections)


class CoveragePublished(str):
    """An export that was published before a stop request could be handled."""


def export_coverage(session, captured, path, cancelled):
    backend = session._backend
    module = backend._verified_imports(("sky_coverage",))["sky_coverage"]
    frames, signatures = [], {}
    for source in captured[2]["sources"]:
        if cancelled():
            return
        if not _participates(backend, source):
            continue
        try:
            signature = backend.signature(source["path"])
            signatures[source["path"]] = signature
            if material_role(source) == "ground":
                raise ValueError(tr("纯地景照片"))
            validated = {**source, "content_role": material_role(source)}
            backend.preparation._check_model(validated, source.get("astrometry"))
            frames.append(module.frame_coverage(validated))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            frames.append({"id": source["id"], "status": "unsolved", "reason": str(error)})
    report = {"frame": "ICRS", "scope": "model footprints only; not a full-field accuracy or complete-sky coverage guarantee",
              "frames": frames}
    destination = Path(path).resolve()
    if destination.suffix.lower() != ".json" or destination.exists():
        raise ProjectError(tr("请选择尚未存在的 JSON 文件名。"))
    staged = destination.with_name(f".{uuid4().hex}.tmp")
    try:
        backend.save(staged, report)
        with session._mutex:
            _check_current(session, captured)
            if cancelled():
                return
            if any(backend.signature(path) != signature for path, signature in signatures.items()):
                raise ProjectError(tr("检查期间原图已变化，请重新导出。"))
            if os.name == "nt":
                staged.rename(destination)
            else:
                os.link(staged, destination)
    finally:
        staged.unlink(missing_ok=True)
    solved = sum(frame["status"] == "solved" for frame in frames)
    return CoveragePublished(tr("已导出覆盖清单 · 有效模型 {solved} 张 · 未提供覆盖 {v1} 张", solved=solved, v1=len(frames) - solved))

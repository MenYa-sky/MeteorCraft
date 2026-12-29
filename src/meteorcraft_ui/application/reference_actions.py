"""Select and verify a common target without editing the source image."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import tifffile

from .calibration_actions import _check_current
from .ha import shared_state
from .meteors import clear_applied, review_for, with_review
from .panorama import signatures_current
from ..backend.preparation import _contained_path, _file_identity, _json, _plain_path, mapping
from .session import ProjectError

FIELD = "selected_reference"
META = "meteorcraft_ui"


def _file(path, extensions):
    path = _plain_path(Path(path))
    if not path.is_absolute() or not path.is_file() or path.suffix.lower() not in extensions:
        raise ValueError("请选择有效的文件：" + str(path))
    return path


def inspect_image(session, path, *, allow_associated=True):
    from meteor_align.image_input import validate_page

    path = _file(path, (".tif", ".tiff"))
    identity = _file_identity(path)
    with tifffile.TiffFile(path) as image:
        if len(image.series) != 1 or len(image.pages) != 1:
            raise ValueError("共同底图必须是单页 RGB TIFF。")
        page = image.pages[0]
        validate_page(page, allow_associated=allow_associated)
        orientation = page.tags.get("Orientation")
        if orientation is not None and int(orientation.value) != 1:
            raise ValueError("请先将 TIFF 保存为标准朝向；应用不会转动底图或模型。")
        if min(page.shape[:2]) < 2:
            raise ValueError("共同底图尺寸无效。")
        size = list(reversed(page.shape[:2]))
    record = dict(image=str(path), size=size, image_signature=session._backend.signature(path),
                  flavor="external", dependencies=[])
    if _file_identity(path) != identity:
        raise ValueError("底图在检查期间发生变化。")
    return record


def _save_preview_asset(root, pixels, suffix):
    from tempfile import NamedTemporaryFile
    _plain_path(root).mkdir(exist_ok=True)
    digest = hashlib.sha256(pixels).hexdigest()
    path = _plain_path(root / (digest + suffix))
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("已保存的工程底图发生变化。")
    else:
        with NamedTemporaryFile(dir=root, delete=False) as temp:
            pending = Path(temp.name)
            try:
                temp.write(pixels)
                temp.close()
                pending.rename(path)
            finally:
                temp.close()
                pending.unlink(missing_ok=True)
    return path


def save_preview_ownership(session, record, seams, composition, pixels):
    root = session.files_dir / "panoramas"
    asset = _save_preview_asset(root, seams.serialize(composition, pixels), ".npz")
    record["preview_ownership"] = session._backend.signature(asset)


def generated_image(session, captured, pixels, composition=None, source_signatures=()):
    """Keep the approved preview's original TIFF when the user adopts it."""
    from tempfile import NamedTemporaryFile
    with session._mutex:
        if captured[1] != session.path or (captured[0] is not None and captured[0] is not session.material_token):
            raise ProjectError("工程已变化，请重新生成底图。")
        root = session.files_dir / "panoramas"
    path = _save_preview_asset(root, pixels, ".tif")
    record = inspect_image(session, path, allow_associated=False)
    record["flavor"] = "desktop_stitch"
    if composition is not None:
        from meteor_align.desktop_stitch import _composition_parts, _validate_alignment
        _, crop, _, layers, _ = _composition_parts(composition)
        from meteor_align.desktop_framing import unpack
        _, local = unpack(composition)
        size = local["target"]["size"] if local else [crop[1]-crop[0], crop[3]-crop[2]]
        if (list(record["size"]) != size
                or len(layers) != len(source_signatures)):
            raise ValueError("底图预览与拼接构图不一致，请重新生成。")
        from meteor_align import native29
        raw, _ = unpack(composition)
        native = native29.native(raw)
        if native:
            record["native_size"] = local["native"] if local else native29.head(raw)["native"]
        geometry_path = _plain_path(root / (hashlib.sha256(composition).hexdigest() + (".mcs" if native else ".pto")))
        with NamedTemporaryFile(dir=root, delete=False) as temp:
            pending = Path(temp.name)
            try:
                temp.write(composition)
                temp.close()
                paths = [Path(row[0]) for row in source_signatures]
                if native:
                    native29.load(raw, paths, None if local else pixels)
                else:
                    _validate_alignment(pending, paths)
                if geometry_path.exists():
                    if geometry_path.read_bytes() != composition:
                        raise ValueError("工程拼接几何文件已变化。")
                else:
                    pending.rename(geometry_path)
            finally:
                temp.close()
                pending.unlink(missing_ok=True)
        signatures = [list(row) for row in source_signatures]
        if not signatures_current(signatures, session._backend.signature):
            raise ValueError("拼接原片已变化，请重新生成底图。")
        record["stitch_geometry"] = dict(pto=session._backend.signature(geometry_path), sources=signatures)
    return record


def inspect_model(session, captured, path):
    image = captured[2].get("reference")
    if not image:
        raise ValueError("请先选择共同底图。")
    selected = mapping(mapping(captured[2].get(META)).get(FIELD))
    record = inspect_image(session, image)
    if not selected or record["image_signature"] != selected.get("image_signature"):
        raise ValueError("请先选择外部共同底图；如文件已变化，请重新选择。")
    path = _file(path, (".json",))
    identity = _file_identity(path)
    if path.stat().st_size > 8_000_000:
        raise ValueError("天球模型文件太大。")
    signature = session._backend.signature(path)
    model = session._backend.preparation.astrometry.inspect_model(path, image, allow_alpha=True)
    if _file_identity(path) != identity or model["image_signature"] != record["image_signature"]:
        raise ValueError("底图或天球模型在检查期间发生变化。")
    record["dependencies"] = [signature]
    return record, model


def selected_base(project, backend):
    selected = mapping(mapping(project.get(META)).get(FIELD))
    model = mapping(project.get("reference_astrometry"))
    dependencies = selected.get("dependencies")
    flavor = selected.get("flavor")
    if (flavor == "external" and not model and dependencies == []
            and selected.get("image") == project.get("reference") and selected.get("image")
            and signatures_current([selected.get("image_signature")], backend.signature)):
        return selected
    if (
        flavor != "external"
        or not isinstance(dependencies, list)
        or len(dependencies) != 1
        or (flavor == "external" and (not isinstance(dependencies[0], list) or not dependencies[0]
                                      or dependencies[0][0] != model.get("origin")))
        or selected.get("image") != project.get("reference")
        or not model.get("payload")
        or model.get("image_signature") != selected.get("image_signature")
        or model.get("kind") in ("native_panorama_v1", "relative_panorama_target_v1")
        or not signatures_current(
            [selected.get("image_signature"), *dependencies], backend.signature,
        )
    ):
        return None
    return model


def apply(session, captured, record, model=None):
    if record.get("flavor") not in ("desktop_stitch", "external"):
        raise ValueError('旧全景合成流程已退役。桌面拼接入口待重建，可选择外部 TIFF 作为共同底图。')
    with session._mutex:
        active = _check_current(session, captured)
        if not signatures_current(
            [record["image_signature"], *record["dependencies"]], session._backend.signature,
        ):
            raise ProjectError("底图或模型已变化，未更新工程。")

        if record["flavor"] == "desktop_stitch":
            from meteor_align.stitch_meteor import detail_record
            metadata = mapping(active.loaded.get(META))
            record = detail_record(record, metadata.get(FIELD))
            record = detail_record(record, metadata.get("stitch_preview"))

        def update(project):
            metadata = dict(mapping(project.get(META)))
            metadata[FIELD] = deepcopy(record)
            if record['flavor'] == 'desktop_stitch':
                metadata['generated_reference'] = deepcopy(record)
            metadata["material_stale"] = {**mapping(metadata.get("material_stale")),
                                          "base": not bool(model), "meteor": True}
            changed = {**project, META: metadata, "reference": record["image"],
                       "sources": [session._without_old_reference(s) for s in project["sources"]]}
            if model is None:
                changed.pop("reference_astrometry", None)
                changed.pop("export_mode", None)
            else:
                changed["reference_astrometry"] = deepcopy(model)
                changed["export_mode"] = "sky_merged"
            review = review_for(changed)
            if review:
                changed = with_review(changed, clear_applied({
                    **review, "status": "stale", "reason": "共同底图已切换，请重新检测流星。",
                }))
            if metadata.get("ha"):
                changed[META]["ha"] = shared_state(changed)
            return changed

        if active.loaded.get("reference") == record["image"] and active.loaded.get("reference_astrometry") == model:
            previous = mapping(mapping(active.loaded.get(META)).get(FIELD))
            if previous == record:
                return False
            if (record["flavor"] == previous.get("flavor") == "external" and model is None
                    and previous.get("external_chart") and {key: value for key, value in previous.items()
                                                           if key != "external_chart"} == record):
                # Re-selecting the same file keeps its verified chart and all reviewed trails.
                return False
            if (record["flavor"] == previous.get("flavor") == "desktop_stitch"
                    and previous.get("stitch_geometry")
                    and previous["stitch_geometry"] == record.get("stitch_geometry")
                    and previous.get("image_signature") == record["image_signature"]):
                # Only attach newly available preview assets. Keep existing meteor decisions.
                record = {**previous, **record}
                for document in (active.original, active.loaded):
                    metadata = dict(mapping(document.get(META)))
                    metadata[FIELD] = deepcopy(record)
                    metadata["generated_reference"] = deepcopy(record)
                    document[META] = metadata
                active.changed()
                return False
        active.original, active.loaded = update(active.original), update(active.loaded)
        active.meteor_token = object()
        active.export_token = object()
        active.export_inspection = active.export_delivery = None
        active.export_settings = {key: value for key, value in active.export_settings.items()
                                  if key != "clipped_confirmation"}
        active.changed()
        return True

def apply_internal_update(session, captured, new, sources, *, verified_inputs=()):
    """Publish a verified migration atomically, keeping original project paths intact."""
    with session._mutex:
        active = _check_current(session, captured)
        old = captured[2][META][FIELD]
        if active.loaded[META].get("stitch_preview") != new or old["flavor"] != "desktop_stitch":
            raise ProjectError("全景底图已变化，请重新检查。")
        participating = [row for row in sources if row.get("stitch_alignment")
                         and row.get("usage") in ("meteor", "both")
                         and row.get("meteor_enabled", row.get("enabled", True))]
        from meteor_align.stitch_meteor import all_stitch_candidates_rejected
        if (participating and all(row.get("stitch_migration_error") for row in participating)
                and any(not all_stitch_candidates_rejected(row) for row in participating)):
            failures = "\n".join(f"{row['id']}：{row['stitch_migration_error']}" for row in participating)
            raise ProjectError("流星落点均未通过核对，已保留原底图。\n" + failures)
        sign = session._backend.signature
        try:
            old_image_current = sign(old["image"]) == old["image_signature"]
        except FileNotFoundError:
            old_image_current = True  # The replacement was registered from the original photos.
        except (OSError, ValueError, TypeError):
            old_image_current = False
        new_geometry = new["stitch_geometry"]
        checks = [new["image_signature"], new_geometry["pto"], *new_geometry["sources"], *verified_inputs]
        if new.get("preview_ownership"):
            checks.append(new["preview_ownership"])
        for row in sources:
            if row.get("stitch_alignment") and not row.get("stitch_migration_error"):
                checks.extend(row["binding"][1:])
        if not old_image_current or not signatures_current(checks, sign):
            raise ProjectError("输入在迁移期间发生变化，已保留原底图。")
        before = {row["id"]: row for row in captured[2]["sources"]}
        changes = {}
        for row in sources:
            previous = before[row["id"]]
            keys = {k for k in previous.keys() | row.keys()
                    if k not in row or k not in previous or previous[k] != row[k]}
            changes[row["id"]] = keys, {k: row[k] for k in keys if k in row}

        def update(document):
            updated = []
            for row in document["sources"]:
                keys, patch = changes[row["id"]]
                updated.append({**{k:v for k,v in row.items() if k not in keys}, **deepcopy(patch)})
            metadata = {**document[META], FIELD: deepcopy(new), "generated_reference": deepcopy(new)}
            changed = {**document, META: metadata, "reference": new["image"], "sources": updated}
            if metadata.get("ha"):
                metadata["ha"] = shared_state(changed)
            return changed

        active.original, active.loaded = update(active.original), update(active.loaded)
        active.meteor_token, active.export_token = object(), object()
        active.export_inspection = active.export_delivery = None
        active.export_settings.pop("clipped_confirmation", None)
        active.changed()

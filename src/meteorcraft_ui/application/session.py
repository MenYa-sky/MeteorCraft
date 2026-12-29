"""Manage an open project and its frontend metadata."""

import copy
import hashlib
import json
import os
import shutil
from collections import Counter
from contextlib import ExitStack, contextmanager
from .edit_history import EditHistory, tracked
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from uuid import uuid4

from ..backend.materials import Cancelled, Progress
from ..backend.preparation import MODES, ROLES, inputs_current, mapping, panorama_mode
from ..backend.project import ProjectBackend
from .ha import input_paths as ha_input_paths
from .export import DEFAULT_SETTINGS, EXPORT_KINDS, EXPORT_VIEWS, PROJECTIONS, group_delivery, input_snapshot, output_items, update_settings
from .material_actions import plan_relinks, relinked_review
from .manual import EditGuard, SIGNATURE_FIELD as MANUAL_SIGNATURE, check_selection_signature, stitched_candidates, validate_polygon
from .meteors import (
    DECISIONS, METEOR_KINDS, base_record, check_saved_meteors, clear_applied, preview_options,
    review_binding, review_for, review_status, selection_parameters, with_review,
)
from .panorama import (
    panorama_parameters, reset_panorama_parameters, signatures_current, store_parameters,
)
from .preparation import (
    KINDS, changed_purposes, merge_processing,
    processing_inputs, processing_snapshot, role_changes,
)
from .project_lock import ProjectInUseError, ProjectLock
from .project_package import package_path, read_package, require_package_path, stage_package
from .recovery import RecoveryStore, SnapshotFence, project_signature, resolve_input_paths

_METADATA = "meteorcraft_ui"
_PAGES = ("materials", "panorama", "meteors", "ha", "export", "settings")
_DEFAULT_PAGE = "materials"
_MATERIAL_PURPOSES = ("base", "meteor")
_INVALID_NAME_CHARACTERS = '<>:"/\\|?*'
_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    *(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in "123456789¹²³"),
}


class ProjectError(Exception):
    """An error that the frontend can display to the user."""


@dataclass
class _OpenProject:
    path: Path
    lock: ProjectLock
    original: dict
    loaded: dict
    files_dir: Path
    signature: list
    last_page: str
    dirty: bool = False
    material_token: object = field(default_factory=object)
    meteor_token: object = field(default_factory=object)
    export_token: object = field(default_factory=object)
    export_settings: dict = field(default_factory=lambda: dict(DEFAULT_SETTINGS))
    export_inspection: dict | None = None
    export_delivery: dict | None = None
    manual_tokens: dict = field(default_factory=dict)
    recovery_fence: SnapshotFence = field(default_factory=SnapshotFence)

    history: EditHistory = field(default_factory=EditHistory)
    files_dirty: bool = False
    saved_document: dict = field(default_factory=dict)

    def __post_init__(self):
        self.recovery_fence.source_path = str(self.path)

    def changed(self):
        self.recovery_fence.advance()
        self.dirty = True


def _save_as_input_signatures(project: dict, directory: Path) -> dict:
    """Capture the identity of original images and external model files."""
    frames = mapping(review_for(project).get("frames")).values()
    models = [project.get("reference_astrometry")]
    models.extend(row.get("astrometry") for row in project["sources"])
    models.extend(mapping(frame).get("astrometry") for frame in frames)
    values = [project.get("reference"), *(mapping(model).get("origin") for model in models)]
    values.extend(ha_input_paths(mapping(project.get(_METADATA)).get("ha")))
    for row in project["sources"]:
        values.extend((row.get("path"), row.get("original_path")))
    paths = {directory / value for value in values if isinstance(value, str) and value}
    signatures = {}
    for path in paths:
        resolved = path.resolve()
        try:
            info = resolved.stat()
        except FileNotFoundError:
            signatures[path] = (resolved, None)
        else:
            signatures[path] = (resolved, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return signatures


def _project_name(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name.strip()
        or name.endswith((".", " "))
        or any(char in _INVALID_NAME_CHARACTERS or ord(char) < 32 for char in name)
    ):
        raise ProjectError("请输入有效的项目名称，名称不能包含特殊字符或以空格、句点结尾。")
    if name.split(".", 1)[0].rstrip(" ").upper() in _RESERVED_NAMES:
        raise ProjectError("该项目名称为 Windows 系统保留名称，请换一个名称。")
    return name


def _new_project(name: str) -> dict:
    return {
        "schema_version": 1,
        "name": name,
        "reference": "",
        "sources": [],
        "import_report": {"imported": 0, "skipped": []},
        _METADATA: {"last_page": _DEFAULT_PAGE},
    }


def _last_page(project: dict) -> str:
    metadata = project.get(_METADATA)
    page = metadata.get("last_page") if isinstance(metadata, dict) else None
    return page if page in _PAGES else _DEFAULT_PAGE


def _write_last_page(project: dict, page: str) -> dict:
    metadata = project.get(_METADATA, {})
    if not isinstance(metadata, dict):
        raise ProjectError("工程中的 MeteorCraft 界面设置格式无效，无法保存当前页面。")
    return {**project, _METADATA: {**metadata, "last_page": page}}


def _material_id(path: str, used_ids: set[str]) -> str:
    stem = "".join(
        "_" if char in _INVALID_NAME_CHARACTERS or ord(char) < 32 else char
        for char in Path(path).stem[:100]
    ).rstrip(". ") or "素材"
    if stem.split(".", 1)[0].rstrip(" ").upper() in _RESERVED_NAMES:
        stem = "_" + stem
    source_id = stem
    index = 2
    while source_id.casefold() in used_ids:
        source_id = f"{stem}_{index}"
        index += 1
    return source_id


def _write_material_stale(project: dict, purposes: set[str]) -> dict:
    purposes = purposes.intersection(_MATERIAL_PURPOSES)
    if not purposes:
        return project
    metadata = project.get(_METADATA, {})
    if not isinstance(metadata, dict) or not isinstance(metadata.get("material_stale", {}), dict):
        raise ProjectError("工程中的素材状态格式无效，无法保存参与名单。")
    stale = {**metadata.get("material_stale", {}), **dict.fromkeys(sorted(purposes), True)}
    metadata = {**metadata, "material_stale": stale}
    return {**project, _METADATA: metadata}


def _publish_new(staged: Path, path: Path) -> None:
    """Publish atomically without overwriting a concurrently created project."""
    try:
        if os.name == "nt":
            staged.rename(path)
        else:
            os.link(staged, path)
    except FileExistsError as error:
        raise ProjectError(f"已有同名项目文件：{path}") from error


def _new_destination(requested: Path) -> Path:
    if not requested.is_absolute():
        raise ProjectError("请选择新工程的完整 .mcproj 路径。")
    path = package_path(requested)
    _project_name(path.stem)
    path = path.parent.resolve(strict=True) / path.name
    if os.path.lexists(path):
        raise ProjectError(f"已有同名项目文件：{path}")
    return path


class ProjectSession:
    """One active project. Operations can safely fail without losing it."""

    def __init__(self, backend_root: Path | str):
        try:
            self._backend = ProjectBackend(backend_root)
        except Exception as error:
            raise ProjectError(f"无法加载工程后端：{error}") from error
        self._active: _OpenProject | None = None
        self._mutex = RLock()

    @property
    def project(self) -> dict | None:
        with self._mutex:
            active = self._active
            if active is None:
                return None
            # Revalidate upstream state even before the first meteor detection.
            # This is a presentation snapshot; do not rewrite the saved document.
            project = active.loaded
            if review_for(project):
                project = check_saved_meteors(project, active.path, self._backend)
                project = with_review(project, {**review_for(project), **review_status(project, self._backend)})
            snapshot = copy.deepcopy(project)
            if active.dirty and isinstance(snapshot.get(_METADATA, {}), dict):
                return _write_last_page(snapshot, active.last_page)
            return snapshot

    @property
    def path(self) -> Path | None:
        active = self._active
        return active.path if active else None

    @property
    def files_dir(self) -> Path | None:
        active = self._active
        return active.files_dir if active else None

    @contextmanager
    def edit(self, *, importing=False):
        with self._mutex:
            active = self._active
            if active is None:
                yield
            else:
                with active.history.edit(active, importing=importing):
                    yield

    @property
    def can_undo(self):
        with self._mutex:
            return bool(self._active and self._active.history.past)

    @property
    def can_redo(self):
        with self._mutex:
            return bool(self._active and self._active.history.future)

    def history_step(self, *, redo=False, busy=False):
        with self._mutex:
            active = self._active
            if not active or busy or not active.history.move(active, redo):
                return False
            dirty = active.files_dirty or _write_last_page(active.original, active.last_page) != active.saved_document
            if not dirty:
                try:
                    self.discard_recovery_snapshot()
                except (OSError, ValueError) as error:
                    active.history.move(active, not redo)
                    raise ProjectError(f"无法停用旧恢复快照，未更改工程：{error}") from error
                active.recovery_fence = SnapshotFence()
                active.recovery_fence.source_path = str(active.path)
            active.material_token = object()
            active.meteor_token = object()
            active.export_token = object()
            active.manual_tokens.clear()
            active.export_inspection = active.export_delivery = None
            active.changed()
            active.dirty = dirty
            return True

    def mark_files_changed(self, files_dir: Path) -> None:
        with self._mutex:
            if self._active and self._active.files_dir == files_dir:
                self._active.files_dirty = True
                self._active.changed()

    @property
    def name(self) -> str:
        active = self._active
        if active is None:
            return ""
        name = active.loaded.get("name")
        return name if isinstance(name, str) and name.strip() else active.path.stem

    @property
    def dirty(self) -> bool:
        active = self._active
        return bool(active and active.dirty)

    @property
    def recovery_revision(self):
        with self._mutex:
            active = self._active
            if not active or not active.dirty or active.recovery_fence.retired:
                return None
            fence = active.recovery_fence
            return fence.session_id, fence.revision

    def recovery_retirement(self):
        with self._mutex:
            active = self._active
            if active is None:
                return None
            fence = active.recovery_fence
            return dict(source_path=str(active.path), session_id=fence.session_id, _fence=fence)

    def capture_recovery_snapshot(self):
        with self._mutex:
            active = self._active
            revision = self.recovery_revision
            if revision is None:
                return None
            document = copy.deepcopy(_write_last_page(active.original, active.last_page))
            return {**self.recovery_retirement(), "revision": revision[1], "baseline": active.signature,
                    "document": document, "_files_dir": active.files_dir}

    def discard_recovery_snapshot(self):
        value = self.recovery_retirement()
        if value is not None:
            RecoveryStore(self._backend).retire(value)

    @property
    def last_page(self) -> str:
        active = self._active
        return active.last_page if active else _DEFAULT_PAGE

    @property
    def material_token(self) -> object | None:
        """Opaque project identity captured before starting a material scan."""
        with self._mutex:
            return self._active.material_token if self._active else None

    def scan_materials(self, paths, progress: Progress | None = None, cancelled: Cancelled | None = None, *, allow_ha=False) -> dict:
        """Inspect files without reading or changing the active project."""
        return self._backend.scan_materials(paths, progress, cancelled, **({'allow_ha': True} if allow_ha else {}))

    def read_material_preview(self, path: str | Path):
        with self._mutex:
            allow_ha = self._active and any(row.get("usage") == "ha" and Path(row["path"]) == Path(path)
                                            for row in self._active.loaded["sources"])
        return self._backend.read_material_preview(path, **({"allow_ha": True} if allow_ha else {}))

    @tracked(importing=True)
    def apply_material_import(self, result: dict, purpose: str, token: object) -> dict:
        """Apply a completed scan to the project that requested it."""
        if purpose not in (*_MATERIAL_PURPOSES, "ha"):
            raise ProjectError("无法识别素材用途。")
        summary = {"added": 0, "shared": 0, "duplicates": 0, "affected_ids": [],
                   "issues": list(result["issues"]), "cancelled": bool(result["cancelled"])}
        if summary["cancelled"]:
            return summary

        with self._mutex:
            active = self._active
            if active is None or token is not active.material_token:
                summary["cancelled"] = True
                summary["issues"].append({"path": "", "reason": "工程已切换，未应用本次导入。"})
                return summary

            original_sources = list(active.original["sources"])
            loaded_sources = list(active.loaded["sources"])
            by_path = {}
            for index, item in enumerate(loaded_sources):
                by_path.setdefault(os.path.normcase(item["path"]), index)
            used_ids = {item["id"].casefold() for item in loaded_sources}
            for item in result["items"]:
                path = item["path"]
                path_key = os.path.normcase(path)
                if path_key in by_path:
                    index = by_path[path_key]
                    existing = loaded_sources[index]
                    if self._backend.belongs(existing, purpose):
                        summary["duplicates"] += 1
                        if purpose == "ha":
                            from .ha import refresh_reimport
                            stamp = self._backend.signature(path)[1:]
                            changed = False
                            for document in (active.original, active.loaded):
                                if refresh_reimport(document, item, stamp):
                                    document["sources"][index].update(image_size=[item["width"], item["height"]],
                                                                       bit_depth=item["bit_depth"], file_size=stamp[0])
                                    changed = True
                            if changed:
                                active.meteor_token = object()
                                active.export_token = object()
                                active.export_inspection = active.export_delivery = None
                                active.changed()
                    elif purpose == "ha" or existing.get("usage") not in _MATERIAL_PURPOSES:
                        summary["duplicates"] += 1
                        summary["issues"].append({
                            "path": path, "reason": "此照片已在工程中，可在素材检查器修改用途。",
                        })
                    else:
                        changes = {"usage": "both", f"{purpose}_enabled": True}
                        original_sources[index] = {**original_sources[index], **changes}
                        loaded_sources[index] = {**existing, **changes}
                        summary["shared"] += 1
                        summary["affected_ids"].append(existing["id"])
                    continue

                source_id = _material_id(path, used_ids)
                new = {
                    "id": source_id, "path": path, "usage": purpose, "enabled": True,
                    "base_enabled": purpose == "base", "meteor_enabled": purpose == "meteor",
                    "polygons": [], "feather_px": 12, "expansion_px": 20,
                    "group_id": "ungrouped", "status": "待对齐", "content_role": "unclassified",
                    "image_size": [item["width"], item["height"]], "bit_depth": item["bit_depth"],
                }
                if "file_size" in item:
                    new["file_size"] = item["file_size"]
                by_path[path_key] = len(loaded_sources)
                used_ids.add(source_id.casefold())
                original_sources.append(new)
                loaded_sources.append(copy.deepcopy(new))
                summary["added"] += 1
                summary["affected_ids"].append(source_id)

            if summary["added"] or summary["shared"]:
                self._replace_material_sources(active, original_sources, loaded_sources, {purpose})
            if summary["added"] or summary["shared"] or summary["issues"]:
                record = {**copy.deepcopy(summary), "purpose": purpose}
                for document in (active.original, active.loaded):
                    document.setdefault(_METADATA, {})["last_import_report"] = copy.deepcopy(record)
                active.changed()
            return summary

    @tracked
    def set_material_enabled(self, source_id: str, purpose: str, enabled: bool) -> None:
        if purpose not in (*_MATERIAL_PURPOSES, "ha"):
            raise ProjectError("无法识别素材用途。")
        with self._mutex:
            active, index, source = self._find_material(source_id)
            if not self._backend.belongs(source, purpose):
                raise ProjectError("该照片尚未设为此用途。")
            self._update_material(active, index, source, {f"{purpose}_enabled": bool(enabled)})

    @tracked
    def set_material_usage(self, source_id: str, usage: str) -> None:
        if usage not in (*_MATERIAL_PURPOSES, "ha", "both"):
            raise ProjectError("无法识别素材用途。")
        with self._mutex:
            active, index, source = self._find_material(source_id)
            if source.get("usage") == "ha" and usage != "ha":
                issues = self._backend.scan_materials([source["path"]])["issues"]
                if issues:
                    raise ProjectError(issues[0]["reason"])
            changes = {"usage": usage}
            for purpose in (*_MATERIAL_PURPOSES, "ha"):
                if self._backend.belongs(changes, purpose) and not self._backend.belongs(source, purpose):
                    if source.get("usage") not in (*_MATERIAL_PURPOSES, "ha"):
                        changes[f"{purpose}_enabled"] = source.get(
                            f"{purpose}_enabled", source.get("enabled", True),
                        )
                    else:
                        changes[f"{purpose}_enabled"] = True
            self._update_material(active, index, source, changes)

    @tracked
    def remove_from_material_purpose(self, source_ids, purpose: str) -> None:
        if purpose not in (*_MATERIAL_PURPOSES, "ha"):
            raise ProjectError("无法识别素材用途。")
        ids = set(source_ids)
        if not ids:
            return
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            matching = {item["id"] for item in active.loaded["sources"] if self._backend.belongs(item, purpose)}
            if ids - matching:
                raise ProjectError("所选素材已变化，请重新选择。")
            remove = self._backend._verified_imports(("material_usage",))["material_usage"].remove_from_purpose
            original, loaded = copy.deepcopy(active.original), copy.deepcopy(active.loaded)
            for document in (original, loaded):
                remove(document, ids, purpose)
            self._apply_material_action(active, original, loaded, {purpose}, ids)

    def relink_material(self, source_id: str, path: Path | str) -> bool:
        plan = self.plan_material_relink(source_id, path)
        return self.apply_material_relink(plan)

    def plan_material_relink(self, source_id, path):
        """Snapshot project inputs before scanning the selected location off the UI thread."""
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开工程。")
            if source_id is not None:
                self._find_material(source_id)
            revision = (active.material_token, active.recovery_fence, active.recovery_fence.revision)
            sources = copy.deepcopy(active.loaded["sources"])
            saved = copy.deepcopy(active.original)
        try:
            target = Path(path).resolve(strict=True)
            if target.is_dir():
                source_id = None
            elif source_id is None:
                raise ValueError("请选择原片所在的文件夹。")
            from .material_relocation import verified_moves
            plan = plan_relinks(self._backend, sources, saved["sources"], target, source_id, revision)
            plan.moves = verified_moves(saved, plan)
            return plan
        except (OSError, ValueError, TypeError) as error:
            raise ProjectError(str(error)) from error

    @tracked
    def apply_material_relink(self, plan):
        """Publish every confirmed replacement together, with one undo record."""
        with self._mutex:
            active = self._active
            if not active or plan.revision != (active.material_token, active.recovery_fence, active.recovery_fence.revision):
                raise ProjectError("工程已变化，请重新选择原片。")
            if not plan.matches:
                return False
            try:
                for source_id, (old, updates, signature) in plan.matches.items():
                    if (source_id != plan.explicit_id or str(old) in plan.moves) and old.is_file():
                        raise ValueError("原路径的照片已恢复，请重新查找。")
                    if self._backend.signature(updates["path"]) != signature:
                        raise ValueError("核对期间照片已变化，请重试。")
            except (OSError, ValueError) as error:
                raise ProjectError(str(error)) from error
            if plan.moves:
                from .material_relocation import relocate
                try:
                    original = relocate(active.original, plan.moves, active.files_dir)
                    loaded = self._load_document(original, active.path)
                except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                    raise ProjectError(f"无法安全恢复底图，未更改工程。{error}") from error
            else:
                original, loaded = copy.deepcopy(active.original), copy.deepcopy(active.loaded)
            pending = {key for key, (old, _, _) in plan.matches.items() if str(old) not in plan.moves}
            groups = self._backend._verified_imports(("groups",))["groups"]
            purposes = set()
            replacements = {}
            reviews = {}
            for item, saved in zip(loaded["sources"], active.original["sources"]):
                key = item["id"]
                if key not in pending:
                    continue
                if item.get("usage") == "ha":
                    purposes.add("ha")
                    continue
                previous, updates, signature = plan.matches[key]
                replacements[previous] = updates["path"]
                # Runtime loading can discard alignment when an input is missing.
                reviews[key] = relinked_review(saved, signature)
                purposes.update(p for p in _MATERIAL_PURPOSES if self._backend.belongs(item, p))

            for document in (original, loaded):
                anchor_groups = {row["id"] for row in document.get("groups", [])
                                 if row.get("anchor_id") in reviews}
                reference = document.get("reference")
                new_reference = reference and replacements.get((active.path.parent / reference).resolve())
                if new_reference:
                    document["reference"] = new_reference
                    document.pop("reference_astrometry", None)
                    purposes.update(_MATERIAL_PURPOSES)
                for item in document["sources"]:
                    key = item["id"]
                    if key in reviews or new_reference or item.get("group_id", "ungrouped") in anchor_groups:
                        groups.invalidate(item)
                    if key not in pending:
                        continue
                    previous, updates, signature = plan.matches[key]
                    # History replays these two documents independently.
                    item.update(copy.deepcopy(updates))
                    if item.get("usage") == "ha":
                        continue
                    item.pop("stitch_migration_error", None)
                    if reviews[key]:
                        item["relinked_review"] = copy.deepcopy(reviews[key])
                    if item.get("original_path") and (active.path.parent / item["original_path"]).resolve() == previous:
                        item["original_path"] = updates["path"]
                    for field_name in ("astrometry", "last_catalog_solve", "manual_points",
                                       "classification_suggestion", "last_export"):
                        item.pop(field_name, None)
                    if item.get("polygons") or MANUAL_SIGNATURE in item:
                        item[MANUAL_SIGNATURE] = list(signature)
                    if region := mapping(item.get("calibration_sky_region")):
                        try:
                            points = validate_polygon(region.get("polygon_px"), updates["image_size"])
                        except ValueError as error:
                            raise ProjectError(f"人工天空选区无法保留：{error}") from error
                        item["calibration_sky_region"] = {**region, "polygon_px": points, "source_signature": list(signature)}
                    item["status"] = "已重关联，需检查选区并重新定位"
            self._apply_material_action(active, original, loaded, purposes, set(plan.matches), moves=plan.moves)
            return True

    def _apply_material_action(self, active, original, loaded, purposes, invalidated_ids, *, moves=None):
        def update(document):
            document = _write_material_stale(document, purposes)
            review = review_for(document)
            if review and "meteor" in purposes:
                review = clear_applied({**review, "status": "stale", "reason": "工程素材已变化，请重新检测。"})
                return with_review(document, review)
            return document
        from .ha import sync_material_layers
        before = active.loaded["sources"]
        if moves:
            # File moves have already rebound the Hα layers, including manual pairs.
            before = [{**row, "path": moves[row["path"]][0]} if row["path"] in moves else row for row in before]
        for document in (original, loaded):
            sync_material_layers(document, before, loaded["sources"])
        replacement = update(original), update(loaded)
        active.original, active.loaded = replacement
        for source_id in invalidated_ids:
            active.manual_tokens.pop(source_id, None)
        if moves or purposes.intersection(_MATERIAL_PURPOSES) or "ha" in purposes:
            active.meteor_token = object()
            active.export_token = object()
            active.export_inspection = active.export_delivery = None
        active.changed()

    @tracked
    def set_material_role(self, source_id: str, role: str) -> None:
        if role not in ROLES:
            raise ProjectError("无法识别素材分类。")
        with self._mutex:
            active, index, source = self._find_material(source_id)
            changes = role_changes(source, role, self._backend.signature)
            updated = {**source, **changes}
            original = {**active.original["sources"][index], **changes}
            if updated == source and original == active.original["sources"][index]:
                return
            original_sources = list(active.original["sources"])
            loaded_sources = list(active.loaded["sources"])
            original_sources[index] = original
            loaded_sources[index] = updated
            self._replace_material_sources(
                active, original_sources, loaded_sources, changed_purposes(source, updated, self._backend),
            )

    @tracked
    def set_ha_adoption(self, effect):
        from meteor_align.ha_adoption import reference_binding, active_effect, is_recipe
        with self._mutex:
            active = self._active
            if not active:
                raise ProjectError("请先打开工程。")
            if effect:
                record = mapping(active.loaded.get(_METADATA)).get("selected_reference") or {}
                if (record.get("image") != active.loaded.get("reference")
                        or reference_binding(record) != effect["reference"]
                        or self._backend.signature(record["image"]) != record["image_signature"]
                        or any(Path(stamp[0]).resolve().parent != active.files_dir / "ha-adopted"
                               or self._backend.signature(stamp[0]) != stamp
                               for stamp in ([effect["preview"]] if is_recipe(effect) else [effect["plane"], effect["preview"]]))):
                    raise ProjectError("Hα 底图或工程已变化，请重新采用。")
                if is_recipe(effect):
                    meta = active.loaded[_METADATA]
                    if active_effect({**active.loaded, _METADATA: {**meta, "ha_adoption": effect}}) is None:
                        raise ProjectError("Hα 底图已经变化。")
            for document in (active.original, active.loaded):
                metadata = document.setdefault(_METADATA, {})
                if effect:
                    metadata["ha_adoption"] = copy.deepcopy(effect)
                else:
                    metadata.pop("ha_adoption", None)
            active.meteor_token = object()
            active.export_token = object()
            active.export_inspection = active.export_delivery = None
            active.changed()

    @tracked
    def set_ha_state(self, state: dict) -> bool:
        """Persist the draft and report whether the material roster needs refreshing."""
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            if mapping(active.loaded.get(_METADATA)).get("ha") == state:
                return False
            roster_changed = False
            layers = {Path(row["path"]): row for row in state.get("layers", [])}
            for document in (active.original, active.loaded):
                kept = []
                for row, loaded in zip(document["sources"], active.loaded["sources"]):
                    if row.get("usage") == "ha":
                        layer = layers.get(Path(loaded["path"]))
                        if layer is None:
                            roster_changed = True
                            continue
                        include = layer.get("include", True)
                        if include != row.get("ha_enabled", row.get("enabled", True)):
                            roster_changed = True
                            row = {**row, "ha_enabled": include}
                    kept.append(row)
                document["sources"] = kept
                document[_METADATA] = {**mapping(document.get(_METADATA)), "ha": copy.deepcopy(state)}
            active.changed()
            return roster_changed

    def store_camera_solution(self, record: dict) -> None:
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            for document in (active.original, active.loaded):
                document[_METADATA] = {**mapping(document.get(_METADATA)), "camera_solution": record}
            active.changed()

    def store_stitch_preview(self, record: dict) -> None:
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            from meteor_align.stitch_meteor import detail_record
            for document in (active.original, active.loaded):
                metadata = dict(mapping(document.get(_METADATA)))
                adopted = metadata.get("selected_reference")
                if adopted and adopted.get("flavor") == "desktop_stitch":
                    # Preserve a historical adopted frame before the editor switches to another one.
                    adopted = detail_record(adopted, metadata.get("stitch_preview"))
                    metadata["selected_reference"] = detail_record(adopted, record)
                document[_METADATA] = {**metadata, "stitch_preview": record}
            active.changed()

    @tracked
    def set_panorama_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ProjectError("无法识别底图模式。")
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            if (
                active.loaded.get("panorama_mode_confirmed") is True
                and mapping(active.loaded.get("panorama")).get("mode") == mode
            ):
                return
            projects = []
            for project in (active.original, active.loaded):
                panorama = project.get("panorama", {})
                if not isinstance(panorama, dict):
                    raise ProjectError("工程中的底图设置格式无效。")
                changed_mode = panorama_mode(project) != mode
                updated = _write_material_stale({
                    **project, "panorama": {**panorama, "mode": mode},
                    "panorama_mode_confirmed": True,
                }, {"base"} if changed_mode else set())
                projects.append(reset_panorama_parameters(updated) if changed_mode else updated)
            active.original, active.loaded = projects
            active.changed()

    @tracked
    def set_panorama_parameters(self, patch: dict) -> dict:
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            current = panorama_parameters(active.loaded)
            try:
                parameters = panorama_parameters(active.loaded, patch)
            except (TypeError, ValueError) as error:
                raise ProjectError(str(error)) from error
            if parameters != current:
                active.original = store_parameters(active.original, parameters)
                active.loaded = store_parameters(active.loaded, parameters)
                active.changed()
            return parameters

    @property
    def meteor_status(self) -> dict:
        with self._mutex:
            active = self._active
            if active is None:
                return dict(valid_base=False, can_detect=False, can_adopt=False,
                            reason="请先打开或新建项目。", blocked_reason="请先打开或新建项目。")
            project = check_saved_meteors(active.loaded, active.path, self._backend)
            return review_status(project, self._backend)

    def _editable_meteor_review(self):
        active = self._active
        if active is None:
            raise ProjectError("请先打开或新建项目。")
        project = check_saved_meteors(active.loaded, active.path, self._backend)
        review = review_for(project)
        if review.get("status") not in ("ready", "applied"):
            raise ProjectError("请先检测当前有效底图的流星候选。")
        return active, clear_applied(review)

    @tracked
    def _write_meteor_review(self, active, review):
        if review != review_for(active.loaded):
            active.original = with_review(active.original, review)
            active.loaded = with_review(active.loaded, review)
            active.meteor_token = object()
            active.changed()

    def set_meteor_candidate_decision(self, source_id: str, candidate_id: str, status: str) -> None:
        self._set_meteor_decisions(source_id, candidate_id, status)

    def set_meteor_candidate_decisions(self, source_id: str, status: str) -> None:
        self._set_meteor_decisions(source_id, "", status)

    def _set_meteor_decisions(self, source_id, candidate_id, status):
        if status not in DECISIONS:
            raise ProjectError("无法识别流星候选决定。")
        with self._mutex:
            active, review = self._editable_meteor_review()
            frames = review["frames"]
            if source_id and source_id not in frames:
                raise ProjectError("找不到该流星素材。")
            selected = [frames[source_id]] if source_id else frames.values()
            candidates = [c for frame in selected for c in frame["candidates"]
                          if not candidate_id or c["id"] == candidate_id]
            if candidate_id and not candidates:
                raise ProjectError("找不到该流星候选。")
            if any(candidate["status"] != status for candidate in candidates):
                for candidate in candidates:
                    candidate["status"] = status
                self._write_meteor_review(active, {**review, "status": "ready"})

    def set_meteor_selection_parameters(self, source_id: str, patch: dict) -> dict:
        with self._mutex:
            active, review = self._editable_meteor_review()
            frame = review["frames"].get(source_id)
            if frame is None:
                raise ProjectError("找不到该流星素材。")
            try:
                values = selection_parameters(frame, patch)
            except (TypeError, ValueError, AttributeError) as error:
                raise ProjectError(str(error)) from error
            if values != selection_parameters(frame):
                frame.update(values)
                self._write_meteor_review(active, {**review, "status": "ready"})
            return values

    def _manual_source(self, source_id):
        active, index, source = self._find_material(source_id)
        if not self._backend.enabled(source, "meteor"):
            raise ProjectError("该素材未参与当前流星处理。")
        return active, index, source

    def manual_selection_status(self, source_id: str) -> dict:
        with self._mutex:
            try:
                active, _, source = self._manual_source(source_id)
            except ProjectError as error:
                return dict(can_edit=False, can_align=False, count=0, polygons=[],
                            parameters=selection_parameters({}), reason=str(error))
            polygons = copy.deepcopy(source.get("polygons", []))
            project = check_saved_meteors(active.loaded, active.path, self._backend)
            review = review_for(project)
            frame = mapping(mapping(review.get("frames")).get(source_id)) if review.get("status") == "applied" else {}
            can_align = bool(polygons and base_record(project, self._backend)
                             and (source.get("astrometry") or frame.get("astrometry")))
            reason = ""
            try:
                if polygons:
                    check_selection_signature(source, self._backend.signature)
            except (OSError, ValueError) as error:
                reason = str(error)
                can_align = False
            return dict(can_edit=True, can_align=can_align, count=len(polygons), polygons=polygons,
                        parameters=selection_parameters(source), reason=reason)

    def create_manual_edit(self, source_id: str) -> dict:
        with self._mutex:
            active, _, source = self._manual_source(source_id)
            try:
                signature = self._backend.signature(source["path"])
                scanned = self._backend.scan_materials([source["path"]])
                if scanned["issues"]:
                    raise ValueError(scanned["issues"][0]["reason"])
                size = scanned["items"][0]
                if self._backend.signature(source["path"]) != signature:
                    raise ValueError("读取期间原图已变化，请重新加载。")
            except (OSError, ValueError) as error:
                raise ProjectError(str(error)) from error
            return {"source_id": source_id, "path": source["path"], "signature": signature,
                    "source_size": [size["width"], size["height"]],
                    "polygons": copy.deepcopy(source.get("polygons", [])),
                    "parameters": selection_parameters(source),
                    "_token": EditGuard(active.material_token, active.manual_tokens.setdefault(source_id, object()),
                                        source_id, tuple(signature), (size["width"], size["height"]))}

    def apply_manual_edit(self, edit: dict, polygons) -> dict:
        with self._mutex:
            guard = edit.get("_token") if isinstance(edit, dict) else None
            if not isinstance(guard, EditGuard) or edit.get("source_id") != guard.source:
                raise ProjectError("人工选区编辑记录无效，请重新打开编辑。")
            active, index, source = self._manual_source(edit["source_id"])
            current = source.get("polygons", [])
            try:
                signature = self._backend.signature(source["path"])
                if (active.material_token is not guard.project
                        or active.manual_tokens.get(source["id"]) is not guard.revision
                        or tuple(signature) != guard.signature or project_signature(active.path) != active.signature):
                    raise ValueError("原图、工程或人工选区已变化，请重新打开选区编辑。")
                if not isinstance(polygons, (tuple, list)) or len(polygons) not in (len(current), len(current) + 1):
                    raise ValueError("请闭合一个新选区或修改已有选区；撤销使用独立操作。")
                if current and MANUAL_SIGNATURE in source and source[MANUAL_SIGNATURE] != signature and any(
                    polygon == existing for polygon, existing in zip(polygons, current)
                ):
                    raise ValueError("原图已变化。请撤销旧选区后重新绘制，或修改全部旧选区再应用。")
                # Historical polygons can contain geometry the current editor would reject.
                # Preserve unchanged polygons and enforce the new contract on edits only.
                updated = [copy.deepcopy(polygon) if i < len(current) and polygon == current[i]
                           else validate_polygon(polygon, guard.size)
                           for i, polygon in enumerate(polygons)]
            except (OSError, ValueError) as error:
                raise ProjectError(str(error)) from error
            changes = {"polygons": updated}
            if updated != current:
                changes[MANUAL_SIGNATURE] = signature
            return self._write_manual_selection(active, index, source, changes)

    def undo_manual_selection(self, source_id: str) -> dict:
        with self._mutex:
            active, index, source = self._manual_source(source_id)
            polygons = source.get("polygons", [])
            if not polygons:
                raise ProjectError("当前素材没有可撤销的人工选区。")
            changes = {"polygons": polygons[:-1]}
            return self._write_manual_selection(active, index, source, changes)

    def set_manual_selection_parameters(self, source_id: str, patch: dict) -> dict:
        with self._mutex:
            active, index, source = self._manual_source(source_id)
            try:
                parameters = selection_parameters(source, patch)
            except (AttributeError, TypeError, ValueError) as error:
                raise ProjectError(str(error)) from error
            if parameters != selection_parameters(source):
                self._write_manual_selection(active, index, source, parameters)
            return parameters

    @tracked
    def _write_manual_selection(self, active, index, source, changes):
        if "polygons" in changes and source.get("stitch_alignment") and not source.get("stitch_migration_error"):
            record = active.loaded.get("meteorcraft_ui", {}).get("selected_reference") or {}
            from meteor_align.project import spherical_reference
            if spherical_reference(active.loaded):
                from meteor_align.stitch_meteor import base_identity, current_alignment, geometry
                try:
                    from meteor_align.project import binding
                    if changes["polygons"]:
                        check_selection_signature({**source, **changes}, self._backend.signature)
                    chart, _, deps = geometry(record)
                    if not current_alignment(source, binding(source["path"], record["image"]),
                                             base_identity(record, chart, deps)):
                        raise ValueError("星点定位已变化，请重新对齐后再应用手动选区。")
                    model = copy.deepcopy(source["stitch_alignment"])
                    model["candidates"] = stitched_candidates(model, changes["polygons"])
                    changes = {**changes, "stitch_alignment": model}
                except (KeyError, OSError, ValueError) as error:
                    raise ProjectError(str(error)) from error
        changed = any(source.get(key) != value for key, value in changes.items())
        updated = {**source, **changes}
        if changed:
            loaded = active.loaded
            original = active.original
            # Update only the manual source fields, independently of automatic review and adopted geometry.
            old_sources, new_sources = list(original["sources"]), list(loaded["sources"])
            old_sources[index] = {**old_sources[index], **copy.deepcopy(changes)}
            old_sources[index].pop("canvas_status", None)
            updated.pop("canvas_status", None)
            new_sources[index] = updated
            active.original = {**original, "sources": old_sources}
            active.loaded = {**loaded, "sources": new_sources}
            active.manual_tokens[source["id"]] = object()
            if "stitch_alignment" in changes:
                active.meteor_token, active.export_token = object(), object()
                active.export_inspection = active.export_delivery = None
            active.changed()
        return dict(source_id=source["id"], polygons=copy.deepcopy(updated.get("polygons", [])),
                    parameters=selection_parameters(updated), changed=changed)


    def _export_snapshot(self, active):
        project = active.loaded
        return input_snapshot(project, active.path, self._backend, active.export_settings["route"], active.export_settings)

    @staticmethod
    def _export_key(settings, snapshot):
        data = json.dumps([settings, snapshot], sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(data.encode("ascii")).hexdigest()

    @property
    def export_status(self) -> dict:
        with self._mutex:
            active = self._active
            settings = active.export_settings if active else DEFAULT_SETTINGS
            route = settings["route"]
            snapshot = self._export_snapshot(active) if active else {}
            key = self._export_key(settings, snapshot)
            preview_options = {"route": route}
            preview_key = self._export_key(preview_options, snapshot)
            status = dict(**settings, status="idle", can_inspect=active is not None, can_preview=False,
                          can_export=False, message="正在等待检查导出输入。" if active else "请先打开或新建项目。",
                          items=output_items(route, meteor_layer_only=settings["meteor_layer_only"]),
                          navigation=None, inspection=None, delivery=None,
                          projection=PROJECTIONS.get(mapping(snapshot.get("parameters")).get("projection"), ""),
                          enabled_count=0, boundary_count=0, inspection_key=key, preview_key=preview_key)
            status["has_meteors"] = snapshot.get("has_meteors", False)
            status["ha_available"] = bool(snapshot.get("ha"))
            status["ha_only"] = bool(snapshot.get("ha_only"))
            status["ha_project"] = bool((snapshot.get("ha") or {}).get("stitch"))
            status["stitch_group"] = bool(snapshot.get("stitch_group"))
            if active is None:
                return status
            inspection, delivery = active.export_inspection, active.export_delivery
            if inspection and (inspection["key"] == key or inspection.get("preview_key") == preview_key):
                dependencies = inspection["dependencies"]
                if not dependencies or signatures_current(dependencies, self._backend.signature):
                    if inspection["key"] == key:
                        report = copy.deepcopy(inspection["report"])
                        status.update(report, status="ready" if report["can_export"] else "blocked", inspection=report)
                else:
                    status["inspection_key"] = key + "-changed"
                    status["preview_key"] = preview_key + "-changed"
            if (delivery and delivery["key"] == key
                    and signatures_current(delivery["dependencies"], self._backend.signature)
                    and signatures_current([f["signature"] for f in delivery["result"]["files"]], self._backend.signature)):
                published = copy.deepcopy(delivery["result"])
                status.update(status="completed", message=f"已导出 {len(published['files'])} 项。",
                              items=published["files"], delivery=published)
            return status

    def set_export_settings(self, patch: dict) -> None:
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            try:
                settings = update_settings(active.export_settings, patch)
            except ValueError as error:
                raise ProjectError(str(error)) from error
            if settings != active.export_settings:
                active.export_settings = settings
                active.export_token = object()

    def _create_export_request(self, active, kind, settings):
        if active.export_settings["route"] != "B":
            raise ProjectError('旧全景合成流程已退役。桌面拼接入口待重建，可选择外部 TIFF 作为共同底图。')
        view = (settings or {}).get("view", "composite")
        if view not in EXPORT_VIEWS or (settings and set(settings) - {"view"}):
            raise ProjectError("无法识别导出预览视图。")
        snapshot = self._export_snapshot(active)
        request = dict(kind=kind, path=active.path, files_dir=active.files_dir, token=active.export_token, view=view,
                       export_settings=copy.deepcopy(active.export_settings), **snapshot)
        if kind == "export_preview":
            request["preview_project_token"] = active.material_token
        return request

    def _apply_export_processing(self, active, request, result, summary):
        kind = request["kind"]
        stale = dict(kind=kind, state="stale", changed=False, partial=False,
                     message="工程、导出设置或输入已变化，未发布本次结果。")
        staging = summary.get("staging_directory")

        def unfinished(record):
            if staging and group_delivery(request) and self._backend.export.discard_group_stage(request, result):
                return {key: value for key, value in record.items() if key != "staging_directory"}
            if staging:
                return {**record, "staging_directory": staging,
                        "message": f"{record['message']}\n成品未发布。暂存目录 {staging}"}
            return record

        if active is None or (kind != "export_preview" and (
                active.export_token is not request["token"] or active.export_settings != request["export_settings"])):
            return unfinished(stale)
        if kind == "export_preview" and (active.material_token is not request["preview_project_token"]
                or active.path != request["path"] or any(
                active.export_settings.get(k) != request["export_settings"].get(k)
                for k in ("background","meteor_layer_only","route"))):
            return unfinished(stale)
        if result["state"] == "cancelled":
            return unfinished(summary)
        snapshot = self._export_snapshot(active)
        deps = result.get("_verified_dependencies", [])
        if (any(request.get(key) != snapshot.get(key) for key in snapshot.keys() | {"ha"})
                or (deps and not signatures_current(deps, self._backend.signature))):
            return unfinished(stale)
        key = self._export_key(active.export_settings, snapshot)
        if "inspection" in result and active.export_settings == request["export_settings"]:
            active.export_inspection = dict(key=key, dependencies=deps, report=copy.deepcopy(result["inspection"]),
                                            preview_key=self._export_key({"route":active.export_settings["route"]},snapshot))
        if result["state"] != "completed":
            return unfinished(summary)
        if kind == "export_preview":
            summary["pixels"] = result["pixels"]
        elif kind == "export_run":
            try:
                if not deps or project_signature(active.path) != active.signature:
                    return unfinished(stale)
                delivery = self._backend.export.publish(request, result)
            except (OSError, ValueError, TypeError, KeyError) as error:
                return unfinished({**summary, "state": "failed", "message": str(error)})
            active.export_delivery = dict(key=key, dependencies=deps, result=delivery)
            message = f"已导出 {len(delivery['files'])} 项。"
            summary.pop("staging_directory", None)
            summary.update(delivery=copy.deepcopy(delivery), message=message)
        return summary

    def create_processing_request(
        self, kind: str, purpose: str = "base", settings: dict | None = None, mode: str | None = None,
    ) -> dict:
        if kind in METEOR_KINDS:
            purpose = "meteor"
        if kind not in (*KINDS, *METEOR_KINDS, *EXPORT_KINDS) or purpose not in _MATERIAL_PURPOSES:
            raise ProjectError("无法识别素材处理任务。")
        if settings is not None and not isinstance(settings, dict):
            raise ProjectError("定位设置格式无效。")
        if mode is not None and mode not in MODES:
            raise ProjectError("无法识别底图模式。")
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            if kind in EXPORT_KINDS:
                return self._create_export_request(active, kind, settings)
            selected_mode = mode or panorama_mode(active.loaded)
            request = {
                "kind": kind, "purpose": purpose, "mode": selected_mode,
                "settings": copy.deepcopy(settings or {}), "token": active.material_token,
                "path": active.path, "files_dir": active.files_dir, "snapshot": processing_snapshot(
                    active.loaded, self._backend, purpose, selected_mode,
                ),
                "inputs": copy.deepcopy(processing_inputs(active.loaded, self._backend, purpose,
                                                           include_manual=kind == "meteor_preview")),
            }
            if kind in METEOR_KINDS:
                project = check_saved_meteors(active.loaded, active.path, self._backend)
                flags = review_status(project, self._backend)
                try:
                    options = preview_options(request["settings"]) if kind == "meteor_preview" else {}
                except ValueError as error:
                    raise ProjectError(str(error)) from error
                from meteor_align.project import spherical_reference
                group_preview = (kind == "meteor_preview" and options["view"] == "composite"
                                 and spherical_reference(project))
                if group_preview:
                    request["stitch_group"] = True
                if kind in ("meteor_detect", "meteor_adopt") and spherical_reference(project):
                    raise ProjectError("请在流星处理页对齐星点并检测流星，然后逐条检查候选。")
                if (kind == "meteor_detect" and not flags["can_detect"]) or (
                    kind == "meteor_adopt" and not flags["can_adopt"]
                ) or (kind == "meteor_preview" and options["view"] != "source" and not group_preview and not flags["valid_base"]):
                    raise ProjectError(flags["reason"])
                review = review_for(project)
                if (kind == "meteor_preview" and review.get("status") == "stale" and options["view"] == "aligned"
                        and options["candidate_id"] and not options["candidate_id"].startswith("manual:")):
                    raise ProjectError("底图或定位已变化，请重新检测后查看对齐效果。")
                request.update(meteor_token=active.meteor_token, binding=review_binding(project, self._backend),
                               review=copy.deepcopy(review), options=options)
            return request

    def run_processing_request(
        self, request: dict, progress: Progress | None = None, cancelled: Cancelled | None = None,
    ) -> dict:
        kind = request["kind"]
        if kind in EXPORT_KINDS:
            backend = self._backend.export
        elif kind in METEOR_KINDS:
            backend = self._backend.meteors
        else:
            if kind not in KINDS:
                raise ProjectError("未知任务类型。")
            backend = self._backend.preparation
        return backend.run(
            request, progress or (lambda done, total, message: None), cancelled or (lambda: False),
        )


    def collect_processing_result(
        self, request: dict, launch_result: dict, exit_code: int, cancelled: bool,
    ) -> dict:
        if request["kind"] in EXPORT_KINDS:
            return self._backend.export.collect(request, launch_result, exit_code, cancelled)
        if request["kind"] in METEOR_KINDS:
            return self._backend.meteors.collect(request, launch_result, exit_code, cancelled)
        raise ProjectError("此任务没有后台进程结果。")

    def apply_processing_result(self, request: dict, result: dict) -> dict:
        kind = request["kind"]
        if kind not in (*KINDS, *METEOR_KINDS, *EXPORT_KINDS):
            raise ProjectError("未知任务类型。")
        summary = copy.deepcopy({key: value for key, value in result.items()
                                 if not key.startswith("_") and key != "pixels"})
        summary.update(kind=kind, partial=False, changed=False)
        if "items" in summary:
            summary["counts"] = dict(Counter(row["state"] for row in summary["items"]))
        with self._mutex:
            active = self._active
            if result.get("kind") != kind:
                raise ProjectError("任务结果类型与当前请求不一致。")
            if kind in EXPORT_KINDS:
                return self._apply_export_processing(active, request, result, summary)
            same_project = active is not None and active.material_token is request["token"]
            if (
                not same_project
                or request["inputs"] != processing_inputs(active.loaded, self._backend, request["purpose"],
                                                          include_manual=kind == "meteor_preview")
                or not inputs_current(result.get("_inputs", {}))
            ):
                return {"kind": kind, "state": "stale", "changed": False, "partial": False,
                        "message": "工程或输入素材已变化，本次结果未应用。"}
            if kind in METEOR_KINDS:
                return self._apply_meteor_processing(active, request, result, summary)
            if kind == "classify":
                with active.history.edit(active, classified=set(result.get("_source_patches", {}))):
                    self._apply_material_processing(active, request, result, summary)
            elif kind == "solve":
                self._apply_material_processing(active, request, result, summary)
            return summary

    def _apply_meteor_processing(self, active, request, result, summary):
        if result["state"] != "completed":
            return summary
        project = check_saved_meteors(active.loaded, active.path, self._backend)
        kind = request["kind"]
        source_preview = kind == "meteor_preview" and request["options"]["view"] == "source"
        if request.get("stitch_group"):
            snapshot = request["snapshot"]
            current = processing_snapshot(project, self._backend, "meteor", request["mode"])
            reference = snapshot["meteorcraft_ui"]["selected_reference"]
            geometry = reference.get("stitch_geometry") or {}
            dependencies = [reference.get("image_signature")]
            if reference.get("flavor") == "desktop_stitch":
                dependencies.extend([geometry.get("pto"), *geometry.get("sources", [])])
            if (not signatures_current(dependencies, self._backend.signature)
                    or reference != current.get("meteorcraft_ui", {}).get("selected_reference")
                    or snapshot["meteorcraft_ui"].get("ha_adoption") != current["meteorcraft_ui"].get("ha_adoption")
                    or snapshot["meteorcraft_ui"].get("target_sky_mask") != current["meteorcraft_ui"].get("target_sky_mask")
                    or snapshot["sources"] != current["sources"]):
                return {"kind": kind, "state": "stale", "changed": False, "partial": False,
                        "message": "工程底图或流星选区已变化，请刷新预览。"}
        if (
            active.meteor_token is not request["meteor_token"]
            or request["review"] != review_for(project)
            or request["binding"] != review_binding(project, self._backend)
            or (not source_preview and not request.get("stitch_group") and base_record(project, self._backend) is None)
        ):
            return {"kind": kind, "state": "stale", "changed": False, "partial": False,
                    "message": "底图、定位、候选或素材已变化，本次结果未应用。"}
        if kind != "meteor_preview":
            before = active.meteor_token
            self._write_meteor_review(active, result["_review"])
            summary["changed"] = active.meteor_token is not before
        elif "pixels" in result:
            summary["pixels"] = result["pixels"]
        return summary


    @staticmethod
    def _without_old_reference(source):
        removed = {"stitch_migration_error", "stitch_alignment", "matrix", "metrics", "binding", "canvas_status", "calibration", "error", "last_export"}
        item = {key: value for key, value in source.items() if key not in removed}
        item["status"] = "待对齐"
        return item

    def _apply_material_processing(self, active, request, result, summary):
        kind = request["kind"]
        allowed_ids = {source["id"] for source in request["snapshot"]["sources"]}
        patches = {key: copy.deepcopy(value) for key, value in result.get("_source_patches", {}).items()
                   if key in allowed_ids}
        project_patch = {}
        if kind == "solve" and "_settings" in result:
            project_patch["catalog_solver_settings"] = copy.deepcopy(result["_settings"])
            if result.get("_journal"):
                project_patch["auto_attempts_v2"] = {
                    **mapping(active.original.get("auto_attempts_v2")), **copy.deepcopy(result["_journal"]),
                }
        original = merge_processing(active.original, patches, kind, project_patch)
        loaded = merge_processing(active.loaded, patches, kind, copy.deepcopy(project_patch))
        stale = set()
        for before, after in zip(active.loaded["sources"], loaded["sources"]):
            stale.update(changed_purposes(before, after, self._backend))
        if original != active.original or loaded != active.loaded:
            original = _write_material_stale(original, stale)
            loaded = _write_material_stale(loaded, stale)
            active.original, active.loaded = original, loaded
            active.changed()
            summary["changed"] = True
        summary["partial"] = result["state"] in ("cancelled", "failed") and bool(patches)

    def _find_material(self, source_id: str) -> tuple[_OpenProject, int, dict]:
        active = self._active
        if active is None:
            raise ProjectError("请先打开或新建项目。")
        for index, item in enumerate(active.loaded["sources"]):
            if item["id"] == source_id:
                return active, index, item
        raise ProjectError("找不到所选素材。")

    def _update_material(self, active: _OpenProject, index: int, source: dict, changes: dict) -> None:
        updated = {**source, **changes}
        stale_purposes = {
            purpose for purpose in _MATERIAL_PURPOSES
            if bool(self._backend.enabled(source, purpose)) != bool(self._backend.enabled(updated, purpose))
        }
        if not stale_purposes and source.get("usage") == updated.get("usage") and source.get("ha_enabled") == updated.get("ha_enabled"):
            return
        original_sources = list(active.original["sources"])
        loaded_sources = list(active.loaded["sources"])
        original_sources[index] = {**original_sources[index], **changes}
        loaded_sources[index] = updated
        self._replace_material_sources(active, original_sources, loaded_sources, stale_purposes)

    @staticmethod
    def _replace_material_sources(
        active: _OpenProject, original_sources: list, loaded_sources: list, stale_purposes: set[str],
    ) -> None:
        for before, after in zip(active.loaded["sources"], loaded_sources):
            if any(before.get(key) != after.get(key) for key in ("id", "path", "usage", "enabled", "meteor_enabled")):
                active.manual_tokens.pop(before["id"], None)
        original = _write_material_stale({**active.original, "sources": original_sources}, stale_purposes)
        loaded = _write_material_stale({**active.loaded, "sources": loaded_sources}, stale_purposes)
        from .ha import sync_material_layers
        for document in (original, loaded):
            sync_material_layers(document, active.loaded["sources"], loaded_sources)
        active.original, active.loaded = original, loaded
        active.changed()

    def _workspace(self, path: Path, rollback: ExitStack) -> Path:
        storage = self._backend._verified_imports(("storage",))["storage"]
        root = storage.cache_dir("project-workspaces")
        if path.is_relative_to(root):
            raise ProjectError("请将工程文件保存在临时工作目录之外。")
        folder = root / uuid4().hex
        folder.mkdir()
        rollback.callback(shutil.rmtree, folder, ignore_errors=True)
        files = folder / "files"
        files.mkdir()
        return files

    def _load_document(self, original: dict, path: Path) -> dict:
        loaded = self._backend.load_document(copy.deepcopy(original), path.parent)
        return check_saved_meteors(loaded, path, self._backend)

    def create(self, name: str, directory: Path | str, *, template: dict | None = None) -> None:
        with self._mutex, ExitStack() as rollback:
            try:
                name = _project_name(name)
                if isinstance(directory, str) and not directory.strip():
                    raise ProjectError("请选择已存在的项目保存文件夹。")
                parent = Path(directory).expanduser().resolve()
                if not parent.is_dir():
                    raise ProjectError("请选择已存在的项目保存文件夹。")
                path = _new_destination(parent / name)
                lock = self._lock(path, rollback)
                files = self._workspace(path, rollback)
                original = _new_project(path.stem) if template is None else resolve_input_paths(template, parent)
                original["name"] = path.stem
                source_files = self.files_dir if template is not None and self.files_dir else files
                with stage_package(path, original, source_files) as staged:
                    if source_files != files:
                        original = read_package(staged, files)
                    loaded = self._load_document(original, path)
                    signature = project_signature(staged)
                    _publish_new(staged, path)
                self._activate(_OpenProject(path, lock, original, loaded, files, signature, _last_page(original)))
                rollback.pop_all()
            except ProjectError:
                raise
            except Exception as error:
                raise ProjectError(f"无法创建项目：{error}") from error

    def open(self, path: Path | str) -> None:
        with self._mutex, ExitStack() as rollback:
            try:
                resolved = require_package_path(Path(path).expanduser()).resolve()
                if resolved == self.path:
                    return
                if not resolved.is_file():
                    raise ProjectError(f"找不到项目文件：{resolved}")
                lock = self._lock(resolved, rollback)
                files = self._workspace(resolved, rollback)
                signature = project_signature(resolved)
                original = resolve_input_paths(read_package(resolved, files), resolved.parent)
                loaded = self._load_document(original, resolved)
                if project_signature(resolved) != signature:
                    raise ProjectError("读取期间项目文件已变化，请重新打开。")
                self._activate(_OpenProject(resolved, lock, original, loaded, files, signature, _last_page(original)))
                rollback.pop_all()
            except ProjectError:
                raise
            except Exception as error:
                raise ProjectError(f"无法打开项目：{error}") from error

    def save(self) -> None:
        with self._mutex:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            if not active.dirty:
                return
            try:
                original = _write_last_page(active.original, active.last_page)
                loaded = _write_last_page(active.loaded, active.last_page)
                with RecoveryStore(self._backend).saving(active.recovery_fence) as before_publish:
                    with stage_package(active.path, original, active.files_dir) as staged:
                        signature = project_signature(staged)
                        try:
                            current = project_signature(active.path)
                        except FileNotFoundError as error:
                            raise ProjectError("项目文件已被移走或删除，未保存当前修改。") from error
                        if current != active.signature:
                            raise ProjectError("项目文件已被其他程序修改，未覆盖磁盘上的版本。")
                        before_publish(staged)
                        os.replace(staged, active.path)
                    active.original, active.loaded = original, loaded
                    active.signature = signature
                    active.files_dirty = False
                    active.saved_document = copy.deepcopy(original)
                    active.dirty = False
                    active.recovery_fence = SnapshotFence()
                    active.recovery_fence.source_path = str(active.path)
            except ProjectError:
                raise
            except Exception as error:
                if not active.dirty:
                    raise ProjectError(f"工程已保存，恢复快照失效记录未能写入：{error}") from error
                raise ProjectError(f"无法保存项目：{error}") from error

    def save_as(self, destination: Path | str) -> dict | None:
        with self._mutex, ExitStack() as rollback:
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            try:
                path = _new_destination(Path(destination).expanduser())
                lock = self._lock(path, rollback)
                files = self._workspace(path, rollback)
                inputs = _save_as_input_signatures(active.loaded, active.path.parent)
                current = check_saved_meteors(active.loaded, active.path, self._backend)
                original = _write_last_page(copy.deepcopy(active.original), active.last_page)
                original["name"] = path.stem
                for key in ("meteor_review", "material_stale"):
                    if key in mapping(current.get(_METADATA)):
                        original[_METADATA][key] = copy.deepcopy(current[_METADATA][key])
                with stage_package(path, original, active.files_dir) as staged:
                    original = read_package(staged, files)
                    loaded = self._load_document(original, path)
                    signature = project_signature(staged)
                    if project_signature(active.path) != active.signature:
                        raise ProjectError("复制期间原工程文件已变化，未发布副本。")
                    old_review = review_for(current)
                    if (old_review.get("status") in ("ready", "applied")
                            and old_review.get("binding") != review_binding(current, self._backend)):
                        raise ProjectError("复制期间原工程流星候选的输入文件已变化，未发布副本。")
                    if _save_as_input_signatures(active.loaded, active.path.parent) != inputs:
                        raise ProjectError("复制期间原工程的素材或模型文件已变化，未发布副本。")
                    if review_for(loaded).get("status") != old_review.get("status"):
                        raise ProjectError("副本的流星候选无法通过校验，原工程保持不变。")
                    _publish_new(staged, path)
                retirement = self.recovery_retirement()
                self._activate(_OpenProject(path, lock, original, loaded, files, signature, active.last_page))
                rollback.pop_all()
                return retirement
            except ProjectError:
                raise
            except Exception as error:
                raise ProjectError(f"无法另存工程：{error}") from error

    def set_last_page(self, key: str) -> None:
        with self._mutex:
            if key not in _PAGES:
                raise ProjectError("无法识别该工作区页面。")
            active = self._active
            if active is None:
                raise ProjectError("请先打开或新建项目。")
            if key != active.last_page:
                active.last_page = key
                active.changed()

    def restore_recovery_snapshot(self, snapshot: dict, destination: Path | str) -> None:
        with self._mutex, ExitStack() as rollback:
            try:
                path = _new_destination(Path(destination).expanduser())
                if path == Path(snapshot["source_path"]).resolve():
                    raise ProjectError("请将恢复副本保存到不同于原工程的位置或名称。")
                files = self._workspace(path, rollback)
                lock = self._lock(path, rollback)
                with RecoveryStore(self._backend).restore(snapshot, path, files) as (original, before_publish):
                    original["name"] = path.stem
                    loaded = self._load_document(original, path)
                    if review_for(loaded) != review_for(original):
                        original = with_review(original, review_for(loaded))
                    with stage_package(path, original, files) as staged:
                        signature = project_signature(staged)
                        before_publish(staged)
                        _publish_new(staged, path)
                self._activate(_OpenProject(path, lock, original, loaded, files, signature, _last_page(original)))
                rollback.pop_all()
            except ProjectError:
                raise
            except Exception as error:
                raise ProjectError(f"无法恢复项目：{error}") from error

    def close(self) -> None:
        with self._mutex:
            if self._active is not None:
                active, self._active = self._active, None
                with active.recovery_fence.lock:
                    active.recovery_fence.advance()
                    active.lock.close()
                    shutil.rmtree(active.files_dir.parent, ignore_errors=True)

    def _activate(self, active: _OpenProject) -> None:
        # Older Hα projects stored their input list solely in the page state.
        state = mapping(mapping(active.loaded.get(_METADATA)).get("ha"))
        # Import the old page-local reference only if the project has no common
        # reference and the exact registered RGB file is still available.
        legacy_base = mapping(state.get("base"))
        if (not active.loaded.get("reference") and not active.loaded.get("reference_astrometry")
                and not mapping(active.loaded.get(_METADATA)).get("selected_reference")
                and legacy_base.get("kind") == "external" and isinstance(legacy_base.get("path"), str)):
            from .reference_actions import inspect_image
            from tifffile import TiffFileError
            try:
                record = inspect_image(self, legacy_base["path"])
            except (OSError, ValueError, TiffFileError):
                record = None
            if record and record["image_signature"][1:] == legacy_base.get("signature"):
                for document in (active.original, active.loaded):
                    document["reference"] = record["image"]
                    document.setdefault(_METADATA, {})["selected_reference"] = copy.deepcopy(record)
        known = {Path(row["path"]) for row in active.loaded["sources"]}
        ids = {row["id"].casefold() for row in active.loaded["sources"]}
        layers = state.get("layers")
        for layer in layers if isinstance(layers, list) else ():
            if not isinstance(layer, dict) or not isinstance(layer.get("path"), str) or not layer["path"]:
                continue
            path = Path(layer["path"])
            if path in known:
                continue
            key = _material_id(str(path), ids)
            ids.add(key.casefold())
            known.add(path)
            row = dict(id=key, path=str(path), usage="ha", enabled=True, ha_enabled=layer.get("include", True),
                       base_enabled=False, meteor_enabled=False, polygons=[], feather_px=12, expansion_px=20)
            for document in (active.original, active.loaded):
                document["sources"].append(copy.deepcopy(row))
        active.saved_document = _write_last_page(copy.deepcopy(active.original), active.last_page)
        self.close()
        self._active = active

    @staticmethod
    def _lock(path: Path, rollback: ExitStack) -> ProjectLock:
        try:
            lock = ProjectLock(path)
        except ProjectInUseError as error:
            raise ProjectError(f"该项目已在另一个 MeteorCraft 会话中打开：{path}") from error
        rollback.callback(lock.close)
        return lock

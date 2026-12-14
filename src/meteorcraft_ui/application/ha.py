"""File bindings used by the Hα page and by project Save As."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json


DEFAULT_SETTINGS = {"strength": 100, "protection": 70, "overlap": "max", "region": None, "mask_path": None,
                    "project_mask": False, "suppress_background": True}


def project_signature(record):
    if not record:
        return None
    geometry = record.get("stitch_geometry") or {}
    stamps = [record.get("image_signature"), record.get("preview_ownership"),
              geometry.get("pto"), *(geometry.get("sources") or [])]
    if any(isinstance(stamp, list) and stamp[1:] == [-1, -1] for stamp in stamps):
        return None
    fields = ("image_signature", "stitch_geometry", "preview_ownership", "native_size")
    data = {key: record.get(key) for key in fields}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def adopted_record(project):
    metadata = project.get("meteorcraft_ui")
    record = metadata.get("selected_reference") if isinstance(metadata, dict) else None
    if (isinstance(record, dict) and record.get("flavor") == "desktop_stitch"
            and record.get("image") == project.get("reference")):
        from meteor_align.stitch_meteor import detail_record

        return detail_record(record, metadata.get("stitch_preview"))
    return None


def shared_state(project):
    """Derive the draft canvas exclusively from the active project reference."""
    metadata = project.get("meteorcraft_ui") or {}
    reference = metadata.get("selected_reference") or {}
    draft = metadata.get("ha")
    state = deepcopy(draft) if isinstance(draft, dict) else {}
    base = None
    if reference.get("image") and reference["image"] == project.get("reference"):
        if reference.get("flavor") == "external" and reference.get("image_signature"):
            base = dict(kind="external", path=reference["image"], signature=reference["image_signature"][1:])
        elif signature := project_signature(adopted_record(project)):
            base = dict(kind="project", signature=signature)
    if state.get("base") != base:
        state["base"] = base
        state["layers"] = [{key: row[key] for key in ("path", "signature", "include", "mode", "separation") if key in row}
                           for row in state.get("layers", []) if isinstance(row, dict)]
        settings = state.setdefault("settings", {})
        settings.update(region=None, mask_path=None)
        settings.pop("project_mask", None)
        state.pop("composite", None)
    return state


def _file_rows(state):
    layers = state.get("layers")
    return [row for row in (state.get("base"), *(layers if isinstance(layers, list) else []))
            if isinstance(row, dict) and isinstance(row.get("path"), str) and row["path"]]


def remap_bindings(original, rebound, map_path):
    """Rebind the Hα page's split file stamps and adopted-panorama digest."""
    metadata = original.get("meteorcraft_ui") if isinstance(original, dict) else None
    state = metadata.get("ha") if isinstance(metadata, dict) else None
    if not isinstance(state, dict):
        return
    copied = rebound["meteorcraft_ui"]["ha"]
    for old, new in zip(_file_rows(state), _file_rows(copied)):
        stamp = old.get("signature")
        if isinstance(stamp, list) and len(stamp) == 2 and all(type(n) is int for n in stamp):
            new["signature"] = map_path(old["path"], stamp)[1:]
    base = state.get("base")
    if isinstance(base, dict) and base.get("kind") == "project" and base.get("signature"):
        if base["signature"] == project_signature(adopted_record(original)):
            signature = project_signature(adopted_record(rebound))
            if signature:
                copied["base"]["signature"] = signature


def _reset_registration(metadata, row):
    effect = metadata.get("ha_adoption") or {}
    # An older frozen gain plane does not record individual input paths.
    if (any(Path(layer["source"][0]) == Path(row["path"]) for layer in effect.get("layers", []))
            or (effect.get("plane") and row.get("include", True))):
        metadata.pop("ha_adoption", None)
    state = metadata["ha"]
    state.pop("composite", None)
    row.update(status="pending", model=None, coverage=None, metrics=None,
               error="", output=None, export_error="")


def refresh_reimport(document, item, stamp):
    """Keep the user's controls, but register replacement pixels afresh."""
    path = Path(item["path"])
    state = document.get("meteorcraft_ui", {}).get("ha", {})
    for layer in state.get("layers", []):
        if Path(layer["path"]) == path and layer.get("signature") != stamp:
            _reset_registration(document["meteorcraft_ui"], layer)
            layer["signature"] = stamp
            return True
    return False


def sync_material_layers(document, before, after):
    """Retain registration only while the corresponding input stays bound."""

    previous = {s["id"]: s for s in before if s.get("usage") == "ha"}
    current = {s["id"]: s for s in after if s.get("usage") == "ha"}
    if not previous and not current:
        return
    metadata = document.setdefault("meteorcraft_ui", {})
    state = metadata.get("ha")
    if not isinstance(state, dict):
        state = metadata["ha"] = {}
    if not isinstance(state.get("layers"), list):
        state["layers"] = []
    layers = state["layers"]
    by_path = {Path(row["path"]): row for row in layers if isinstance(row, dict) and isinstance(row.get("path"), str)}
    for key, source in previous.items():
        if key not in current and (old := by_path.get(Path(source["path"]))) is not None:
            layers.remove(old)
    for key, source in current.items():
        path = Path(source["path"])
        row = by_path.get(Path(previous.get(key, source)["path"]))
        if row is None:
            row = {"path": str(path)}
            layers.append(row)
        elif Path(row["path"]) != path:
            _reset_registration(metadata, row)
        if "signature" not in row or Path(row["path"]) != path:
            try:
                stat = path.stat()
                row["signature"] = [stat.st_size, stat.st_mtime_ns]
            except OSError:
                row["signature"] = None
            row["path"] = str(path)
        row["include"] = source.get("ha_enabled", source.get("enabled", True))


def input_paths(state):
    if not isinstance(state, dict):
        return []
    values = [row["path"] for row in _file_rows(state)]
    settings = state.get("settings")
    if isinstance(settings, dict):
        values.append(settings.get("mask_path"))
    return [path for path in values if isinstance(path, str) and path]

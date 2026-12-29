"""Validate replacement material paths."""

import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT


@dataclass
class RelinkPlan:
    revision: tuple
    explicit_id: str | None
    matches: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)
    moves: dict = field(default_factory=dict)


def _candidates(root, names, recursive):
    """Index only requested TIFF names. Never descend into directory junctions."""
    found = defaultdict(list)

    def failed(error):
        raise error

    for directory, children, files in os.walk(root, onerror=failed):
        for name in files:
            key = name.casefold()
            if key in names:
                path = Path(directory) / name
                if not path.is_symlink() and path.is_file():
                    found[key].append(path)
        if not recursive:
            break
        for name in children.copy():
            path = Path(directory) / name
            if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT:
                children.remove(name)
    return found


def _unique_match(old, originals, candidates, root):
    if not candidates:
        raise ValueError("未找到同名原片。")
    if len(originals) == len(candidates) == 1:
        return candidates[0]
    # Repeated camera filenames need a unique trailing directory on both sides.
    for depth in range(1, len(old.parent.parts)):
        suffix = Path(*old.parent.parts[-depth:])
        if sum(Path(*p.parent.parts[-depth:]) == suffix for p in originals) != 1:
            continue
        matches = [p for p in candidates if Path(*p.parent.relative_to(root).parts[-depth:]) == suffix]
        if len(matches) == 1:
            return matches[0]
    raise ValueError("同名文件无法唯一匹配，请单独选择原照片。")


def plan_relinks(backend, sources, saved, target, explicit_id, revision):
    """An explicit file may be renamed. Infer other missing paths by name only."""
    plan = RelinkPlan(revision, explicit_id)
    root = target if explicit_id is None else target.parent
    missing = defaultdict(list)
    reserved = {Path(row["path"]) for row in sources}
    for row in sources:
        old = Path(row["path"])
        if row["id"] == explicit_id:
            if old == target:
                return plan
            original = next(r for r in saved if r["id"] == explicit_id)
            updates, signature = replace_material_path(backend, row, target, sources, original)
            plan.matches[explicit_id] = (old, updates, signature)
            if old.is_file():
                return plan
            reserved.add(target)
        elif not old.is_file():
            missing[old.name.casefold()].append(old)
    if not missing:
        return plan
    found = _candidates(root, missing, recursive=explicit_id is None)
    anchor = plan.matches[explicit_id][0].parent if explicit_id is not None else None
    for row, original in zip(sources, saved):
        old = Path(row["path"])
        key = old.name.casefold()
        if old not in missing.get(key, ()):
            continue
        try:
            # Choosing a file identifies its old directory even if the folder was renamed.
            if anchor == old.parent and len(found[key]) == 1:
                path = found[key][0]
            else:
                path = _unique_match(old, missing[key], found[key], root)
            if path in reserved:
                raise ValueError("此照片已经关联到其他素材。")
            updates, signature = replace_material_path(backend, row, path, (), original)
            if row.get("bit_depth") and row["bit_depth"] != updates["bit_depth"]:
                raise ValueError("照片位深不同。")
            binding = original.get("binding") or []
            stamp = (binding[1] if len(binding) == 3 else original.get("manual_selection_signature")
                     or (original.get("relinked_review") or {}).get("signature"))
            if ((stamp and stamp[1:] != signature[1:])
                    or (row.get("file_size") and row["file_size"] != signature[1])):
                raise ValueError("文件大小或修改时间不符，请单独核对。")
            reserved.add(path)
            plan.matches[row["id"]] = (old, updates, signature)
        except (OSError, ValueError, TypeError) as error:
            plan.issues.append({"path": str(old), "reason": str(error)})
    return plan


def relinked_review(source, signature):
    saved = source.get("relinked_review") or {}
    alignment = source.get("stitch_alignment") or {}
    candidates = alignment.get("candidates") or saved.get("candidates")
    if not candidates:
        return None
    binding = source.get("binding") or []
    old = binding[1] if len(binding) == 3 else saved.get("signature")
    rows = []
    for item in candidates:
        row = {k: item[k] for k in ("id", "source", "outline", "decision") if k in item}
        if (not old or old[1:] != signature[1:]) and row.get("decision") == "accepted":
            row["decision"] = "pending"
        rows.append(row)
    return {"signature": signature, "candidates": rows}


def replace_material_path(backend, source, path, sources, saved=None):
    """Check TIFF geometry and current selection bounds before binding the new path."""
    signature = backend.signature(path)
    options = {"allow_ha": True} if source.get("usage") == "ha" else {}
    scanned = backend.scan_materials([path], **options)
    if scanned["issues"]:
        raise ValueError(scanned["issues"][0]["reason"])
    new = scanned["items"][0]
    size = [new["width"], new["height"]]
    old = Path(source["path"])
    if old.is_file():
        previous = backend.scan_materials([old], **options)
        if previous["issues"]:
            raise ValueError(f"无法核对原照片尺寸：{previous['issues'][0]['reason']}")
        item = previous["items"][0]
        old_size = [item["width"], item["height"]]
    else:
        # Older aligned meteor rows only stored dimensions in their camera model.
        camera = ((saved or {}).get("stitch_alignment") or {}).get("camera") or {}
        old_size = (source.get("image_size")
                    or (source.get("astrometry") or {}).get("report", {}).get("size")
                    or camera.get("size"))
    if not isinstance(old_size, (list, tuple)) or len(old_size) != 2:
        raise ValueError("工程没有记录原图尺寸，无法安全保留选区。请作为新素材导入。")
    if list(old_size) != size:
        raise ValueError("新旧图像尺寸不同，请选择移动后的同一张照片。")
    if any(os.path.normcase(item["path"]) == os.path.normcase(new["path"])
           for item in sources if item["id"] != source["id"]):
        raise ValueError("该照片已在工程中。")
    if any(not (-.5 <= x <= size[0] - .5 and -.5 <= y <= size[1] - .5)
           for polygon in source["polygons"] for x, y in polygon):
        raise ValueError("现有选区超出照片尺寸，请核对原文件。")
    if backend.signature(new["path"]) != signature:
        raise ValueError("核对期间照片已变化，请重试。")
    return dict(path=new["path"], image_size=size, bit_depth=new["bit_depth"], file_size=signature[1]), signature

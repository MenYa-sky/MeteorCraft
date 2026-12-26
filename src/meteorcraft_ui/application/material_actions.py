"""Validate replacement material paths."""

from meteor_align.i18n import tr
import os
from pathlib import Path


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


def replace_material_path(backend, source, path, sources):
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
            raise ValueError(tr("无法核对原照片尺寸：{v0}", v0=previous['issues'][0]['reason']))
        item = previous["items"][0]
        old_size = [item["width"], item["height"]]
    else:
        old_size = (source.get("image_size")
                    or (source.get("astrometry") or {}).get("report", {}).get("size"))
    if not isinstance(old_size, (list, tuple)) or len(old_size) != 2:
        raise ValueError(tr("工程没有记录原图尺寸，无法安全保留选区。请作为新素材导入。"))
    if list(old_size) != size:
        raise ValueError(tr("新旧图像尺寸不同，请选择移动后的同一张照片。"))
    if any(os.path.normcase(item["path"]) == os.path.normcase(new["path"])
           for item in sources if item["id"] != source["id"]):
        raise ValueError(tr("该照片已在工程中。"))
    if any(not (-.5 <= x <= size[0] - .5 and -.5 <= y <= size[1] - .5)
           for polygon in source["polygons"] for x, y in polygon):
        raise ValueError(tr("现有选区超出照片尺寸，请核对原文件。"))
    if backend.signature(new["path"]) != signature:
        raise ValueError(tr("核对期间照片已变化，请重试。"))
    return dict(path=new["path"], image_size=size, bit_depth=new["bit_depth"]), signature

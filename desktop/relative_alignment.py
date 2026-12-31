"""Relative star registration, independent of the spherical solution."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np


def _size(row):
    return row["width"], row["height"]


def _target(doc):
    return doc.get("ha") or doc.get("base")


def _group(row):
    return row.get("group") or {}


def _anchor(row, rows):
    anchor_id = _group(row).get("anchor_id")
    if anchor_id is None:
        return None
    anchor = rows.get(anchor_id)
    if anchor is None:
        raise ValueError("组参考片已移除，请重新选择组参考")
    from processing import classification_block
    if classification_block(anchor):
        raise ValueError("组参考片为地景或待确认，请先复核分类")
    key, anchor_key = _group(row).get("id"), _group(anchor).get("id")
    if key and anchor_key and key != anchor_key:
        raise ValueError("组参考片属于其他镜头组")
    if _group(anchor).get("anchor_id") not in (None, anchor_id):
        raise ValueError("组参考片另有组参考，请检查组配置")
    return anchor


def _checked(matrix, size):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("相对映射无效")
    matrix = matrix / matrix[2, 2]
    w, h = size
    denominators = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]]) @ matrix[2]
    if abs(np.linalg.det(matrix)) < 1e-12 or np.any(denominators <= 1e-6):
        raise ValueError("映射在原片内存在投影奇点，需改用直接定位或重新配对")
    return matrix


def _approved(row, alignment, target):
    return (alignment.get("method") == "relative" and alignment.get("manual") is True
            and alignment.get("source") == row["stamp"] and alignment.get("target") == target["stamp"]
            and alignment.get("pairs") == row.get("pairs"))


def _manual_revision(row, alignment, target):
    if not _approved(row, alignment, target):
        return None
    payload = json.dumps([alignment["matrix"], alignment["pairs"]], separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def validate(doc, ctx, row):
    """Validate a saved relative mapping and return its additional file dependencies."""
    alignment = row.get("alignment") or {}
    target = _target(doc)
    if not target or alignment.get("target") != target["stamp"] or (
            alignment.get("source") is not None and alignment["source"] != row["stamp"]):
        raise ValueError("原片或底图已变化，请重新相对定位")
    _checked(alignment["matrix"], _size(row))
    if alignment.get("manual"):
        if not _approved(row, alignment, target):
            raise ValueError("手工对应点已变化，请重新拟合并确认")
        return []
    photos = {photo["id"]: photo for photo in doc["photos"] if photo["role"] == "meteor"}
    anchor = _anchor(row, photos)
    if (anchor["id"] if anchor else None) != alignment.get("anchor_id"):
        raise ValueError("组参考片已变化，请重新相对定位")
    if anchor is None:
        return []
    ctx.verify(anchor)
    revision = _manual_revision(anchor, anchor.get("alignment") or {}, target)
    if alignment.get("anchor_stamp") != anchor["stamp"] or alignment.get("anchor_manual_revision") != revision:
        raise ValueError("组参考片或其手工映射已变化，请重新相对定位")
    return [anchor]


def _preview_pixels(path):
    import cv2
    from meteor_align.image_input import read_image

    pixels = read_image(path)
    h, w = pixels.shape[:2]
    factor = min(1., 1200 / max(w, h))
    size = max(1, round(w * factor)), max(1, round(h * factor))
    green = cv2.resize(pixels[..., 1], size, interpolation=cv2.INTER_AREA).astype(np.float32)
    if pixels.shape[2] == 4:
        mask = cv2.resize(pixels[..., 3], size, interpolation=cv2.INTER_AREA) > 0
        green[~mask] = 0
    return green


def _overlay(path, target, matrix, source_size, target_size, ctx):
    import cv2
    import tifffile
    from PIL import ImageCms
    from meteor_align.project import display_rgb, scale_matrix

    ctx.space(8_000_000)
    ctx.check()
    source = _preview_pixels(path)
    ctx.check()
    base = _preview_pixels(target)
    dest_size = base.shape[::-1]
    preview_matrix = scale_matrix(target_size, dest_size) @ matrix @ np.linalg.inv(
        scale_matrix(source_size, source.shape[::-1]))
    incoming = cv2.warpPerspective(display_rgb(source), preview_matrix, dest_size)
    reference = display_rgb(base)
    # Green is the warped source, magenta the reference. Coincident structures appear neutral.
    rgb = np.dstack((reference, incoming, reference))
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    result = ctx.out / "relative-preview.tif"
    ctx.check()
    tifffile.imwrite(result, rgb, photometric="rgb", iccprofile=profile, compression="lzw", metadata=None)
    return result


def manual(doc, ctx, uid):
    """Prepare a review image and fit. Confirmation belongs to the caller."""
    from meteor_align.manual import fit_manual

    row = next((photo for photo in doc["photos"] if photo["role"] == "meteor" and photo["id"] == uid), None)
    if row is None:
        raise ValueError("请选择一张流星原片")
    base = _target(doc)
    path, target = ctx.verify(row), ctx.verify(base)
    pairs = row.get("pairs") or []
    ctx.progress("拟合原片与共同底图上的手工对应星点")
    matrix, metrics = fit_manual([pair["source"] for pair in pairs],
                                 [pair["target"] for pair in pairs], _size(row), _size(base))
    preview = _overlay(path, target, matrix, _size(row), _size(base), ctx)
    ctx.check()
    ctx.verify(row)
    ctx.verify(base)
    alignment = dict(method="relative", manual=True, matrix=matrix.tolist(),
                     p95=metrics["fit_p95_px"], metrics=metrics, pairs=deepcopy(pairs),
                     source=row["stamp"], target=base["stamp"])
    doc["_relative"] = dict(alignment=alignment, path=str(preview), stamp=ctx.stamp(preview), uid=uid)
    return [row, base]


def _pair(source, target, size):
    from meteor_align.core import align as solve
    if source == target:
        return np.eye(3), dict(holdout_p95_px=0., scope="same input identity")
    matrix, metrics = solve(source, target)
    if not 0 <= metrics["holdout_p95_px"] <= 3:
        raise ValueError("留出星 P95 大于 3 px，请更换同星场参考片或手工配对")
    return _checked(matrix, size), metrics


def align(doc, ctx):
    """Solve direct or grouped relative mappings against the adopted composition."""
    base = _target(doc)
    target = ctx.verify(base)
    inputs = ctx.selected(doc, "meteor")
    if not inputs:
        raise ValueError("请启用流星原片")
    all_rows = {row["id"]: row for row in doc["photos"] if row["role"] == "meteor"}
    previous = {key: row.get("alignment") or {} for key, row in all_rows.items()}
    references = {row["id"]: row for row in inputs}
    cache = {}
    for row in inputs:
        path = ctx.verify(row)
        ctx.progress("相对星点定位 · " + path.name)
        row.pop("alignment", None)
        for candidate in row.get("candidates", []):
            candidate.pop("projection", None)
            candidate.pop("validity", None)
        try:
            old = previous[row["id"]]
            if _approved(row, old, base):
                _checked(old["matrix"], _size(row))
                alignment = old
            else:
                anchor = _anchor(row, all_rows)
                anchor_data = {}
                if anchor is None:
                    matrix, metrics = _pair(path, target, _size(row))
                    p95 = metrics["holdout_p95_px"]
                else:
                    key = anchor["id"]
                    reference = ctx.verify(anchor)
                    references[key] = anchor
                    if key not in cache:
                        ctx.progress("定位镜头组参考 · " + reference.name)
                        old_anchor = previous[key]
                        revision = _manual_revision(anchor, old_anchor, base)
                        try:
                            if revision:
                                anchor_matrix = _checked(old_anchor["matrix"], _size(anchor))
                                anchor_metrics = old_anchor["metrics"]
                                anchor_error = old_anchor["p95"]
                            else:
                                anchor_matrix, anchor_metrics = _pair(reference, target, _size(anchor))
                                anchor_error = anchor_metrics["holdout_p95_px"]
                            cache[key] = anchor_matrix, anchor_metrics, anchor_error, revision
                        except InterruptedError:
                            raise
                        except Exception as error:
                            cache[key] = str(error) or type(error).__name__
                    if isinstance(cache[key], str):
                        raise ValueError("组参考片匹配失败 · " + cache[key])
                    anchor_matrix, anchor_metrics, anchor_error, revision = cache[key]
                    ctx.check()
                    local_matrix, local_metrics = _pair(path, reference, _size(row))
                    matrix = _checked(anchor_matrix @ local_matrix, _size(row))
                    p95 = max(anchor_error, local_metrics["holdout_p95_px"])
                    metrics = dict(scope="two relative fits; stage errors are not final canvas error",
                                   source_to_anchor=local_metrics, anchor_to_reference=anchor_metrics)
                    anchor_data = dict(anchor_id=key, anchor_stamp=anchor["stamp"], anchor_manual_revision=revision)
                alignment = dict(method="relative", matrix=matrix.tolist(), p95=p95, metrics=metrics,
                                 source=row["stamp"], target=base["stamp"], **anchor_data)
            row["alignment"] = alignment
            row.pop("problem", None)
        except InterruptedError:
            raise
        except Exception as error:
            row["problem"] = str(error) or type(error).__name__
    ctx.check()
    for row in (*references.values(), base):
        ctx.verify(row)
    ctx.changed(doc, "meteor")
    import meteor_validity
    sky = doc.get("sky")
    with meteor_validity.matte(sky,ctx) as mask:
        meteor_validity.review(doc,ctx,mask)
    dependencies = [sky,sky["tiff"]] if sky else []
    return [*references.values(),base,*dependencies]

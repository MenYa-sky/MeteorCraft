"""Validate editable source-pixel polygons before applying a project change."""

def stitched_candidates(model, polygons):
    """Link saved source selections to the normal stitched review and renderer."""
    import numpy as np
    from meteor_align.stitch_meteor import forward

    existing = {item["id"]: item for item in model.get("candidates", [])
                if item["id"].startswith("manual:")}
    rows = [item for item in model.get("candidates", []) if not item["id"].startswith("manual:")]
    for index, polygon in enumerate(polygons):
        key = f"manual:{index}"
        previous = existing.get(key)
        if previous is not None and previous["source"] == polygon:
            rows.append(previous)
            continue
        projected = forward(np.asarray(polygon, dtype=float), model)
        if not np.isfinite(projected).all():
            raise ValueError(tr("手动选区超出可用投影范围，请调整后再应用。"))
        rows.append(dict(id=key, source=polygon, target=projected.tolist(),
                         local_status=tr("手动新增 · 请检查合成落点"), decision="pending"))
    return rows


from meteor_align.i18n import tr
import math
from dataclasses import dataclass


FIELDS = ("polygons", "feather_px", "expansion_px")
SIGNATURE_FIELD = "manual_selection_signature"


@dataclass(frozen=True)
class EditGuard:
    project: object
    revision: object
    source: str
    signature: tuple
    size: tuple[int, int]


def check_selection_signature(source, signature):
    if SIGNATURE_FIELD in source and source[SIGNATURE_FIELD] != signature(source["path"]):
        raise ValueError(tr("人工选区对应的原图已变化，请核对原图和选区。"))


def manual_index(candidate_id):
    if not candidate_id.startswith("manual:"):
        return None
    value = candidate_id.removeprefix("manual:")
    if not value.isascii() or not value.isdecimal() or len(value) > 9:
        raise ValueError(tr("人工选区编号无效。"))
    return int(value)


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _crosses(a, b, c, d):
    if any(max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]) for i in (0, 1)):
        return False
    return _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0


def validate_polygon(polygon, size):
    if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
        raise ValueError(tr("闭合选区至少需要三个顶点。"))
    points = []
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) != 2 or any(
            type(value) not in (int, float) or not 0 <= value <= limit - 1 or not math.isfinite(value)
            for value, limit in zip(point, size)
        ):
            raise ValueError(tr("选区顶点须位于原图像素范围内。"))
        points.append(tuple(float(value) for value in point))
    if len(set(points)) != len(points):
        raise ValueError(tr("选区含有重复顶点。"))
    edges = list(zip(points, points[1:] + points[:1]))
    for index, (start, end) in enumerate(edges):
        following = edges[(index + 1) % len(edges)][1]
        if _cross(start, end, following) == 0 and sum(
            (a - b) * (c - b) for a, b, c in zip(start, end, following)
        ) > 0:
            raise ValueError(tr("选区边发生重叠或自交。"))
        if any(_crosses(start, end, a, b) for a, b in edges[index + 2:len(edges) - (index == 0)]):
            raise ValueError(tr("选区边发生重叠或自交。"))
    area = sum(_cross(points[0], start, end) for start, end in edges)
    if abs(area) < 2.0:
        raise ValueError(tr("选区面积过小，请覆盖至少一个原图像素。"))
    return [list(point) for point in points]

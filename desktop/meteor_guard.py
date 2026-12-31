"""Source-pixel checks shared by the desktop and the isolated worker."""
from math import isfinite
from pathlib import Path


def manual_pending(host):
    if getattr(host, "tool", None) == "manual" and host.canvas.points:
        host.notice("请先按 Enter 闭合选区或按 Esc 放弃")
        return True
    return False


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _touch(a, b, c, d):
    for i in (0, 1):
        if min(a[i], b[i]) > max(c[i], d[i]) or min(c[i], d[i]) > max(a[i], b[i]):
            return False
    return _cross(a, b, c)*_cross(a, b, d) <= 0 and _cross(c, d, a)*_cross(c, d, b) <= 0


def checked_polygon(row, polygon):
    """Follow 1.3.1 manual.validate_polygon without loading the engine in the GUI."""
    if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
        raise ValueError("闭合选区至少需要三个顶点")
    size = row["width"], row["height"]
    points = []
    seen = set()
    for index, point in enumerate(polygon, 1):
        if not isinstance(point, (tuple, list)) or len(point) != 2 or any(
                type(v) not in (int, float) or not 0 <= v <= bound-1 or not isfinite(v)
                for v, bound in zip(point, size)):
            raise ValueError(f"第 {index} 个顶点超出原图像素范围")
        point = tuple(map(float, point))
        if point in seen:
            raise ValueError(f"第 {index} 个顶点与已有顶点重合")
        seen.add(point)
        points.append(point)
    edges = list(zip(points, points[1:] + points[:1]))
    area = 0.
    for i, (a, b) in enumerate(edges):
        c = edges[(i+1) % len(edges)][1]
        if _cross(a, b, c) == 0 and sum((v-w)*(x-w) for v, w, x in zip(a, b, c)) > 0:
            raise ValueError(f"第 {i+1} 条边与下一条边重叠")
        for j in range(i+2, len(edges) - (i == 0)):
            if _touch(a, b, *edges[j]):
                raise ValueError(f"第 {i+1} 条边与第 {j+1} 条边相交或重叠")
        area += _cross(points[0], a, b)
    if abs(area) < 2.:
        raise ValueError("选区面积过小，请覆盖至少一个原图像素")
    return [list(p) for p in points]


def validate_selections(doc, *, kept_only=False):
    """Old invalid drafts can still be opened, corrected, excluded or removed."""
    for row in doc["photos"]:
        if row["role"] != "meteor" or not row["enabled"]:
            continue
        for number, item in enumerate(row["candidates"], 1):
            if not (item.get("manual") or item.get("edited")):
                continue
            if item["state"] == 2 or (kept_only and item["state"] != 1):
                continue
            try:
                checked_polygon(row, item["polygon"])
            except ValueError as exc:
                name = Path(row["path"]).name
                raise ValueError(f"{name} · 候选 {number} · {exc}，请修改或排除该候选") from exc

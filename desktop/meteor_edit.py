"""Draft editing for real meteor polygons and their base-space placement."""
from dataclasses import dataclass
from math import atan2, cos, dist, sin
from meteor_guard import checked_polygon, manual_pending

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPolygonF
from viewport import pen
from processing import changed


@dataclass
class Edit:
    photo: str
    candidate: str
    polygon: list
    landing: list
    outlines: list
    original_landing: list
    drag: tuple | None = None


def current(host):
    row = host.current
    if host.page == 3 and row and 0 <= host.candidate < len(row["candidates"]):
        return row, row["candidates"][host.candidate]
    return None


def start(host):
    pair = current(host)
    if host.task or not pair or manual_pending(host):
        return
    if host.tool == "trajectory":
        host.stop_tools()
        host.refresh()
        return
    if host.view[3] != 1:
        host.mode(1)
    else:
        host.stop_tools()
    row, candidate = pair
    landing = list(candidate.get("landing", [0., 0.]))
    host.trajectory = Edit(row["id"], candidate["id"], [list(pt) for pt in candidate["polygon"]],
                           landing, host.canvas.projected_tracks(row, candidate), landing.copy())
    host.tool = "trajectory"
    host.mark = host.rawMarks = True
    host.refresh()
    host.canvas.locate("file")
    host.notice("左侧拖动顶点、端点或宽度。右侧拖动投影落点。")


def cancel(host):
    host.trajectory = None


def draft(host):
    edit = getattr(host, "trajectory", None)
    pair = current(host)
    if edit and pair and (edit.photo, edit.candidate) == (pair[0]["id"], pair[1]["id"]):
        return edit


def _next(host):
    from real_meteor import _choose, _entries, _current_key, _visible
    key = _current_key(host)
    if entry := next((entry for entry in _visible(host, _entries(host))
                     if entry.candidate and entry.key > key), None):
        _choose(host, entry)
        host.panel = 0
        start(host)
    else:
        has_kept = any(entry.state == 1 for entry in _entries(host))
        if host.doc.get("merge"):
            host.mode(2)
            message = "已完成当前筛选范围的检查，可核对合成预览"
        elif has_kept:
            host.panel = 2
            host.refresh()
            message = "已完成当前筛选范围的检查，请在对齐面板合并保留选区"
        else:
            message = "已完成当前筛选范围的检查，当前无保留选区"
        host.status = message
        host.notice(message)


def apply(host, advance=False):
    edit = draft(host)
    if host.task or edit is None:
        return
    row, candidate = current(host)
    try:
        polygon = checked_polygon(row, edit.polygon)
    except ValueError as exc:
        host.notice(str(exc))
        return
    modified = polygon != candidate["polygon"] or edit.landing != candidate.get("landing", [0., 0.])
    if modified and row.get("alignment", {}).get("method") in ("sphere", "icrs"):
        host.submit("meteor_reproject", uid=edit.photo, cid=edit.candidate,
                    polygon=polygon, landing=edit.landing)
        if host.task:
            host.trajectory_next = advance
        return
    if modified:
        host.checkpoint()
        if polygon != candidate["polygon"] and not candidate.get("manual"):
            candidate.setdefault("original_polygon", candidate["polygon"])
        candidate.update(polygon=polygon, landing=edit.landing,edited=True)
        candidate.pop("projection", None)
        candidate.pop("validity", None)
        changed(host.doc, "meteor")
    host.stop_tools()
    host.refresh()
    if advance:
        _next(host)


def finished(host, kind, success):
    if kind == "meteor_reproject":
        advance = getattr(host, "trajectory_next", False)
        host.trajectory_next = False
        if success and advance:
            _next(host)


def placed(points, landing):
    x, y = landing
    return [[a+x,b+y] for a,b in points]


def _axes(polygon):
    n = len(polygon)
    x = sum(a for a, _ in polygon)/n
    y = sum(b for _, b in polygon)/n
    u = [(a-x,b-y) for a,b in polygon]
    angle = atan2(2*sum(a*b for a,b in u), sum(a*a-b*b for a,b in u))/2
    ux, uy = cos(angle), sin(angle)
    along = [a*ux+b*uy for a,b in u]
    across = [-a*uy+b*ux for a,b in u]
    return (x,y), (ux,uy), along, across


def _handles(polygon):
    (x,y), (ux,uy), along, across = _axes(polygon)
    mid = (min(along)+max(along))/2
    return [(x+u*ux,y+u*uy) for u in (min(along),max(along))] + [
        (x+mid*ux-v*uy,y+mid*uy+v*ux) for v in (min(across),max(across))
    ]


def _point(view, key, pos, clamp=False):
    a,b = view.image_point(key, pos)
    w,h = view.dimensions(key)
    if clamp or 0 <= a < w and 0 <= b < h:
        return [min(w-1,max(0,a-.5)),min(h-1,max(0,b-.5))]


def _center(outline):
    return [(min(v)+max(v))/2 for v in zip(*outline)]


def press(view, event, key):
    h = view.host
    edit = draft(h)
    if not edit or event.button() != Qt.MouseButton.LeftButton:
        return False
    loader = view.loaders[key]
    if not loader.source or loader.loading or loader.problem or loader.source.path != view.images[key]:
        return True
    if key == "file" and not view.source_valid():
        return True
    if not (point := _point(view, key, event.position())):
        return True
    zoom = view.geometry_for(key)[2]
    if key == "result":
        if not edit.outlines:
            h.notice("请先定位到共同底图")
            return True
        try:
            loader.source.check()
        except (OSError, ValueError):
            h.notice("底图已变化，请重新采用")
            return True
        delta = [b-a for a,b in zip(edit.original_landing,edit.landing)]
        centers = [placed([_center(line)],delta)[0] for line in edit.outlines if line]
        if centers:
            center = min(centers,key=lambda pt:dist(pt,point))
            if dist(center,point)*zoom <= 12:
                edit.drag = ("landing", point, edit.landing.copy())
                return True
    else:
        polygon = edit.polygon
        handles = polygon+_handles(polygon)
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            indices = range(len(polygon), len(handles))
        else:
            indices = range(len(handles))
        index = min(indices,key=lambda i:dist(handles[i],point))
        if dist(handles[index],point)*zoom <= 11:
            edit.drag = ("polygon", index, [pt.copy() for pt in polygon], point)
            return True
    return False


def _reshape(polygon,index,dx,dy):
    if index < len(polygon):
        return [[a+dx,b+dy] if i == index else [a,b] for i,(a,b) in enumerate(polygon)]
    (x,y),(ux,uy),along,across = _axes(polygon)
    control = index-len(polygon)
    values = along if control < 2 else across
    shift = dx*ux+dy*uy if control < 2 else -dx*uy+dy*ux
    low,high = min(values),max(values)
    if high-low < .01:
        return polygon
    if control % 2:
        lo,hi = low,max(low+1,high+shift)
    else:
        lo,hi = min(high-1,low+shift),high
    scaled = [lo+(v-low)*(hi-lo)/(high-low) for v in values]
    if control < 2:
        along = scaled
    else:
        across = scaled
    return [[x+a*ux-b*uy,y+a*uy+b*ux] for a,b in zip(along,across)]


def move(view, event):
    edit = draft(view.host)
    if not edit or not edit.drag:
        return False
    if edit.drag[0] == "landing":
        _, start, before = edit.drag
        point = _point(view, "result", event.position(), True)
        edit.landing = [old+a-b for old,a,b in zip(before,point,start)]
    else:
        _, index, polygon, start = edit.drag
        a,b = _point(view, "file", event.position(), True)
        w,h = view.dimensions("file")
        edit.polygon = [[min(w-1,max(0,x)),min(h-1,max(0,y))]
                        for x,y in _reshape(polygon,index,a-start[0],b-start[1])]
    view.update()
    return True


def release(view,event):
    if event.button() != Qt.MouseButton.LeftButton or not move(view,event):
        return False
    draft(view.host).drag = None
    return True


def paint(view,painter,key):
    edit = draft(view.host)
    if not edit:
        return
    x,y,z,*_ = view.geometry_for(key)
    def screen(point):
        a,b = point
        return QPointF(x+z*(a+.5),y+z*(b+.5))
    painter.setPen(pen("#ffb05f",1.6))
    if key == "file":
        painter.drawPolygon(QPolygonF([screen(pt) for pt in edit.polygon]))
        painter.setBrush(QColor("#252125"))
        for pt in edit.polygon:
            painter.drawEllipse(screen(pt),4,4)
        for i,pt in enumerate(_handles(edit.polygon)):
            center = screen(pt)
            painter.drawRect(int(center.x())-5,int(center.y())-5,10,10)
            painter.drawText(center+QPointF(8,-6),"端点" if i < 2 else "宽度")
    else:
        delta = [b-a for a,b in zip(edit.original_landing,edit.landing)]
        for points in edit.outlines:
            if not points:
                continue
            line = placed(points,delta)
            painter.drawPolygon(QPolygonF([screen(pt) for pt in line]))
            center = screen(_center(line))
            painter.drawEllipse(center,7,7)
            painter.drawLine(center-QPointF(10,0),center+QPointF(10,0))
            painter.drawLine(center-QPointF(0,10),center+QPointF(0,10))

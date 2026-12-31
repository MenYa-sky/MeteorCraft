"""Device-pixel viewport requests and an in-memory panorama detail cache."""
from collections import OrderedDict
from math import ceil, floor


def intersection(a, b):
    box = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return box if box[0] < box[2] and box[1] < box[3] else None


def visible_box(geometry, mapping, size, height, alignment=64):
    x, y, zoom, _, _, left, width = geometry
    px, py, ox, oy = mapping
    l = ((left-x)/zoom-ox)/px
    t = (-y/zoom-oy)/py
    r = ((left+width-x)/zoom-ox)/px
    b = ((height-y)/zoom-oy)/py
    return intersection((floor(l/alignment)*alignment, floor(t/alignment)*alignment,
                         ceil(r/alignment)*alignment, ceil(b/alignment)*alignment), (0, 0, *size))


def subtract(box, cover):
    common = intersection(box, cover)
    if common is None:
        return [box]
    l,t,r,b = box
    x,y,u,v = common
    return [(a,c,d,e) for a,c,d,e in ((l,t,r,y),(l,v,r,b),(l,y,x,v),(u,y,r,v))
            if a < d and c < e]


def plan(visible, covered, edge, *, dual=False):
    if visible is None:
        return ()
    missing = [visible]
    used = []
    for cached in covered:
        if intersection(cached, visible) is not None:
            used.append(cached)
            missing = [piece for box in missing for piece in subtract(box, cached)]
    pending = []
    for l,t,r,b in missing:
        columns, rows = ceil((r-l)/edge), ceil((b-t)/edge)
        for j in range(rows):
            for i in range(columns):
                pending.append((l+(r-l)*i//columns, t+(b-t)*j//rows,
                                l+(r-l)*(i+1)//columns, t+(b-t)*(j+1)//rows))
    # Large cold viewports can use the worker's two independent renderers.
    # Keep the cut stable while one half is still being decoded.
    if dual and not used and len(pending)==1:
        l,t,r,b=pending[0]
        if (r-l)*(b-t)>1_400_000:
            if r-l>=b-t:
                m=(l+r)//2
                return ((l,t,m,b),(m,t,r,b))
            m=(t+b)//2
            return ((l,t,r,m),(l,m,r,b))
    cx, cy = (visible[0]+visible[2])/2, (visible[1]+visible[3])/2
    pending.sort(key=lambda box: ((box[0]+box[2])/2-cx)**2+((box[1]+box[3])/2-cy)**2)
    return tuple(used+pending)


class DetailCache:
    """Bound the cost across levels and retain the current viewport preferentially."""

    def __init__(self, limit=160 << 20):
        self.limit = limit
        self.items = OrderedDict()
        self.bytes = 0

    def clear(self):
        self.items.clear()
        self.bytes = 0

    def entries(self, level):
        return {box: value for (tier, box), value in self.items.items() if tier == level}

    def put(self, level, box, value, visible):
        key = level, box
        old = self.items.pop(key, None)
        if old is not None:
            self.bytes -= old[1].sizeInBytes()
        cost = value[1].sizeInBytes()
        if cost <= self.limit:
            self.items[key] = value
            self.bytes += cost
        for old_key in list(self.items):
            if self.bytes <= self.limit:
                return
            if old_key not in visible:
                self.bytes -= self.items.pop(old_key)[1].sizeInBytes()
        while self.bytes > self.limit:
            self.bytes -= self.items.popitem(last=False)[1][1].sizeInBytes()

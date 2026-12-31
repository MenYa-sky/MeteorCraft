"""Private request loop for low-resolution composition and on-demand source tiles."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from threading import Event, Lock, Thread
from time import perf_counter
import json
import shutil
import subprocess
import sys


def _identity(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _preview_maps(spec, size, source_size):
    """Evaluate cylindrical chart rays by rows/columns for the interactive proxy only."""
    import numpy as np
    from meteor_align import desktop_framing as framing

    source = spec["base"]
    target = framing.resize_chart(spec["target"], size)
    kind = target["kind"]
    if spec.get("continuous") or kind not in (1, 2, 5) or source["kind"] != kind or "pose" in source or "axes" in source:
        return framing.maps(spec, size, (0, 0, *size), source_size, native_canvas=False)

    w, h = size
    x = (np.arange(w) - target["center"][0]) / target["scale"]
    y = (np.arange(h)[:, None] - target["center"][1]) / target["scale"]
    axes = target["axes"]
    if axes[0][1] == 0 and axes[0][0] == 1:
        u, v = x, y
    else:
        u = x * axes[0][0] + y * axes[1][0]
        v = x * axes[0][1] + y * axes[1][1]
    # Exclude duplicate turns before rotation, as in desktop_framing.maps.
    invalid = np.abs(u) > np.pi
    if kind == 2:
        invalid = invalid | (np.abs(v) > np.pi / 2)
    pose = np.asarray(target["pose"])
    if not np.any(pose[1, [0, 2]]) and pose[1, 1] > 0:
        # Pure heading: latitude is invariant. Preserve the signed seam at ±pi.
        sx, cz = np.sin(u), np.cos(u)
        lon = np.arctan2(sx * pose[0, 0] + cz * pose[2, 0], sx * pose[0, 2] + cz * pose[2, 2])
        lat = v
    else:
        angle = v if kind == 2 else np.arctan(v if kind == 1 else np.sinh(v))
        cos_lat = np.cos(angle)
        a, b, c = np.sin(u) * cos_lat, np.sin(angle), np.cos(u) * cos_lat
        rx, ry, rz = (a * i + b * j + c * k for i, j, k in pose.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            lon = np.arctan2(rx, rz)
            slope = ry / np.hypot(rx, rz)
            lat = slope if kind == 1 else np.arctan(slope) if kind == 2 else np.arcsinh(slope)

    def grid(value, axis):
        pts = (value * source["scale"] + source["center"][axis] + .5)
        scaled = pts * source_size[axis] / source["size"][axis] - .5
        return np.broadcast_to(scaled, (h, w)).astype(np.float32, order="C")

    mx, my = grid(lon, 0), grid(lat, 1)
    bad = invalid | ~np.isfinite(mx) | ~np.isfinite(my)
    mx[bad] = my[bad] = -65536.
    return mx, my


def _preview_pixels(proxy, mx, my, wrap, profile, layer=None):
    """Remap in source ICC at 16 bits. Quantize only the display payload."""
    import numpy as np
    from meteor_align import desktop_framing, panorama_encoding as enc
    from PIL import ImageCms
    rgba=desktop_framing.remap(proxy,mx,my,np.uint16,wrap=wrap)
    if layer is not None:
        from panorama_detail import integrate_cpu
        integrate_cpu(rgba,layer,mx,my,wrap)
    target=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    rgba[...,:3]=enc._convert_rgb(rgba[...,:3],profile,target)
    return enc._TO_UINT8[rgba]


def _surroundings(spec, points):
    """Display-only chart outside a magnified frame. Never resize the output grid."""
    import numpy as np
    if spec["values"]["zoom"] <= 1 or not len(points) or not np.isfinite(points).all():
        return None
    target = spec["target"]
    size = np.array(target["size"], dtype=float)
    lo, hi = points.min(axis=0), points.max(axis=0) + 1
    if (lo >= 0).all() and (hi <= size).all():
        return None
    # Leave a few source pixels for interpolation. Reuse the same GPU surface,
    # including when zoomed far out or looking at a tiny crop on a 4K monitor.
    margin = 4 * max(1., target["scale"] / spec["base"]["scale"])
    lo, hi = np.minimum(0, lo - margin), np.maximum(size, hi + margin)
    ratio = float(max((hi - lo) / size))
    offset = (lo + hi - size * ratio) / 2
    center = (np.array(target["center"]) + .5 - offset) / ratio - .5
    chart = dict(target, center=center.tolist(), scale=target["scale"] / ratio)
    return dict(target=chart, offset=offset.tolist(), ratio=ratio)


class ZoneMaps:
    """Share only the immutable source grids across lanes of the same solve."""
    def __init__(self, factory):
        self.factory = factory
        self.lock = Lock()
        self.entry = None

    def __call__(self, images, rotation, geometry, mode, shape, fov, zones):
        args = images, rotation, geometry, mode, shape, fov
        if zones is None:
            return self.factory(*args, None)
        sizes = tuple(image.shape for image in images)
        with self.lock:
            # Keep the actual solve objects alive. Array ids alone can be reused
            # on a project switch. Projection parameters belong to each lane.
            entry = self.entry
            if (entry and entry[0] is zones and entry[1] is rotation and entry[2] == sizes):
                mapper = self.factory(*args, None)
                mapper.alts, mapper.mm = entry[3:]
            else:
                mapper = self.factory(*args, zones)
                self.entry = zones, rotation, sizes, mapper.alts, mapper.mm
            return mapper

class FramedSource:
    """One read-only native image for the small fit grid of one signed solve."""

    def __init__(self, backing):
        self.backing = backing
        self.lock = Lock()
        self.image = None

    def __getattr__(self, name):
        return getattr(self.backing, name)

    def render(self, folder, box, cancelled, budget):
        # sample_windows requests many overlapping 512px patches. Each one
        # otherwise pays the 256px blend apron and opens the same originals.
        with self.lock:
            if cancelled():
                raise InterruptedError()
            if self.image is None:
                width, height = self.size
                try:
                    image = self.backing.render(folder, (0, 0, width, height), cancelled, budget)
                except MemoryError:
                    return self.backing.render(folder, box, cancelled, budget)
                if cancelled():
                    raise InterruptedError()
                image.flags.writeable = False
                self.image = image
                self.backing.last = None
            left, top, right, bottom = box
            return self.image[top:bottom, left:right]


class PreviewSession:
    def __init__(self, cache, ctx):
        self.cache, self.ctx = cache, ctx
        self.sampling=self.sampler=self.fusion=None
        self.token = self.state = self.proxy = self.outline = self.alpha = None
        self.renderers = OrderedDict()
        self.renderer_lock = Lock()
        self.prepared_doc = None
        self.fit_source = None

    def release(self):
        sampling=self.sampling
        self.sampling=self.sampler=self.fusion=None
        self.token=self.state=self.prepared_doc=None
        self.renderers.clear()
        self.fit_source = None
        if getattr(self, "zone_maps", None):
            self.zone_maps.entry = None
        if sampling:
            sampling.__exit__(None,None,None)

    def open(self, doc):
        from panorama_source import open_pano
        pano = doc["pano"]
        meteor = doc.get("meteors")
        key = (meteor["shown"]["stamp"],meteor["layer_only"]) if meteor else None
        proof = (doc.get("proof") or {}).get("stamp")
        token = _identity([doc.get("fusion_key"),key,proof,pano,
                           [row["stamp"] for row in self.ctx.selected(doc,"pano")],doc["projection"]])
        if token != self.token:
            if doc.get("external"):
                source = (meteor["ha"] or meteor["base"]) if meteor else pano
                self.ctx.verify(source)
                state = SimpleNamespace(pano=pano,external=source,model=None,spec=None)
            else:
                state = open_pano(doc, self.ctx)
            self.release()
            self.token, self.state = token, state
            self.proxy = self.outline = self.alpha = None
        return self.state

    @staticmethod
    def maximum(state, doc):
        proof = doc.get("proof")
        return proof["target"] if proof else state.pano["native"]

    def levels(self, state, maximum=None, doc=None):
        # Always use the engine's pixel-centre transform, including framed views.
        external = getattr(state,"external",None)
        if state.model is None and not external:
            return []
        if external:
            from meteor_align.external_tiff import coordinates
            geometry = state.pano["native"]
        else:
            from meteor_align.target_sky import coordinates
            geometry = state.data
        w,h = maximum or state.pano["native"]
        shown = (doc or {}).get("proof") or ((doc or {}).get("meteors") or {}).get("shown",state.pano)
        result = []
        step = .5
        divisor = 2**step
        while min(w,h)//divisor >= 2 and w//divisor >= shown["width"]/2:
            size = [round(w/divisor),round(h/divisor)]
            pitch, offset = coordinates(geometry, tuple(size))
            result.append([size,float(pitch),*map(float,offset)])
            step += .5
            divisor = 2**step
        return result

    def _prepare_outline(self, state):
        import tifffile
        import panorama_source

        if self.outline is None:
            origin = state.pano.get("frame_origin") or state.pano
            with tifffile.TiffFile(self.ctx.verify(origin)) as tif:
                page = tif.pages[0]
                if page.samplesperpixel != 4 or page.bitspersample != 16:
                    raise ValueError("构图需要带透明度的 16 位预览")
                self.alpha = page.asarray(maxworkers=2)[..., 3].copy()
                self.outline = panorama_source.framing.outline(self.alpha)
            self.wrap = bool(panorama_source.stitch._composition_parts(state.raw)[-1])
            if self.wrap:
                import cv2
                self.alpha = cv2.copyMakeBorder(self.alpha,0,0,1,1,cv2.BORDER_WRAP)
    def prepare(self, doc, coverage=False, fusion=None):
        """Bind the original-photo geometry and defer the outline until needed."""
        state = self.open(doc)
        self.fusion = fusion
        self.prepared_doc = doc
        maximum = self.maximum(state,doc)
        result = dict(levels=self.levels(state,maximum,doc),maximum=maximum)
        if maximum != state.pano["native"]:
            if getattr(state,"external",None):
                from meteor_align.external_tiff import coordinates
                pitch,offset = coordinates(state.pano["native"],tuple(maximum))
            else:
                from meteor_align.target_sky import coordinates
                pitch,offset = coordinates(state.data,tuple(maximum))
            result["native_grid"] = [float(pitch),*map(float,offset)]
        if coverage and state.model is not None:
            import tifffile
            import panorama_source
            self._prepare_outline(state)
            target = tifffile.imread(self.ctx.verify(state.pano))[...,3] if state.spec else None
            result["seams"] = list(panorama_source.seam_rows(state.model,self.alpha,state.spec,self.ctx,target_alpha=target))
        return result

    def _visible(self, spec, points):
        """Clipping an oblique outline can move all four visible extrema."""
        import cv2
        import numpy as np
        import panorama_source

        w, h = spec["target"]["size"]
        inside = ((points >= 0) & (points <= (w-1, h-1))).all(1)
        if inside.all():
            return points
        seen = [points[inside]]
        # Check only the four crop edges, including the case where the entire
        # outer contour is off-screen and the crop lies inside a solid region.
        source = spec["base"]["size"]
        for box in ((0,0,w,1), (0,h-1,w,h), (0,0,1,h), (w-1,0,w,h)):
            mx, my = panorama_source.framing.maps(spec, (w,h), box, source, native_canvas=False)
            if self.wrap:
                mx = (mx+1) % source[0]
            y, x = np.nonzero(cv2.remap(self.alpha, mx, my, cv2.INTER_LINEAR))
            if x.size:
                seen.append(np.column_stack((x+box[0], y+box[1])))
        return np.concatenate(seen)

    def _content(self, spec, low, high):
        """Refine the projected bounding box at actual overview pixel centres."""
        import cv2
        import numpy as np
        import panorama_source

        size = w, h = tuple(spec["target"]["size"])
        bounds = [*map(int,low), *map(int,high)]
        # A projected pixel centre is not the boundary of bilinear coverage.
        # Evaluate only narrow strips, expanding on magnified edges.
        for i in range(4):
            horizontal = i in (1, 3)
            limit = h if horizontal else w
            radius = 3
            while True:
                start = max(0, bounds[i]-radius)
                stop = min(limit, bounds[i]+radius)
                box = (0,start,w,stop) if horizontal else (start,0,stop,h)
                mx,my = panorama_source.framing.maps(spec,size,box,spec["base"]["size"],native_canvas=False)
                coverage = cv2.remap(self.alpha, mx,my,cv2.INTER_LINEAR)
                lines = np.flatnonzero(coverage.any(axis=1 if horizontal else 0))
                if lines.size:
                    edge = start + (int(lines[0]) if i < 2 else int(lines[-1])+1)
                    if (i < 2 and (edge > start or not start)) or (i >= 2 and (edge < stop or stop == limit)):
                        bounds[i] = edge
                        break
                if not start and stop == limit:
                    raise ValueError("当前构图没有照片覆盖")
                radius *= 2
        return bounds

    def geometry(self, doc, values):
        import numpy as np
        import panorama_source

        state = self.open(doc)
        self._prepare_outline(state)
        origin = state.pano.get("frame_origin") or state.pano
        spec = panorama_source.make_spec(state.raw, origin, self.outline, panorama_source._frame_values(values),
                               alpha=self.alpha)
        target = spec["target"]
        size = np.asarray(target["size"])
        # Project contour samples only. The GPU samples all interior pixels.
        points = panorama_source._present(self.outline, spec)
        points = np.round(points, 8)
        surroundings = _surroundings(spec, points)
        points = self._visible(spec, points)
        if not len(points):
            raise ValueError("当前构图没有照片覆盖")
        low = np.maximum(0, np.floor(points.min(axis=0)))
        high = np.minimum(size, np.ceil(points.max(axis=0)) + 1)
        if not np.isfinite(points).all() or (high <= low).any():
            raise ValueError("构图超出有效范围，请检查裁切和角度")
        panorama_source._confirm(state, self.ctx)
        self.ctx.verify(origin)
        content = (self._content(spec, low, high) if spec.get("continuous")
                   else [*low.tolist(), *high.tolist()])
        return dict(spec=spec, size=target["size"], native=spec["native"], wrap=self.wrap,
                    content=content, surroundings=surroundings)

    def _cpu_prepare(self, doc):
        import cv2
        import numpy as np
        import tifffile
        import panorama_source

        state = self.open(doc)
        if self.proxy is None:
            from panorama_detail import detail
            origin = state.pano.get("frame_origin") or state.pano
            with tifffile.TiffFile(self.ctx.verify(origin)) as tif:
                page = tif.pages[0]
                pixels = page.asarray(maxworkers=2)
                profile = page.tags[34675].value
                layer = detail(page) if state.model is not None else None
            if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 4:
                raise ValueError("构图需要带透明度与 ICC 的 16 位预览")
            outline = panorama_source.framing.outline(pixels[..., 3])
            self.cpu_alpha = pixels[..., 3].copy()
            w, h = pixels.shape[1::-1]
            factor = 1 if layer is not None else min(1, 1280 / max(w, h))
            working = max(2, round(w * factor)), max(2, round(h * factor))
            rgba = cv2.resize(panorama_source.framing.premultiplied(pixels), working, interpolation=cv2.INTER_AREA)
            self.proxy = (rgba, origin, outline, panorama_source.stitch._composition_parts(state.raw)[-1],profile,layer)
        return {}

    def frame(self, doc, values, edge):
        import numpy as np
        import panorama_source

        self._cpu_prepare(doc)
        state = self.state
        values = panorama_source._frame_values(values)
        proxy, origin, outline, wrap, profile, layer = self.proxy
        spec = panorama_source.make_spec(state.raw, origin, outline, values, alpha=self.cpu_alpha)
        w, h = spec["target"]["size"]
        factor = min(1, max(96, min(1280, int(edge))) / max(w, h))
        size = max(2, round(w * factor)), max(2, round(h * factor))
        mx, my = _preview_maps(spec, size, proxy.shape[1::-1])
        pixels = _preview_pixels(proxy, mx, my, wrap, profile, layer)
        alpha = pixels[..., 3]
        columns = np.flatnonzero(alpha.any(axis=0))
        rows = np.flatnonzero(alpha.any(axis=1))
        if not columns.size or not rows.size:
            raise ValueError("当前构图没有照片覆盖，请调整裁切或角度")
        content = [columns[0]*w/size[0], rows[0]*h/size[1],
                   (columns[-1]+1)*w/size[0], (rows[-1]+1)*h/size[1]]
        surroundings = _surroundings(spec, panorama_source._present(outline, spec))
        if surroundings:
            extra = dict(spec, target=surroundings["target"])
            mx, my = _preview_maps(extra, size, proxy.shape[1::-1])
            surroundings["image"] = _encode(_preview_pixels(proxy, mx, my, wrap, profile, layer))
        panorama_source._confirm(state, self.ctx)
        return dict(image=_encode(pixels), native=spec["native"], content=content, size=[w, h],
                    surroundings=surroundings)

    def _ha_compositor(self,doc,state,size):
        from meteor_align import ha_recipe,ha_image,target_sky
        import ha_native,processing_worker as worker
        if not self.fusion or state.model is None:
            raise ValueError("缺少匹配的 Hα 高清配准，保留当前预览")
        if not self.sampler:
            worker.job=self.cache
            ha_image.scratch_directory.set(self.cache)
            base=dict(state.pano,origin="pano")
            mask=self.fusion["settings"].get("mask")
            bound=dict(doc,base=base,ha=self.fusion)
            deps=[]
            effect=ha_native.adopted_recipe(bound,worker,mask,deps)
            if not effect:
                raise ValueError("当前遮罩或配准仅支持概览，保留 Hα 预览")
            worker.check()
            import tifffile
            reserve=0
            for row in [base,*self.fusion["inputs"],*([mask] if mask else [])]:
                with tifffile.TiffFile(worker.verify(row)) as tif:
                    page=tif.pages[0]
                    if not page.is_memmappable or page.photometric==0 or page.extrasamples==(
                            tifffile.EXTRASAMPLE.ASSOCALPHA,):
                        reserve+=page.nbytes
            worker.space(reserve)
            sampling=ha_recipe.sampling(effect,self.ctx.cancelled)
            self.sampler=sampling.__enter__()
            self.sampling=sampling
            self.deps=deps
        transform=target_sky.coordinates(state.data,size)
        return lambda raw,box: self.sampler.paint(raw,box[:2],box,transform)

    def _compose(self,doc,state,renderer):
        from meteor_align.sky_engine.output22 import display

        ha = self._ha_compositor(doc,state,renderer.size) if doc.get("fusion_key") else None
        record = doc.get("meteors")
        if record:
            from high_detail_meteors import MeteorDetail
            meteor_doc = dict(record,pano=state.pano)
            background = self._background_reader(state,renderer.size,ha) if record.get("background") else None
            frame = MeteorDetail(meteor_doc,self.ctx,renderer.size,record["layer_only"],background)
            def compose(raw,box,profile,cancelled):
                return frame.paint(ha(raw,box) if ha else raw,box,profile,cancelled)
        else:
            def compose(raw,box,profile,cancelled):
                return display(ha(raw,box),profile)
        renderer.composite_window=compose

    def _renderer(self, state, size):
        if getattr(state,"external",None):
            from high_detail_meteors import ExternalDetail
            return ExternalDetail(state.external,state.pano["native"],size,self.ctx)
        from panorama_source import _native_renderer
        renderer = _native_renderer(state,size)
        # Only the fit-level stereo projection has this repeated, wide
        # footprint. Keep zoom, local charts and derived layers windowed.
        if (state.spec and state.model is not None and not self.fusion
                and state.pano["projection"] == "surround"
                and size[0] <= state.pano["width"] and size[1] <= state.pano["height"]):
            source = renderer.backing
            w, h = source.size
            if max(w,h) <= 2048:
                from meteor_align.render_resources import available_memory
                shared = self.fit_source
                if shared is not None and shared.size == source.size:
                    renderer.backing = shared
                else:
                    try:
                        free = available_memory() or 0
                    except OSError:
                        free = 0  # Unknown budget: keep the windowed renderer.
                    if free >= max(2 << 30, w*h*(256+len(state.paths)*8)):
                        self.fit_source = renderer.backing = FramedSource(source)
        return renderer

    def _background_reader(self, state, size, ha):
        import numpy as np

        backing = None

        def read(box):
            nonlocal backing
            if backing is None:
                backing = self._renderer(state,size)
                backing.composite_window = lambda pixels,*_: pixels
            l,t,r,b = box
            output = np.empty((b-t,r-l,4),np.uint16)
            for y in range(t,b,1024):
                for x in range(l,r,1024):
                    right,bottom = min(r,x+1024),min(b,y+1024)
                    crop = (x,y,right,bottom)
                    if ha:
                        crop = (max(0,x-3),max(0,y-3),min(size[0],right+3),min(size[1],bottom+3))
                    with TemporaryDirectory(dir=self.cache,prefix="detail-background-") as temp:
                        pixels = backing.render(Path(temp),crop,self.ctx.cancelled)
                    if ha:
                        pixels = ha(pixels,crop)
                    a,c = x-crop[0],y-crop[1]
                    output[y-t:bottom-t,x-l:right-l] = pixels[c:c+bottom-y,a:a+right-x]
            return output
        return read

    def tiles(self, doc, boxes, level):
        # Each lane owns its viewport renderer, including the backing renderer
        # and its cache for framed panoramas. No shared Hα or meteor sampler.
        state = self.open(doc)
        if state.model is None or self.fusion or doc.get("meteors") or not 1 <= len(boxes) <= 2:
            raise ValueError("当前高清配方不支持并行块")
        with ThreadPoolExecutor(max_workers=len(boxes), thread_name_prefix="viewport") as pool:
            jobs = {pool.submit(self.tile, doc, box, level, True, lane): box
                    for lane,box in enumerate(boxes)}
            for job in as_completed(jobs):
                try:
                    yield job.result()
                except InterruptedError:
                    raise
                except (OSError, ValueError, RuntimeError, KeyError, TypeError, MemoryError) as error:
                    yield dict(box=jobs[job], error=str(error)), None

    def tile(self, doc, box, level=0, wire=False, lane=0):
        from panorama_source import HUGIN_PREVIEW_BYTES, _confirm, _tile_boxes

        if doc is None:
            if self.prepared_doc is None:
                raise ValueError("尚未准备高清合成数据")
            doc = self.prepared_doc
        state = self.open(doc)
        size = self.maximum(state,doc)
        if level:
            levels = self.levels(state,size,doc)
            if type(level) is not int or not 1 <= level <= len(levels):
                raise ValueError("无效的高清显示级别")
            size = levels[level-1][0]
        external = getattr(state,"external",None)
        limit = 2048 if external or state.model is not None and state.spec is None else 1024 if state.model is not None else 513
        box, = _tile_boxes([box], size, edge=limit)
        reserve = HUGIN_PREVIEW_BYTES if state.model is None and not external else 0
        # Native detail renders return pixels directly in memory. Only the
        # external stitcher spools temporary images; check its budget every time.
        if reserve:
            main_cache = self.cache.parent.parent if self.cache.parent.name == "jobs" else self.cache
            consumed = sum(row.stat().st_size for row in main_cache.rglob("*") if row.is_file())
            if consumed + reserve > 5_000_000_000:
                raise ValueError("缓存空间不足，无法读取全景原片细节")
        if reserve and shutil.disk_usage(self.cache).free < reserve + 512_000_000:
            raise ValueError("空间不足，无法读取全景原片细节")
        key = tuple(size), lane
        with self.renderer_lock:
            renderer = self.renderers.get(key)
            if renderer is None:
                renderer = self._renderer(state,size)
                if doc.get("fusion_key") or doc.get("meteors"):
                    self._compose(doc, state, renderer)
                elif external:
                    from meteor_align.stitch_meteor_layer import display_meteor_pixels
                    transfer = renderer.transfer
                    renderer.composite_window = lambda raw,box,profile,cancel: display_meteor_pixels(raw,profile,transfer)
                self.renderers[key] = renderer
                while len(self.renderers) > 3:
                    self.renderers.popitem(last=False)
            self.renderers.move_to_end(key)
        if self.sampler:
            for row in self.deps:
                self.ctx.verify(row)
        def expand(bounds, margin):
            l,t,r,b = bounds
            return max(0,l-margin), max(0,t-margin), min(size[0],r+margin), min(size[1],b+margin)
        # Carry enough genuine neighbouring pixels for GPU interpolation, and
        # keep the native Hα star-protection filter off the artificial tile edge.
        display_box = expand(box, 2) if wire else box
        padded = expand(display_box, 3) if self.sampler else display_box
        timings = {}
        start = perf_counter()
        def observe(name, value):
            if name == "timings":
                timings.update(prepare=value[0], remap=value[1], blend=value[2])
            elif name.endswith("_s"):
                timings[name] = value
        with TemporaryDirectory(dir=self.cache, prefix="detail-") as temp:
            pixels = renderer.render(Path(temp), padded, self.ctx.cancelled, reserve or None, observe=observe)
        l,t,r,b = display_box
        x,y = padded[:2]
        pixels = pixels[t-y:b-y,l-x:r-x]
        timings["render"] = perf_counter()-start
        if external:
            self.ctx.verify(external)
        else:
            _confirm(state,self.ctx)
        if self.sampler:
            for row in self.deps:
                self.ctx.verify(row)
        if wire:
            start = perf_counter()
            data = pixels.tobytes(order="C")
            timings["pack"] = perf_counter()-start
            return dict(box=box, image_box=display_box, timings=timings, raw_size=len(data)), data
        return dict(image=_encode(pixels), box=box)


def _encode(pixels):
    from PIL import Image

    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format="PNG", compress_level=1)
        return b64encode(buffer.getvalue()).decode("ascii")


def _main(engine, cache):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from processing import BASELINE, stamp, verify
    from processing_worker import selected, stitch_record

    from app_runtime import bind
    bind(engine,BASELINE)
    import panorama_source  # Warm the projection libraries while the stitch worker is running.
    # This private preview process handles one session. Export workers always
    # retain the original engine and never see this in-memory adapter.
    from meteor_align.sky_engine import detail10
    detail10.Mapper = ZoneMaps(detail10.Mapper)
    cache.mkdir(parents=True, exist_ok=True)
    request_queue = Queue()
    events = {}
    lock = Lock()

    def read_requests():
        for line in sys.stdin:
            request = json.loads(line)
            with lock:
                number = request.get("number")
                if request["kind"] == "cancel":
                    if number in events:
                        events[number].set()
                    continue
                if number is not None:
                    events[number] = Event()
            request_queue.put(request)
        request_queue.put(None)

    Thread(target=read_requests, daemon=True).start()
    current = Event()

    def check():
        if current.is_set():
            raise InterruptedError()

    # Report actual renderer checkpoints, not a free-running heartbeat. Both
    # lanes share stdout, so headers must never interleave with pixel buffers.
    output_lock = Lock()
    def cancelled():
        nonlocal last_progress
        if monitor and perf_counter()-last_progress >= 2:
            last_progress = perf_counter()
            send(number, dict(progress=True))
        return current.is_set()

    monitor = False
    last_progress = perf_counter()
    ctx = SimpleNamespace(check=check, cancelled=cancelled, selected=selected, stamp=stamp, verify=verify,
                          stitch_record=stitch_record, progress=lambda _text: check())
    session = PreviewSession(cache, ctx)
    session.zone_maps = detail10.Mapper

    def send(number, payload, data=None):
        stream = sys.stdout.buffer
        header = json.dumps(dict(number=number, **payload), ensure_ascii=False).encode("utf-8")
        with output_lock:
            stream.write(header+b"\n")
            if data is not None:
                stream.write(data)
            stream.flush()

    while (request := request_queue.get()) is not None:
        if request.get("kind")=="release":
            try:session.release()
            except (OSError,ValueError,RuntimeError):pass  # No outstanding image to publish.
            continue
        number = request.pop("number")
        kind = request.pop("kind")
        monitor = kind in ("tile","tiles") and request.get("wire",True)
        last_progress = perf_counter()
        with lock:
            current = events[number]
        data = None
        try:
            check()
            if kind == "tiles":
                for part,data_part in session.tiles(**request):
                    check()
                    send(number, dict(part, partial=True), data_part)
                payload = dict(complete=True)
            else:
                handler = {"frame": session.frame, "tile": session.tile, "prepare": session.prepare,
                           "geometry": session.geometry}[kind]
                payload = handler(**request)
                check()
                if isinstance(payload, tuple):
                    payload, data = payload
        except InterruptedError:
            payload, data = dict(cancelled=True), None
        except panorama_source.ProjectionPoleError as error:
            payload = dict(error=str(error), invalid_projection=True)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, MemoryError) as error:
            payload = dict(error=str(error))
        finally:
            with lock:
                events.pop(number, None)
        send(number, payload, data)
    session.release()


if __name__ == "__main__":
    _main(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())

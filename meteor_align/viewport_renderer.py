"""Local viewport renderer using the partitioned export seam solution."""
from .i18n import tr
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from os.path import isabs
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import numpy as np
import tifffile

from meteor_align import desktop_stitch as stitch, partitioned_panorama as partition
from meteor_align.panorama_encoding import display_output_window
from meteor_align.project import signature
from meteor_align.performance import workers
from .viewport_blend import blend_window


class ViewportRenderer:
    """Reuse one seam plan and a bounded set of recent rendered views."""

    def __init__(self, composition, size, paths, *, cache_bytes=24 * 1024 * 1024, cached_seams_only=False):
        self.composition = composition
        self.size = size
        self.paths = tuple(Path(path).resolve(strict=True) for path in paths)
        self.signatures = tuple(map(signature, self.paths))
        self.cache_bytes = cache_bytes
        self.cached_seams_only = cached_seams_only
        self.cache = OrderedDict()
        self.plan = None
        self.ownership = None

    composite_window = None
    base_tiles = None

    def _check_sources(self, cancelled):
        stitch._check_cancelled(cancelled)
        if tuple(map(signature, self.paths)) != self.signatures:
            raise ValueError(tr('底图原片发生变化，请重新生成预览。'))

    def _read_plan(self, folder, cancelled, budget):
        if self.plan is None:
            sizes, profile = stitch._input_details(self.paths)
            self.job_memory = max(w*h for w,h in sizes) * 32
            full = stitch._export_layout(self.composition, folder / 'full.pto', self.size)
            stitch._validate_alignment(full.pto, self.paths)
            owners, low = partition._seams(
                folder, self.composition, self.size, self.paths, profile, cancelled, budget,
                cached_only=self.cached_seams_only,
            )
            self.ownership = sha256(owners.tobytes()).hexdigest()
            full_size = stitch._parameters(full.pto)[1:3]
            low_size = stitch._parameters(low.pto)[1:3]
            self._check_sources(cancelled)
            self.plan = profile, full, full.pto.read_bytes(), full_size, owners, low.crop, low_size
        return self.plan

    @staticmethod
    def _crop_box(pixels, bounds, box):
        l, t, r, b = box
        x, y, _, _ = bounds
        return pixels[t-y:b-y, l-x:r-x].copy(order='C')

    def render(self, folder, box, cancelled, budget=None, *, observe=None, include_margin=False):
        """Return the requested crop or the containing grid-aligned display tile."""
        self._check_sources(cancelled)
        width, height = self.size
        l, t, r, b = box
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            raise ValueError(tr('局部预览范围超出全景构图。'))
        if max(r-l, b-t) > partition.CORE:
            raise ValueError(tr('局部预览范围超过单块尺寸。'))
        for bounds, pixels in self.cache.items():
            x, y, right, bottom = bounds
            if x <= l and y <= t and r <= right and b <= bottom:
                self.cache.move_to_end(bounds)
                if observe is not None:
                    observe('view_cache', True)
                return (bounds, pixels) if include_margin else self._crop_box(pixels, bounds, box)

        start = perf_counter()
        profile, full, content, (fw, fh), owners, low_crop, (sw, sh) = self._read_plan(
            folder, cancelled, budget,
        )
        if observe:
            observe('plan_s', perf_counter()-start)
        # Align the six-level pyramid to the same grid as the partitioned export.
        # The snapped interior also covers nearby pans with no additional remap.
        step = 64
        left, top = l // step * step, t // step * step
        right = min(width, (r + step - 1) // step * step)
        bottom = min(height, (b + step - 1) // step * step)
        bounds = left, top, right, bottom
        if self.base_tiles is not None:
            base_context = (self.base_signature, self.composition, tuple(map(tuple, self.signatures)),
                            self.ownership, tuple(self.size), profile)
            cached = self.base_tiles.get(base_context, bounds)
            if cached is not None:
                display = self.composite_window(cached, bounds, profile, cancelled)
                self._check_sources(cancelled)
                if observe:
                    observe('base_tile_hit', True)
                return (bounds, display) if include_margin else self._crop_box(display, bounds, box)
        halo = partition.HALO
        x0, y0 = full.crop[0], full.crop[2]
        periodic_edge = full.wrap and (left < halo or right + halo > width)
        x = x0 + (left-halo if periodic_edge else max(0, left-halo))
        stop_x = x0 + (right+halo if periodic_edge else min(width, right+halo))
        y, stop_y = y0 + max(0, top-halo), y0 + min(height, bottom+halo)
        xs = np.arange(x, stop_x)
        if periodic_edge:
            xs = (xs - x0) % width + x0
        xx = np.floor((xs+.5-fw/2)*sw/fw+sw/2-low_crop[0]).astype(int)
        yy = np.floor((np.arange(y, stop_y)+.5-fh/2)*sw/fw+sh/2-low_crop[2]).astype(int)
        selected = owners[np.ix_(yy.clip(0, owners.shape[0]-1), xx.clip(0, owners.shape[1]-1))]
        native = stitch._Native(folder, cancelled, budget)
        start = perf_counter()
        if periodic_edge:
            layers = _periodic_layers(native, full, content, profile, x, stop_x, y, stop_y,
                                      selected, len(self.paths), cancelled, self.job_memory)
        else:
            layout = _window_layout(full, content, folder, (x, stop_x, y, stop_y))
            layers = [(0, 0, np.empty((0, 0, 4), np.uint16))] * len(self.paths)
            _load_layers(native, layout, profile, layers, selected, x, y, cancelled, self.job_memory)
        if observe is not None:
            observe('read_and_remap_s', perf_counter()-start)
            observe('layers', [index for index, (_, _, rgba) in enumerate(layers) if rgba.size])
        start = perf_counter()
        pixels = blend_window(layers, selected, x, y, cancelled)
        if observe:
            observe('blend_s', perf_counter()-start)
        start = perf_counter()
        interior = pixels[top+y0-y:bottom+y0-y, left+x0-x:right+x0-x]
        bounds = left, top, right, bottom
        if self.composite_window is None:
            display = display_output_window(interior, False, profile, dict(format='png', bits=8, color='srgb'))
        else:
            display = self.composite_window(interior, bounds, profile, cancelled)
        self._check_sources(cancelled)
        if self.base_tiles is not None:
            self.base_tiles.put(base_context, bounds, interior)
        if observe:
            observe('display_color_s', perf_counter()-start)
        bounds = left, top, right, bottom
        if display.nbytes <= self.cache_bytes:
            while self.cache and sum(data.nbytes for data in self.cache.values()) + display.nbytes > self.cache_bytes:
                self.cache.popitem(last=False)
            self.cache[bounds] = display
        return (bounds, display) if include_margin else self._crop_box(display, bounds, box)


class FramedViewportRenderer(ViewportRenderer):
    """Reproject native panorama tiles first, then composite meteors in the final view."""
    def __init__(self, composition, size, paths, spec, backing):
        super().__init__(composition, size, paths)
        self.spec, self.backing = spec, backing
        self.wrap = stitch._composition_parts(backing.composition)[-1]
        backing.composite_window = lambda pixels, *_: pixels

    def render(self, folder, box, cancelled, budget=None, *, observe=None, include_margin=False):
        from .desktop_framing import maps, sample_windows
        self._check_sources(cancelled)
        l,t,r,b = box
        if not (0 <= l < r <= self.size[0] and 0 <= t < b <= self.size[1] and max(r-l,b-t)<=partition.CORE):
            raise ValueError(tr("局部预览范围超出当前构图。"))
        if box in self.cache:
            self.cache.move_to_end(box)
            data = self.cache[box]
            return (box,data) if include_margin else data
        with TemporaryDirectory(dir=folder) as temp:
            profile = self.backing._read_plan(Path(temp), cancelled, budget)[0]
        self.ownership = self.backing.ownership
        base_key = (getattr(self,"base_signature",None), self.composition, tuple(map(tuple,self.signatures)),
                    self.ownership,tuple(self.size),profile)
        pixels = self.base_tiles.get(base_key,box) if self.base_tiles else None
        if pixels is None:
            def fetch(region):
                with TemporaryDirectory(dir=folder) as temp:
                    return self.backing.render(Path(temp), region, cancelled, budget)
            mx,my = maps(self.spec,self.size,box,self.backing.size)
            pixels = sample_windows(fetch,self.backing.size,mx,my,cancelled,self.wrap)
            if self.base_tiles is not None:
                self.base_tiles.put(base_key,box,pixels)
        if self.composite_window:
            data = self.composite_window(pixels,box,profile,cancelled)
        else:
            data = display_output_window(pixels,False,profile,dict(format="png",bits=8,color="srgb"))
        self._check_sources(cancelled)
        if data.nbytes <= self.cache_bytes:
            while self.cache and sum(v.nbytes for v in self.cache.values())+data.nbytes > self.cache_bytes:
                self.cache.popitem(last=False)
            self.cache[box] = data
        return (box,data) if include_margin else data


def for_presentation(composition, size, paths, factory):
    from .desktop_framing import unpack, raw_size
    raw, spec = unpack(composition)
    if spec is None:
        return factory(composition,size,paths)
    backing = factory(raw,raw_size(spec,size),paths)
    return FramedViewportRenderer(composition,size,paths,spec,backing)


def _load_layers(native, layout, profile, layers, selected, x, y, cancelled, job_memory):
    indices = np.unique(selected)
    if indices[0] >= 0 and len(indices) < len(layers):
        try:
            _remap_selected(native, layout, profile, layers, indices, cancelled, job_memory)
        except _MissingOwner:
            pass
        except ValueError:
            # Nona rejects -i when a selected image misses the native crop.
            log = native.folder / 'local-owners.log'
            if not log.is_file() or b'does not contains an image with number' not in log.read_bytes():
                raise
    # Only owner RGB values participate in multiband fusion. If every owner
    # has full alpha throughout the padded block, other layers cannot change
    # its colors, alpha union, or fallback ownership.
    if not _covered(selected, layers, indices, x, y):
        _remap_remaining(native, layout, profile, layers, cancelled, job_memory)


def _window_layout(full, content, folder, crop):
    panorama = next(line for line in content.splitlines() if line.startswith(b'p '))
    row = panorama.replace((' S%d,%d,%d,%d' % full.crop).encode(), (' S%d,%d,%d,%d' % crop).encode())
    layout = replace(full, pto=folder / 'window.pto', crop=crop)
    layout.pto.write_bytes(content.replace(panorama, row, 1))
    return layout


def _periodic_layers(native, full, content, profile, left, right, top, bottom,
                     selected, count, cancelled, job_memory):
    """Read each halo strip at its physical longitude, then join in unwrapped coordinates."""
    origin, end = full.crop[:2]
    width = end - origin
    pieces = [[] for _ in range(count)]
    start = left
    while start < right:
        x = origin + (start - origin) % width
        length = min(end - x, right - start)
        crop = x, x + length, top, bottom
        with TemporaryDirectory(dir=native.folder) as temp:
            folder = Path(temp)
            layout = _window_layout(full, content, folder, crop)
            child = stitch._Native(folder, cancelled, native.budget, native.budget_root or native.folder)
            layers = [(0, 0, np.empty((0, 0, 4), np.uint16))] * count
            _load_layers(child, layout, profile, layers, selected[:, start-left:start-left+length],
                         x, top, cancelled, job_memory)
            for parts, (sx, sy, pixels) in zip(pieces, layers):
                if pixels.size:
                    parts.append((sx + start - x, sy, pixels))
        start += length
    result = []
    for parts in pieces:
        if len(parts) < 2:
            result.append(parts[0] if parts else (0, 0, np.empty((0, 0, 4), np.uint16)))
            continue
        x = min(sx for sx, _, _ in parts)
        y = min(sy for _, sy, _ in parts)
        w = max(sx + pixels.shape[1] for sx, _, pixels in parts) - x
        h = max(sy + pixels.shape[0] for _, sy, pixels in parts) - y
        joined = np.zeros((h, w, 4), np.uint16)
        for sx, sy, pixels in parts:
            ph, pw = pixels.shape[:2]
            joined[sy-y:sy-y+ph, sx-x:sx-x+pw] = pixels
        result.append((x, y, joined))
    return result


class _MissingOwner(Exception):
    """An ownership index in the coarse grid has no image in the native crop."""


def _remap_selected(native, layout, profile, layers, indices, cancelled, job_memory):
    count = _parallel_count(layout, job_memory)
    if count == 1 or len(indices) < 4:
        _remap(native, layout, profile, layers, indices, 'local-owners', cancelled)
        return

    def run(child, group):
        private = {}
        try:
            _remap(child, layout, profile, private, group, 'local-owners', child.cancelled, omp_threads=3)
        except ValueError:
            log = child.folder / 'local-owners.log'
            if log.is_file() and b'does not contains an image with number' in log.read_bytes():
                raise _MissingOwner() from None
            raise
        return private

    _run_groups(native, layers, cancelled, [indices[i::count] for i in range(count)], run)


def _parallel_count(layout, job_memory):
    projection, width, height, _ = stitch._parameters(layout.pto)
    l, r, t, b = layout.crop
    if projection == 4 and width % 2 and height % 2 and l <= width//2 < r and t <= height//2 < b:
        # The odd stereographic optical axis needs its separate native repair.
        return 1
    return workers(job_memory, limit=4)


def _run_groups(native, layers, cancelled, groups, run):
    failed = Event()

    def abort():
        return failed.is_set() or cancelled()

    # Keep every directory until the full batch exits. Sibling workers scan
    # the shared budget root while Nona is running.
    with ExitStack() as stack:
        children = [stitch._Native(Path(stack.enter_context(TemporaryDirectory(dir=native.folder))),
                                  abort, native.budget, native.budget_root or native.folder)
                    for _ in groups]
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            jobs = [pool.submit(run, child, group) for child, group in zip(children, groups)]
            try:
                for completed in as_completed(jobs):
                    for index, layer in completed.result().items():
                        layers[index] = layer
            finally:
                failed.set()


def _activity_plan(pto, count):
    lines = pto.read_bytes().splitlines(keepends=True)
    image_rows = [i for i, line in enumerate(lines) if line.startswith(b'i ')]
    if (len(image_rows) != count
            or sum(line.startswith(b'#-hugin ') for line in lines) != count):
        return None
    comments = []
    for row in image_rows:
        match = re.search(rb' n"([^"]+)"', lines[row])
        if not row or not lines[row-1].startswith(b'#-hugin ') or not match or not isabs(match[1]):
            return None
        comments.append(row-1)
    return lines, comments


def _remap_remaining(native, layout, profile, layers, cancelled, job_memory):
    count = _parallel_count(layout, job_memory)
    plan = _activity_plan(layout.pto, len(layers)) if count > 1 else None
    if plan is None:
        layers[:] = [(0, 0, np.empty((0, 0, 4), np.uint16))] * len(layers)
        _remap(native, layout, profile, layers, None, 'local-all', cancelled)
        return

    lines, comments = plan
    active = [index for index, row in enumerate(comments) if b'disabled' not in lines[row]]
    remaining = [index for index in active if not layers[index][2].size]
    if not remaining:
        return
    count = min(count, len(remaining))

    def run(child, group):
        chosen = set(group)
        content = lines.copy()
        for index in active:
            if index not in chosen:
                row = comments[index]
                content[row] = content[row].rstrip(b'\r\n') + b' disabled\n'
        subset = replace(layout, pto=child.folder / 'active.pto')
        subset.pto.write_bytes(b''.join(content))
        # Each group keeps the same image indices and links. Nona applies the
        # same ROI overlap check to its active images before opening them.
        private = {}
        _remap(child, subset, profile, private, None, 'local-all', child.cancelled, omp_threads=3)
        if private.keys() - chosen:
            raise ValueError(tr('Nona 局部图层索引与激活的原片不一致。'))
        return private

    _run_groups(native, layers, cancelled, [remaining[i::count] for i in range(count)], run)


def _remap(native, layout, profile, layers, indices, stage, cancelled, *, omp_threads=None):
    arguments = [] if indices is None else [arg for index in indices for arg in ('-i', int(index))]
    native.run(stage, 'nona', *arguments, '-r', 'ldr', '-p', 'UINT16', '-m', 'TIFF_m',
               '-z', 'NONE', '-o', stage + '-', layout.pto, omp_threads=omp_threads)
    files = sorted(native.folder.glob(stage + '-*.tif'))
    if files:
        stitch._repair_stereo_axis(native, layout, files)
    for path, (x, y, w, h) in zip(files, stitch._remap_geometry(files, profile)):
        stitch._check_cancelled(cancelled)
        l, r, t, b = layout.crop
        if not (l <= x < x+w <= r and t <= y < y+h <= b):
            raise ValueError(tr('Nona 局部图层位置与构图不一致。'))
        layers[int(path.stem.rsplit('-', 1)[-1])] = x, y, tifffile.imread(path)


def _covered(selected, layers, indices, x, y):
    if indices[0] < 0:
        return False
    expected = np.zeros(selected.shape, dtype=bool)
    for index in indices:
        left, top, rgba = layers[index]
        if not rgba.size:
            return False
        h, w = rgba.shape[:2]
        area = np.s_[top-y:top-y+h, left-x:left-x+w]
        expected[area] |= (selected[area] == index) & (rgba[..., 3] == 65535)
    return expected.all()

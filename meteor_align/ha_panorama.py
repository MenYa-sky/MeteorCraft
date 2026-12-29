"""Hα registration against an adopted panorama, in native output pixel coordinates."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
from scipy.spatial import cKDTree

from . import desktop_stitch, ha_image, ha_local_warp, ha_neighborhood as neighborhoods
from . import ha_registration as registration, stitch_meteor, target_sky
from .ha_reference import _check_inputs, _native_size
from .preview_seams import PreviewSeams


class Panorama:
    def __init__(self, record, cancelled, directory=None):
        self.record = record
        self.cancelled = cancelled
        self.directory = directory or ha_image.scratch_directory.get()
        self.path = Path(record["image"])
        self.chart, pto, deps = stitch_meteor.geometry(record)
        self.composition = pto.read_bytes()
        self.paths = [Path(stamp[0]) for stamp in deps[1:]]
        self.preview = tuple(record["size"])
        self.native = _native_size(record, self.composition, self.directory, self.chart, cancelled)
        self.native_grid = target_sky.coordinates(self.composition, self.native)
        archive = record.get("preview_ownership")
        self.deps = [record["image_signature"], *deps, *([archive] if archive else [])]
        self.check()
        self.seams = PreviewSeams.restore(self.paths, self.composition, self.path.read_bytes(),
                                          Path(archive[0]).read_bytes() if archive else None)
        self._renderer = None

    def check(self):
        stitch_meteor.check(self.cancelled)
        _check_inputs(self.deps)

    def renderer(self, size):
        if self.seams is None:
            raise ValueError("原尺寸精校需要与当前构图匹配的接缝，请重新生成并采用拼接预览。")
        renderer = self.seams.renderer(self.composition, size, self.paths)
        renderer.composite_window = lambda rgba, *_: rgba.copy()
        return renderer

    def patch(self, box):
        if self._renderer is None:
            self._renderer = self.renderer(self.native)
        self.check()
        with TemporaryDirectory(dir=self.directory) as folder:
            return self._renderer.render(Path(folder), tuple(box), self.cancelled)

    def display_patch(self, box):
        from .display_color import display_pixels
        _, profile = desktop_stitch._input_details(self.paths)
        return display_pixels(self.patch(box), False, profile)

    def map_grid(self, size):
        pitch, offset = target_sky.coordinates(self.composition, size)
        return pitch / self.native_grid[0], (offset - self.native_grid[1]) / self.native_grid[0]


def coarse(ref, layer, pairs=None):
    ref.check()
    size = ha_image.ha_size(layer["path"])
    if pairs:
        source, native = registration._manual_pairs(pairs, size, ref.native)
        chart = native * ref.native_grid[0] + ref.native_grid[1]
        held = registration._holdout(source)
        sphere, metrics = stitch_meteor.fit_camera_candidate(
            source, chart, size, ref.chart, holdout=held, estimate_focal=True)
        # The camera is only a seed for remeasurement on original pixels.
        if not np.isfinite(metrics["holdout_p95_px"]) or metrics["holdout_p95_px"] > 2:
            guess = registration._polynomial_prediction(source[~held], native[~held], 4)
            if guess is None:
                raise ValueError("初配不可靠，请在覆盖边缘补选同名星。")
            mesh, metrics = ha_local_warp.fit_local_warp(
                guess, size, ref.native, source[~held], native[~held], source[held], native[held], 3., ref.cancelled)
            return mesh, metrics, source
        seeds = source
    else:
        seeds = registration._measured_catalog(layer["path"], size, "ha", ref.cancelled)
        try:
            field = stitch_meteor.prepare(ref.record, ref.cancelled, lambda msg: None)
            sphere, metrics = stitch_meteor.solve(layer["path"], field, ref.cancelled,
                                                  measurements=(seeds, np.asarray(size)))
        except (ValueError, FileNotFoundError):
            # Narrow fields may lack enough catalogue identities. Measure common
            # stars on the adopted preview to seed the same native validation.
            ref.check()
            target = registration.prepare_target(ref.path, cancelled=ref.cancelled)
            _, _, train, measured, held, reference, _ = registration._match_stars(
                seeds, size, target, ref.cancelled, layer["path"])
            source = np.vstack((train, held))
            pitch, offset = target_sky.coordinates(ref.composition, ref.preview)
            chart_points = np.vstack((measured, reference))*pitch + offset
            holdout = np.arange(len(source)) >= len(train)
            sphere, metrics = stitch_meteor.fit_camera_candidate(
                source, chart_points, size, ref.chart, holdout=holdout, estimate_focal=True)
    pitch, offset = ref.native_grid
    model = dict(kind="sphere", camera=sphere["camera"], chart=sphere["chart"],
                 correction=sphere.get("correction"), pitch=pitch, offset=list(offset))
    return model, metrics, seeds

def predict(model, points):
    camera = {key: value for key, value in model.items() if value is not None}
    return (stitch_meteor.forward(points, camera) - model["offset"]) / model["pitch"]


def manual_fine(ref, layer, model, pairs):
    size = ha_image.ha_size(layer["path"])
    source, native = registration._manual_pairs(pairs, size, ref.native)
    held = registration._holdout(source)
    return ha_local_warp.fit_local_warp(
        lambda xy: predict(model, xy), size, ref.native,
        source[~held], native[~held], source[held], native[held], 3., ref.cancelled)


def refine(ref, layer, model, seeds):
    from .performance import workers

    ref.check()
    grid = np.mgrid[-95:96, -95:96].astype("f")[::-1]
    w, h = ha_image.ha_size(layer["path"])

    def forward(xy):
        return predict(model, xy)

    spacing = max(90, math.ceil(math.sqrt(w*h/2000)))
    radius = min(70,(spacing-28)//2)
    tree = cKDTree(seeds)
    worker_count = workers(bytes_per_job=64*1024**2, limit=4)
    training, validation = ([], []), ([], [])
    measured = set()
    # Spatially separate edge and centre fields. All candidate locations and
    # train/hold assignments depend only on the source, before seeing residuals.
    nw,nh = ref.native
    with ha_image._open(layer["path"], "ha") as (src,_):
        cells = []
        for row,y in enumerate(range(165,h-165,spacing)):
            stitch_meteor.check(ref.cancelled)
            for col,x in enumerate(range(165,w-165,spacing)):
                tile = neighborhoods._patch(src,x-radius,y-radius,2*radius+1,2*radius+1)
                if tile is None:
                    continue
                light = neighborhoods._contrast(tile)
                iy,ix = np.unravel_index(light.argmax(),light.shape)
                pos = neighborhoods._centroid(src, (x-radius+ix,y-radius+iy),3)
                if pos is not None and tree.query(pos)[0] >= 20:
                    cells.append((pos, (row+2*col)%4 == 0))
        if len(cells) < 16:
            raise ValueError("独立星点不足，请补选分散的同名星。")
        pts = np.array([c for c,_ in cells])
        projected = np.stack([forward(pts+delta) for delta in ((0,0),(1,0),(0,1))],axis=1)
        # Cover the populated target cells, including the irregular footprint edges.
        # Overlap supplies the interpolation/correlation halo on both sides of each tile.
        valid=np.isfinite(projected[:,0]).all(axis=1) & (projected[:,0]>=0).all(axis=1)
        valid &= (projected[:,0]<[nw,nh]).all(axis=1)
        centres=(np.unique((projected[valid,0]//960).astype(int),axis=0)+.5)*960
        for centre in centres:
            cx,cy=np.rint(centre).astype(int)
            left,top=max(0,cx-595),max(0,cy-595)
            right,bottom=min(nw,cx+595),min(nh,cy+595)
            if min(right-left, bottom-top) < 180:
                continue
            ids=[i for i,(x,y) in enumerate(projected[:,0]) if i not in measured and
                 left+72<x<right-72 and top+72<y<bottom-72]
            if not ids:
                continue
            tile=ref.patch((left,top,right,bottom))
            def verify(i):
                stitch_meteor.check(ref.cancelled)
                return neighborhoods._verify(src,tile,cells[i][0],projected[i]-[left,top],grid)
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                for index, matched in zip(ids, pool.map(verify, ids)):
                    if matched is None:
                        continue
                    measured.add(index)
                    point, held = cells[index]
                    source_points, target_points = validation if held else training
                    source_points.append(point)
                    target_points.append(matched + [left, top])
    return ha_local_warp.fit_local_warp(
        forward, (w, h), ref.native, *training, *validation, 3., ref.cancelled,
        spherical_retry=ref.chart.get("kind") == 4 and not layer.get("pairs"))


def render_base(ref, size, work, dest, progress):
    """Use the adopted seam at the delivery scale; never run a second automatic seam search."""
    import shutil
    import tifffile
    from .panorama_encoding import encode_panorama, needs_bigtiff
    from .export_progress import stage

    w,h=size
    if shutil.disk_usage(work).free < (w*h*42 + 256_000_000):
        raise ValueError("正式输出工作盘空间不足")
    _,profile=desktop_stitch._input_details(ref.paths)
    renderer = ref.renderer(size)
    raw=work/"ha-base-raw.tif"
    mapped=tifffile.memmap(raw,shape=(h,w,4),dtype=np.uint16,photometric="rgb",metadata=None,
                 extrasamples="unassalpha",iccprofile=profile,resolution=(300,300),bigtiff=needs_bigtiff(size,16))
    try:
        for y in range(0,h,1024):
            stage(progress, y*95//h, f"渲染采用接缝的底图 · {y*100//h}%")
            for x in range(0,w,1024):
                box=(x,y,min(x+1024,w),min(y+1024,h))
                with TemporaryDirectory(dir=work) as tmp:
                    mapped[y:box[3],x:box[2]]=renderer.render(Path(tmp),box,ref.cancelled)
        mapped.flush()
    finally:
        mapped._mmap.close()
    encode_panorama(raw,dest,dict(format="tiff",bits=16,color="source"),cancelled=ref.cancelled)
    ref.check()


class DetailSource:
    def __init__(self, ref, recipe):
        from .ha_recipe import dependencies
        self.ref = ref
        self.context = ref.composition, ref.native, tuple(ref.paths)
        self.recipe = recipe
        self.stamps = dependencies(recipe)

    def current(self):
        try:
            _check_inputs(self.stamps)
            return True
        except (OSError, ValueError):
            return False

    def renderer(self, composition, size, paths):
        return _DetailRenderer(self.ref, self.recipe, size)


class _DetailRenderer:
    """Read the same three-pixel RGB neighbourhood used for native star protection in the writer."""

    def __init__(self, ref, recipe, size):
        self.raw = ref.renderer(size)
        self._crop_box = self.raw._crop_box
        self.signatures = self.raw.signatures
        self.recipe = recipe
        self.size = size
        self.grid = target_sky.coordinates(ref.composition, size)
        _, self.profile = desktop_stitch._input_details(ref.paths)

    def render(self, folder, box, cancelled, budget=None, *, observe=None, include_margin=False):
        from .display_color import display_pixels
        from .ha_recipe import sampling
        from .partitioned_panorama import CORE

        left, top, right, bottom = box
        width, height = self.size
        result = np.empty((bottom-top, right-left, 4), np.uint8)
        halo = 3
        step = CORE - 2*halo
        with sampling(self.recipe, cancelled) as sampler:
            for y in range(top, bottom, step):
                for x in range(left, right, step):
                    r, b = min(right, x+step), min(bottom, y+step)
                    region = max(0, x-halo), max(0, y-halo), min(width, r+halo), min(height, b+halo)
                    with TemporaryDirectory(dir=folder) as temp:
                        raw = self.raw.render(Path(temp), region, cancelled, budget, observe=observe)
                    output = sampler.paint(raw, region[:2], (x, y, r, b), self.grid)
                    result[y-top:b-top, x-left:r-left] = display_pixels(output, False, self.profile)
        return (box, result) if include_margin else result

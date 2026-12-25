"""Composite reviewed meteor signal on a same-seam, original-photo viewport."""
from .i18n import tr
from pathlib import Path
from collections import OrderedDict
from threading import Lock

import numpy as np
import tifffile

from . import target_sky
from .external_tiff import coordinates, viewport_rgba
from .formal_meteor_export import reviewed_plan, scaled_sources
from .preview_seams import PreviewSeams
from .project import signature
from .stitch_meteor import check, detail_record
from .stitch_meteor_layer import _resample, blend_signal, display_meteor_pixels, meteor_profile, projected_regions, straight_layer
from .viewport_renderer import ViewportRenderer


class MeteorBaseTiles:
    """Session-local 16-bit panorama pixels before meteor composition."""
    def __init__(self):
        self.lock = Lock()
        self.tiles = OrderedDict()
        self.limit = 48 * 1024**2

    def get(self, context, bounds):
        key = (context, bounds)
        with self.lock:
            value = self.tiles.get(key)
            if value is not None:
                self.tiles.move_to_end(key)
            return value

    def put(self, context, bounds, pixels):
        if pixels.nbytes > self.limit:
            return
        key = (context, bounds)
        with self.lock:
            self.tiles.pop(key, None)
            while self.tiles and sum(t.nbytes for t in self.tiles.values()) + pixels.nbytes > self.limit:
                self.tiles.popitem(last=False)
            self.tiles[key] = pixels.copy(order="C")


class _ExternalViewport:
    """The adopted TIFF already contains the stitched background at native resolution."""
    _crop_box = staticmethod(ViewportRenderer._crop_box)

    def __init__(self, plan, size, profile):
        self.plan = plan
        self.size = size
        self.profile = profile
        self.signatures = (plan.signatures[0],)

    def render(self, folder, box, cancelled, budget=None, *, observe=None, include_margin=False):
        check(cancelled)
        key = (self.base_signature, self.size)
        base = self.base_tiles.get(key, box) if self.base_tiles is not None else None
        missing = base is None
        if missing:
            base = viewport_rgba(self.plan.external_image, self.plan.native_size, self.size, box, cancelled)
        display = self.composite_window(base, box, self.profile, cancelled)
        if missing and self.base_tiles is not None:
            self.base_tiles.put(key, box, base)
        return box, display


class MeteorViewportSource:
    def __init__(self, project, native_size=None, preview_seams=None, base_tiles=None, base_only=False,
                 layer_only=False):
        self.layer_only = layer_only
        metadata = project["meteorcraft_ui"]
        self.record = detail_record(metadata["selected_reference"], metadata.get("stitch_preview"))
        self.seams = preview_seams
        self.base_tiles = base_tiles
        if self.record.get("flavor") == "external":
            # Unpacking a native-size sky mask can be expensive. Keep it off the UI thread.
            self._plan = None
            self._project = project
            self._base_only = base_only
            self._plan_lock = Lock()
            self.context = None, tuple(self.record["size"]), (Path(self.record["image"]),)
        else:
            self._plan = reviewed_plan(project, preview=True, base_only=base_only)
            # Historical records may lack a native size. The canvas can zoom to 8x.
            maximum = native_size or self.record.get("native_size") or tuple(8*n for n in self.plan.chart["size"])
            self.context = self.plan.composition, tuple(maximum), tuple(self.plan.paths)

    @property
    def plan(self):
        if self._plan is None:
            with self._plan_lock:
                if self._plan is None:
                    self._plan = reviewed_plan(self._project, preview=True, base_only=self._base_only)
        return self._plan

    def current(self):
        try:
            return self._plan is not None and all(signature(s[0]) == s for s in self._plan.signatures)
        except OSError:
            return False

    def _panorama_renderer(self, composition, size, paths):
        seams = self.seams
        if seams is None:
            archive = self.record.get("preview_ownership")
            data = None
            if archive:
                try:
                    if signature(archive[0]) == archive:
                        data = Path(archive[0]).read_bytes()
                except OSError:
                    pass  # The verified project-specific cache may still contain these seams.
            seams = PreviewSeams.restore(paths, composition, Path(self.record["image"]).read_bytes(), data)
            if archive and seams is None:
                raise ValueError(tr("已采用底图的接缝不可用，显示普通合成预览。"))
        from .viewport_renderer import for_presentation
        if seams is not None:
            return seams.renderer(composition,size,paths)
        return for_presentation(composition,size,paths,
            lambda raw,dims,inputs: ViewportRenderer(raw,dims,inputs,cached_seams_only=True))

    def renderer(self, composition, size, paths):
        plan = self.plan
        if composition != self.context[0] or tuple(paths) != self.context[2] or not self.current():
            raise ValueError(tr("整组合成的底图或原片已变化。"))
        external = plan.external_image is not None
        with tifffile.TiffFile(paths[0]) as tif:
            profile, transfer = meteor_profile(tif.pages[0], external)
        if external:
            renderer = _ExternalViewport(plan, size, profile)
            sky_transform = coordinates(plan.native_size, size) if size != plan.native_size else None
        else:
            renderer = self._panorama_renderer(composition, size, paths)
            sky_transform = target_sky.coordinates(composition, size)
        regions = []
        for path, model, polygons in scaled_sources(self.plan, size):
            entries = [(polygon, low, high) for polygon in polygons
                       for low, high in projected_regions(polygon, model, size)[0]]
            regions.append((path, model, entries))

        def compose(base, bounds, profile, cancelled):
            x, y, right, bottom = bounds
            composite = base.copy()
            layer = np.zeros_like(base)
            for path, model, entries in regions:
                intersecting = [(polygon, (low, high)) for polygon, low, high in entries
                                if low[0] < right and high[0] > x and low[1] < bottom and high[1] > y]
                if not intersecting:
                    continue
                check(cancelled)
                with tifffile.TiffFile(path) as tif:
                    page = tif.pages[0]
                    source_icc, _ = meteor_profile(page, external)
                    for polygon, box in intersecting:
                        for (ys, xs), alpha, flux in _resample(
                                polygon, path, model, source_icc, profile, transfer, size, cancelled,
                                clip=bounds, box=box):
                            area = np.s_[ys.start-y:ys.stop-y, xs.start-x:xs.stop-x]
                            alpha, flux = target_sky.clip_signal(self.plan.sky, sky_transform, (ys, xs), alpha, flux)
                            blend_signal(base[area], composite[area], layer[area], alpha, flux, transfer)
            if not self.current():
                raise ValueError(tr("流星原片或底图已变化。"))
            if self.layer_only or plan.ha_effect:
                straight_layer(base, composite, layer)
            if self.layer_only:
                return display_meteor_pixels(layer, profile, transfer)
            if plan.ha_effect:
                from .ha_adoption import enhanced, overlay
                composite = overlay(enhanced(base, plan.ha_effect, bounds, sky_transform), layer)
            return display_meteor_pixels(composite, profile, transfer)

        renderer.composite_window = compose
        renderer.base_tiles = self.base_tiles
        renderer.base_signature = tuple(self.record["image_signature"])
        return renderer

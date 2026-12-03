"""A frozen Hα recipe, sampled on the adopted panorama's pixel grids."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy

import numpy as np
from . import ha_emission, ha_image, ha_registration as registration, ha_sky, target_sky
from .project import signature
from .stitch_meteor import check


def make_recipe(ref, layers, settings):
    ref.check()
    frozen = []
    for row in layers:
        stamp = [row["path"], *row["signature"]]
        if signature(stamp[0]) != stamp:
            raise ValueError("Hα 原片发生变化，请重新配准。")
        frozen.append(dict(source=stamp, model=deepcopy(row["model"]),
                           separation=min(100, max(0, int(row.get("separation", 50)))),
                           background_samples=deepcopy(row.get("background_samples", []))))
    native_pitch, native_offset = ref.native_grid
    preview_grid = target_sky.coordinates(ref.composition, ref.preview)
    mask = ref.record.get("_sky_mask") if settings.get("project_mask") else None
    if settings.get("project_mask") and not mask:
        raise ValueError("当前构图没有可用的工程天空遮罩。")
    custom = settings.get("mask_path")
    return dict(kind="panorama_recipe_v1", layers=frozen, settings=deepcopy(settings),
                size=list(ref.native), grid=[native_pitch, native_offset.tolist()],
                preview_grid=[preview_grid[0], preview_grid[1].tolist()],
                panorama={key: ref.record[key] for key in ("flavor","image","image_signature","size",
                          "stitch_geometry","native_size","preview_ownership") if key in ref.record},
                sky_mask=deepcopy(mask), mask_signature=signature(custom) if custom else None)


def dependencies(effect):
    record = effect["panorama"]
    geometry = record["stitch_geometry"]
    stamps = [record["image_signature"], geometry["pto"], *geometry["sources"]]
    if record.get("preview_ownership"):
        stamps.append(record["preview_ownership"])
    stamps.extend(row["source"] for row in effect["layers"])
    if effect["mask_signature"]:
        stamps.append(effect["mask_signature"])
    return stamps


class Sampler:
    def __init__(self, recipe, stack, cancelled):
        self.recipe = recipe
        self.cancelled = cancelled
        self.native = tuple(recipe["size"])
        record = recipe["panorama"]
        self.preview = tuple(record["size"])
        self.settings = settings = recipe["settings"]
        self.layers = []
        for row in recipe["layers"]:
            check(cancelled)
            raw, _ = stack.enter_context(ha_image._open(row["source"][0], "ha"))
            layer = ha_image._EmissionLayer(raw, row["model"])
            layer.sky = ha_sky.sky_map(raw, role="ha", cancelled=cancelled)
            if settings["suppress_background"]:
                samples = ha_image._background_points(layer, row["background_samples"], self.native, registration.inverse_map)
                layer.emission = ha_emission.prepare_emission(raw, layer.sky, samples, cancelled)
            self.layers.append(layer)
        preview, self.page = stack.enter_context(ha_image._open(record["image"], "base"))
        self.preview_pixels = preview
        self.protect = settings["protection"]/100
        self.halos = (ha_emission.prepare_star_protection(preview, cancelled)
                      if self.protect and settings["suppress_background"] else None)
        self.matte = None
        if recipe["sky_mask"]:
            self.matte = target_sky.load_mask({"meteorcraft_ui": dict(selected_reference=record,
                                               target_sky_mask=recipe["sky_mask"])}, formal=True)
        self.custom_mask = None
        if recipe["mask_signature"] and self.matte is None:
            self.custom_mask, _ = stack.enter_context(ha_image._open(recipe["mask_signature"][0], "mask"))
            if self.custom_mask.shape[:2] != self.native[::-1]:
                raise ValueError("自定义遮罩须与原尺寸画布一致。")
        self.auto_sky = (ha_sky.sky_map(preview, role="base", cancelled=cancelled)
                         if self.matte is None and self.custom_mask is None else None)
        if settings["suppress_background"] and len(self.layers)>1:
            x, y = np.meshgrid(*ha_image._grid(*self.preview, 512))
            scale, offset = self.map_grid(recipe["preview_grid"])
            nx, ny = x*scale + offset[0], y*scale + offset[1]
            keep = self.weight(nx,ny,x,y,preview[y,x]) > .8
            ha_image._balance_layers(self.layers,nx[keep],ny[keep],registration.inverse_map,cancelled)
        for layer, row in zip(self.layers, recipe["layers"]):
            layer.set_separation(row.get("separation", 50))

    def map_grid(self, transform):
        pitch, offset = transform or self.recipe["preview_grid"]
        npitch, origin = self.recipe["grid"]
        return pitch / npitch, (np.array(offset) - origin) / npitch

    def weight(self, native_x, native_y, preview_x, preview_y, rgba):
        alpha = ha_image._alpha(rgba)
        weight = np.ones(native_x.shape, np.float32) if alpha is None else (alpha > 0).astype(np.float32)
        if self.matte is not None:
            weight *= ha_sky.sample_map(self.matte, preview_x, preview_y, self.preview) / 255
        elif self.custom_mask is not None:
            mask = self.custom_mask
            maximum = np.iinfo(mask.dtype).max
            weight *= ha_sky.sample_map(ha_image._channel(mask), native_x, native_y, self.native) / maximum
            mask_alpha = ha_image._alpha(mask)
            if mask_alpha is not None:
                weight *= ha_sky.sample_map(mask_alpha, native_x, native_y, self.native) / maximum
        elif self.auto_sky is not None:
            weight *= ha_sky.sample_map(self.auto_sky, preview_x, preview_y, self.preview)
        if self.settings.get("region"):
            left, top, right, bottom = self.settings["region"]
            weight *= (native_x >= left) & (native_x < right) & (native_y >= top) & (native_y < bottom)
        return weight

    def paint(self, base, origin, box, transform, emission=None):
        """Apply a native-coordinate recipe to the requested rectangle of an RGB tile."""
        left, top, right, bottom = box
        step, offset = self.map_grid(transform)
        preview_step, preview_offset = self.map_grid(self.recipe["preview_grid"])
        ox, oy = origin
        result = base[top-oy:bottom-oy, left-ox:right-ox].copy()
        maximum = float(np.iinfo(base.dtype).max)
        rows = max(1, min(64, 192000 // max(1, right-left)))
        mean = self.settings["overlap"] == "mean"
        for start in range(top, bottom, rows):
            check(self.cancelled)
            stop = min(bottom, start+rows)
            y, x = np.mgrid[start:stop, left:right]
            nx, ny = x*step + offset[0], y*step + offset[1]
            px, py = (nx-preview_offset[0])/preview_step, (ny-preview_offset[1])/preview_step
            band = slice(start-top, stop-top)
            block = result[band]
            merged = np.zeros(x.shape, np.float32)
            if mean:
                total_alpha = np.zeros_like(merged)
                largest_alpha = np.zeros_like(merged)
            for layer in self.layers:
                signal, alpha = layer.measure(nx, ny, registration.inverse_map, self.protect)
                if mean:
                    merged += signal
                    total_alpha += alpha
                    np.maximum(largest_alpha, alpha, out=largest_alpha)
                else:
                    np.maximum(merged, signal, out=merged)
            if mean:
                merged *= largest_alpha / np.where(total_alpha > 0, total_alpha, 1)
            gain = merged * (self.settings["strength"]/100) * self.weight(nx, ny, px, py, block)
            active = gain > 0
            if not np.any(active):
                continue
            rgb = block[..., :3][active].astype(np.float32) / maximum
            amount = gain[active]
            if self.protect:
                core = ha_image._star_weight(base, x[active]-ox, y[active]-oy, rgb, maximum)
                if self.halos is not None:
                    core = np.maximum(core, ha_sky.sample_map(self.halos, px[active], py[active], self.preview))
                amount *= 1-self.protect*core
            delta = (1-rgb[:, 0]) * np.clip(amount, 0, 1)
            if emission is not None:
                emission[band, :, 0][active] = ha_image._quantize(np.arcsinh(32*delta)/np.arcsinh(32.), np.uint8)
            block[..., 0][active] = ha_image._quantize(rgb[:, 0] + delta, block.dtype)
        return result

    def views(self):
        width, height = self.preview
        emission = np.zeros((height, width, 3), np.uint8)
        pixels = self.paint(self.preview_pixels,(0,0),(0,0,width,height),self.recipe["preview_grid"],emission)
        alpha = ha_image._alpha(pixels)
        def display(raw):
            rgb = ha_image._display(raw[..., :3], self.page)
            if alpha is None:
                return rgb
            return np.dstack((rgb, ha_image._quantize(alpha / np.iinfo(alpha.dtype).max, np.uint8)))
        return dict(base=display(self.preview_pixels), composite=display(pixels), emission=emission)


@contextmanager
def sampling(recipe, cancelled):
    from .ha_reference import _check_inputs
    stamps = dependencies(recipe)
    _check_inputs(stamps)
    with ExitStack() as stack:
        yield Sampler(recipe, stack, cancelled)
        check(cancelled)
        _check_inputs(stamps)

def write_rgb(base_path, destination, effect, size, transform, work, bits, cancelled):
    from contextlib import nullcontext
    from .display_color import tiff_color_options
    from .ha_adoption import enhanced, is_recipe
    from .panorama_encoding import encode_panorama
    if ha_image.base_size(base_path) != size:
        raise ValueError("Hα 与交付画布不一致。")
    width, height = size
    intermediate = destination if bits is None else work / "ha-composite.tif"
    context = sampling(effect, cancelled) if is_recipe(effect) else nullcontext()
    with context as sampler, ha_image._open(base_path, "base") as (base, page):
        extras = ("unassalpha",) if page.extrasamples else ()
        with ha_image._output(intermediate, base.shape, base.dtype, "rgb", extras, tiff_color_options(page)) as output:
            for top in range(0,height,128):
                bottom = min(height,top+128)
                check(cancelled)
                bounds = (0, top, width, bottom)
                if sampler is None:
                    output[top:bottom] = enhanced(base[top:bottom], effect, bounds, transform)
                else:
                    output[top:bottom] = sampler.paint(base, (0, 0), bounds, transform)
    if bits is not None:
        encode_panorama(intermediate, destination, dict(format="tiff", bits=bits, color="source"), cancelled=cancelled)
    return destination

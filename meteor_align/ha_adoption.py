"""An adopted Hα screen-gain plane lives on the native panorama pixel grid."""
from .i18n import tr
import numpy as np
import tifffile

from .project import signature


def reference_binding(record):
    # File signatures are deliberately structured: project packaging relocates them.
    return {key: record[key] for key in ("flavor", "image_signature", "size", "stitch_geometry")
            if key in record}


def active_effect(project):
    metadata = project.get("meteorcraft_ui", {})
    effect = metadata.get("ha_adoption")
    record = metadata.get("selected_reference") or {}
    if not effect or effect.get("reference") != reference_binding(record) or record.get("image") != project.get("reference"):
        return None
    if is_recipe(effect):
        if reference_binding(effect["panorama"]) != effect["reference"]:
            raise ValueError(tr("已保存的 Hα 配方与采用的底图不匹配。"))
        owner = record.get("preview_ownership")
        if owner and owner != effect["panorama"].get("preview_ownership"):
            raise ValueError(tr("已采用的 Hα 接缝发生变化，请重新配准并采用。"))
        if effect.get("sky_mask") and effect["sky_mask"].get("digest") != (metadata.get("target_sky_mask") or {}).get("digest"):
            raise ValueError(tr("工程天空遮罩已变化，请重新采用 Hα。"))
    if any(signature(stamp[0]) != stamp for stamp in effect_inputs(effect)):
        raise ValueError(tr("已采用的 Hα 星云层发生变化，请重新采用或恢复原始底图。"))
    return effect


def is_recipe(effect):
    return isinstance(effect, dict) and effect.get("kind") == "panorama_recipe_v1"


def effect_inputs(effect):
    if is_recipe(effect):
        from .ha_recipe import dependencies
        return dependencies(effect)
    return [effect["plane"]]


def enhanced(base, effect, bounds, transform=None):
    """Sample only this output rectangle; both transforms map pixel centres to the reference."""
    if not effect:
        return base
    if is_recipe(effect):
        from .ha_recipe import sampling
        with sampling(effect, lambda: False) as sampler:
            return sampler.paint(base, bounds[:2], bounds, transform)
    plane = tifffile.memmap(effect["plane"][0], mode="r")
    try:
        if plane.dtype != np.uint16 or plane.shape != tuple(reversed(effect["size"])):
            raise ValueError(tr("已采用的 Hα 星云层尺寸或位深无效。"))
        pitch, offset = transform if transform is not None else (1., (0., 0.))
        native_pitch, native_offset = effect["grid"]
        left, top, right, bottom = bounds
        def axis(start, stop, dimension):
            coords = ((np.arange(start, stop) * pitch + offset[dimension] - native_offset[dimension])
                      / native_pitch).clip(0, plane.shape[1-dimension]-1)
            first = coords.astype(np.intp)
            return first, np.minimum(first + 1, plane.shape[1-dimension]-1), coords - first
        x, xx, fx = axis(left, right, 0)
        y, yy, fy = axis(top, bottom, 1)
        result = base.copy()
        for start in range(0, len(y), 128):
            rows = slice(start, start+128)
            def sample(indices):
                return plane[indices[rows,None], x] * (1-fx) + plane[indices[rows,None], xx] * fx
            gain = (sample(y) * (1-fy[rows,None]) + sample(yy) * fy[rows,None]) / 65535
            red = result[rows, :len(x), 0]
            red[:] = np.rint(red + (np.iinfo(red.dtype).max - red) * gain)
        return result
    finally:
        plane._mmap.close()


def enhance_reference_preview(pixels, project, cancelled):
    """Apply the adopted plane on the celestial preview's original sampling grid."""
    effect = active_effect(project)
    if not effect:
        return pixels
    height, width = pixels.shape[:2]
    result = np.empty_like(pixels)
    for top in range(0, height, 128):
        if cancelled():
            raise InterruptedError(tr("已取消底图预览。"))
        bottom = min(top + 128, height)
        result[top:bottom] = enhanced(pixels[top:bottom], effect, (0, top, width, bottom))
    return result


def base_preview(record, effect, cancelled):
    from .display_color import display_pixels, is_linear_srgb
    from .image_input import associated_alpha, normalize, validate_page
    with tifffile.TiffFile(record["image"]) as tif:
        page = tif.pages[0]
        if record.get("flavor") == "external":
            from .external_tiff import coordinates, preview_rgba
            from .stitch_meteor_layer import display_meteor_pixels, meteor_profile
            base = preview_rgba(record["image"], page, cancelled)
            size = base.shape[1::-1]
            pixels = enhanced(base, effect, (0, 0, *size), coordinates(record["size"], size))
            return display_meteor_pixels(pixels, *meteor_profile(page, True))
        validate_page(page, True)
        icc = page.tags.get(34675)
        pixels = normalize(page.asarray(), associated=associated_alpha(page))
        pixels = enhanced(pixels, effect, (0, 0, *pixels.shape[1::-1]))
        return display_pixels(pixels, is_linear_srgb(page), icc.value if icc else None)


def overlay(base, layer):
    """Recompose the exact exported straight-alpha layer at its delivery bit depth."""
    maximum = np.iinfo(layer.dtype).max
    result = base.copy()
    alpha = layer[..., 3:4].astype(np.float64) / maximum
    result[..., :3] = np.rint(base[..., :3] + (layer[..., :3].astype(np.float64) - base[..., :3]) * alpha)
    return result

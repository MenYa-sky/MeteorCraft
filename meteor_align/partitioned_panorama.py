"""Large panorama renderer using one Enblend seam solution and bounded native-resolution bands."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import hashlib
import re

import cv2
import numpy as np
import tifffile

from . import analysis_cache
from .hugin_geometry import tool
from .project import signature
from .desktop_stitch import (_Native, _check_cancelled, _export_layout, _layer_progress, _parameters, _position,
                             _remap_coverage, _remap_geometry, _repair_stereo_axis, _validate_alignment, _verify_blend)
from .panorama_encoding import needs_bigtiff

CORE = 1536
HALO = 256


def _remap(parent, name, composition, size, paths, profile, cancelled, compressed, budget, progress=None):
    folder = parent / name
    folder.mkdir()
    native = _Native(folder, cancelled, budget, parent)
    layout = _export_layout(composition, folder / 'layout.pto', size)
    _validate_alignment(layout.pto, paths)
    native.run('remap', 'nona', '-v', '-r', 'ldr', '-p', 'UINT16', '-m', 'TIFF_m',
               *(['--bigtiff'] if needs_bigtiff(size, 16) else ()),
               '-z', 'DEFLATE' if compressed else 'NONE', '-o', 'layer-', layout.pto,
               progress=_layer_progress(progress, rb'saving layer-(\d+)\.tif',
                                        '全尺寸重投影', len(paths), 20, 36))
    layers = sorted(folder.glob('layer-*.tif'))
    if [p.name for p in layers] != [f'layer-{i:04}.tif' for i in range(len(paths))]:
        raise ValueError('大图重投影图层缺失。')
    _repair_stereo_axis(native, layout, layers)
    return native, layout, layers, _remap_geometry(layers, profile)


def _seams(parent, composition, size, paths, profile, cancelled, budget, *, cached_only=False):
    low_size = tuple(max(2, round(n * 3200 / max(size))) for n in size)
    key = ("panorama-seams-v1", hashlib.sha256(composition).hexdigest(), low_size,
           [signature(path) for path in paths], signature(tool('nona')), signature(tool('enblend')))
    low_layout = _export_layout(composition, parent / 'seam-layout.pto', low_size)
    kind, width, height, _ = _parameters(low_layout.pto)
    if kind == 4 and width % 2 and height % 2:
        key += ("axis-sampling-v1",)
    saved = analysis_cache.get('panorama-seams', paths[0], key)
    if (saved is not None and saved.shape == low_size[::-1] and saved.dtype == np.int32
            and saved.min() >= -1 and 0 <= saved.max() < len(paths)):
        _check_cancelled(cancelled)
        return saved, low_layout
    if cached_only:
        raise ValueError('当前构图尚无可复用的全景接缝。')
    native, layout, layers, geometry = _remap(parent, 'seams', composition, low_size, paths, profile,
                                             cancelled, True, budget)
    with _remap_coverage(native, layers, layout, profile) as (origin, *_):
        x0, y0 = origin
    arguments = ['-l', 'auto', '-f', f'{low_size[0]}x{low_size[1]}+{x0}+{y0}',
                 *(['--wrap=horizontal'] if layout.wrap else ()),
                 '-o', 'seam-pass.tif', '--', *(p.name for p in layers)]
    stage, prefix = 'seams', 'mask'
    try:
        native.run(stage, 'enblend', '--verbose=2', '--primary-seam-generator=graph-cut',
                   f'--save-masks={prefix}-%n.tif', *arguments)
    except ValueError:
        log = native.folder / 'seams.log'
        if not log.is_file() or b'mask is entirely black' not in log.read_bytes():
            raise
        # Preserve narrow overlaps that disappear on Enblend's default 1/8 mask grid.
        _check_cancelled(cancelled)
        stage, prefix = 'seams-fine', 'fine-mask'
        native.run(stage, 'enblend', '--verbose=2', '--primary-seam-generator=graph-cut',
                   '--fine-mask', f'--save-masks={prefix}-%n.tif', *arguments)
    masks = {}
    current = None
    loaded_layers = []
    skipped = set()
    for line in (native.folder / f'{stage}.log').read_text(encoding='utf8', errors='replace').splitlines():
        loaded = re.search(r'loading (?:next |first )?image: layer-(\d+)\.tif', line)
        if loaded:
            current = int(loaded[1])
            loaded_layers.append(current)
        if current is not None and ('images are redundant' in line or 'images do not overlap' in line):
            skipped.add(current)
        saved = re.search(rf'saving mask "({prefix}-\d+\.tif)"', line)
        if saved:
            if current is None or current in masks:
                raise ValueError('无法关联 Enblend 接缝与原片。')
            masks[current] = native.folder / saved[1]
    if (loaded_layers != list(range(len(layers)))
            or set(masks.values()) != set(native.folder.glob(f'{prefix}-*.tif'))):
        raise ValueError('全图接缝记录与重投影图层或遮罩文件不一致。')
    owners = np.full(low_size[::-1], -1, np.int32)
    for i, (layer, (x, y, w, h)) in enumerate(zip(layers, geometry)):
        _check_cancelled(cancelled)
        valid = tifffile.imread(layer)[..., 3] > 0
        region = owners[y-y0:y-y0+h, x-x0:x-x0+w]
        overlap = valid & (region >= 0)
        region[valid & (region < 0)] = i
        if i in masks:
            with tifffile.TiffFile(masks[i]) as tiff:
                page = tiff.pages[0]
                mask = page.asarray()
                mx, my = _position(page, 'X'), _position(page, 'Y')
            left, top = max(x, mx), max(y, my)
            right, bottom = min(x+w, mx+mask.shape[1]), min(y+h, my+mask.shape[0])
            if left < right and top < bottom:
                target = np.s_[top-y:bottom-y, left-x:right-x]
                choice = mask[top-my:bottom-my, left-mx:right-mx] > 0
                region[target][choice & valid[target]] = i
        elif overlap.any() and i not in skipped:
            raise ValueError(f'未取得第 {i+1} 张原片的全图重叠接缝。')
    _check_cancelled(cancelled)
    analysis_cache.put('panorama-seams', paths[0], key, owners)
    return owners, layout


@contextmanager
def _mapped(layer, parent):
    # Nona may interleave TIFF directory records with the uncompressed strips.
    data = None
    try:
        try:
            data = tifffile.memmap(layer, mode='r')
        except ValueError:
            with tifffile.TiffFile(layer) as tif:
                data = np.memmap(parent / (layer.stem + '.rgba'), mode='w+', dtype=np.uint16,
                                 shape=tif.pages[0].shape)
                tif.pages[0].asarray(out=data, maxworkers=1)
            layer.unlink()
        yield data
    finally:
        if data is not None:
            data._mmap.close()


def _window(layers, selected, x, y, shifts, cancelled):
    h, w = selected.shape
    alpha = np.zeros((h, w), np.uint16)
    fallback = np.full((h, w), -1, np.int32)
    valid_owner = np.zeros((h, w), bool)
    pieces = []
    for i, (lx, ly, layer) in enumerate(layers):
        for shift in shifts:
            left = max(x, lx+shift)
            top = max(y, ly)
            right = min(x+w, lx+shift+layer.shape[1])
            bottom = min(y+h, ly+layer.shape[0])
            if left >= right or top >= bottom:
                continue
            source = layer[top-ly:bottom-ly, left-lx-shift:right-lx-shift]
            target = np.s_[top-y:bottom-y, left-x:right-x]
            a = source[..., 3]
            valid = a > 0
            if not valid.any():
                continue
            np.maximum(alpha[target], a, out=alpha[target])
            valid_owner[target] |= valid & (selected[target] == i)
            fallback[target][valid] = i
            pieces.append((i, target, source))
    selected[~valid_owner] = fallback[~valid_owner]
    result = np.zeros((h, w, 4), np.uint16)
    if not pieces:
        return result
    blender = cv2.detail_MultiBandBlender(0, 6)
    blender.prepare((0, 0, w, h))
    for i in np.unique(selected):
        if i < 0:
            continue
        _check_cancelled(cancelled)
        valid = np.zeros((h, w), bool)
        colors = np.zeros((h, w, 3), np.int16)
        for index, target, source in pieces:
            if index == i:
                valid[target] = source[..., 3] > 0
                colors[target] = source[..., :3] >> 1
        if not valid.all():
            _, nearest = cv2.distanceTransformWithLabels(
                (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            colors[~valid] = colors[valid][nearest[~valid]-1]
        blender.feed(colors, np.uint8(selected == i)*255, (0, 0))
    rgb, _ = blender.blend(None, None)
    result[..., :3] = rgb.clip(0, 32767).astype(np.uint16)*2
    result[..., 3] = alpha
    result[alpha == 0] = 0
    return result


def render_partitioned(folder, paths, composition, size, profile, progress, cancelled, *,
                       observe=None, budget=None):
    """Return a verified disk-backed RGBA16 TIFF in the caller's private workspace."""
    folder = Path(folder)
    from .export_progress import stage
    stage(progress, 3, '3200 像素全图自动选缝')
    owners, low = _seams(folder, composition, size, paths, profile, cancelled, budget)
    stage(progress, 20, '全尺寸重投影')
    native, layout, layers, geometry = _remap(folder, 'originals', composition, size, paths, profile,
                                             cancelled, False, budget, progress)
    width, height = size
    _, fw, fh, _ = _parameters(layout.pto)
    _, sw, sh, _ = _parameters(low.pto)
    def indices(coords, start, center, small_start, small_center, limit):
        return np.floor((coords + start + .5 - center/2) * sw/fw + small_center/2 - small_start
                        ).astype(np.int64).clip(0, limit-1)
    output = folder / 'partitioned.tif'
    stage(progress, 37, "核对全尺寸原片覆盖")
    with _remap_coverage(native, layers, layout, profile) as (origin, pos, union, _, _), ExitStack() as stack:
        mapped = [(x-origin[0], y-origin[1], stack.enter_context(_mapped(p, folder)))
                  for p, (x, y, _, _) in zip(layers, geometry)]
        rgba = tifffile.memmap(output, shape=(height,width,4), dtype=np.uint16, photometric='rgb',
                               extrasamples='unassalpha', bigtiff=needs_bigtiff(size, 16),
                               metadata=None, iccprofile=profile, resolution=(300,300))
        stack.callback(rgba._mmap.close)
        native.check_space()
        shifts = (-width,0,width) if layout.wrap else (0,)
        for y in range(0,height,CORE):
            for x in range(0,width,CORE):
                _check_cancelled(cancelled)
                right, bottom = min(width,x+CORE), min(height,y+CORE)
                left = x-HALO if layout.wrap else max(0,x-HALO)
                end = right+HALO if layout.wrap else min(width,right+HALO)
                top, base = max(0,y-HALO), min(height,bottom+HALO)
                xs = np.arange(left,end)
                if layout.wrap:
                    xs %= width
                u = indices(xs,layout.crop[0],fw,low.crop[0],sw,owners.shape[1])
                v = indices(np.arange(top,base),layout.crop[2],fh,low.crop[2],sh,owners.shape[0])
                block = _window(mapped, owners[np.ix_(v,u)], left, top, shifts, cancelled)
                rgba[y:bottom,x:right] = block[y-top:bottom-top,x-left:right-left]
                if observe is not None:
                    observe(x,y,right,bottom,left,top,block)
                stage(progress, 38 + 44*(y*width + (bottom-y)*right)/(width*height),
                      f'分区多频段融合 · {right}/{width} 列，{bottom}/{height} 行')
            native.check_space()
        rgba.flush()
        _verify_blend(output, size, profile, union, pos, cancelled)
    return output

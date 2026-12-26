"""Sample narrowband TIFFs on an immutable RGB canvas, in bounded row blocks."""
from .i18n import tr
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from itertools import combinations
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
import tifffile

from .display_color import display_pixels, is_linear_srgb, tiff_color_options
from .ha_preview_cache import PreviewCache
from .image_input import associated_alpha, normalize, unpremultiply, validate_page
from .performance import workers
from .project import signature

scratch_directory = ContextVar("ha_scratch_directory", default=None)
_preview_cache = PreviewCache()


def _check(cancelled):
    if cancelled and cancelled():
        raise InterruptedError(tr('已取消 Hα 处理'))


def _verify_inputs(observed):
    if any(signature(row[0]) != row for row in observed):
        raise ValueError(tr("处理期间输入图像已改变，请重新核对固定底图与 Hα 素材。"))


def _validate(page, role):
    if role == 'base':
        validate_page(page, allow_associated=True)
        return
    if page.dtype not in (np.dtype('uint8'), np.dtype('uint16')):
        raise ValueError(tr('Hα 和遮罩需要 8 位或 16 位整数 TIFF'))
    if int(page.photometric) == 2 and role != 'mask':
        validate_page(page)
        return
    orientation = page.tags.get(274)
    if orientation and int(orientation.value) != 1:
        raise ValueError(tr('请先将 TIFF 保存为正常像素朝向'))
    if (int(page.photometric) not in (0, 1) or
            not (len(page.shape) == 2 or (page.axes == 'YXS' and page.shape[2] == 2
                 and page.extrasamples in ((1,), (2,))))):
        raise ValueError(tr('需要灰度 TIFF，可带直通或预乘 Alpha；彩色 Hα 也支持 RGB TIFF'))


def _size(path, role):
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        _validate(page, role)
        return page.imagewidth, page.imagelength


def base_size(path):
    return _size(path, 'base')


def ha_size(path):
    return _size(path, 'ha')


@contextmanager
def _open(path, role):
    with ExitStack() as stack:
        page = stack.enter_context(tifffile.TiffFile(path)).pages[0]
        _validate(page, role)
        white_is_zero = int(page.photometric) == 0
        premultiplied = associated_alpha(page)
        if page.is_memmappable and not white_is_zero and not premultiplied:
            pixels = tifffile.memmap(path, page=0, mode='r')
            stack.callback(pixels._mmap.close)
        elif page.size * page.dtype.itemsize > 32 * 1024**2:
            backing = stack.enter_context(tempfile.TemporaryFile(dir=scratch_directory.get()))
            pixels = np.memmap(backing, mode='w+', dtype=page.dtype, shape=page.shape)
            stack.callback(pixels._mmap.close)
            # Honor eco mode and the configured memory/worker budget for large TIFFs.
            decode_workers = workers(bytes_per_job=64*1024**2, limit=min(4, len(page.dataoffsets)))
            page.asarray(out=pixels, maxworkers=decode_workers)
        else:
            pixels = page.asarray()
        if premultiplied:
            unpremultiply(pixels)
        if white_is_zero:
            gray = _channel(pixels)
            np.bitwise_not(gray, out=gray)
            if premultiplied:
                gray[_alpha(pixels) == 0] = 0
        yield pixels, page


def _channel(pixels):
    return pixels if pixels.ndim == 2 else pixels[..., 0]


def _alpha(pixels):
    if pixels.ndim == 3 and pixels.shape[2] in (2, 4):
        return pixels[..., -1]
    return None


def read_ha(path):
    """Return original single channel (or RGB red); transparent holes have no signal."""
    with _open(path, 'ha') as (pixels, _):
        result = _channel(pixels).astype(np.uint16)
        if pixels.dtype.itemsize == 1:
            result *= 257
        alpha = _alpha(pixels)
        if alpha is not None:
            result[alpha == 0] = 0
        return result


def _open_layers(stack, layers, canvas):
    opened = []
    for path, model in layers:
        pixels, _ = stack.enter_context(_open(path, 'ha'))
        if model is None and pixels.shape[:2] != canvas:
            raise ValueError(tr('已对齐 Hα 的宽高必须与底图一致'))
        opened.append((pixels, model))
    if not opened:
        raise ValueError(tr('请选择 Hα 素材'))
    return opened


def _sample(pixels, model, x, y, inverse_map):
    """Interpolate premultiplied signal and coverage; keep black sky valid."""
    channel, alpha = _channel(pixels), _alpha(pixels)
    maximum = float(np.iinfo(pixels.dtype).max)
    if model is None:
        value = channel[y, x].astype(np.float32) / maximum
        coverage = np.ones_like(value) if alpha is None else alpha[y, x].astype(np.float32) / maximum
        return value * coverage, coverage, x, y
    if inverse_map is None:
        from .ha_registration import inverse_map
    sx, sy = inverse_map(model, x, y)
    h, w = channel.shape
    sx, sy = np.broadcast_arrays(sx, sy)
    valid = np.isfinite(sx) & np.isfinite(sy) & (sx > -1) & (sx < w) & (sy > -1) & (sy < h)
    sx = np.where(valid, sx, 0)
    sy = np.where(valid, sy, 0)
    ix, iy = np.floor(sx).astype(np.intp), np.floor(sy).astype(np.intp)
    fx, fy = (sx - ix).astype(np.float32), (sy - iy).astype(np.float32)
    signal = np.zeros(sx.shape, np.float32)
    coverage = np.zeros_like(signal)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xx, yy = ix + dx, iy + dy
            weight = wx * wy * (valid & (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h))
            xx, yy = np.clip(xx, 0, w - 1), np.clip(yy, 0, h - 1)
            if alpha is not None:
                weight *= alpha[yy, xx].astype(np.float32) / maximum
            coverage += weight
            signal += weight * (channel[yy, xx].astype(np.float32) / maximum)
    return signal, coverage, sx, sy


def _quantize(values, dtype):
    return np.rint(np.clip(values, 0, 1) * np.iinfo(dtype).max).astype(dtype)


def _display(pixels, page):
    native = pixels.astype(pixels.dtype.newbyteorder('='), copy=False)
    icc = page.tags.get(34675)
    return display_pixels(normalize(native), is_linear_srgb(page), icc.value if icc else None)


def _grid(width, height, limit):
    if limit is not None and limit < 1:
        raise ValueError(tr('预览尺寸须为正数'))
    scale = min(1., limit / max(width, height)) if limit else 1.
    xs = np.rint(np.linspace(0, width - 1, max(1, round(width * scale)))).astype(np.intp)
    ys = np.rint(np.linspace(0, height - 1, max(1, round(height * scale)))).astype(np.intp)
    return xs, ys


def _blocks(xs, ys, cancelled):
    rows = max(1, min(256, 192000 // len(xs)))
    for start in range(0, len(ys), rows):
        _check(cancelled)
        section = slice(start, min(len(ys), start + rows))
        yield section, *np.meshgrid(xs, ys[section])


def _encode_delivery(pixels, path, photometric, extra, color, bits, cancelled):
    """Encode one bounded strip at a time, including grayscale and untagged TIFFs."""
    from .imagecodecs_runtime import require_codec
    from .panorama_encoding import needs_bigtiff
    encode = require_codec("LZW").lzw_encode
    rows = max(1, min(256, 192000 // pixels.shape[1]))
    dtype = np.uint16 if bits == 16 else np.uint8

    def strips():
        for start in range(0, len(pixels), rows):
            _check(cancelled)
            band = pixels[start:start + rows]
            if band.dtype != dtype:
                band = (band.astype(np.uint16) * 257 if bits == 16 else
                        ((band.astype(np.uint32) + 128) // 257).astype(np.uint8))
            yield encode(np.ascontiguousarray(band))

    tifffile.imwrite(path, strips(), shape=pixels.shape, dtype=dtype, rowsperstrip=rows,
                     compression="lzw", photometric=photometric, extrasamples=extra,
                     bigtiff=needs_bigtiff(pixels.shape[1::-1], bits), resolution=(300, 300), **color)
    _check(cancelled)


@contextmanager
def _output(path, shape, dtype, photometric, extra, color, *, delivery_bits=None, cancelled=None):
    """Publish only complete TIFFs; preserve sources and earlier exports."""
    path = Path(path)
    if path.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError(tr('请选择 TIFF 输出路径'))
    if path.exists():
        raise FileExistsError(tr("文件已存在，请另存：{path}", path=path))
    with tempfile.TemporaryDirectory(prefix='.ha-', dir=path.parent) as work:
        tmp = Path(work) / 'image.tif'
        output = tifffile.memmap(tmp, shape=shape, dtype=dtype, photometric=photometric,
                                extrasamples=extra, planarconfig='contig',
                                bigtiff=int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize >= 2**32 - 2**25,
                                **color)
        try:
            yield output
            output.flush()
            if delivery_bits is not None:
                tmp = Path(work) / 'delivery.tif'
                _encode_delivery(output, tmp, photometric, extra, color, delivery_bits, cancelled)
        finally:
            output._mmap.close()
        if os.name == 'nt':
            os.rename(tmp, path)
        else:
            os.link(tmp, path)


def export_aligned(base_path, ha_path, model, output_path, *, inverse_map=None, cancelled=None, monochrome=False,
                   canvas_size=None, delivery_bits=None):
    """Write aligned Hα as straight-alpha red, or as coverage-weighted monochrome."""
    observed = [signature(base_path), signature(ha_path)]
    w, h = canvas_size or base_size(base_path)
    with ExitStack() as stack:
        [(pixels, model)] = _open_layers(stack, [(ha_path, model)], (h, w))
        shape, photo, extras = ((h, w), 'minisblack', ()) if monochrome else ((h, w, 4), 'rgb', ['unassalpha'])
        out = stack.enter_context(_output(output_path, shape, np.uint16, photo, extras, dict(metadata=None),
                                          delivery_bits=delivery_bits, cancelled=cancelled))
        for section, x, y in _blocks(*_grid(w, h, None), cancelled):
            signal, alpha, _, _ = _sample(pixels, model, x, y, inverse_map)
            if monochrome:
                out[section] = _quantize(signal, np.uint16)
                continue
            signal = np.divide(signal, alpha, out=signal, where=alpha > 0)
            out[section, :, 0] = _quantize(signal, np.uint16)
            out[section, :, 1:3] = 0
            out[section, :, 3] = _quantize(alpha, np.uint16)
        _check(cancelled)
        _verify_inputs(observed)
    return Path(output_path)


def export_merged(base_path, layers, output_path, *, overlap="max", cancelled=None,
                  canvas_size=None, delivery_bits=None):
    """Merge monochrome samples on the requested canvas, retaining fractional edge coverage."""
    if overlap not in ("max", "mean"):
        raise ValueError(tr("无法识别 Hα 重叠区合并方式。"))
    observed = [signature(base_path), *(signature(path) for path, _ in layers)]
    w, h = canvas_size or base_size(base_path)
    with ExitStack() as stack:
        sources = _open_layers(stack, layers, (h, w))
        out = stack.enter_context(_output(output_path, (h, w), np.uint16, "minisblack", (), dict(metadata=None),
                                          delivery_bits=delivery_bits, cancelled=cancelled))
        for section, x, y in _blocks(*_grid(w, h, None), cancelled):
            merged = np.zeros(x.shape, np.float32)
            if overlap == "mean":
                weights = np.zeros_like(merged)
                coverage = np.zeros_like(merged)
            for pixels, model in sources:
                _check(cancelled)
                signal, alpha, _, _ = _sample(pixels, model, x, y, None)
                if overlap == "max":
                    np.maximum(merged, signal, out=merged)
                else:
                    merged += signal
                    weights += alpha
                    np.maximum(coverage, alpha, out=coverage)
            if overlap == "mean":
                merged *= np.divide(coverage, weights, out=coverage, where=weights > 0)
            out[section] = _quantize(merged, np.uint16)
        _check(cancelled)
        _verify_inputs(observed)
    return Path(output_path)


def coverage_info(base_path, ha_path, model, *, inverse_map=None, cancelled=None, canvas_size=None):
    """Estimate coverage on a bounded grid; center is a covered sample."""
    w, h = canvas_size or base_size(base_path)
    with ExitStack() as stack:
        [(pixels, model)] = _open_layers(stack, [(ha_path, model)], (h, w))
        xs, ys = _grid(w, h, 768)
        support = np.zeros((len(ys), len(xs)), bool)
        for section, x, y in _blocks(xs, ys, cancelled):
            _, alpha, _, _ = _sample(pixels, model, x, y, inverse_map)
            support[section] = alpha > 0
    iy, ix = np.nonzero(support)
    if not len(ix):
        return dict(ratio=0., center=None, bbox=None, outlines=[])
    xx, yy = xs[ix], ys[iy]
    nearest = np.argmin((xx - xx.mean())**2 + (yy - yy.mean())**2)
    contours, _ = cv2.findContours(support.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    outlines = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:48]:
        points = cv2.approxPolyDP(contour, 0.8, True).reshape(-1, 2)
        if len(points) >= 3:
            outlines.append(np.column_stack((xs[points[:, 0]], ys[points[:, 1]])).tolist())
    return dict(ratio=float(support.mean()), center=(int(xx[nearest]), int(yy[nearest])),
                bbox=(int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1),
                outlines=outlines)


def preview_blink(base_path, ha_path, model, *, center=None, size=768, inverse_map=None, cancelled=None, panorama=None):
    w, h = panorama.native if panorama else base_size(base_path)
    if size < 1:
        raise ValueError(tr('预览尺寸须为正数'))
    cx, cy = center if center is not None else ((w - 1) / 2, (h - 1) / 2)
    width, height = min(w, size), min(h, size)
    x0 = int(np.clip(round(cx - (width - 1) / 2), 0, w - width))
    y0 = int(np.clip(round(cy - (height - 1) / 2), 0, h - height))
    bbox = (x0, y0, x0 + width, y0 + height)
    with ExitStack() as stack:
        base, page = stack.enter_context(_open(base_path, 'base'))
        [(pixels, model)] = _open_layers(stack, [(ha_path, model)], (h, w))
        rgb = (_display(base[y0:y0+height, x0:x0+width, :3], page) if panorama is None
               else panorama.display_patch(bbox))
        gray = np.empty((height, width), np.uint8)
        for section, x, y in _blocks(np.arange(x0, x0+width), np.arange(y0, y0+height), cancelled):
            signal, _, _, _ = _sample(pixels, model, x, y, inverse_map)
            gray[section] = _quantize(signal, np.uint8)
    return rgb, np.repeat(gray[..., None], 3, axis=2), bbox


def _star_weight(base, x, y, rgb, maximum):
    # Local bright cores (including colored or faint stars) and saturated highlights.
    peak = rgb.max(axis=-1)
    neighbors = np.zeros_like(peak)
    h, w = base.shape[:2]
    for dx, dy in ((-3, -3), (-3, 3), (3, -3), (3, 3)):
        neighbors += base[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1), :3].max(axis=-1) / maximum
    background = neighbors * .25
    contrast = np.clip((peak - background) / (.015 + .6 * background), 0., 1.)
    return np.maximum(contrast, np.clip((peak - .7) / .25, 0., 1.))


def _edge_weight(pixels, x, y, broad=False):
    """Fade inside the source footprint, including transparent cutouts."""
    h, w = pixels.shape[:2]
    radius = round(min(h, w) * .035) if broad else min(32, round(min(h, w) * .01))
    if radius < 2:
        return 1.
    distance = np.minimum(np.minimum(x + .5, w - .5 - x), np.minimum(y + .5, h - .5 - y))
    alpha = _alpha(pixels)
    if alpha is not None:
        ix, iy = np.rint(x).astype(np.intp), np.rint(y).astype(np.intp)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            outside = alpha[np.clip(iy + dy*radius, 0, h-1), np.clip(ix + dx*radius, 0, w-1)] == 0
            if not outside.any():
                continue
            xx, yy = ix[outside], iy[outside]
            near = np.zeros_like(xx)
            far = np.full_like(xx, radius)
            for _ in range(radius.bit_length()):
                mid = (near + far) // 2
                inside = alpha[np.clip(yy + dy*mid, 0, h-1), np.clip(xx + dx*mid, 0, w-1)] > 0
                near, far = np.where(inside, mid, near), np.where(inside, far, mid)
            distance[outside] = np.minimum(distance[outside], far - .5)
    t = np.clip(distance / radius, 0, 1).astype(np.float32)
    return t * t * (3 - 2 * t)


def _ha_star_weight(pixels, x, y):
    """Carry compact Hα peaks into nearby wings without selecting smooth emission."""
    h, w = pixels.shape[:2]
    channel, alpha = _channel(pixels), _alpha(pixels)
    x = np.clip(np.rint(x).astype(np.intp), 0, w-1)
    y = np.clip(np.rint(y).astype(np.intp), 0, h-1)
    maximum = np.iinfo(pixels.dtype).max

    def level(dx, dy, *, outer=False):
        xx, yy = np.clip(x + dx, 0, w-1), np.clip(y + dy, 0, h-1)
        value = channel[yy, xx]
        fallback = maximum if outer else 0
        if alpha is not None:
            value = np.where(alpha[yy, xx] > 0, value, fallback)
        if outer:
            value = np.where((xx == x + dx) & (yy == y + dy), value, fallback)
        return value
    peak = level(0, 0)
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        peak = np.maximum(peak, level(dx, dy))
    # A point source must stand above the surrounding emission on every side.
    sky = np.maximum.reduce([level(dx, dy, outer=True) for dx, dy in ((-6, 0), (6, 0), (0, -6), (0, 6))])
    contrast = (peak.astype(np.float32) - sky) / (.07 * maximum + .8 * sky)
    return np.clip(contrast, 0., 1.)


@dataclass
class _EmissionLayer:
    pixels: np.ndarray
    model: object
    sky: object = None
    emission: object = None
    scale: float = 1.

    def set_separation(self, percent):
        if self.emission is not None:
            self.emission = self.emission.with_separation(percent / 100)

    def measure(self, x, y, inverse_map, protection):
        from .ha_sky import sample_map

        signal, alpha, sx, sy = _sample(self.pixels, self.model, x, y, inverse_map)
        valid = alpha > 0
        if not valid.any():
            return signal, alpha
        px, py = sx[valid], sy[valid]
        weight = _edge_weight(self.pixels, px, py, broad=self.emission is not None)
        weight = weight * sample_map(self.sky, px, py, self.pixels.shape[1::-1])
        if self.emission is not None:
            raw = signal[valid] / alpha[valid]
            signal[valid] = self.scale * self.emission.sample(px, py, raw, protection) * alpha[valid]
        elif protection:
            signal[valid] *= 1 - protection * _ha_star_weight(self.pixels, px, py)
        signal[valid] *= weight
        alpha[valid] *= weight
        return signal, alpha


def _background_points(layer, points, canvas, inverse_map):
    from .ha_sky import sample_map

    if not len(points):
        return []
    xy = np.asarray(points, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all()
            or (xy < 0).any() or (xy > np.asarray(canvas)-1).any()):
        raise ValueError(tr("空天样本须位于底图内"))
    x, y = np.rint(xy).astype(np.intp).T
    _, alpha, sx, sy = _sample(layer.pixels, layer.model, x, y, inverse_map)
    if not (alpha > 0).all():
        raise ValueError(tr("空天样本位于当前素材覆盖范围外，请重新选点"))
    if (sample_map(layer.sky, sx, sy, layer.pixels.shape[1::-1]) < .5).any():
        raise ValueError(tr("当前素材有样本落在地景或天空边缘，请清除本片样本并在天空内重新选点"))
    return np.column_stack((sx, sy))


def _canvas_weight(size, mask, sky, region, x, y, alpha):
    from .ha_sky import sample_map

    weight = np.ones(x.shape, np.float32)
    if sky is not None:
        weight *= sample_map(sky, x, y, size)
    if mask is not None:
        maximum = float(np.iinfo(mask.dtype).max)
        weight *= _channel(mask)[y, x] / maximum
        if _alpha(mask) is not None:
            weight *= _alpha(mask)[y, x] / maximum
    if region is not None:
        x0, y0, x1, y1 = region
        weight *= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    if alpha is not None:
        weight *= alpha > 0
    return weight


def _balance_layers(layers, x, y, inverse_map, cancelled):
    """Measure relative gains only where two fields show correlated emission."""
    fields = []
    for layer in layers:
        _check(cancelled)
        signal, weight = layer.measure(x, y, inverse_map, 1.)
        fields.append(np.divide(signal, weight, out=np.zeros_like(signal), where=weight > .85))
    equations, ratios = [], []
    for i, j in combinations(range(len(fields)), 2):
        _check(cancelled)
        a, b = fields[i], fields[j]
        common = (a > 0) & (b > 0)
        if common.sum() < 48:
            continue
        a, b = a[common], b[common]
        lo, hi = np.percentile(a, [20, 95])
        middle = (a >= lo) & (a <= hi)
        if hi <= max(1e-5, 1.3*lo) or np.ptp(a[middle]) < 1e-5 or np.ptp(b[middle]) < 1e-5:
            continue
        if np.corrcoef(a[middle], b[middle])[0, 1] < .65:
            continue
        log_ratio = np.log(b[middle] / a[middle])
        if np.subtract(*np.percentile(log_ratio, [75, 25])) > np.log(1.6):
            continue
        row = np.zeros(len(layers))
        row[i], row[j] = 1., -1.
        equations.append(row)
        ratios.append(np.median(log_ratio))
    if equations:
        # The minimum-norm solution preserves the geometric mean in each connected group.
        log_scale = np.linalg.lstsq(equations, ratios, rcond=None)[0]
        for layer, scale in zip(layers, np.exp(np.clip(log_scale, -np.log(2.), np.log(2.)))):
            layer.scale = scale


@dataclass
class _PreviewBase:
    pixels: np.ndarray
    cores: np.ndarray
    balance_alpha: object


def _sample_base(base, xs, ys, cancelled):
    """Own the preview samples so the full TIFF and its decode file can close."""
    shape = len(ys), len(xs)
    pixels = np.empty((*shape, base.shape[2]), base.dtype)
    cores = np.empty(shape, np.float32)
    maximum = float(np.iinfo(base.dtype).max)
    for section, x, y in _blocks(xs, ys, cancelled):
        block = base[y, x]
        pixels[section] = block
        rgb = block[..., :3].astype(np.float32) / maximum
        cores[section] = _star_weight(base, x, y, rgb, maximum)
    alpha = _alpha(base)
    if alpha is not None:
        bx, by = _grid(*base.shape[1::-1], 512)
        alpha = alpha[np.ix_(by, bx)]
    return _PreviewBase(pixels, cores, alpha)


def _sky_signature():
    from .sky_segment import MODEL, SHA256
    try:
        return (*signature(MODEL), SHA256)
    except FileNotFoundError:
        return (str(MODEL), None)


def _composite(base_path, layers, output_path, limit, strength, star_protection, mask_path,
               region, overlap, inverse_map, cancelled, suppress_background, background_samples, view, separations):
    if not (0 <= strength <= 1 and 0 <= star_protection <= 1) or overlap not in ('max', 'mean'):
        raise ValueError(tr('强度或星点保护范围为 0–1，重叠方式为 max 或 mean'))
    if view not in ('base', 'emission', 'composite', 'all', 'gain'):
        raise ValueError(tr('未知 Hα 预览模式'))
    if view == 'base':
        layers, mask_path, region, separations = [], None, None, None
    layers = list(layers)
    if separations is not None and len(separations) != len(layers):
        raise ValueError(tr("背景分离值与素材数量不一致"))
    paths = [base_path, *(path for path, _ in layers)]
    if mask_path:
        paths.append(mask_path)
    observed = [signature(path) for path in paths]
    shared = view == 'all'
    with ExitStack() as stack:
        base = None

        def base_pixels():
            nonlocal base
            if base is None:
                base, _ = stack.enter_context(_open(base_path, 'base'))
            return base

        if shared:
            page = stack.enter_context(tifffile.TiffFile(base_path)).pages[0]
            _validate(page, 'base')
        else:
            base, page = stack.enter_context(_open(base_path, 'base'))
        h, w = page.shape[:2]

        def analysis(key, stamp, build):
            if not shared:
                return build()
            def checked_build():
                value = build()
                _check(cancelled)
                _verify_inputs([stamp])
                return value
            return _preview_cache.get((tuple(stamp), key), checked_build)

        opened = _open_layers(stack, layers, (h, w)) if layers or output_path is not None else []
        sources = [_EmissionLayer(pixels, model) for pixels, model in opened]
        mask = None
        if mask_path:
            mask, _ = stack.enter_context(_open(mask_path, 'mask'))
            if mask.shape[:2] != (h, w):
                raise ValueError(tr('遮罩宽高必须与底图一致'))
        if region is not None:
            x0, y0, x1, y1 = region
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(tr('作用区域须位于底图范围内'))
        xs, ys = _grid(w, h, limit)
        sampled = None
        if shared and len(xs)*len(ys) <= 2048**2:
            sampled = analysis(('base-grid', len(xs), len(ys)), observed[0],
                               lambda: _sample_base(base_pixels(), xs, ys, cancelled))
        if output_path is None:
            shape = len(ys), len(xs), 3
            result = np.empty(shape, np.uint8)
            if shared:
                base_view = np.empty(shape, np.uint8)
            if shared or view == 'emission':
                emission_view = np.zeros(shape, np.uint8) if shared else result
                if not shared:
                    emission_view.fill(0)
        elif view == 'gain':
            result = stack.enter_context(_output(output_path, (h, w), np.uint16, 'minisblack', (), dict(metadata=None)))
        else:
            result = stack.enter_context(_output(output_path, base.shape, base.dtype, 'rgb',
                                                 ('unassalpha',) if page.extrasamples else (), tiff_color_options(page)))
        maximum = float(np.iinfo(page.dtype).max)
        sky = None
        rgb_halos = None
        if strength and sources:
            from .ha_emission import prepare_emission, prepare_star_protection
            from .ha_sky import sample_map, sky_map

            sky_dependency = _sky_signature() if shared else None
            if mask is None:
                sky = analysis(('sky', 'base', sky_dependency), observed[0],
                               lambda: sky_map(base_pixels(), role='base', cancelled=cancelled))
            if star_protection and suppress_background:
                rgb_halos = analysis('halos', observed[0], lambda: prepare_star_protection(base_pixels(), cancelled))
            if background_samples is None:
                background_samples = [[] for _ in sources]
            if len(background_samples) != len(sources):
                raise ValueError(tr("空天样本与素材数量不一致"))
            for layer, points, stamp in zip(sources, background_samples, observed[1:]):
                _check(cancelled)
                layer.sky = analysis(('sky', 'ha', sky_dependency), stamp,
                                     lambda: sky_map(layer.pixels, role='ha', cancelled=cancelled))
                if suppress_background:
                    samples = _background_points(layer, points, (w, h), inverse_map)
                    # Native sample positions include the effect of the current registration.
                    sample_key = hashlib.sha256(np.asarray(samples, dtype=np.float64).tobytes()).digest() if shared else None
                    layer.emission = analysis(('emission', sky_dependency, sample_key), stamp,
                                              lambda: prepare_emission(layer.pixels, layer.sky, samples, cancelled))
            if suppress_background and len(sources) > 1:
                bx, by = np.meshgrid(*_grid(w, h, 512))
                if sampled is not None:
                    alpha = sampled.balance_alpha
                else:
                    channel = _alpha(base_pixels())
                    alpha = channel[by, bx] if channel is not None else None
                allowed = _canvas_weight((w, h), mask, sky, region, bx, by, alpha) > .8
                _balance_layers(sources, bx[allowed], by[allowed], inverse_map, cancelled)
            # Measure relative exposure at the automatic setting so manual cuts
            # on one layer cannot change another layer's gain.
            if separations is not None:
                for layer, percent in zip(sources, separations):
                    layer.set_separation(percent)
        for section, x, y in _blocks(xs, ys, cancelled):
            block = sampled.pixels[section].copy() if sampled is not None else base_pixels()[y, x]
            if view == 'gain':
                result[section] = 0
            if shared:
                base_view[section] = _display(block[..., :3], page)
            if strength and sources:
                merged = np.zeros(x.shape, np.float32)
                if overlap == 'mean':
                    total_alpha = np.zeros_like(merged)
                    largest_alpha = np.zeros_like(merged)
                for layer in sources:
                    _check(cancelled)
                    signal, alpha = layer.measure(x, y, inverse_map, star_protection)
                    if overlap == 'max':
                        np.maximum(merged, signal, out=merged)
                    else:
                        merged += signal
                        total_alpha += alpha
                        np.maximum(largest_alpha, alpha, out=largest_alpha)
                if overlap == 'mean':
                    merged *= largest_alpha / np.where(total_alpha > 0, total_alpha, 1)
                gain = strength * merged * _canvas_weight((w, h), mask, sky, region, x, y, _alpha(block))
                active = gain > 0
                if active.any():
                    rgb = block[..., :3][active].astype(np.float32) / maximum
                    amount = gain[active]
                    if star_protection:
                        if sampled is not None:
                            core = sampled.cores[section][active]
                        else:
                            core = _star_weight(base_pixels(), x[active], y[active], rgb, maximum)
                        if rgb_halos is not None:
                            core = np.maximum(core, sample_map(rgb_halos, x[active], y[active], (w, h)))
                        amount *= 1 - star_protection * core
                    # Screen the emission into red only; copy all other samples verbatim.
                    delta = (1 - rgb[..., 0]) * np.clip(amount, 0., 1.)
                    if view == 'emission' or shared:
                        emission_view[section, :, 0][active] = _quantize(np.arcsinh(32*delta) / np.arcsinh(32.), np.uint8)
                    if view == 'gain':
                        result[section][active] = _quantize(amount, np.uint16)
                    elif view != 'emission':
                        block[..., 0][active] = _quantize(rgb[..., 0] + delta, block.dtype)
            if view in ('emission', 'gain'):
                continue
            if output_path is None:
                result[section] = _display(block[..., :3], page)
            else:
                result[section] = block
        _check(cancelled)
        _verify_inputs(observed)
        if shared:
            return dict(base=base_view, emission=emission_view, composite=result)
        if output_path is None:
            return result
    return Path(output_path)


def export_composite(base_path, layers, output_path, *, strength=1., star_protection=.7,
                     mask_path=None, region=None, overlap='max', inverse_map=None, cancelled=None,
                     suppress_background=True, background_samples=None, gain_only=False, separations=None):
    return _composite(base_path, layers, output_path, None, strength, star_protection,
                      mask_path, region, overlap, inverse_map, cancelled, suppress_background, background_samples,
                      'gain' if gain_only else 'composite', separations)


def preview_composite(base_path, layers, *, max_size=1000, strength=1., star_protection=.7,
                      mask_path=None, region=None, overlap='max', inverse_map=None, cancelled=None,
                      suppress_background=True, background_samples=None, view='composite', separations=None):
    if view not in ('base', 'emission', 'composite'):
        raise ValueError(tr('未知 Hα 预览模式'))
    return _composite(base_path, layers, None, max_size, strength, star_protection, mask_path,
                      region, overlap, inverse_map, cancelled, suppress_background, background_samples, view, separations)


def preview_views(base_path, layers, *, max_size=1000, strength=1., star_protection=.7,
                  mask_path=None, region=None, overlap='max', inverse_map=None, cancelled=None,
                  suppress_background=True, background_samples=None, separations=None):
    """Render base, emission and composite from a single pass over the preview grid."""
    return _composite(base_path, layers, None, max_size, strength, star_protection, mask_path,
                      region, overlap, inverse_map, cancelled, suppress_background, background_samples, 'all', separations)

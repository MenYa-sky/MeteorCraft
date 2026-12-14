"""Resample the adopted TIFF on the same centered pixel grid as its spherical chart."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile

from .display_color import tiff_color_options
from .image_input import associated_alpha, normalize, validate_page
from .imagecodecs_runtime import require_codec
from .stitch_stars import check


def coordinates(native, size):
    pitch = native[0] / size[0]
    offset = (np.asarray(native) - 1 - (np.asarray(size) - 1) * pitch) / 2
    return pitch, offset


def visible_outlines(tif, outlines, cancelled):
    """Sample exact native alpha at candidate vertices, decoding each touched segment once."""
    page = tif.pages[0]
    height, width, channels = validate_page(page, allow_associated=True)
    visible = [bool(((xy >= 0) & (xy < [width, height])).all()) for xy in outlines]
    if channels == 3 or not any(visible):
        return visible
    if page.is_memmappable:
        pixels = tifffile.memmap(tif.filehandle.path, page=0, mode="r")
        try:
            for polygon, xy in enumerate(outlines):
                check(cancelled)
                if visible[polygon]:
                    x, y = np.floor(xy).astype(int).T
                    visible[polygon] = bool(np.all(pixels[y, x, 3]))
        finally:
            pixels._mmap.close()
        return visible
    # TIFF stores contiguous RGB(A) in row-major strips or rectangular tiles.
    tw = page.tilewidth if page.is_tiled else width
    th = page.tilelength if page.is_tiled else page.rowsperstrip
    columns = (width + tw - 1) // tw
    segments = {}
    for polygon, xy in enumerate(outlines):
        if visible[polygon]:
            for x, y in np.floor(xy).astype(int):
                segment = (y // th) * columns + x // tw
                segments.setdefault(segment, []).append((polygon, y % th, x % tw))
    for segment, vertices in segments.items():
        check(cancelled)
        tif.filehandle.seek(page.dataoffsets[segment])
        encoded = tif.filehandle.read(page.databytecounts[segment])
        pixels, _, _ = page.decode(encoded or None, int(segment), jpegtables=page.jpegtables)
        for polygon, y, x in vertices:
            if pixels is None or pixels[0, y, x, 3] == 0:
                visible[polygon] = False
    return visible


@contextmanager
def mapped_pixels(path, page, scratch):
    decoded = None
    if page.is_memmappable:
        pixels = tifffile.memmap(path, page=0, mode="r")
    else:
        decoded = Path(scratch) / "external-pixels.bin"
        pixels = page.asarray(out=decoded, maxworkers=1)
    try:
        yield pixels
    finally:
        pixels._mmap.close()
        if decoded:
            decoded.unlink()


def _rgba(pixels, associated):
    values = normalize(pixels, associated=associated)
    if values.shape[-1] == 3:
        values = np.dstack((values, np.full(values.shape[:2], 65535, np.uint16)))
    return values


def _straight_rgba(filtered):
    opacity = filtered[..., 3]
    output = np.empty(filtered.shape, np.uint16)
    for channel in range(3):
        color = filtered[..., channel]
        color = np.divide(color, opacity, out=np.zeros_like(color), where=opacity > 0)
        output[..., channel] = color.round().clip(0, 65535)
    output[..., 3] = np.rint(opacity.clip(0, 1) * 65535)
    return output


def viewport_rgba(path, native, size, box, cancelled):
    """Read just the TIFF ROI and Lanczos support on the centered preview grid."""
    from .detail_cache import window_reader

    with tifffile.TiffFile(path) as tif:
        return _viewport_rgba(window_reader(path, tif.pages[0]), native, size, box, cancelled)


def _viewport_rgba(read_window, native, size, box, cancelled):
    left, top, right, bottom = box
    if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
        raise ValueError("局部预览范围超出外部底图。")
    check(cancelled)
    if tuple(native) == tuple(size):
        return _rgba(read_window(box), False)

    pitch, offset = coordinates(native, size)
    y_origin = offset[1] + (1 - pitch) / 2
    margin = int(np.ceil(3 * pitch)) + 1
    # Limit the decoded source footprint even for a very large native panorama.
    step = max(1, int(1024 / pitch))
    output = np.empty((bottom-top, right-left, 4), np.uint16)
    for y in range(top, bottom, step):
        b = min(bottom, y + step)
        y0, y1 = y_origin + y*pitch, y_origin + b*pitch
        first, last = int(np.floor(y0))-margin, int(np.ceil(y1))+margin
        for x in range(left, right, step):
            check(cancelled)
            r = min(right, x + step)
            x0, x1 = x*pitch, min(native[0], r*pitch)
            l0, r1 = max(0, int(np.floor(x0))-margin), min(native[0], int(np.ceil(x1))+margin)
            pixels = read_window((l0, max(0, first), r1, min(native[1], last)))
            samples = _rgba(pixels, False).astype(np.float32)
            if first < 0 or last > native[1]:
                samples = np.pad(samples, ((max(0,-first), max(0,last-native[1])), (0,0), (0,0)), mode="edge")
            samples[..., 3] /= 65535
            samples[..., :3] *= samples[..., 3:]
            crop = (x0-l0, y0-first, x1-l0, y1-first)
            filtered = np.empty((b-y, r-x, 4), np.float32)
            for channel in range(4):
                plane = Image.fromarray(samples[..., channel])
                filtered[..., channel] = plane.resize((r-x, b-y), Image.Resampling.LANCZOS, box=crop)
            output[y-top:b-top, x-left:r-left] = _straight_rgba(filtered)
    return output


def _horizontal(pixels, first, last, width, cancelled, associated, read_window):
    """Filter premultiplied samples in small batches, including extreme downscales."""
    h, w = pixels.shape[:2]
    rows = max(1, (4 * 1024**2) // (16 * max(width, w)))
    result = np.empty((last - first, width, 4), np.float32)
    for top in range(first, last, rows):
        check(cancelled)
        bottom = min(top + rows, last)
        indices = np.clip(np.arange(top, bottom), 0, h - 1)
        if read_window is None:
            block = _rgba(pixels[indices], associated)
        else:
            # read_window already normalizes premultiplied alpha. Decode a
            # contiguous band once even when edge pixels repeat.
            start, end = int(indices[0]), int(indices[-1]) + 1
            band = read_window((0, start, w, end))
            block = _rgba(band[indices - start], False)
        samples = block.astype(np.float32)
        samples[..., 3] /= 65535
        samples[..., :3] *= samples[..., 3:]
        for channel in range(4):
            plane = Image.fromarray(samples[..., channel])
            result[top-first:bottom-first, :, channel] = plane.resize(
                (width, bottom - top), Image.Resampling.LANCZOS)
    return result


def bands(pixels, size, rows, cancelled, *, associated=False, window_path=None):
    """Filter straight RGBA through premultiplied color, in bounded output strips."""
    from .detail_cache import window_reader

    read_window = window_reader(window_path, pixels) if window_path is not None else None
    height, width = pixels.shape[:2]
    pitch, offset = coordinates((width, height), size)
    native = (width, height) == tuple(size)
    margin = int(np.ceil(3 * max(pitch, 1))) + 1
    for top in range(0, size[1], rows):
        check(cancelled)
        bottom = min(top + rows, size[1])
        if native:
            yield _rgba(pixels[top:bottom], associated)
            continue
        # Pillow's resize box uses pixel edges. Include Lanczos support beyond
        # each strip boundary so filtering is independent of strip height.
        start = (top - .5) * pitch + offset[1] + .5
        end = start + (bottom - top) * pitch
        first = int(np.floor(start)) - margin
        last = int(np.ceil(end)) + margin
        source = _horizontal(pixels, first, last, size[0], cancelled, associated, read_window)
        filtered = np.empty((bottom - top, size[0], 4), np.float32)
        box = (0, start - first, size[0], end - first)
        for channel in range(4):
            plane = Image.fromarray(source[..., channel])
            filtered[..., channel] = plane.resize((size[0], bottom - top), Image.Resampling.LANCZOS, box=box)
        yield _straight_rgba(filtered)


def strip_rows(native, size):
    # Each output row needs roughly max(native_width, output_width) filtered pixels.
    return max(1, min(256, (4 * 1024**2) // (16 * max(native[0], size[0]))))


def preview_rgba(path, page, cancelled, *, max_edge=3000):
    from contextlib import nullcontext
    validate_page(page, allow_associated=True)
    native = page.shape[1::-1]
    associated = associated_alpha(page)
    factor = min(1., max_edge / max(native))
    size = tuple(max(2, round(n * factor)) for n in native)
    if size == native:
        return _rgba(page.asarray(), associated)
    rows = strip_rows(native, size)
    output = np.empty((size[1], size[0], 4), dtype=np.uint16)
    window_path = None if page.is_memmappable else path
    context = mapped_pixels(path, page, None) if page.is_memmappable else nullcontext(page)
    with context as pixels:
        for i, band in enumerate(bands(pixels, size, rows, cancelled,
                                       associated=associated, window_path=window_path)):
            output[i*rows:i*rows+len(band)] = band
    return output


def prepare_base(path, output, size, work, cancelled):
    """Normalize arbitrary RGB/RGBA strip or tile encoding for the pair writer."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        validate_page(page, allow_associated=True)
        rows = strip_rows(page.shape[1::-1], size)
        xres, yres = page.tags.get("XResolution"), page.tags.get("YResolution")
        resolution = (xres.value, yres.value) if xres and yres else None
        lzw_encode = require_codec("LZW").lzw_encode
        with mapped_pixels(path, page, work) as pixels:
            strips = (lzw_encode(band) for band in
                      bands(pixels, size, rows, cancelled, associated=associated_alpha(page)))
            tifffile.imwrite(output, strips,
                             shape=(size[1], size[0], 4), dtype=np.uint16, rowsperstrip=rows,
                             compression="lzw", photometric="rgb", extrasamples="unassalpha",
                             bigtiff=True, resolution=resolution, resolutionunit=page.resolutionunit,
                             maxworkers=1, **tiff_color_options(page))

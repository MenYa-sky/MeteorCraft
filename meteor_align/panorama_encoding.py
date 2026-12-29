"""Encode the validated, color-managed 16-bit panorama in a private output directory."""

import io
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
import tifffile
from PIL import Image, ImageCms

from .image_input import associated_alpha, normalize as normalize_samples, validate_page
from .imagecodecs_runtime import require_codec, tiff_codec_errors
from .panorama_output import normalize


_BLOCK_BYTES = 8 * 1024**2
_TO_UINT8 = ((np.arange(65536, dtype=np.uint32) + 128) // 257).astype(np.uint8)
_SRGB_NAMES = {"sRGB built-in", "sRGB IEC61966-2.1"}
_ADOBE_RGB = "Adobe RGB (1998)"


def timed_color(timings, function, *args):
    """Accumulate ICC work separately from TIFF compression and file I/O."""
    if timings is None:
        return function(*args)
    start = perf_counter()
    try:
        return function(*args)
    finally:
        timings['color_conversion_s'] = timings.get('color_conversion_s', 0.) + perf_counter() - start


def lzw_tiff_bytes(size, bits):
    """Conservatively budget LZW codes, strip tables, and metadata."""
    width, height = map(int, size)
    return width * height * 6 * (bits // 8) + 32 * height + 4_000_000


def needs_bigtiff(size, bits):
    # Leave room for TIFF directories and metadata before a 32-bit offset wraps.
    return lzw_tiff_bytes(size, bits) >= 2**32 - 32 * 1024**2


def _profile(page):
    tag = page.tags.get(34675)
    if tag:
        try:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(tag.value))
            name = ImageCms.getProfileDescription(profile).strip()
            if profile.profile.xcolor_space.strip() == "RGB" and name in (_SRGB_NAMES | {_ADOBE_RGB}):
                ImageCms.buildTransform(profile, ImageCms.createProfile("sRGB"), "RGB", "RGB")
                return tag.value, name
        except (OSError, TypeError, ValueError, ImageCms.PyCMSError) as error:
            raise ValueError("全景源图的 ICC 无法读取或转换。") from error
    raise ValueError("全景源图需要有效的 Adobe RGB 或 sRGB ICC。")


def _source_blocks(source, page, *, rows=None):
    """Read contiguous strips by mapping and compressed or tiled data by segment."""
    height, width, _ = page.shape
    associated = associated_alpha(page)
    if rows is None:
        rows = max(1, _BLOCK_BYTES // (width * 8))
    if page.is_memmappable:
        pixels = tifffile.memmap(source, page=0, mode="r")
        try:
            for top in range(0, height, rows):
                yield top, 0, normalize_samples(pixels[top:top + rows], associated=associated)
        finally:
            pixels._mmap.close()
        return

    for segment, position, shape in page.segments(maxworkers=1, buffersize=_BLOCK_BYTES):
        _, _, top, left, _ = position
        _, block_height, block_width, _ = shape
        block_height = min(block_height, height - top)
        block_width = min(block_width, width - left)
        for offset in range(0, block_height, rows):
            bottom = min(offset + rows, block_height)
            pixels = (np.zeros((bottom - offset, block_width, 4), dtype=np.uint16)
                      if segment is None else segment[0, offset:bottom, :block_width])
            yield top + offset, left, normalize_samples(pixels, associated=associated)


def _convert_rgb(pixels, source_icc, target_icc):
    imagecodecs = require_codec("CMS")
    return imagecodecs.cms_transform(
        np.ascontiguousarray(pixels, dtype=np.uint16), source_icc, target_icc,
        colorspace="RGB", outcolorspace="RGB", outdtype="uint16",
        intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC,
    )


def _write_pixels(source, page, output, source_icc, target_icc, background, cancelled, converter=None):
    blocks = _source_blocks(source, page)
    try:
        for top, left, pixels in blocks:
            if cancelled and cancelled():
                raise InterruptedError("全景编码已取消")
            height, width = pixels.shape[:2]
            target = output[top:top + height, left:left + width]
            _encode_block(pixels, target, source_icc, target_icc, background, converter)
    finally:
        blocks.close()


def _encode_block(pixels, target, source_icc, target_icc, background, converter=None):
    rgb = pixels[..., :3]
    if source_icc != target_icc:
        rgb = (converter or _convert_rgb)(rgb, source_icc, target_icc)
    alpha = pixels[..., 3:]
    if background is not None:
        weight = alpha.astype(np.uint32)
        rgb = (rgb * weight + background * (65535 - weight) + 32767) // 65535
        target[..., 3] = 255
    else:
        target[..., 3:] = alpha if target.dtype == np.uint16 else _TO_UINT8[alpha]
    target[..., :3] = rgb if target.dtype == np.uint16 else _TO_UINT8[rgb]


def _mapped_lzw(source, page, rows, encode, cancelled):
    """Read contiguous native RGBA strips once, compress in parallel, write in order."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from .performance import workers

    height, width, _ = page.shape
    stride = width * 8
    count = workers(max(32 * 1024**2, stride * rows * 4), limit=4)
    pending = deque()
    # Each job owns its bytes, independent of the file and of the next read.
    # Do not retain a mapping of the entire full-size image in the working set.
    with open(source, "rb") as stream, ThreadPoolExecutor(max_workers=count) as pool:
        stream.seek(page.dataoffsets[0])
        try:
            for y in range(0, height, rows):
                if cancelled and cancelled():
                    raise InterruptedError("全景编码已取消")
                size = min(rows, height - y) * stride
                block = stream.read(size)
                if len(block) != size:
                    raise ValueError("全景编码读取的条带不完整")
                pending.append(pool.submit(encode, block))
                if len(pending) == count:
                    yield pending.popleft().result()
            while pending:
                if cancelled and cancelled():
                    raise InterruptedError("全景编码已取消")
                yield pending.popleft().result()
        finally:
            for job in pending:
                job.cancel()


def _lzw_segments(source, page, rows, tile, dtype, source_icc, target_icc, cancelled, converter):
    lzw_encode = require_codec("LZW").lzw_encode
    # Bypass the pixel copy only for the renderer's straight, native-endian
    # 16-bit output. Tiled, compressed, converted and associated data use the
    # normal per-block normalization and colour pipeline.
    if (not tile and page.is_memmappable and np.dtype(page.parent.byteorder + 'u2').isnative
            and page.shape[2] == 4 and page.dtype == dtype == np.uint16 and source_icc == target_icc
            and not associated_alpha(page) and page.shape[0] > rows * 3):
        yield from _mapped_lzw(source, page, rows, lzw_encode, cancelled)
        return
    blocks = _source_blocks(source, page, rows=rows)
    try:
        for _, _, pixels in blocks:
            if cancelled and cancelled():
                raise InterruptedError("全景编码已取消")
            height, width = pixels.shape[:2]
            shape = (*tile, 4) if tile else pixels.shape
            if shape == pixels.shape:
                encoded = np.empty(shape, dtype=dtype)
            else:
                encoded = np.zeros(shape, dtype=dtype)
            _encode_block(pixels, encoded[:height, :width], source_icc, target_icc, None, converter)
            yield lzw_encode(encoded)
    finally:
        blocks.close()


def _write_tiff(source, page, output, bits, source_icc, target_icc, cancelled, converter=None):
    height, width, _ = page.shape
    dtype = np.uint16 if bits == 16 else np.uint8
    tile = (page.tilelength, page.tilewidth) if page.is_tiled else None
    if tile:
        rows = tile[0]
        container_size = tuple((size + step - 1) // step * step
                               for size, step in zip((width, height), tile[::-1]))
    else:
        # Compressed strips already have bounded size in the renderer's TIFF.
        rows = (max(1, 2 * 1024**2 // (width * 4 * (bits // 8)))
                if page.is_memmappable else page.rowsperstrip)
        container_size = (width, height)

    xres, yres = page.tags.get("XResolution"), page.tags.get("YResolution")
    resolution = (xres.value, yres.value) if xres is not None and yres is not None else None
    strips = _lzw_segments(source, page, rows, tile, dtype, source_icc, target_icc, cancelled, converter)
    try:
        tifffile.imwrite(
            output, strips, shape=page.shape, dtype=dtype, photometric="rgb",
            compression="lzw", rowsperstrip=rows, tile=tile,
            bigtiff=needs_bigtiff(container_size, bits),
            extrasamples="unassalpha", metadata=None, iccprofile=target_icc,
            resolution=resolution, resolutionunit=page.resolutionunit,
        )
    finally:
        strips.close()


def _target_encoding(values, source_icc, profile_name):
    color = values["color"]
    if values["format"] != "jpeg" and (color == "source" or profile_name != _ADOBE_RGB):
        return source_icc, None
    srgb_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    target_icc = srgb_icc if color == "srgb" and profile_name == _ADOBE_RGB else source_icc
    matte = None
    if values["format"] == "jpeg":
        matte = np.array(list(bytes.fromhex(values["background"][1:])), dtype=np.uint16).reshape(1, 1, 3) * 257
        if profile_name == _ADOBE_RGB and color == "source":
            matte = _convert_rgb(matte, srgb_icc, source_icc)
        matte = matte.astype(np.uint32)
    return target_icc, matte


def display_output_window(pixels, linear, source_icc, options):
    """Display a bounded uncompressed window with the chosen output color and alpha."""
    from .display_color import display_pixels
    from .meteor_background import linear_to_srgb

    if options is None:
        return display_pixels(pixels, linear, source_icc)
    values = normalize(options)
    if linear:
        pixels = pixels.copy()
        pixels[..., :3] = np.rint(linear_to_srgb(pixels[..., :3] / 65535) * 65535).astype(np.uint16)
    name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(source_icc))).strip() if source_icc else None
    target_icc, matte = _target_encoding(values, source_icc, name)
    encoded = np.empty(pixels.shape, dtype=np.uint8 if values["bits"] == 8 else np.uint16)
    _encode_block(pixels, encoded, source_icc, target_icc, matte)
    if encoded.dtype == np.uint8:
        encoded = encoded.astype(np.uint16) * 257
    return display_pixels(encoded, False, target_icc)


def encode_panorama(source, destination, options, *, cancelled=None, timings=None):
    """Encode TIFF, PNG, or JPEG from an integer RGBA TIFF."""
    values = normalize(options)
    kind, bits = values["format"], values["bits"]
    quality = values["quality"]

    source, destination = Path(source), Path(destination)
    with tiff_codec_errors(), tifffile.TiffFile(source) as tiff:
        if len(tiff.pages) != 1:
            raise ValueError("全景编码需要单页 TIFF。")
        page = tiff.pages[0]
        height, width, channels = validate_page(page)
        if channels != 4:
            raise ValueError("全景编码需要 RGBA TIFF。")
        source_icc, profile_name = timed_color(timings, _profile, page)
        target_icc, matte = timed_color(timings, _target_encoding, values, source_icc, profile_name)

        device_blocks = {}
        total_blocks = 0

        def used(name):
            device_blocks[name] = device_blocks.get(name, 0) + 1

        output = destination.open("x+b")
        try:
            with output:
                if kind == "tiff":
                    converter = _convert_rgb
                    if bits == 16 and source_icc != target_icc and values["acceleration"] == "auto":
                        from .gpu_export_color import select_converter
                        converter = select_converter(width * height, source_icc, target_icc, _convert_rgb, used=used)

                    def counted(pixels, source_profile, target_profile):
                        nonlocal total_blocks
                        result = timed_color(timings, converter, pixels, source_profile, target_profile)
                        total_blocks += 1
                        return result

                    _write_tiff(source, page, output, bits, source_icc, target_icc, cancelled, counted)
                else:
                    with TemporaryFile(dir=destination.parent) as raw:
                        pixels = np.memmap(raw, shape=page.shape, dtype=np.uint8, mode="w+")
                        try:
                            def convert(rgb, source_profile, target_profile):
                                return timed_color(timings, _convert_rgb, rgb, source_profile, target_profile)

                            _write_pixels(source, page, pixels, source_icc, target_icc, matte, cancelled, convert)
                            mode = "RGBX" if kind == "jpeg" else "RGBA"
                            save_options = {"quality": quality, "subsampling": 0} if kind == "jpeg" else {}
                            image = Image.frombuffer(mode, (width, height), pixels, "raw", mode, 0, 1)
                            try:
                                image.save(output, format=kind.upper(), dpi=(300, 300),
                                           icc_profile=target_icc, **save_options)
                            finally:
                                image.close()
                        finally:
                            pixels._mmap.close()
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    if source_icc == target_icc:
        return "输出色彩空间与原片一致"
    cpu_blocks = total_blocks - sum(device_blocks.values())
    if cpu_blocks:
        device_blocks["CPU"] = cpu_blocks
    details = "、".join(f"{name} {blocks} 块" for name, blocks in device_blocks.items())
    return "色彩转换：" + (details or "CPU")

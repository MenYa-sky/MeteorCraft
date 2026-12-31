"""Read TIFF windows from independent strips or tiles without full-page decompression."""

from collections import OrderedDict
import json
from pathlib import Path
from threading import Lock
import zlib

import numpy as np
import tifffile

MAX_DECODE_BYTES = 64 * 1024**2
_CACHE_BYTES = 32 * 1024**2
_segment_cache = OrderedDict()
_cached_bytes = 0
_cache_lock = Lock()
_large_lzw_lock = Lock()
_ASSOC = tifffile.EXTRASAMPLE.ASSOCALPHA
_UNASS = tifffile.EXTRASAMPLE.UNASSALPHA


def _linear_srgb(page):
    """Mirror 1.3.1 display_color.is_linear_srgb without loading the engine in Qt."""
    if page.tags.get(34675) is not None:
        return False
    try:
        info = json.loads(page.description or "{}")
    except (ValueError, RecursionError):
        return False
    return isinstance(info, dict) and (
        info.get("processing") == "camera white balance; linear sRGB primaries; no auto brightness; no rotation"
        or (info.get("producer") == "meteor_align_local_v1" and info.get("color_encoding") == "linear_srgb")
    )


def _ceildiv(n, d):
    return (n + d - 1) // d


def _lzw_budget():
    """Limit the single extra decoder to a fraction of free physical memory."""
    import ctypes
    import os
    if os.name != 'nt':
        return 0

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                    ("remaining", ctypes.c_ulonglong * 5)]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 0
    return min(status.available // 16, 256 * 1024**2)


def _put_segment(key, block):
    global _cached_bytes
    if block.nbytes > _CACHE_BYTES:
        return
    with _cache_lock:
        old = _segment_cache.pop(key, None)
        if old is not None:
            _cached_bytes -= old.nbytes
        while _cached_bytes + block.nbytes > _CACHE_BYTES:
            _, old = _segment_cache.popitem(last=False)
            _cached_bytes -= old.nbytes
        _segment_cache[key] = block
        _cached_bytes += block.nbytes


def _alpha_bounds(alpha, x, y, bounds):
    cols = np.flatnonzero(alpha.any(axis=0))
    if not cols.size:
        return bounds
    rows = np.flatnonzero(alpha.any(axis=1))
    l, t, r, b = bounds
    return (min(l, x + int(cols[0])), min(t, y + int(rows[0])),
            max(r, x + int(cols[-1]) + 1), max(b, y + int(rows[-1]) + 1))


class TiffRaster:
    def __init__(self, path, *, single_page=False):
        self.path = path = Path(path).resolve(strict=True)
        if path.suffix.lower() not in (".tif", ".tiff") or not path.is_file():
            raise ValueError("请选择下载完成的 TIFF 文件")
        stat = path.stat()
        self.uid = str(path), stat.st_size, stat.st_mtime_ns
        with tifffile.TiffFile(path, mode="r") as image:
            if single_page and len(image.pages) != 1:
                raise ValueError("TIFF 须恰好包含一个主图像页面，请选择单张照片。")
            page = image.pages[0]
            self.width, self.height = page.imagewidth, page.imagelength
            self.dtype = page.dtype
            self.channels = page.samplesperpixel
            self.gray = page.photometric in (0, 1)
            self.white_is_zero = page.photometric == 0
            self.alpha = self.channels in (2, 4)
            self.associated = page.extrasamples == (_ASSOC,)
            if (self.dtype is None or self.dtype.kind != "u" or page.bitspersample not in (8, 16)
                    or page.axes not in ("YX", "YXS") or self.width < 1 or self.height < 1):
                raise ValueError("仅支持连续 RGB 或灰度 8/16 位整数 TIFF")
            if not ((self.gray and self.channels in (1, 2))
                    or (page.photometric == 2 and self.channels in (3, 4))):
                raise ValueError("此 TIFF 光度类型或通道布局尚未支持")
            if self.alpha and page.extrasamples not in ((_ASSOC,), (_UNASS,)):
                raise ValueError("带透明度的 TIFF 须明确标记直通或预乘 Alpha")
            if int(page.tags.valueof(274, 1)) != 1:
                raise ValueError("请使用正向 TIFF 进行检查")
            self.chunk_w = page.tilewidth if page.is_tiled else self.width
            self.chunk_h = page.tilelength if page.is_tiled else page.rowsperstrip
            if not self.chunk_w or not self.chunk_h:
                raise ValueError("TIFF 条带或瓦片尺寸无效")
            self.columns = _ceildiv(self.width, self.chunk_w)
            expected = self.columns * _ceildiv(self.height, self.chunk_h)
            if (len(page.dataoffsets) != expected or len(page.databytecounts) != expected
                    or any(offset < 0 or count < 0 or offset + count > self.uid[1]
                           or (offset == 0 and count != 0)
                           for offset, count in zip(page.dataoffsets, page.databytecounts))):
                raise ValueError("TIFF 像素数据的目录范围无效或文件已截断")
            self.map_offset = page.dataoffsets[0] if page.is_memmappable else None
            self.map_dtype = self.dtype.newbyteorder(image.byteorder)
            self.icc = page.tags.valueof(34675, b"")
            self.linear_srgb = _linear_srgb(page)
            self.tiled = page.is_tiled
        self.check()

    @property
    def image_box(self):
        return 0, 0, self.width, self.height

    def check(self):
        stat = self.path.stat()
        if self.uid[1:] != (stat.st_size, stat.st_mtime_ns):
            raise ValueError("文件正在变化，请等待下载完成")

    def _mapped(self, top, bottom):
        bytes_per_row = self.width * self.channels * self.dtype.itemsize
        return np.memmap(self.path, dtype=self.map_dtype, mode="r",
                         offset=self.map_offset + top * bytes_per_row,
                         shape=(bottom - top, self.width, self.channels))

    def _segment(self, image, page, index, x, y, cache):
        key = (self.uid, index)
        if cache:
            with _cache_lock:
                block = _segment_cache.get(key)
                if block is not None:
                    _segment_cache.move_to_end(key)
                    return block
        offset, count = page.dataoffsets[index], page.databytecounts[index]
        if not count:
            return None
        width, height = self.chunk_w, self.chunk_h
        if not self.tiled:
            height = min(height, self.height - y)
        image.filehandle.seek(offset)
        encoded = image.filehandle.read(count)
        if len(encoded) != count:
            raise ValueError("TIFF 文件已截断")
        segment, _, _ = page.decode(encoded, index, jpegtables=page.jpegtables)
        height, width = min(height, self.height - y), min(width, self.width - x)
        if (segment is None or segment.ndim != 4 or segment.shape[0] != 1
                or segment.shape[1] < height or segment.shape[2] < width
                or segment.shape[3] != self.channels):
            raise ValueError("TIFF 条带或瓦片解码数据不完整")
        block = segment[0]
        if cache:
            _put_segment(key, block)
        return block

    def _inflate(self, image, page, index, height, stride, check):
        """Stream Deflate into whole scan lines. Never expand past the declared shape."""
        handle = image.filehandle
        handle.seek(page.dataoffsets[index])
        remaining = page.databytecounts[index]
        stream = zlib.decompressobj()
        rows = max(1, (4 * 1024**2) // stride)
        start, data = 0, bytearray()
        try:
            while not stream.eof:
                check()
                part = stream.unconsumed_tail
                if not part and remaining:
                    part = handle.read(min(256 * 1024, remaining))
                    remaining -= len(part)
                lines = min(rows, height - start)
                target = lines * stride
                chunk = stream.decompress(part, max(1, target - len(data)))
                if not part and not chunk and not stream.eof:
                    raise ValueError("TIFF Deflate 数据已截断")
                data.extend(chunk)
                if len(data) > target:
                    raise ValueError("TIFF Deflate 解码长度超过图像尺寸")
                if lines and len(data) == target:
                    band = np.frombuffer(data, self.map_dtype).reshape(lines, self.chunk_w, self.channels)
                    if page.predictor == 2:
                        np.add.accumulate(band, axis=1, dtype=self.dtype, out=band)
                    yield start, band
                    start += lines
                    data = bytearray()
            if start != height or data:
                raise ValueError("TIFF Deflate 数据不完整")
        except zlib.error as error:
            raise ValueError("TIFF Deflate 数据损坏") from error

    def _bands(self, image, page, index, x, y, cache, check):
        count = page.databytecounts[index]
        if not count:
            return
        height = self.chunk_h if self.tiled else min(self.chunk_h, self.height - y)
        stride = self.chunk_w * self.channels * self.dtype.itemsize
        estimate = stride * height
        if max(estimate, count) <= MAX_DECODE_BYTES:
            yield 0, self._segment(image, page, index, x, y, cache)
            return
        if page.fillorder == 1 and page.predictor in (1, 2):
            if page.compression in (8, 32946) and stride <= 8 * 1024**2:
                yield from self._inflate(image, page, index, height, stride, check)
                return
            if page.compression == 5:
                # The native LZW codec needs a contiguous output. Serialize
                # oversized reads and never keep these segments in the cache.
                with _large_lzw_lock:
                    check()
                    required = count + estimate * (1 if self.map_dtype.isnative else 2)
                    if required <= _lzw_budget():
                        yield 0, self._segment(image, page, index, x, y, False)
                        return
        raise ValueError(f"TIFF 第 {index + 1} 段（{page.compression.name}）压缩后 "
                         f"{count / 1024**2:.1f} MiB，解码需 {estimate / 1024**2:.1f} MiB，"
                         "超过安全读取范围。请保留原片，另存为每段不超过 64 MiB 的条带或分块 TIFF")

    def read(self, box, step=1, *, content=False, cancelled=None):
        """Return stored native samples and, if requested, the exact coverage bounds."""
        l, t, r, b = box
        if not (0 <= l < r <= self.width and 0 <= t < b <= self.height and step >= 1):
            raise ValueError("局部像素范围超出原图")
        shape = _ceildiv(b - t, step), _ceildiv(r - l, step), self.channels
        if shape[0] * shape[1] * self.channels * self.dtype.itemsize > MAX_DECODE_BYTES:
            raise ValueError("TIFF 读取范围过大，请缩小区域或降低采样分辨率")
        if content and box != self.image_box:
            raise ValueError("透明度范围需要通过整幅概览统计")
        self.check()
        bounds = self.width, self.height, 0, 0

        def check_cancelled():
            if cancelled is not None and cancelled():
                raise InterruptedError("已取消")

        if self.map_offset is not None:
            check_cancelled()
            mapped = self._mapped(t, b)
            try:
                samples = np.array(mapped[::step, l:r:step], dtype=self.dtype, copy=True)
            finally:
                mapped._mmap.close()
            if content and self.alpha:
                rows = max(1, (8 * 1024**2) // (self.width * self.channels * self.dtype.itemsize))
                for top in range(0, self.height, rows):
                    check_cancelled()
                    band = self._mapped(top, min(top + rows, self.height))
                    try:
                        bounds = _alpha_bounds(band[..., -1], 0, top, bounds)
                    finally:
                        band._mmap.close()
                    if bounds == self.image_box:
                        break
        else:
            samples = np.zeros(shape, dtype=self.dtype)
            with tifffile.TiffFile(self.path, mode="r") as image:
                page = image.pages[0]
                for row in range(t // self.chunk_h, _ceildiv(b, self.chunk_h)):
                    check_cancelled()
                    y = row * self.chunk_h
                    yend = min(y + self.chunk_h, b)
                    v0, v1 = max(0, _ceildiv(y - t, step)), _ceildiv(yend - t, step)
                    for col in range(l // self.chunk_w, _ceildiv(r, self.chunk_w)):
                        x = col * self.chunk_w
                        xend = min(x + self.chunk_w, r)
                        u0, u1 = max(0, _ceildiv(x - l, step)), _ceildiv(xend - l, step)
                        take_samples = u0 < u1 and v0 < v1
                        take_bounds = content and self.alpha and bounds != self.image_box
                        if not (take_samples or take_bounds):
                            continue
                        bands = self._bands(image, page, row * self.columns + col, x, y,
                                            not content and box != self.image_box, check_cancelled)
                        for dy, block in bands:
                            top = y + dy
                            stop = min(yend, top + len(block))
                            first = max(v0, _ceildiv(top - t, step))
                            last = min(v1, _ceildiv(stop - t, step))
                            if take_samples and first < last:
                                sx, sy = l + u0 * step - x, t + first * step - top
                                samples[first:last, u0:u1] = block[sy:stop-top:step, sx:xend-x:step]
                            if take_bounds and stop > top:
                                bounds = _alpha_bounds(block[:stop-top, :xend-x, -1], x, top, bounds)
                            del block
        check_cancelled()
        self.check()
        if self.channels == 1:
            samples = samples[..., 0]
        return samples, bounds if bounds[2] > bounds[0] else self.image_box

    def straight16(self, samples):
        """Match 1.3.1 normalization, including white-zero grayscale."""
        pixels = samples.astype(np.uint16)
        if self.dtype.itemsize == 1:
            pixels *= 257
        if self.associated:
            rows = max(1, 262144 // pixels.shape[1])
            for top in range(0, len(pixels), rows):
                band = pixels[top:top + rows]
                color, alpha = band[..., :-1], band[..., -1]
                color[alpha == 0] = 0
                partial = (alpha > 0) & (alpha < 65535)
                a = alpha[partial, None].astype(np.uint32)
                values = (color[partial].astype(np.uint32) * 65535 + a // 2) // a
                color[partial] = np.minimum(values, 65535)
        if self.white_is_zero:
            if self.alpha:
                pixels[..., 0] = 65535 - pixels[..., 0]
            else:
                np.subtract(65535, pixels, out=pixels)
        return pixels

"""Read matching luminance from original TIFF pixels without creating working files."""
from collections import OrderedDict
from contextlib import contextmanager
from threading import Condition, Lock
from time import perf_counter

import cv2
import numpy as np
import tifffile

from .image_input import associated_alpha, unpremultiply, validate_page


# Shared across the proxy workers of one matching session. A codec must hold
# at least one entire encoded + decoded segment, even for a one-strip image.
_PROXY_CODEC_BUDGET = 64 * 1024 * 1024


def _gray_blocks(page):
    """Yield positioned luminance blocks, bounding scratch even for one raw strip."""
    height, width, channels = validate_page(page)
    row_bytes = width * channels * page.dtype.itemsize
    band_height = max(1, (2 * 1024 * 1024) // row_bytes)
    premultiplied = associated_alpha(page)

    def luminance(block):
        if premultiplied:
            block = block.copy()
            unpremultiply(block)
        gray = cv2.cvtColor(block, cv2.COLOR_RGB2GRAY)
        valid = None
        if channels == 4:
            valid = block[..., 3] > 0
            gray[~valid] = 0
        return gray, valid

    if page.is_final and not page.is_tiled:
        handle = page.parent.filehandle
        handle.seek(page.dataoffsets[0])
        dtype = page.dtype.newbyteorder(page.parent.byteorder)
        for y in range(0, height, band_height):
            rows = min(band_height, height - y)
            data = handle.read(rows * row_bytes)
            pixels = np.frombuffer(data, dtype=dtype).reshape(rows, width, channels)
            yield y, 0, *luminance(pixels.astype(page.dtype, copy=False))
        return

    # The codec's allocation unit is a tile or strip. Do not call page.asarray(),
    # which would assemble all decoded segments into an additional RGB frame.
    for segment, (_, _, y, x, _), (_, rows, cols, _) in page.segments(maxworkers=1, buffersize=1):
        rows, cols = min(rows, height - y), min(cols, width - x)
        for offset in range(0, rows, band_height):
            length = min(band_height, rows - offset)
            if segment is None:
                shape = (length, cols)
                valid = np.zeros(shape, bool) if channels == 4 else None
                yield y + offset, x, np.zeros(shape, page.dtype), valid
            else:
                yield y + offset, x, *luminance(segment[0, offset:offset + length, :cols])
        del segment  # Release the decoded RGB block before the iterator decodes its successor.


def _reduce_axis(block, start, source_size, target_size):
    """Return this block's area-weighted contribution to global pixel bins along axis 0."""
    if source_size == target_size:
        return start, block
    length = len(block)
    first = start * target_size // source_size
    stop = ((start + length) * target_size + source_size - 1) // source_size
    edges = np.clip(np.arange(first, stop + 1) * (source_size / target_size) - start, 0, length)
    whole = edges.astype(np.intp)
    integral = np.empty((length + 1, block.shape[1]), np.float64)
    integral[0] = 0
    np.cumsum(block, axis=0, dtype=np.float64, out=integral[1:])
    sums = integral[whole] + (edges - whole)[:, None] * block[np.minimum(whole, length - 1)]
    return first, np.diff(sums, axis=0) * (target_size / source_size)


def _proxy_plane(page, edge):
    """Area-average scanline bands, including fractional rows crossing band edges."""
    h, w, channels = validate_page(page)
    return _reduce_blocks(_gray_blocks(page), h, w, edge, channels == 4)


def _reduce_blocks(blocks, h, w, edge, has_alpha):
    scale = min(1., edge / max(h, w))
    ph, pw = max(1, round(h * scale)), max(1, round(w * scale))
    reduced = np.zeros((ph, pw), np.float32)
    coverage = np.zeros_like(reduced) if has_alpha else None

    def accumulate(target, gray, x, y):
        if gray.shape[1] == w:
            left = 0
            narrow = cv2.resize(gray.astype(np.float32), (pw, len(gray)), interpolation=cv2.INTER_AREA)
        else:
            left, transposed = _reduce_axis(gray.T, x, w, pw)
            narrow = transposed.T
        top, averaged = _reduce_axis(narrow, y, h, ph)
        rows, cols = averaged.shape
        target[top:top + rows, left:left + cols] += averaged

    for y, x, gray, valid in blocks:
        accumulate(reduced, gray, x, y)
        if coverage is not None:
            accumulate(coverage, valid, x, y)
    return np.rint(reduced, out=reduced), coverage


class LuminanceReader:
    """Cache small SIFT proxies and keep a byte-limited LRU of native luminance."""

    def __init__(self, paths, *, proxy_edge=1600, max_bytes=1_200_000_000, timings=None):
        if proxy_edge < 1 or max_bytes < 0:
            raise ValueError("Invalid luminance reader size")
        self.paths = paths
        self.proxy_edge = proxy_edge
        self.max_bytes = max_bytes
        self.timings = timings
        self._proxies = {}
        self._sizes = {}
        self.proxy_masks = {}
        self._planes = OrderedDict()
        self.bytes = 0
        self.proxy_bytes = 0
        self._lock = Lock()
        self._frame_locks = [Lock() for _ in paths]
        self._codec_condition = Condition()
        self._codec_bytes = 0
        self._active_reads = 0
        if timings is not None:
            for name in ('read_and_luminance_s', 'proxy_reads', 'full_reads',
                         'proxy_bytes', 'full_cache_peak_bytes'):
                timings.setdefault(name, 0)

    @contextmanager
    def _proxy_scratch(self, page):
        if page.is_final and not page.is_tiled:
            yield
            return
        if page.is_tiled:
            pixels = page.tilewidth * page.tilelength
        else:
            pixels = page.imagewidth * min(page.imagelength, page.rowsperstrip)
        decoded = pixels * page.samplesperpixel * page.dtype.itemsize
        reservation = min(_PROXY_CODEC_BUDGET, decoded + max(page.databytecounts))
        # A segment above the budget has exclusive access to decoder scratch.
        with self._codec_condition:
            self._codec_condition.wait_for(lambda: self._codec_bytes + reservation <= _PROXY_CODEC_BUDGET)
            self._codec_bytes += reservation
        try:
            yield
        finally:
            with self._codec_condition:
                self._codec_bytes -= reservation
                self._codec_condition.notify_all()

    @contextmanager
    def _reading(self):
        # Count wall time once even when multiple workers decode concurrently.
        if self.timings is None:
            yield
            return
        with self._lock:
            if self._active_reads == 0:
                self._started = perf_counter()
            self._active_reads += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_reads -= 1
                if self._active_reads == 0:
                    self.timings['read_and_luminance_s'] += perf_counter() - self._started

    def source_size(self, index):
        with self._frame_locks[index]:
            if index not in self._sizes:
                with self._reading(), tifffile.TiffFile(self.paths[index]) as source:
                    h, w, _ = validate_page(source.pages[0])
                    self._sizes[index] = (w, h)
            return self._sizes[index]

    def get_proxy(self, index):
        """Return an 8-bit contrast-stretched proxy, never decoding a full luminance plane."""
        with self._frame_locks[index]:
            if index in self._proxies:
                return self._proxies[index]
            with self._reading():
                raw = self._cached(index)
                if raw is None:
                    with tifffile.TiffFile(self.paths[index]) as source:
                        page = source.pages[0]
                        h, w, _ = validate_page(page)
                        with self._proxy_scratch(page):
                            reduced, coverage = _proxy_plane(page, self.proxy_edge)
                    if self.timings is not None:
                        with self._lock:
                            self.timings['proxy_reads'] += 1
                else:
                    plane, valid = raw
                    h, w = plane.shape
                    rows = max(1, 262144 // w)
                    blocks = ((y, 0, plane[y:y+rows], None if valid is None else valid[y:y+rows])
                              for y in range(0, h, rows))
                    reduced, coverage = _reduce_blocks(blocks, h, w, self.proxy_edge, valid is not None)
                valid = None if coverage is None else coverage >= 1 - 1e-5
                samples = reduced if valid is None else reduced[valid]
                low, high = np.percentile(samples, [1, 99.8]) if samples.size else (0, 1)
                gain = 240 / max(high - low, 1)
                proxy = cv2.convertScaleAbs(reduced, alpha=gain, beta=-low * gain)
                if valid is not None:
                    proxy[~valid] = 0
                    self.proxy_masks[index] = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8))
                self._sizes[index] = (w, h)
                self._proxies[index] = proxy
                with self._lock:
                    self.proxy_bytes += proxy.nbytes
                    if index in self.proxy_masks:
                        self.proxy_bytes += self.proxy_masks[index].nbytes
                    if self.timings is not None:
                        self.timings['proxy_bytes'] = self.proxy_bytes
                return proxy

    def _cached(self, key):
        with self._lock:
            plane = self._planes.get(key)
            if plane is not None:
                self._planes.move_to_end(key)
            return plane

    def _retain(self, key, plane, valid):
        size = plane.nbytes + (valid.nbytes if valid is not None else 0)
        if size <= self.max_bytes:
            with self._lock:
                while self.bytes + size > self.max_bytes:
                    old_plane, old_valid = self._planes.popitem(last=False)[1]
                    self.bytes -= old_plane.nbytes + (old_valid.nbytes if old_valid is not None else 0)
                self._planes[key] = (plane, valid)
                self.bytes += size
                if self.timings is not None:
                    self.timings['full_cache_peak_bytes'] = max(
                        self.bytes, self.timings['full_cache_peak_bytes'])
        return plane, valid

    def get_full_raw(self, index, *, with_coverage=False):
        """Read native luminance, optionally with the TIFF's valid-pixel mask."""
        result = self._read_full(index)
        return result if with_coverage else result[0]

    def _read_full(self, index):
        with self._frame_locks[index]:
            plane = self._cached(index)
            if plane is not None:
                return plane
            with self._reading(), tifffile.TiffFile(self.paths[index]) as source:
                page = source.pages[0]
                h, w, channels = validate_page(page)
                self._sizes[index] = (w, h)
                plane = np.empty((h, w), page.dtype)
                valid = np.empty((h, w), bool) if channels == 4 else None
                for y, x, block, coverage in _gray_blocks(page):
                    rows, cols = block.shape
                    plane[y:y + rows, x:x + cols] = block
                    if valid is not None:
                        valid[y:y + rows, x:x + cols] = coverage
            if self.timings is not None:
                with self._lock:
                    self.timings['full_reads'] += 1
            return self._retain(index, plane, valid)

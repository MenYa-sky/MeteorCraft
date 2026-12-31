"""Bounded, lossless intermediate storage and TIFF strip scheduling for a single export worker."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import tifffile


def _check(cancel):
    if cancel and cancel():
        raise InterruptedError("全景编码已取消")


def _parallel(encoder, original, timings):
    def segments(source, page, rows, tile, dtype, profile, target, cancel, converter):
        from meteor_align.performance import workers

        # Preserve the engine's tiled / associated-alpha / endian conversion paths.
        size = rows * page.shape[1] * 8
        straight = (not tile and page.dtype == np.uint16 and page.shape[2] == 4
                    and page.extrasamples == (2,) and page.is_contiguous
                    and np.dtype(page.parent.byteorder + "u2").isnative)
        count = 1
        if (straight and size <= 8 * 1024**2 and page.shape[0] > 3 * rows
                and not (page.is_memmappable and profile == target and dtype == np.uint16)):
            try:
                count = workers(max(32 * 1024**2, size * 4), limit=4)
            except OSError:
                pass
        if count <= 1:
            yield from original(source, page, rows, tile, dtype, profile, target, cancel, converter)
            return

        encode = encoder.require_codec("LZW").lzw_encode
        pending = deque()
        timings["lzw_threads"] = count
        timings["lzw_wait_s"] = 0.
        timings["strips"] = 0

        def take():
            _check(cancel)
            start = perf_counter()
            data = pending.popleft().result()
            timings["lzw_wait_s"] += perf_counter() - start
            return data

        # The producer alone owns the ICC transform and OpenCL queue. Each
        # submitted block owns its bytes until the ordered consumer drains it.
        blocks = encoder._source_blocks(source, page, rows=rows)
        with closing(blocks), ThreadPoolExecutor(max_workers=count, thread_name_prefix="lzw") as pool:
            try:
                for _, _, pixels in blocks:
                    _check(cancel)
                    if profile == target and dtype == np.uint16:
                        encoded = pixels.copy()
                    else:
                        encoded = np.empty(pixels.shape, dtype=dtype)
                        encoder._encode_block(pixels, encoded, profile, target, None, converter)
                    pending.append(pool.submit(encode, encoded))
                    timings["strips"] += 1
                    if len(pending) == count:
                        yield take()
                while pending:
                    yield take()
            finally:
                for future in pending:
                    future.cancel()
    return segments


def _use_ram(size, framed=None):
    from meteor_align.render_resources import available_memory
    from meteor_align.storage import config

    if config().get("performance_mode") == "eco":
        return False
    try:
        free = available_memory() or 0
    except OSError:
        return False
    sizes = (size,) if framed is None else (size, framed)
    needs = [w * h * 8 + 4_000_000 for w, h in sizes]
    return max(needs) <= 2_000_000_000 and sum(needs) <= free // 6


def sample_frame(raw, output, spec, wrap, cancelled, before_band):
    """Use the pinned sampling windows. Only the consumer writes the output."""
    from meteor_align import desktop_framing as framing, performance

    size = output.shape[1::-1]
    source_size = raw.shape[1::-1]
    width, height = size
    try:
        lanes = performance.workers(192 * 1024**2, limit=4)
    except OSError:
        lanes = 1

    def fetch(box):
        l, t, r, b = box
        return raw[t:b, l:r]

    def tile(box):
        _check(cancelled)
        mx, my = framing.maps(spec, size, box, source_size)
        return framing.sample_windows(fetch, source_size, mx, my, cancelled, wrap)

    pending = deque()

    def store():
        _check(cancelled)
        (l, t, r, b), future = pending.popleft()
        output[t:b, l:r] = future.result()

    from contextlib import nullcontext
    executor = ThreadPoolExecutor(max_workers=lanes, thread_name_prefix="framing") if lanes > 1 else nullcontext()
    with executor as pool:
        try:
            for y in range(0, height, 512):
                _check(cancelled)
                before_band(y)
                for x in range(0, width, 512):
                    box = (x, y, min(width, x+512), min(height, y+512))
                    if pool is None:
                        output[y:box[3], x:box[2]] = tile(box)
                        continue
                    pending.append((box, pool.submit(tile, box)))
                    if len(pending) == lanes:
                        store()
                while pending:
                    store()
        finally:
            for _, future in pending:
                future.cancel()
    _check(cancelled)
    return lanes


class _Canvas:
    """A genuine, seekable straight RGBA16 TIFF in RAM, local to the pinned encoder."""
    def __init__(self, size, bits, timings, renderer, framed=None):
        self.size, self.bits, self.timings = size, bits, timings
        self.fallback, self.band = renderer.publish, renderer.stripe
        self.path = self.buffer = None
        self.framed = framed
        self.raw = self.destination = None

    def __getattr__(self, name):
        return getattr(tifffile, name)

    def TiffFile(self, path, *args, **kwargs):
        if self.buffer is not None and path == self.path:
            self.buffer.seek(0)
            return tifffile.TiffFile(self.buffer, *args, **kwargs)
        return tifffile.TiffFile(path, *args, **kwargs)

    @contextmanager
    def stripe(self, src, first, last, mode="r+"):
        if isinstance(src, np.memmap):
            with self.band(src, first, last, mode) as band:
                yield band
        else:
            yield src[first:last]

    def _allocate(self, size, icc, framed=False):
        w, h = size
        # Match the pinned encoder's input band size for PNG/JPEG. TIFF uses
        # its output strip size, including the different stride for TIFF8.
        if self.bits is None:
            from meteor_align.panorama_encoding import _BLOCK_BYTES
            rows = max(1, _BLOCK_BYTES // (w * 8))
        else:
            rows = max(1, 2 * 1024**2 // (w * 4 * (self.bits // 8)))
        stream = BytesIO()
        tags = dict(metadata=None, resolution=(300, 300)) if framed else {}
        offset, length = tifffile.imwrite(
            stream, shape=(h, w, 4), dtype=np.uint16, photometric="rgb",
            extrasamples="unassalpha", iccprofile=icc, rowsperstrip=rows, returnoffset=True, **tags)
        if length != h * w * 8:
            raise ValueError("原片重算缓冲区大小不符")
        pixels = np.ndarray((h, w, 4), dtype=np.uint16, buffer=stream.getbuffer(), offset=offset)
        return stream, pixels, offset

    def _validate(self, pixels, offset, icc):
        with self.TiffFile(self.path) as tif:
            page = tif.pages[0]
            if (len(tif.pages) != 1 or page.shape != pixels.shape or page.dtype != np.uint16
                    or page.extrasamples != (2,) or page.tags.valueof(34675) != icc
                    or not page.is_contiguous or page.dataoffsets[0] != offset):
                raise ValueError("原片重算 TIFF 或 ICC 核验失败")

    @contextmanager
    def publish(self, final, work, fixed, h, w, cancel, validate, icc):
        _check(cancel)
        if not fixed or (w, h) != self.size or not icc or final.exists() or final.is_symlink():
            raise ValueError("原片重算网格、ICC 或工作路径不符")
        # Reserve both independent buffers before rendering anything. Allocation
        # failure must leave a real source path for the pinned disk writer.
        try:
            stream, pixels, offset = self._allocate(self.size, icc)
            if self.framed:
                _check(cancel)
                self.destination = self._allocate(self.framed, icc, framed=True)
        except MemoryError:
            # Leave the exception handler before entering the fallback so an
            # allocation failure's traceback cannot pin a partially built TIFF.
            stream = pixels = None
        if stream is None:
            with self.fallback(final, work, fixed, h, w, cancel, validate, icc) as stage:
                yield stage
            return
        self.path, self.buffer = Path(final), stream
        self.timings["ram_bytes"] = pixels.nbytes
        if self.framed:
            self.timings["ram_bytes"] += self.destination[1].nbytes
        crop = []
        yield pixels, crop
        _check(cancel)
        if crop != [0, 0, w, h]:
            raise ValueError("原片重算范围不符")
        self._validate(pixels, offset, icc)
        validate()
        _check(cancel)
        if self.framed:
            pixels.flags.writeable = False
            self.raw, self.icc = pixels, icc

    def write_frame(self, source, destination, spec, size, raw_dims, wrap, native):
        if self.raw is None:
            return self.disk_writer(source, destination, spec, size, raw_dims, wrap, native)
        if (source != self.path or tuple(size) != self.framed or tuple(raw_dims) != self.size
                or destination.exists() or destination.is_symlink()):
            raise ValueError("原片重算网格与目标构图不一致")
        stream, pixels, offset = self.destination
        self.timings["frame_threads"] = sample_frame(
            self.raw, pixels, spec, wrap, native.cancelled, lambda _: native.check_space())
        self.raw = self.destination = None
        self.path, self.buffer = destination, stream
        self._validate(pixels, offset, self.icc)
        return destination


@contextmanager
def accelerate(data, dimensions, bits, timings):
    """Only entered by the isolated one-job process. Restore hooks on every exit."""
    from meteor_align import desktop_framing, native29, panorama_encoding as encoder
    from meteor_align.sky_engine import render10

    raw, spec = desktop_framing.unpack(data)
    original = encoder._lzw_segments
    canvas = None
    timings["ram_bytes"] = 0
    output_size = tuple(dimensions)
    framed = output_size if spec else None
    source_size = desktop_framing.raw_size(spec, output_size) if spec else output_size
    if native29.native(raw) and _use_ram(source_size, framed):
        canvas = _Canvas(source_size, bits, timings, render10, framed)
        canvas.disk_writer = desktop_framing.write_framed_tiff
    module = encoder.tifffile
    try:
        if canvas:
            render10.publish, render10.stripe = canvas.publish, canvas.stripe
            encoder.tifffile = canvas
            if framed:
                desktop_framing.write_framed_tiff = canvas.write_frame
        encoder._lzw_segments = _parallel(encoder, original, timings)
        yield
    finally:
        encoder._lzw_segments = original
        if canvas:
            desktop_framing.write_framed_tiff = canvas.disk_writer
            render10.publish, render10.stripe = canvas.fallback, canvas.band
            encoder.tifffile = module
            # A cancelled renderer may still hold ndarray views in traceback frames.
            canvas.buffer = canvas.raw = canvas.destination = None

"""Read visible Hα thumbnails in the background and keep their display copies in memory."""

from collections import OrderedDict
from threading import Event

import cv2
import numpy as np
import tifffile
from PyQt6.QtCore import QObject, QRunnable, Qt, QThreadPool, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap

from meteor_align.ha_image import _validate
from meteor_align.image_input import associated_alpha, unpremultiply

from .ha_jobs import file_signature


_THUMBNAIL_SIZE = (352, 190)
_CACHE_LIMIT = 64


def _sample_grid(path, cancelled):
    """Sample the red or mono channel and coverage without a full-size display copy."""
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        _validate(page, "ha")
        width, height = page.imagewidth, page.imagelength
        scale = min(1., 2 * _THUMBNAIL_SIZE[0] / width, 2 * _THUMBNAIL_SIZE[1] / height)
        nx, ny = max(1, round(width * scale)), max(1, round(height * scale))
        xs = ((np.arange(nx) + .5) * width / nx).astype(np.intp)
        ys = ((np.arange(ny) + .5) * height / ny).astype(np.intp)
        samples = np.zeros((ny, nx, 2), dtype=page.dtype)
        maximum = np.iinfo(page.dtype).max

        def copy(destination, source):
            destination[..., 0] = source[..., 0]
            destination[..., 1] = source[..., -1] if page.extrasamples else maximum

        if page.is_memmappable:
            pixels = tifffile.memmap(path, page=0, mode="r")
            try:
                selected = pixels[ys[:, None], xs]
                copy(samples, selected[..., None] if pixels.ndim == 2 else selected)
            finally:
                pixels._mmap.close()
        else:
            for segment, (_, _, top, left, _), (_, rows, cols, _) in page.segments(
                maxworkers=1, buffersize=8 * 1024**2
            ):
                if cancelled():
                    raise InterruptedError
                if segment is None:
                    continue
                y0, y1 = ys.searchsorted((top, top + rows))
                x0, x1 = xs.searchsorted((left, left + cols))
                if x0 < x1 and y0 < y1:
                    selected = segment[0, ys[y0:y1, None] - top, xs[x0:x1] - left]
                    copy(samples[y0:y1, x0:x1], selected)
        if associated_alpha(page):
            unpremultiply(samples)
        if int(page.photometric) == 0:
            samples[..., 0] = maximum - samples[..., 0]
        samples[..., 0][samples[..., 1] == 0] = 0
    return samples[..., 0].astype(np.float32), samples[..., 1].astype(np.float32) / maximum, (width, height)


def _opened(gray, valid, radius):
    """Remove bright structures narrower than the footprint, ignoring transparent pixels."""
    diameter = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    eroded = cv2.erode(np.where(valid, gray, np.float32(65536)), kernel)
    return cv2.dilate(np.where(valid, eroded, np.float32(-1)), kernel)


def _noise_level(gray, valid):
    pairs = valid[:, 1:] & valid[:, :-1]
    deltas = np.diff(gray, axis=1)[pairs]
    if not deltas.size:
        pairs = valid[1:] & valid[:-1]
        deltas = np.diff(gray, axis=0)[pairs]
    if not deltas.size:
        return .5
    return max(.5, float(np.median(np.abs(deltas - np.median(deltas)))) * 1.048)


def _sky_residual(diffuse, valid):
    """Estimate a shallow sky plane from the lower envelope of the covered field."""
    height, width = diffuse.shape
    rows = slice(None, None, max(1, height // 24))
    cols = slice(None, None, max(1, width // 40))
    covered = valid[rows, cols]
    if covered.sum() < 12:
        return diffuse - np.median(diffuse[valid])
    y, x = np.broadcast_arrays(np.linspace(-1, 1, height)[:, None], np.linspace(-1, 1, width))
    coordinates = np.column_stack((x[rows, cols][covered], y[rows, cols][covered], np.ones(covered.sum())))
    levels = diffuse[rows, cols][covered]
    keep = np.ones(levels.size, dtype=bool)
    for _ in range(3):
        coefficients, _, rank, _ = np.linalg.lstsq(coordinates[keep], levels[keep], rcond=None)
        if rank < 3:
            return diffuse - np.median(diffuse[valid])
        residual = levels - coordinates @ coefficients
        keep = residual <= np.percentile(residual, 65)
    residual = diffuse - np.float32(coefficients[0]) * x - np.float32(coefficients[1]) * y
    return (residual - np.percentile(residual[valid], 35)).astype(np.float32)


def _emission(gray, coverage):
    """Estimate coherent diffuse emission for the card, in scanner sample units."""
    valid = coverage > .05
    if not valid.any():
        return np.zeros_like(gray)
    noise = _noise_level(gray, valid)
    radius = max(3, round(min(gray.shape) * .035))
    starless = _opened(gray, valid, radius)
    compact = valid & (gray - _opened(gray, valid, 2) > 8 * noise)
    if compact.any():
        wide = _opened(gray, valid, radius * 3)
        halo = cv2.dilate(compact.astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
        blend = cv2.GaussianBlur(halo.astype(np.float32), (0, 0), max(1., radius / 3))
        blend[halo != 0] = 1.
        starless += blend * (wide - starless)
    weight = np.where(valid, coverage, 0.)
    total = cv2.GaussianBlur(weight, (0, 0), 1.5)
    diffuse = cv2.GaussianBlur(starless * weight, (0, 0), 1.5)
    np.divide(diffuse, total, out=diffuse, where=total > 0)
    residual = _sky_residual(diffuse, valid)
    return np.where(valid, np.maximum(residual - 2 * noise, 0.), 0.)


def _thumbnail_images(path, cancelled):
    gray, coverage, (width, height) = _sample_grid(path, cancelled)
    if cancelled():
        raise InterruptedError
    emission = _emission(gray, coverage)
    scale = min(1., _THUMBNAIL_SIZE[0] / width, _THUMBNAIL_SIZE[1] / height)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    alpha = cv2.resize(coverage, size, interpolation=cv2.INTER_AREA)
    signal = cv2.resize(emission * coverage, size, interpolation=cv2.INTER_AREA)
    np.divide(signal, alpha, out=signal, where=alpha > 0)
    positive = signal[signal > 0]
    if positive.size:
        white = max(1., float(np.percentile(positive, 98)))
        signal = np.minimum(1., np.arcsinh(4 * signal / white) / np.arcsinh(4.))

    def image(rgb):
        pixels = np.ascontiguousarray(np.rint(255 * np.dstack((rgb, alpha))), dtype=np.uint8)
        return QImage(pixels.data, size[0], size[1], pixels.strides[0], QImage.Format.Format_RGBA8888).copy()

    red = np.array([1., .22, .16], dtype=np.float32)
    luma = float(red @ [.2126, .7152, .0722])
    muted = .28 * (.90 * luma + .10 * red)
    return image(signal[..., None] * red), image(signal[..., None] * muted)


class _ThumbnailResult(QObject):
    finished = pyqtSignal(object, object)


class _ThumbnailRead(QRunnable):
    def __init__(self, key, cancelled, stopped):
        super().__init__()
        self.key = key
        self.result = _ThumbnailResult()
        self.cancelled = cancelled
        self.stopped = stopped

    def run(self):
        path, signature = self.key

        def cancelled():
            return self.cancelled.is_set() or self.stopped.is_set()

        images = None
        try:
            if not cancelled() and file_signature(path) == list(signature):
                images = _thumbnail_images(path, cancelled)
                if file_signature(path) != list(signature):
                    images = None
        except Exception:
            images = None
        if not self.stopped.is_set():
            self.result.finished.emit(self.key, images)


class ThumbnailLoader(QObject):
    """Load at most one visible thumbnail at a time and deliver pixmaps on the UI thread."""

    ready = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cache = OrderedDict()
        self._visible = ()
        self._pending = []
        self._active = None
        self._stopped = Event()
        self.destroyed.connect(self._stopped.set)

    def get(self, key):
        if key in self._cache:
            self._cache.move_to_end(key)
        return self._cache.get(key)

    def failed(self, key):
        return key in self._cache and self._cache[key] is None

    def set_visible(self, keys):
        keys = tuple(dict.fromkeys(keys))
        if keys == self._visible:
            return
        previous = self._visible
        self._visible = keys
        active_key = None
        if self._active is not None:
            key, cancel = self._active
            if key not in keys:
                cancel.set()
            if not cancel.is_set():
                active_key = key
        for key in keys:
            if self.failed(key) and key not in previous:
                del self._cache[key]
        self._pending = [key for key in keys if key != active_key and key not in self._cache]
        self._start_next()

    def _start_next(self):
        if self._active is not None or not self._pending:
            return
        key = self._pending.pop(0)
        cancel = Event()
        self._active = key, cancel
        reader = _ThumbnailRead(key, cancel, self._stopped)
        reader.result.finished.connect(self._finished, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(reader)

    @pyqtSlot(object, object)
    def _finished(self, key, images):
        _, cancel = self._active
        self._active = None
        if not cancel.is_set() and key in self._visible:
            self._cache[key] = tuple(QPixmap.fromImage(image) for image in images) if images else None
            while len(self._cache) > _CACHE_LIMIT:
                self._cache.popitem(last=False)
            self.ready.emit(key)
        self._start_next()

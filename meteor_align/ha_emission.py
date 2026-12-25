"""Extract diffuse excess in the encoded intensity space of a finished Hα TIFF."""
from .i18n import tr
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import ndimage


def _check(cancelled):
    if cancelled and cancelled():
        raise InterruptedError(tr('已取消 Hα 处理'))


def _proxy(pixels, cancelled, *, rgb_peak=False):
    """Area averages exclude transparent pixels; only one source stripe is converted."""
    h, w = pixels.shape[:2]
    stride = max(1, (max(h, w) + 1535) // 1536)
    ph, pw = (h + stride - 1) // stride, (w + stride - 1) // stride
    image = np.empty((ph, pw), np.float32)
    coverage = np.ones_like(image)
    channel = pixels if pixels.ndim == 2 else pixels[..., 0]
    alpha = pixels[..., -1] if pixels.ndim == 3 and pixels.shape[-1] in (2, 4) else None
    maximum = float(np.iinfo(pixels.dtype).max)
    rows = max(1, min(128, 1_000_000 // max(w * stride, 1)))
    for start in range(0, ph, rows):
        _check(cancelled)
        end = min(ph, start + rows)
        region = slice(start * stride, min(h, end * stride))
        stripe = channel[region]
        if rgb_peak:
            # A pair of vectorized maxima avoids a channel reduction per native pixel.
            stripe = np.maximum(stripe, pixels[region, :, 1])
            np.maximum(stripe, pixels[region, :, 2], out=stripe)
        values = stripe.astype(np.float32) / maximum
        size = pw, end - start
        if alpha is not None:
            weight = alpha[region].astype(np.float32) / maximum
            values *= weight
            coverage[start:end] = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
        image[start:end] = cv2.resize(values, size, interpolation=cv2.INTER_AREA)
    if alpha is not None:
        np.divide(image, coverage, out=image, where=coverage > 0)
    return image, coverage


def _basis(x, y):
    return np.column_stack((np.ones_like(x), x, y, x * x, x * y, y * y))


def _local_floor(residual_grid, shape):
    """Model non-polynomial gradients, continuing their slopes across frame edges."""
    good = np.isfinite(residual_grid)
    if min(good.shape) < 4 or np.count_nonzero(good) < 16:
        return 0.
    nearest = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
    grid = residual_grid[tuple(nearest)]
    # Odd reflection extends a ramp. Edge replication would leave a bright strip
    # at the outer edge of a monotonic gradient after the opening operation.
    pad = 5
    extended = np.pad(grid, pad, mode='reflect', reflect_type='odd')
    quiet = cv2.medianBlur(extended, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    local = cv2.morphologyEx(quiet, cv2.MORPH_OPEN, kernel)
    local = cv2.GaussianBlur(local, (3, 3), .6)
    h, w = shape
    ny, nx = good.shape
    sx = (np.arange(w) + .5) * nx / w + pad - .5
    sy = (np.arange(h) + .5) * ny / h + pad - .5
    ix, iy = sx.astype(np.intp), sy.astype(np.intp)
    fx, fy = (sx - ix).astype(np.float32), (sy - iy).astype(np.float32)[:, None]
    rows = (1 - fx) * local[:, ix] + fx * local[:, ix+1]
    return (1 - fy) * rows[iy] + fy * rows[iy+1]


def _surface(shape, valid, image, samples, source_shape, quantum, cancelled):
    """Fit a low-order sky surface to sky-cell medians, rejecting bright nebulosity."""
    h, w = shape
    cell = max(8, (max(h, w) + 23) // 24)
    ny, nx = (h + cell - 1) // cell, (w + cell - 1) // cell
    ye = np.linspace(0, h, ny+1, dtype=np.intp)
    xe = np.linspace(0, w, nx+1, dtype=np.intp)
    sigmas = np.full((ny, nx), np.nan, np.float32)
    anchors = []
    cells = []
    for j in range(ny):
        _check(cancelled)
        for i in range(nx):
            x0, y0 = xe[i], ye[j]
            window = np.s_[y0:ye[j+1], x0:xe[i+1]]
            tile, good = image[window], valid[window]
            if not good.any():
                continue
            yy, xx = np.nonzero(good)
            anchors.append(((x0 + np.median(xx) + .5) / w,
                            (y0 + np.median(yy) + .5) / h,
                            np.median(tile[good])))
            cells.append((j, i))
            # The mixed second difference cancels both planar gradients and offsets.
            complete = good[1:, 1:] & good[:-1, 1:] & good[1:, :-1] & good[:-1, :-1]
            if np.count_nonzero(complete) >= 8:
                detail = (tile[1:, 1:] - tile[:-1, 1:]) - (tile[1:, :-1] - tile[:-1, :-1])
                sigmas[j, i] = np.median(np.abs(detail[complete])) / 1.349
    present = np.isfinite(sigmas)
    if present.any():
        nearest = ndimage.distance_transform_edt(~present, return_distances=False, return_indices=True)
        sigmas = sigmas[tuple(nearest)]
    else:
        sigmas.fill(0)
    noise = cv2.resize(sigmas, (w, h), interpolation=cv2.INTER_LINEAR)
    if not anchors:
        return np.ones_like(image), noise
    x, y, levels = np.array(anchors).T
    design = _basis(x - .5, y - .5)
    terms = 1
    for n in (6, 3):
        if len(x) >= 2*n and np.linalg.cond(design[:, :n]) < 300:
            terms = n
            break
    design = design[:, :terms]
    weights = np.ones_like(levels)
    for _ in range(12):
        factors = np.sqrt(weights)
        coeff = np.linalg.lstsq(design * factors[:, None], levels * factors, rcond=None)[0]
        residual = levels - design @ coeff
        # Fit a lower quantile of cell medians. A bright outlier cannot dominate the fit.
        weights = np.where(residual > 0, .15, .85) / np.maximum(
            np.abs(residual), max(quantum * .25, float(np.median(sigmas)) / cell))
    coeff = np.pad(coeff, (0, 6 - terms))
    xx = (np.arange(w, dtype=np.float32)[None, :] + .5) / w - .5
    yy = (np.arange(h, dtype=np.float32)[:, None] + .5) / h - .5
    a, b, c, d, e, f = coeff.astype(np.float32)
    floor = a + xx * (b + d * xx + e * yy) + yy * (c + f * yy)
    mesh = np.full((ny, nx), np.nan, np.float32)
    mesh[tuple(np.asarray(cells).T)] = levels - design @ coeff[:terms]
    floor += _local_floor(mesh, shape)

    # An explicit empty-sky reference fixes the pedestal. Distributed references
    # can also correct the fitted slopes without requiring a known transfer curve.
    manual = []
    sh, sw = source_shape
    for sx, sy in samples:
        if not (0 <= sx < sw and 0 <= sy < sh):
            continue
        ix, iy = min(w-1, int((sx+.5)*w/sw)), min(h-1, int((sy+.5)*h/sh))
        if not valid[iy, ix]:
            continue
        box = np.s_[max(0, iy-3):iy+4, max(0, ix-3):ix+4]
        delta = (image[box] - floor[box])[valid[box]]
        manual.append((xx[0, ix], yy[iy, 0], np.median(delta)))
    if manual:
        mx, my, delta = np.asarray(manual).T
        plane = _basis(mx, my)[:, :3]
        if len(delta) >= 3 and np.linalg.cond(plane) < 30:
            a, b, c = np.linalg.lstsq(plane, delta, rcond=None)[0].astype(np.float32)
            floor += a + b * xx + c * yy
        else:
            floor += np.median(delta)
    return np.clip(floor, 0, 1), noise


def _fill_holes(values, known):
    """Normalized image pyramid interpolates unknown cores from surviving surroundings."""
    moments = values * known
    weights = known.astype(np.float32)
    pyramid = []
    while max(weights.shape) > 2 and len(pyramid) < 8:
        pyramid.append((moments, weights))
        moments, weights = cv2.pyrDown(moments), cv2.pyrDown(weights)
    filled = moments / np.maximum(weights, 1e-7)
    for moments, weights in reversed(pyramid):
        diffuse = cv2.pyrUp(filled, dstsize=weights.shape[::-1])
        # Trust fine scale only where some of its neighbours remain known.
        mix = np.minimum(weights * 3., 1.)
        filled = diffuse * (1 - mix) + mix * (moments / np.maximum(weights, 1e-7))
    return filled


_DIRECTIONS = np.linspace(0., 2*np.pi, 12, endpoint=False)


def _ring(image, xs, ys, radius):
    h, w = image.shape
    dx = np.rint(radius * np.cos(_DIRECTIONS)).astype(np.intp)
    dy = np.rint(radius * np.sin(_DIRECTIONS)).astype(np.intp)
    return image[np.clip(ys[:, None] + dy, 0, h-1), np.clip(xs[:, None] + dx, 0, w-1)]


def _star_mask(image, noise, valid, quantum, cancelled, *, minimum_peak=0.):
    """Seek compact 2D peaks, then follow coherent radial wings of each detection."""
    smoothed = cv2.GaussianBlur(image, (0, 0), .85)
    maxima = cv2.dilate(smoothed, np.ones((5, 5), np.uint8))
    # Take one coordinate per contiguous maximum, including quantized plateaus.
    candidates = valid & (smoothed >= maxima) & (smoothed > np.maximum(2*noise, max(quantum, minimum_peak)))
    count, _, _, centers = cv2.connectedComponentsWithStats(candidates.astype(np.uint8))
    mask = np.zeros(image.shape, np.uint8)
    if count == 1:
        return mask
    xs, ys = np.rint(centers[1:]).astype(np.intp).T
    peak = smoothed[ys, xs]
    local_noise = noise[ys, xs]
    surrounds = np.quantile(_ring(smoothed, xs, ys, 4), .83, axis=1)
    amplitude = peak - surrounds
    bright = peak > .6
    if bright.any():
        wider = np.quantile(_ring(smoothed, xs[bright], ys[bright], 9), .83, axis=1)
        amplitude[bright] = np.maximum(amplitude[bright], peak[bright] - wider)
    stars = amplitude > np.maximum.reduce((2.8 * local_noise, .18 * peak,
                                            np.full_like(peak, 1.5 * quantum)))
    xs, ys, peak, local_noise = xs[stars], ys[stars], peak[stars], local_noise[stars]
    # Stop at the first ring where most directions cease to decline. This avoids
    # growing a halo along a filament or across a gradient in a crowded field.
    radii = np.full(len(xs), 3)
    growing = np.arange(len(xs))
    for inner, outer in ((2, 5), (4, 8), (7, 12), (11, 18), (16, 26), (24, 36)):
        _check(cancelled)
        if not len(growing):
            break
        xx, yy = xs[growing], ys[growing]
        drop = _ring(smoothed, xx, yy, inner) - _ring(smoothed, xx, yy, outer)
        falloff = np.quantile(drop, .25, axis=1)
        threshold = np.maximum(.25 * local_noise[growing], .0015 * peak[growing] + quantum * .25)
        growing = growing[falloff > threshold]
        radii[growing] = outer
    for radius in np.unique(radii):
        select = radii == radius
        seeds = np.zeros_like(mask)
        seeds[ys[select], xs[select]] = 1
        size = 2 * int(radius) + 1
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask |= cv2.dilate(seeds, disk)
    return mask


def prepare_star_protection(pixels, cancelled=None):
    """Return a soft source-coordinate protection map for bright broadband stars."""
    _check(cancelled)
    image, coverage = _proxy(pixels, cancelled, rgb_peak=True)
    valid = coverage > .1
    if not valid.any():
        return np.zeros_like(image)
    # Estimate the continuum on a coarser grid to keep the PSF and its wings.
    h, w = image.shape
    coarse_size = max(1, w // 8), max(1, h // 8)
    low = cv2.resize(image, coarse_size, interpolation=cv2.INTER_AREA)
    weights = cv2.resize(coverage, coarse_size, interpolation=cv2.INTER_AREA)
    low = cv2.GaussianBlur(low * weights, (0, 0), 2.5)
    weights = cv2.GaussianBlur(weights, (0, 0), 2.5)
    background = cv2.resize(low / np.maximum(weights, 1e-6), (w, h))
    high = image - background
    quantum = 1. / np.iinfo(pixels.dtype).max
    noise = max(quantum, float(np.median(np.abs(high[valid] - np.median(high[valid])))) * 1.4826)
    minimum_peak = max(.012, float(np.quantile(high[valid], .97)), 4 * noise)
    stars = _star_mask(high, np.full_like(image, noise), valid, quantum, cancelled,
                       minimum_peak=minimum_peak)
    _check(cancelled)
    return cv2.GaussianBlur(stars.astype(np.float32), (0, 0), .9)


@dataclass
class Emission:
    source_shape: tuple
    floor: np.ndarray
    unprotected: np.ndarray
    diffuse: np.ndarray
    raw_support: np.ndarray
    clean_support: np.ndarray
    threshold: np.ndarray
    peak: float
    separation: float = .5

    def with_separation(self, separation):
        """Derive sampling maps without refitting the cached sky or stellar masks."""
        separation = float(np.clip(separation, 0., 1.))
        if separation == self.separation:
            return self
        t = min(1., 2 * separation)

        def support(smoothed):
            if t == 1:
                return np.maximum(smoothed - self.threshold, 0.)
            return np.maximum(smoothed + (1-t) * self.floor - t * self.threshold, 0.)

        if separation >= .5 and self.separation >= .5:
            return replace(self, separation=separation)
        return replace(self, separation=separation, unprotected=support(self.raw_support),
                       diffuse=support(self.clean_support))

    def sample(self, x, y, raw, protection):
        if self.separation >= 1.:
            return np.zeros_like(raw, dtype=np.float32)
        sh, sw = self.source_shape
        h, w = self.floor.shape
        px = np.clip((np.asarray(x) + .5) * (w / sw) - .5, 0, w-1)
        py = np.clip((np.asarray(y) + .5) * (h / sh) - .5, 0, h-1)
        ix, iy = px.astype(np.intp), py.astype(np.intp)
        jx, jy = np.minimum(ix + 1, w-1), np.minimum(iy + 1, h-1)
        fx, fy = (px - ix).astype(np.float32), (py - iy).astype(np.float32)

        def interpolate(grid):
            upper = grid[iy, ix] * (1-fx) + grid[iy, jx] * fx
            lower = grid[jy, ix] * (1-fx) + grid[jy, jx] * fx
            return upper * (1-fy) + lower * fy

        signal = interpolate(self.diffuse) if protection else interpolate(self.unprotected)
        if 0 < protection < 1:
            signal += (1-protection) * (interpolate(self.unprotected) - signal)
        # Never paint beyond source structure, even if its support map was downscaled.
        floor = interpolate(self.floor)
        if self.separation < .5:
            t = 2 * self.separation
            remaining = np.maximum(raw - t * floor, 0.)
            # Release native detail as well as sky, retaining the protected star cap.
            capped = np.minimum(remaining, signal)
            if t == 0 and protection == 0:
                return np.clip(raw, 0., 1.).astype(np.float32)
            return np.clip(capped + (1-t)*(1-protection)*(remaining-capped), 0., 1.).astype(np.float32)
        automatic = np.minimum(np.maximum(raw - floor, 0.), signal).astype(np.float32)
        if self.separation == .5:
            return automatic
        return np.maximum(automatic - (2*self.separation-1)**1.5 * self.peak, 0.)


def prepare_emission(pixels, sky, samples=(), cancelled=None, *, separation=.5):
    """Build source-coordinate maps shared by every preview/export sampling block."""
    _check(cancelled)
    image, coverage = _proxy(pixels, cancelled)
    h, w = image.shape
    if sky is None:
        sky = np.ones_like(image)
    else:
        sky = cv2.resize(np.asarray(sky, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    valid = (coverage > .1) & (sky >= .5)
    quantum = 1. / np.iinfo(pixels.dtype).max
    floor, noise = _surface(image.shape, valid, image, () if samples is None else samples,
                            pixels.shape[:2], quantum, cancelled)
    residual = image - floor
    if not valid.all():
        residual = _fill_holes(residual, valid)
    stars = _star_mask(residual, noise, valid, quantum, cancelled)
    _check(cancelled)
    clean = _fill_holes(residual, valid & (stars == 0)) if stars.any() else residual
    # The smoothed residual must rise above the local noise of the analysis image.
    # Keep the result in the input tone scale; independent normalization would
    # promote tiny noise in a blank frame to a strong red layer.
    threshold = np.maximum(.85 * noise, quantum * .8)
    _check(cancelled)
    raw_support = cv2.GaussianBlur(residual, (0, 0), 1.25)
    clean_support = cv2.GaussianBlur(clean, (0, 0), 1.25) if clean is not residual else raw_support
    unprotected = np.maximum(raw_support - threshold, 0.)
    diffuse = np.maximum(clean_support - threshold, 0.)
    peak = max(unprotected.max(where=valid, initial=0.), diffuse.max(where=valid, initial=0.))
    return Emission(pixels.shape[:2], floor, unprotected, diffuse, raw_support, clean_support,
                    threshold, float(peak) or 1.).with_separation(separation)

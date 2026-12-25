"""Conservative sky weights in the native orientation of a narrowband or RGB image."""
from .i18n import tr
import cv2
import numpy as np

from . import sky_segment


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError(tr("已取消 Hα 天空识别"))


def _thumbnail(pixels, cancelled):
    """Area-average all channels in short native strips, including strided inputs."""
    height, width = pixels.shape[:2]
    scale = min(1., 960 / max(height, width))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    has_alpha = pixels.ndim == 3 and pixels.shape[2] in (2, 4)
    if (w, h) == (width, height) and not has_alpha:
        return np.asarray(pixels)
    small = np.empty((h, w) + pixels.shape[2:], pixels.dtype.newbyteorder('='))
    # The native strip boundaries are rounded to the closest pixel edge.
    # Keep OpenCV's conversion of non-native or strided TIFF data bounded.
    rows = max(1, round(192 * h / height))
    for start in range(0, h, rows):
        _check(cancelled)
        end = min(h, start + rows)
        block = pixels[round(start * height / h):round(end * height / h)]
        if has_alpha:
            # Filter signal and coverage together so RGB hidden in holes cannot enter the sky model.
            weighted = block.astype(np.float32)
            weighted[..., :-1] *= weighted[..., -1:]
            reduced = cv2.resize(weighted, (w, end - start), interpolation=cv2.INTER_AREA)
            np.divide(reduced[..., :-1], reduced[..., -1:], out=reduced[..., :-1], where=reduced[..., -1:] > 0)
            small[start:end] = np.rint(reduced)
        else:
            small[start:end] = cv2.resize(np.ascontiguousarray(block, dtype=small.dtype),
                                          (w, end - start), interpolation=cv2.INTER_AREA)
    return small


def _star_density(light, valid):
    # Compact positive maxima above the local noise and pedestal. Measuring
    # this on the area average retains native star flux in wide panoramas.
    residual = light - cv2.medianBlur(light, 5)
    noise = cv2.GaussianBlur(abs(residual), (0, 0), 6)
    peak = (residual > np.maximum.reduce((4 * noise, .025 * light,
                                          np.full_like(light, .008))))
    peak &= residual >= cv2.dilate(residual, np.ones((5, 5), np.uint8))
    peak &= cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    radius = max(3., min(valid.shape) * .02)
    return cv2.GaussianBlur(peak.astype(np.float32), (0, 0), radius)


def _model_ground(rgb, cancelled):
    """An upright-only sky prior is unreliable on either end of a panorama."""
    from .auto_target_sky import _predict
    square = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA)
    votes = []
    for turns in range(4):
        _check(cancelled)
        probability = _predict(np.rot90(square, turns))
        votes.append(np.rot90(probability, -turns))
    ground = np.sum(np.asarray(votes) < .12, axis=0).astype(np.float32)
    return cv2.resize(ground, rgb.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)


def _edge_land(candidate, valid):
    # Retain dark, star-poor areas connected to the actual coverage boundary.
    # This keeps interior dust lanes from punching holes in extended nebulae.
    inside = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
    at_edge = np.bincount(labels[valid & (inside == 0)], minlength=len(stats))
    significant = (stats[:, cv2.CC_STAT_AREA] >= max(6., .0005 * valid.sum())) & (at_edge >= 2)
    significant[0] = False
    return significant[labels]


def sky_map(pixels, *, role, cancelled=None):
    """Return an aspect-preserving float32 weight map. Axes match input pixels."""
    if role not in ('base', 'ha'):
        raise ValueError(tr("天空识别需要底图或 Hα 素材"))
    _check(cancelled)
    small = _thumbnail(pixels, cancelled)
    small = np.asarray(small, dtype=small.dtype.newbyteorder('='))
    channels = 1 if small.ndim == 2 else small.shape[2]
    mono = small if small.ndim == 2 else small[..., 0]
    maximum = float(np.iinfo(small.dtype).max)
    if role == 'base' and channels >= 3:
        rgb = small[..., :3]
        light = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        valid = rgb.max(axis=2) > 0
    else:
        rgb = None
        light = mono
        valid = mono > 0
    if channels in (2, 4):
        valid &= small[..., -1] > 0
    if min(valid.shape) < 16 or not valid.any():
        return valid.astype(np.float32)
    light = light.astype(np.float32) / maximum
    density = _star_density(light, valid)
    density_scale = np.percentile(density[valid], 75)
    sky_seeds = valid & (density > max(.0005, density_scale * .65))
    smooth = cv2.medianBlur(light, 5)
    # With sparse stars use overall image quantiles as the reference.
    widespread = density_scale > .0005 and sky_seeds.sum() > valid.sum() * .08
    reference = smooth[sky_seeds] if widespread else smooth[valid]
    typical = np.percentile(reference, 50)
    dark = np.percentile(reference, 15)
    poor = density < max(.001, density_scale * .72)
    candidate = poor & ((smooth < .82 * dark) | (smooth < .45 * typical))
    if widespread and sky_segment.MODEL.is_file():
        model_rgb = np.repeat(mono[..., None], 3, axis=2) if rgb is None else rgb
        if small.dtype.itemsize == 1:
            model_rgb = model_rgb.astype(np.uint16) * 257
        votes = _model_ground(model_rgb, cancelled)
        candidate |= poor & (votes >= 2)
    land = _edge_land(candidate & valid, valid)
    if land.any():
        if role == 'base':
            # A thin silhouette (mast, wire, branch) can average almost to
            # sky color. Follow local dark contrast back to known land.
            background = cv2.GaussianBlur(smooth, (0, 0), 4)
            silhouette = (light < .89 * background - .004) & valid
            _, shapes = cv2.connectedComponents((land | silhouette).astype(np.uint8))
            land = np.isin(shapes, np.unique(shapes[land]))
        # Isolated illuminated structures beyond a dark horizon are land too.
        count, labels, stats, _ = cv2.connectedComponentsWithStats((valid & ~land).astype(np.uint8))
        if count > 1:
            largest = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
            area = stats[:, cv2.CC_STAT_AREA]
            stellar = np.bincount(labels[sky_seeds], minlength=count)
            keep = (area >= .02 * area[largest]) & (stellar > .25 * area)
            keep[largest] = True
            keep[0] = False
            land |= valid & ~keep[labels]
        # Tracked Hα stacks have smeared, translucent ground well above their
        # solid silhouettes. Exclude that transition on the source grid.
        radius = max(2., min(valid.shape) * (.045 if role == 'ha' else .022))
        distance = cv2.distanceTransform((~land).astype(np.uint8), cv2.DIST_L2, 5)
        sky = np.clip((distance - radius) / max(2., radius * .45), 0., 1.)
    else:
        sky = np.ones(valid.shape, np.float32)
    sky[~valid] = 0
    _check(cancelled)
    return sky


def sample_map(field, x, y, size):
    """Bilinearly sample pixel-center coordinates; exterior pixels have zero weight."""
    w, h = size
    fh, fw = field.shape
    x, y = np.broadcast_arrays(np.asarray(x), np.asarray(y))
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    u = np.clip((np.where(inside, x, 0) + .5) * fw / w - .5, 0, fw - 1)
    v = np.clip((np.where(inside, y, 0) + .5) * fh / h - .5, 0, fh - 1)
    i, j = u.astype(np.intp), v.astype(np.intp)
    right, lower = np.minimum(i + 1, fw - 1), np.minimum(j + 1, fh - 1)
    dx, dy = (u - i).astype(np.float32), (v - j).astype(np.float32)
    top = field[j, i] * (1 - dx) + field[j, right] * dx
    bottom = field[lower, i] * (1 - dx) + field[lower, right] * dx
    return np.where(inside, top * (1 - dy) + bottom * dy, 0).astype(np.float32)

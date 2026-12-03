"""Verify weak panorama overlaps with native-resolution stellar centroids."""

from dataclasses import dataclass

import cv2
import numpy as np
import sep
from scipy.spatial import cKDTree


@dataclass
class StarCatalogue:
    xy: np.ndarray
    below_8bit_step: np.ndarray
    low_snr: np.ndarray


def detect_stars(luminance, sky_mask=None, *, check=lambda: None, coverage=None):
    """Run SEP at native precision in overlapping tiles. SEP edits only tile copies."""
    h, w = luminance.shape
    tile, halo = 768, 24
    if sky_mask is not None:
        mh, mw = sky_mask.shape
        mx = np.minimum(((np.arange(w) + .5) * mw / w).astype(int), mw - 1)
        my = np.minimum(((np.arange(h) + .5) * mh / h).astype(int), mh - 1)
    catalog = []
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            check()
            x0, x1 = max(0, x - halo), min(w, x + tile + halo)
            y0, y1 = max(0, y - halo), min(h, y + tile + halo)
            excluded = None
            if sky_mask is not None:
                excluded = sky_mask[np.ix_(my[y0:y1], mx[x0:x1])] <= .75
                if excluded.all():
                    continue
            plane = np.array(luminance[y0:y1, x0:x1], dtype=np.float32, order='C', copy=True)
            if coverage is not None:
                holes = ~coverage[y0:y1, x0:x1]
                excluded = holes if excluded is None else excluded | holes
                if excluded.all():
                    continue
            background = sep.Background(plane, mask=excluded)
            background.subfrom(plane)
            # A local RMS map tracks smooth gradients and structured sky noise.
            noise = np.maximum(background.rms(), max(1e-6, .25 * background.globalrms))
            stars = sep.extract(plane, 5., err=noise, mask=excluded, minarea=5)
            px, py = stars['x'] + x0, stars['y'] + y0
            owned = ((px >= max(x, 6)) & (px < min(x + tile, w - 6))
                     & (py >= max(y, 6)) & (py < min(y + tile, h - 6)))
            # The filtered footprint of a lone hot pixel can look round. tnpix
            # measures support in the unfiltered pixels; flux also tests the wings.
            clean = ((stars['flag'] == 0) & (stars['tnpix'] >= 5)
                     & (stars['peak'] < .45 * stars['flux']) & (stars['b'] > .6)
                     & (stars['a'] < 6.) & (stars['a'] < 2.6 * stars['b']))
            ids = np.flatnonzero(owned & clean)
            ids = ids[np.argsort(-stars['flux'][ids])]
            # Keep faint candidates alongside the brightest stars in dense tiles.
            # Report both native contrast and peak S/N: a faint star on a bright,
            # noisy sky may span many 8-bit codes on the source tone curve.
            below_step = (stars['peak'] < 256) & (luminance.dtype == np.uint16)
            low_snr = stars['peak'] <= 10 * noise[stars['ypeak'], stars['xpeak']]
            chosen = np.unique(np.r_[ids[:64], ids[below_step[ids] | low_snr[ids]][:32]])
            if len(chosen):
                catalog.append(np.c_[px[chosen], py[chosen], below_step[chosen], low_snr[chosen]])
    records = np.concatenate(catalog) if catalog else np.empty((0, 4))
    return StarCatalogue(records[:, :2].copy(), records[:, 2].astype(bool), records[:, 3].astype(bool))


def _project(xy, model):
    homogeneous = xy @ model[:, :2].T + model[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        return homogeneous[:, :2] / homogeneous[:, 2:]


def _mutual(predicted, measured, tree, radius):
    dist, idx = tree.query(predicted, k=2)
    rev_dist, reverse = cKDTree(predicted).query(measured, k=2)
    target = idx[:, 0]
    good = ((dist[:, 0] <= radius) & (dist[:, 0] < .65 * dist[:, 1])
            & (reverse[target, 0] == np.arange(len(predicted)))
            & (rev_dist[target, 0] < .65 * rev_dist[target, 1]))
    return np.flatnonzero(good), target[good]


def _coarse_shifts(predicted, measured, tree, radius):
    """Vote for a common sky displacement under the preliminary ground solution."""
    neighbors = tree.query_ball_point(predicted, radius)
    counts = np.fromiter(map(len, neighbors), int, len(neighbors))
    if counts.sum() < 8:
        return []
    offsets = measured[np.concatenate([ids for ids in neighbors if len(ids)])] - np.repeat(predicted, counts, axis=0)
    step = 5.
    cells = np.rint(offsets / step).astype(int)
    margin = int(np.ceil(radius / step))
    side = 2 * margin + 1
    bins = np.bincount((cells[:, 1] + margin) * side + cells[:, 0] + margin,
                       minlength=side * side).reshape(side, side).astype(np.float32)
    votes = cv2.GaussianBlur(bins, (5, 5), .85, borderType=cv2.BORDER_CONSTANT)
    shifts = [np.zeros(2)]
    for _ in range(3):
        iy, ix = np.unravel_index(votes.argmax(), votes.shape)
        if votes[iy, ix] < 1.:
            break
        shifts.append((np.array([ix, iy]) - margin) * step)
        votes[max(0, iy-2):iy+3, max(0, ix-2):ix+3] = 0
    return shifts


def _locally_supported(predicted, measured):
    """Predict each star's displacement using only nearby, independent centroids."""
    dist, neighbors = cKDTree(predicted).query(predicted, k=min(9, len(predicted)))
    # Robust extent prevents an isolated, high-leverage star from inflating its
    # own support radius. The floor accommodates a small or narrow overlap.
    extent = np.ptp(np.percentile(predicted, [5, 95], axis=0), axis=0).max()
    radius = max(96., extent * .30)
    residual = measured - predicted
    good = np.zeros(len(measured), dtype=bool)
    for index, (row, d) in enumerate(zip(neighbors, dist)):
        near = row[(row != index) & (d <= radius)]
        if len(near) < 3:
            continue
        delta = (predicted[near] - predicted[index]) / max(d[1], 1.)
        design = np.c_[delta, np.ones(len(near))]
        # Barycentric weights for evaluating a local affine model at this
        # star. Limit extrapolation when the neighbors lie along one edge.
        weights, _, rank, _ = np.linalg.lstsq(design.T, [0., 0., 1.], rcond=1e-3)
        if rank == 3 and abs(weights).sum() <= 3.:
            good[index] = np.linalg.norm(residual[index] - weights @ residual[near]) <= 1.25
    return good


def _verified_indices(left_catalogue, right_catalogue, seeds):
    """Mutual proximity proposes stars. Other centroids must predict each accepted match."""
    left, right = left_catalogue.xy, right_catalogue.xy
    empty = np.empty(0, int)
    seeds = np.asarray(seeds, dtype=float).reshape(-1, 4)
    seeds = seeds[np.isfinite(seeds).all(axis=1) & (seeds >= 0).all(axis=1)]
    if len(seeds) < 4 or min(len(left), len(right)) < 8:
        return empty, empty
    initial, _ = cv2.findHomography(seeds[:, :2], seeds[:, 2:], cv2.RANSAC, 12.)
    if initial is None:
        return empty, empty
    predicted = _project(left, initial)
    # Sidereal motion can put a whole sky field tens of pixels away from
    # terrain-based overlap predictions, especially across panorama rows.
    radius = 160.
    in_bounds = (np.isfinite(predicted).all(axis=1)
                 & (predicted >= right.min(axis=0) - radius).all(axis=1)
                 & (predicted <= right.max(axis=0) + radius).all(axis=1))
    ids = np.flatnonzero(in_bounds)
    if len(ids) < 8:
        return empty, empty
    predicted = predicted[ids]
    tree = cKDTree(right)
    best = None
    most = 7
    for shift in _coarse_shifts(predicted, right, tree, radius):
        i, j = _mutual(predicted + shift, right, tree, 10.)
        if len(i) < 8:
            continue
        model, inliers = cv2.findHomography(left[ids[i]], right[j], cv2.RANSAC, 2., maxIters=600)
        support = int(inliers.sum()) if model is not None else 0
        if support > most:
            best, most = model, support
    if best is None:
        return empty, empty
    projected = _project(left[ids], best)
    finite = np.isfinite(projected).all(axis=1)
    ids, projected, predicted = ids[finite], projected[finite], predicted[finite]
    if len(ids) < 8:
        return empty, empty
    i, j = _mutual(projected, right, tree, 2.0)
    if len(i) < 8:
        return empty, empty
    # Use the *preliminary* projection here. Using the fitted stellar homography
    # would allow an isolated star to influence its own verification.
    consistent = _locally_supported(predicted[i], right[j])
    i, j = i[consistent], j[consistent]
    if len(i) < 8:
        return empty, empty
    for points in (left[ids[i]], right[j]):
        area = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
        if area < max(1000., .01 * max(np.ptp(points, axis=0))**2):
            return empty, empty
    # Spread a bounded number of well-localized centers across the overlap.
    ordered = [int(np.linalg.norm(right[j] - projected[i], axis=1).argmin())]
    distance = np.full(len(i), np.inf)
    weak = left_catalogue.low_snr[ids[i]] | right_catalogue.low_snr[j]
    reserve = min(6, weak.sum())
    while len(ordered) < min(24, len(i)):
        distance = np.minimum(distance, np.linalg.norm(right[j] - right[j[ordered[-1]]], axis=1))
        distance[ordered] = -1.
        available = np.where(weak, distance, -1.) if weak[ordered].sum() < reserve else distance
        ordered.append(int(available.argmax()))
    return ids[i[ordered]], j[ordered]


def match_stars(left, right, seeds):
    i, j = _verified_indices(left, right, seeds)
    return np.c_[left.xy[i], right.xy[j]]


class FaintStarMatcher:
    def __init__(self, originals, *, masks=None, check=lambda: None):
        self.originals = originals
        self.masks = masks
        self.check = check
        self.catalogues = {}
        self.stats = dict(faint_star_frames=0, faint_star_detections=0,
                          faint_star_below_8bit_step=0, faint_star_matched_pairs=0,
                          faint_star_matches=0, faint_star_matches_below_8bit_step=0,
                          faint_star_low_snr_detections=0, faint_star_low_snr_matches=0)

    def _catalogue(self, index):
        if index not in self.catalogues:
            mask = self.masks[index] if self.masks is not None else None
            plane, coverage = self.originals.get_full_raw(index, with_coverage=True)
            catalog = detect_stars(plane, mask, check=self.check, coverage=coverage)
            self.catalogues[index] = catalog
            self.stats['faint_star_frames'] += 1
            self.stats['faint_star_detections'] += len(catalog.xy)
            self.stats['faint_star_below_8bit_step'] += int(catalog.below_8bit_step.sum())
            self.stats['faint_star_low_snr_detections'] += int(catalog.low_snr.sum())
        return self.catalogues[index]

    def match(self, pair, seeds):
        if len(seeds) < 4:
            return np.empty((0, 4))
        left, right = (self._catalogue(k) for k in pair)
        i, j = _verified_indices(left, right, seeds)
        matches = np.c_[left.xy[i], right.xy[j]]
        if len(i):
            self.stats['faint_star_matched_pairs'] += 1
            self.stats['faint_star_matches'] += len(i)
            self.stats['faint_star_matches_below_8bit_step'] += int(
                (left.below_8bit_step[i] | right.below_8bit_step[j]).sum())
            weak = left.low_snr[i] | right.low_snr[j]
            self.stats['faint_star_low_snr_matches'] += int(weak.sum())
        return matches

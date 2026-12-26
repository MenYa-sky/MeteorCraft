"""Automatic bright-trail proposals for human review."""
from .i18n import tr
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .detail_cache import read_pixels
from .project import signature

VERSION = 'bright-trail-proposals-v7'
_CURVE_HALF_WIDTH_PX = 13.
_REVIEW = tr('自动检测到连续亮轨迹；请确认是否流星，排除飞机／卫星或星迹')
_TRUNCATED = tr('。自动延伸达到上限，请核对端部并按需手工补充。')


def covered_by_selection(proposal, selection):
    """Check how much of a fresh source-pixel band is already selected by hand."""
    band, manual = np.asarray(proposal), np.asarray(selection)
    lo, hi = band.min(axis=0), band.max(axis=0)
    if (manual.max(axis=0) < lo).any() or (manual.min(axis=0) > hi).any():
        return False
    # Work only inside the candidate bounds. Different x/y scales preserve
    # the area ratio and keep even very long, thin bands measurable.
    extent = np.maximum(hi - lo, 1.)
    scale = np.minimum(2., 512. / extent)
    width, height = np.ceil(extent * scale).astype(int) + 1
    def mask(points):
        local = np.rint((points - lo) * scale).astype(np.int32)
        return cv2.fillPoly(np.zeros((height, width), np.uint8), [local], 1)
    candidate = mask(band)
    return np.count_nonzero(candidate & mask(manual)) >= .85 * np.count_nonzero(candidate)


def _allowed_points(allowed, points):
    h, w = allowed.shape
    x, y = points.T
    valid = cv2.remap(allowed, x[None].astype(np.float32), y[None].astype(np.float32),
                      cv2.INTER_NEAREST)[0].astype(bool)
    return valid & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)


def _ridge_scores(gray, allowed, noise, start, direction, normal, distances, lateral=0.):
    """Sample the narrow ridge against local sky on both sides."""
    points = start + distances[:, None] * direction + np.asarray(lateral)[..., None] * normal
    offsets = np.array([-8, -7, -6, -5, -1, 0, 1, 5, 6, 7, 8])
    strip = points + offsets[:, None, None] * normal
    x, y = (strip[:, :, axis].astype(np.float32) for axis in range(2))
    samples = cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sides = np.concatenate((samples[:4], samples[-4:]))
    background = np.median(sides, axis=0)
    scatter = np.median(np.abs(sides - background), axis=0) * 1.4826
    scores = (samples[4:7].mean(axis=0) - background) / np.maximum(noise, scatter)
    return scores, _allowed_points(allowed, points)


def _core_support(scores, valid):
    """Require a connected ridge through the Hough seed."""
    supported = scores > 1.5
    gaps = np.convolve(scores <= 1.0, np.ones(6, dtype=int), mode='valid')
    support = float(supported.mean())
    return support if valid.all() and support >= .65 and not (gaps == 6).any() else 0.


def _fragmented_profile(scores):
    # A train of point sources has repeated, deep valleys relative to its
    # neighbouring peaks, even when the wings exceed the background floor.
    smoothed = np.convolve(scores, [.25, .5, .25], mode='valid').astype(np.float32)
    nearby_peak = cv2.dilate(smoothed[None], np.ones((1, 9), dtype=np.uint8))[0]
    valleys = (smoothed < .4 * nearby_peak) & (nearby_peak >= 3.)
    boundaries = np.flatnonzero(np.diff(np.r_[False, valleys, False]))
    runs = boundaries[1::2] - boundaries[::2]
    return float(valleys.mean()), int((runs >= 2).sum())


def _ridge_transverse_profile(gray, points, normal):
    offsets = np.arange(-8., 9.)
    strip = points + offsets[:, None, None] * normal
    x, y = (strip[:, :, axis].astype(np.float32) for axis in range(2))
    samples = cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    flank = np.median(np.concatenate((samples[:4], samples[-4:])), axis=0)
    return samples[3:14] - flank


def _ridge_width(central, peaks, bright):
    return np.median((central[:, bright] >= .5 * peaks[bright]).sum(axis=0))


def _ridge_offsets(central, noise, length, sustained):
    indices = central[3:8].argmax(axis=0) + 3
    columns = np.arange(central.shape[1])
    peaks = central[indices, columns]
    bright = peaks >= 3. * noise
    if bright.mean() < .8:
        return None
    max_width = min(6., length / 5.) if sustained else min(3., length / 6.)
    if _ridge_width(central, peaks, bright) > max_width:
        return None

    # Refine the axis before extending a short proposal. A seed across
    # the side of a much brighter track must converge to its actual ridge.
    left, right = central[indices - 1, columns], central[indices + 1, columns]
    curvature = 2 * peaks - left - right
    fraction = np.divide(.5 * (right - left), curvature, out=np.zeros_like(peaks),
                         where=curvature > 0)
    centers = indices - 5 + np.clip(fraction, -.5, .5)
    along = np.linspace(0, 1, central.shape[1])
    fit = np.polyfit(along[bright], centers[bright], 1)
    if np.quantile(np.abs(np.polyval(fit, along[bright]) - centers[bright]), .8) > .9:
        return None
    shifts = np.polyval(fit, [0., 1.])
    return shifts if np.max(np.abs(shifts)) <= 2.5 else None


def _recover_long_core(gray, noise, points, normal, scores):
    """Discard a fading Hough tip only if a single long, narrow spine remains."""
    # Split at the same dark gaps rejected by _core_support; never bridge them.
    gaps = np.flatnonzero(np.convolve(scores <= 1., np.ones(6, dtype=int), mode='valid') == 6)
    if not gaps.size:
        return None
    starts = np.r_[0, gaps + 6]
    ends = np.r_[gaps, len(scores)]
    longest = np.argmax(ends - starts)
    lo, hi = starts[longest], ends[longest]
    core = scores[lo:hi]
    if len(core) < .75 * len(scores) or np.mean(core > 1.5) < .85:
        return None
    if _fragmented_profile(core)[0] > .12:
        return None
    profile = _ridge_transverse_profile(gray, points[lo:hi], normal)
    if _ridge_offsets(profile, noise, len(core), False) is None:
        return None
    return lo, hi


def _tail_length(scores, valid):
    """Follow contiguous weak ridge windows outward, tolerating a brief fade."""
    window = np.ones(9, dtype=int)
    if len(scores) < len(window):
        return 0

    # A ground/transparent boundary or a genuinely dark gap has no continuation.
    dark_gap = np.convolve(scores < .65, np.ones(4, dtype=int), mode='valid') == 4
    stops = np.flatnonzero(~valid | np.pad(dark_gap, (0, 3)))
    if stops.size:
        scores = scores[:stops[0]]
    if len(scores) < len(window):
        return 0

    coverage = np.convolve(scores >= .8, window, mode='valid')
    contrast = np.convolve(np.clip(scores, -2., 2.5), window, mode='valid') / len(window)
    supported = (coverage >= 6) & (contrast >= 1.0)
    # Stop after four consecutive unsupported windows. The first strong
    # point after a gap cannot carry the vote for its neighbouring samples.
    gaps = np.convolve(~supported, np.ones(4, dtype=int), mode='full')
    stop = np.flatnonzero(gaps[:len(supported)] == 4)
    end = int(stop[0]) - 3 if stop.size else len(supported)
    good = np.flatnonzero(supported[:end])
    if not good.size:
        return 0
    last_window = good[-1]
    tail_points = np.flatnonzero(scores[last_window:last_window + len(window)] >= .8)
    return int(last_window + tail_points[-1] + 1)


def _duplicates(start, end, direction, normal, found):
    length = float((end - start) @ direction)
    for candidate in found:
        first = np.asarray(candidate['start']) - start
        last = np.asarray(candidate['end']) - start
        first_across, last_across = first @ normal, last @ normal
        if abs(last_across - first_across) > .035 * candidate['length']:
            continue
        first_along, last_along = first @ direction, last @ direction
        low, high = sorted((first_along, last_along))
        low, high = max(0., low), min(length, high)
        if high - low < .5 * min(length, candidate['length']):
            continue
        # Measure lateral separation over the shared interval. A distant
        # endpoint of the longer proposal says nothing about a short duplicate.
        fractions = (np.array([low, high]) - first_along) / (last_along - first_along)
        separation = first_across + fractions * (last_across - first_across)
        if np.max(np.abs(separation)) <= 4.:
            return True
    return False


def _straight_polygon(start, end, direction, normal, pad, scale, size):
    first = start - direction * pad
    last = end + direction * pad
    polygon = np.array([first - normal * pad, last - normal * pad,
                        last + normal * pad, first + normal * pad]) / scale
    return np.clip(polygon, [0, 0], np.asarray(size) - 1).tolist()


def _join_short_overlap(existing, extra, gray, allowed, noise, pad, scale, size):
    """Retain both measured ends of nearly coincident, overlapping short ridges."""
    first, last = np.asarray([existing['start'], existing['end']])
    length = existing['length']
    if max(length, extra['length']) > 80:
        return False
    direction = (last - first) / length
    normal = np.array([-direction[1], direction[0]])
    other = np.asarray([extra['start'], extra['end']]) - first
    along, across = other @ direction, other @ normal
    order = np.argsort(along)
    low, high = along[order]
    overlap = min(length, high) - max(0., low)
    if overlap < .75 * min(length, high - low):
        return False
    if np.max(np.abs(across)) > 2. or abs(across[1] - across[0]) > .08 * extra['length']:
        return False
    if low >= 0 and high <= length:
        return True

    start = first + other[order[0]] if low < 0 else first
    end = first + other[order[-1]] if high > length else last
    length = float(np.linalg.norm(end - start))
    direction = (end - start) / length
    normal = np.array([-direction[1], direction[0]])
    distances = np.linspace(0, length, int(np.ceil(length)) + 1)
    scores, valid = _ridge_scores(gray, allowed, noise, start, direction, normal, distances)
    support = _core_support(scores, valid)
    if not support:
        return False
    midpoints = (distances[1:] + distances[:-1]) * .5
    if not _allowed_points(allowed, start + midpoints[:, None] * direction).all():
        return False
    existing.update(start=start.tolist(), end=end.tolist(), length=length, support=support,
                    polygon=_straight_polygon(start, end, direction, normal, pad, scale, size))
    if extra['reason'].endswith(_TRUNCATED) and not existing['reason'].endswith(_TRUNCATED):
        existing['reason'] += _TRUNCATED
    return True


def _paired_edge_seeds(gray, noise, allowed):
    """Two adjoining, same-polarity edges can seed a faint narrow trail."""
    contrast = gray - cv2.GaussianBlur(gray, (0, 0), 4)
    edges = cv2.createLineSegmentDetector().detect(
        np.clip(50 + contrast * (25 / noise), 0, 255).astype(np.uint8))[0]
    if edges is None:
        return
    edges = edges.reshape(-1, 2, 2)
    lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    xy = np.rint(edges).astype(np.intp)
    np.clip(xy, [0, 0], np.asarray(allowed.shape[::-1]) - 1, out=xy)
    keep = ((lengths >= 12) & (lengths <= 128) &
            allowed[xy[:, :, 1], xy[:, :, 0]].all(axis=1))
    edges, lengths = edges[keep], lengths[keep]
    if not len(edges):
        return
    directions = (edges[:, 1] - edges[:, 0]) / lengths[:, None]
    starts = cKDTree(edges[:, 0])
    for i, neighbors in enumerate(starts.query_ball_point(edges[:, 1], 7)):
        direction = directions[i]
        normal = np.array([-direction[1], direction[0]])
        for j in neighbors:
            if direction @ directions[j] < .995 or lengths[i] + lengths[j] < 32:
                continue
            gap = edges[j, 0] - edges[i, 1]
            if gap @ direction >= -1 and abs(gap @ normal) <= 1.5:
                yield np.r_[edges[i, 0], edges[j, 1]]


def _proposals(gray, residual, noise, allowed, scale, size):
    threshold = max(noise * 3.5, float(np.percentile(residual, 94)))
    mask = np.uint8((residual > threshold) & allowed) * 255
    min_length = max(22, round(max(mask.shape) * .012))
    lines = cv2.HoughLinesP(mask.copy(), 1, np.pi / 720, threshold=18,
                            minLineLength=min_length, maxLineGap=8)
    short_lines = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=10,
                                  minLineLength=9, maxLineGap=5)

    found = []
    pad = max(4., scale * 8)
    base = () if lines is None else lines.reshape(-1, 4)
    short = () if short_lines is None else short_lines.reshape(-1, 4)
    seeds = [(line, 'long') for line in base] + [(line, 'short') for line in short]
    seeds.extend((line, 'paired') for line in _paired_edge_seeds(gray, noise, allowed))
    for line, kind in seeds:
        short_seed = kind == 'short'
        start = line[:2].astype(float)
        vector = line[2:] - start
        seed_length = float(np.linalg.norm(vector))
        if short_seed:
            if seed_length < 12 or seed_length > 1.6 * min_length:
                continue
        elif kind == 'long' and seed_length < min_length:
            continue
        direction = vector / seed_length
        normal = np.array([-direction[1], direction[0]])
        if kind == 'paired':
            # The segments describe one side of a line. Locate its central
            # peak and require a narrow profile against sky on both sides.
            points = start + np.linspace(0, 1, round(seed_length) + 1)[:, None] * vector
            profile = _ridge_transverse_profile(gray, points, normal)
            shifts = _ridge_offsets(profile, noise, seed_length, False)
            if shifts is None:
                continue
            start += shifts[0] * normal
            vector += (shifts[1] - shifts[0]) * normal
            seed_length = float(np.linalg.norm(vector))
            direction = vector / seed_length
            normal = np.array([-direction[1], direction[0]])
            midpoints = start + (np.arange(round(seed_length))[:, None] + .5) * vector / round(seed_length)
            if not _allowed_points(allowed, midpoints).all():
                continue
        # A short seed can only grow a short distance. All distances here
        # are measured at the bounded Hough detection resolution.
        limit = min(128, max(12, round(seed_length * .3)))
        step_count = round(seed_length)
        offsets = np.arange(-limit, step_count + limit + 1)
        distances = offsets * (seed_length / step_count)
        scores, valid = _ridge_scores(gray, allowed, noise, start, direction, normal, distances)
        core_start = limit
        core_end = limit + step_count + 1
        core_scores = scores[limit:core_end]
        support = _core_support(core_scores, valid[limit:core_end])
        if kind == 'paired':
            if support < .85 or np.median(core_scores) < 2.5 or _fragmented_profile(core_scores)[0] > .12:
                continue
        elif not support:
            if short_seed or seed_length < 2.25 * min_length or not valid[limit:core_end].all():
                continue
            points = start + distances[limit:core_end, None] * direction
            if not _allowed_points(allowed, (points[:-1] + points[1:]) * .5).all():
                continue
            core = _recover_long_core(gray, noise, points, normal, core_scores)
            if core is None:
                continue
            core_start, core_end = limit + core[0], limit + core[1]
            support = float((scores[core_start:core_end] > 1.5).mean())
            kind = 'recovered'

        if kind != 'paired' and (short_seed or seed_length < 2.25 * min_length):
            valley_fraction, deep_valleys = _fragmented_profile(core_scores)
            points = start + distances[limit:core_end, None] * direction
            if not short_seed and deep_valleys >= 2 and valley_fraction >= .17:
                profile = _ridge_transverse_profile(gray, points, normal)
                peaks = profile[3:8].max(axis=0)
                bright = peaks >= 3. * noise
                # A narrow persistent spine can pulsate along its length;
                # require both the deep axial valleys and point-like width.
                if bright.any() and _ridge_width(profile, peaks, bright) >= 2.5:
                    continue
            if short_seed:
                floor = float(np.quantile(core_scores, .2))
                if support < .9 or floor < 2.5 or valley_fraction > .2:
                    continue
                profile = _ridge_transverse_profile(gray, points, normal)
                shifts = (_ridge_offsets(profile, noise, seed_length, False)
                          if valley_fraction <= .12 else None)
                # A bright persistent ridge can have a broad head and
                # still show shallow absolute troughs beside stronger peaks.
                sustained = shifts is None and support >= .98 and floor >= 5. and deep_valleys <= 2
                if sustained:
                    shifts = _ridge_offsets(profile, noise, seed_length, True)
                if shifts is None:
                    continue
                start += shifts[0] * normal
                vector += (shifts[1] - shifts[0]) * normal
                seed_length = float(np.linalg.norm(vector))
                direction = vector / seed_length
                normal = np.array([-direction[1], direction[0]])
                if sustained:
                    # The high-pass seed can cover only the side of a
                    # wider bright section. Continue under the same dark
                    # gap and exclusion rules to a bounded local distance.
                    limit = min(36, max(12, round(seed_length * .7)))
                    core_start = limit
                    offsets = np.arange(-limit, step_count + limit + 1)
                    core_end = limit + step_count + 1
                distances = offsets * (seed_length / step_count)
                scores, valid = _ridge_scores(gray, allowed, noise, start, direction, normal, distances)
                core_scores = scores[limit:core_end]
                support = _core_support(core_scores, valid[limit:core_end])
                if support < .9:
                    continue
                if sustained and (support < .98 or np.quantile(core_scores, .2) < 5.):
                    continue

        pre = _tail_length(scores[core_start-limit:core_start][::-1],
                           valid[core_start-limit:core_start][::-1])
        post = _tail_length(scores[core_end:core_end+limit], valid[core_end:core_end+limit])
        end = start + distances[core_end - 1 + post] * direction
        start = start + distances[core_start - pre] * direction
        length = float(np.linalg.norm(end - start))
        polygon = _straight_polygon(start, end, direction, normal, pad, scale, size)
        found.append((dict(start=start.tolist(), end=end.tolist(), length=length,
                           polygon=polygon, support=support, status='pending',
                           reason=_REVIEW + (_TRUNCATED if limit in (pre, post) else '')), kind))

    # Prefer the best-supported extent of overlapping ridges. Separated
    # fragments remain independent proposals instead of bridging blank sky.
    priority = {'long': 0, 'short': 1, 'recovered': 2, 'paired': 2}
    found.sort(key=lambda item: (priority[item[1]], -item[0]['length'] * item[0]['support']))
    distinct = []
    for candidate, kind in found:
        start = np.asarray(candidate['start'])
        end = np.asarray(candidate['end'])
        direction = (end - start) / candidate['length']
        normal = np.array([-direction[1], direction[0]])
        if kind == 'short' and any(_join_short_overlap(other, candidate, gray, allowed, noise,
                                                  pad, scale, size) for other in distinct):
            continue
        if kind == 'short':
            if any(_same_ridge(np.array([start, end]), np.array([c['start'], c['end']])) for c in distinct):
                continue
        elif _duplicates(start, end, direction, normal, distinct):
            continue
        candidate['_supplemental'] = kind in ('paired', 'recovered')
        distinct.append(candidate)
    return sorted(distinct, key=lambda c: (c['_supplemental'], -c['length'] * c['support']))


def _ridge_curve(gray, allowed, noise, start, direction, normal, length, prior_offsets):
    """Fit only to high-contrast sections of an already verified proposal."""
    centers = np.arange(6., length - 5., 12.)
    if len(centers) < 5:
        return None
    distances = (centers[:, None] + np.arange(-4., 5.)).ravel()
    lateral = np.arange(-4., 5.)
    prior = prior_offsets(distances)
    window_scores = []
    for shift in lateral:
        scores, valid = _ridge_scores(gray, allowed, noise, start, direction, normal,
                                      distances, prior + shift)
        score = np.median(np.where(valid, scores, -np.inf).reshape(-1, 9), axis=1)
        window_scores.append(score)
    quality = np.asarray(window_scores)
    best = np.argmax(quality - .05 * np.abs(lateral[:, None]), axis=0)
    reliable = quality[best, np.arange(len(centers))] >= 3.
    where = centers[reliable]
    shift = prior_offsets(where) + lateral[best[reliable]]
    if len(where) < 5 or where[-1] - where[0] < length * .5:
        return None
    positions = where - length / 2.
    coefficients = np.polyfit(positions, shift, 2)
    if np.quantile(np.abs(np.polyval(coefficients, positions) - shift), .8) > 1.25:
        return None
    if abs(2 * coefficients[0]) > .003:
        return None
    return coefficients


def _clip_polygon(polygon, size):
    """Clip the narrow band to each source edge while preserving its order."""
    w, h = size
    for axis, bound, sign in ((0, 0., 1), (0, w - 1., -1),
                              (1, 0., 1), (1, h - 1., -1)):
        points = []
        for first, last in zip(polygon, np.roll(polygon, -1, axis=0)):
            first_in = (first[axis] - bound) * sign >= 0
            last_in = (last[axis] - bound) * sign >= 0
            if first_in:
                points.append(first)
            if first_in != last_in:
                point = first + (last - first) * (bound - first[axis]) / (last[axis] - first[axis])
                point[axis] = bound
                if not np.array_equal(point, first) and not np.array_equal(point, last):
                    points.append(point)
        if len(points) < 3:
            return None
        polygon = np.asarray(points)
    return polygon


def _curve_selection(padded, normal, pad, scale, size, allowed):
    side_pad = _CURVE_HALF_WIDTH_PX * scale
    widths = np.full(len(padded), pad)
    if side_pad > pad:
        # Allow for the 20-pixel selection expansion on newly imported frames.
        # The remaining slack covers rounding on the analysis and source grids.
        clearance = side_pad + 20 * scale + 2
        # Every point of a segment is at most half its length from a knot.
        reach = clearance + .5 * np.linalg.norm(np.diff(padded, axis=0), axis=1)
        limit = np.asarray(allowed.shape[::-1]) - 1
        points = np.clip(np.rint(padded), 0, limit).astype(np.int32)
        border = np.ceil(reach.max()).astype(int)
        x0, y0 = np.maximum(0, points.min(axis=0) - border)
        x1, y1 = np.minimum(limit + 1, points.max(axis=0) + border + 1)
        sky = allowed[y0:y1, x0:x1]
        widths.fill(side_pad)
        if not sky.all():
            distance = cv2.distanceTransform(sky, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            knots = distance[points[:, 1] - y0, points[:, 0] - x0]
            narrow = np.minimum(knots[:-1], knots[1:]) <= reach
            # Retain the old width at both knots of each obstructed segment.
            widths[np.r_[narrow, False] | np.r_[False, narrow]] = pad
    offset = widths[:, None] * normal
    band = np.concatenate((padded - offset, (padded + offset)[::-1])) / scale
    return _clip_polygon(band, size)


def _extend_curve(candidate, gray, allowed, noise, scale, size, origin, prior=None):
    start, end = np.asarray(candidate['start']), np.asarray(candidate['end'])
    length = float(np.linalg.norm(end - start))
    direction = (end - start) / length
    normal = np.array([-direction[1], direction[0]])
    if prior is not None:
        prior = prior - start
        prior_along, prior_across = prior @ direction, prior @ normal
        if (np.diff(prior_along) <= 0).any():
            return None

    def prior_offsets(distances):
        if prior is None:
            return np.zeros_like(distances)
        return np.interp(distances, prior_along, prior_across)

    coefficients = _ridge_curve(gray, allowed, noise, start, direction, normal, length,
                                prior_offsets)
    if coefficients is None:
        return

    def lateral(distances):
        return np.polyval(coefficients, distances - length / 2.)

    def curve(distances):
        return start + distances[:, None] * direction + lateral(distances)[:, None] * normal

    core = np.linspace(0, length, int(np.ceil(2 * length)) + 1)
    if not _allowed_points(allowed, curve(core)).all():
        return
    if np.max(np.abs(lateral(core) - prior_offsets(core))) > 4.:
        return

    derivative = np.polyder(coefficients)
    if np.max(np.abs(np.polyval(derivative, [-length / 2., length / 2.]))) > .16:
        return

    # Extrapolate from the fitted ridge only. Each outward sample still
    # needs adjoining evidence; the search does not bend towards new light.
    consumed = np.ceil(np.linalg.norm(np.asarray([start, end]) - origin, axis=1)).astype(int)
    limits = np.minimum(round(length), 256 - consumed)
    extents = []
    capped = False
    tip_padding = []
    pad = max(4., scale * 8)
    for endpoint, sign, limit, origin_point in zip((0., length), (-1., 1.), limits, origin):
        if limit < 9:
            extents.append(0)
            tip_padding.append(pad)
            capped = True
            continue
        distances = endpoint + sign * np.arange(1., limit + 1.)
        shift = lateral(distances)
        speed = np.polyval(derivative, distances - length / 2.)
        growth = np.linalg.norm(curve(distances) - origin_point, axis=1)
        feasible = (np.abs(shift) <= 18.) & (np.abs(speed) <= .16) & (growth <= 256.)
        scores, valid = _ridge_scores(gray, allowed, noise, start, direction, normal,
                                      distances, shift)
        valid &= _allowed_points(allowed, curve(distances - .5 * sign))
        # Refit passes recover persistent strong ends. The first curve
        # pass already handles faint tails without a new model choosing
        # another bright source beyond a subdued interval.
        if prior is not None and np.quantile(scores[:12], .25) < 2.:
            extent = 0
        else:
            extent = _tail_length(scores, valid & feasible)
        extents.append(extent)
        capped |= extent == limit or (extent > 0 and valid[extent] and not feasible[extent])

        excluded = np.flatnonzero(~valid)
        margin = float(excluded[0]) - extent if excluded.size else pad
        tip_padding.append(min(pad, margin))
    left, right = extents
    if max(left, right) < 4:
        return

    t0, t1 = -left, length + right
    knots = np.linspace(t0, t1, int(np.ceil((t1 - t0) / 24)) + 1)
    ridge = curve(knots)
    if np.any(np.linalg.norm(ridge[[0, -1]] - origin, axis=1) > 256.):
        return None
    padded = ridge
    if tip_padding[0] > 0:
        padded = np.concatenate((ridge[:1] - tip_padding[0] * direction, padded))
    if tip_padding[1] > 0:
        padded = np.concatenate((padded, ridge[-1:] + tip_padding[1] * direction))
    # Lateral room follows the tracked ridge and leaves both cap positions fixed.
    polygon = _curve_selection(padded, normal, pad, scale, size, allowed)
    if polygon is None:
        return
    candidate.update(start=ridge[0].tolist(), end=ridge[-1].tolist(),
                     length=float(np.linalg.norm(np.diff(ridge, axis=0), axis=1).sum()),
                     polygon=polygon.tolist(), reason=_REVIEW + (_TRUNCATED if capped else ''))


    return ridge


def _same_ridge(first, second):
    """Collapse proposals that independently recovered the same curved track."""
    direction = first[-1] - first[0]
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    left = first @ direction
    right = second @ direction
    if right[-1] < right[0]:
        right, second = right[::-1], second[::-1]
    if (np.diff(left) <= 0).any() or (np.diff(right) <= 0).any():
        return False
    if left[0] < right[0] - 2. or left[-1] > right[-1] + 2.:
        return False
    low, high = max(left[0], right[0]), min(left[-1], right[-1])
    samples = np.linspace(low, high, int(np.ceil((high - low) / 12)) + 1)
    separation = (np.interp(samples, left, first @ normal) -
                  np.interp(samples, right, second @ normal))
    return np.max(np.abs(separation)) <= 2.5 and np.ptp(separation) <= 2.5


def _refine_curves(found, gray, allowed, noise, scale, size):
    refined = []
    for candidate in found:
        origin = np.asarray([candidate['start'], candidate['end']])
        seed_length = candidate['length']
        ridge = _extend_curve(candidate, gray, allowed, noise, scale, size, origin)
        curved = ridge is not None
        # A supported initial extension can constrain a better local tangent
        # near the endpoints. Refit only within its existing narrow band.
        for _ in range(2):
            if ridge is None or candidate['support'] < .85 or candidate['length'] < seed_length + 24.:
                break
            extended = _extend_curve(candidate, gray, allowed, noise, scale, size, origin, prior=ridge)
            if extended is None:
                break
            ridge = extended
        if not curved:
            ridge = np.asarray([candidate['start'], candidate['end']])
        refined.append((candidate, ridge, curved))
    refined.sort(key=lambda item: (item[0]['_supplemental'], -item[0]['length'] * item[0]['support']))
    selected = []
    for candidate, ridge, curved in refined:
        if candidate.pop('_supplemental'):
            start, end = ridge[[0, -1]]
            direction = (end - start) / np.linalg.norm(end - start)
            normal = np.array([-direction[1], direction[0]])
            if _duplicates(start, end, direction, normal, (item[0] for item in selected)):
                continue
        if not any((curved or other_curved) and _same_ridge(ridge, other_ridge)
                   for _, other_ridge, other_curved in selected):
            selected.append((candidate, ridge, curved))
    return [candidate for candidate, _, _ in selected]


def detect(path, progress=lambda s: None):
    before = signature(path)
    raw = read_pixels(path)
    h, w = raw.shape[:2]
    scale = min(1., 2800 / max(h, w))
    shape = (round(w * scale), round(h * scale))
    rgb = raw[..., :3]
    covered = None
    if raw.shape[2] == 4:
        visible = raw[..., 3] > 0
        rgb = np.where(visible[..., None], rgb, 0)
        covered = cv2.resize(visible.astype(np.float32), shape, interpolation=cv2.INTER_AREA) >= 1.
        covered = cv2.erode(covered.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    gray = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA).max(2).astype(np.float32)
    residual = gray - cv2.medianBlur(gray, 5)
    samples = residual if covered is None else residual[covered]
    noise = max(1., float(np.median(np.abs(samples))) * 1.4826) if samples.size else 1.
    np.maximum(residual, 0, out=residual)

    # Reliable ground is excluded while uncertain sky remains available.
    from .sky_segment import segment_probability
    probability = segment_probability(path)
    allowed = np.ones(gray.shape, dtype=np.uint8)
    if probability is not None:
        allowed[cv2.resize(probability, shape) < .15] = 0
    if covered is not None:
        allowed[~covered] = 0
        residual[~covered] = 0

    found = _proposals(gray, residual, noise, allowed, scale, (w, h))
    crowded = len(found) > 80
    found = _refine_curves(found[:80], gray, allowed, noise, scale, (w, h))
    for n, candidate in enumerate(found, 1):
        candidate['id'] = f'candidate-{n}'
    if signature(path) != before:
        raise ValueError(tr('检测期间原片改变，请重新检测'))
    return dict(version=VERSION, input_signature=before,
                status='candidates' if found else 'no_candidates',
                label=tr("待确认 {v0} 个候选", v0=len(found)) if found else tr('未发现候选（可复查）'),
                candidates=found, crowded=crowded,
                semantic_classification='unconfirmed', size=[w, h])

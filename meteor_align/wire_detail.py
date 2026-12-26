"""Restore measured foreground line contrast while suppressing the sky projection."""
from .i18n import tr
import copy

import cv2
import numpy as np
from scipy.ndimage import median_filter

from .catalog_solver import vectors
from .panorama_target import canvas_from_payload


def normalize_records(records):
    """Validate optional repairs in the signed photographic mask record."""
    if records is None:
        return []
    if not isinstance(records, list) or len(records) > 2:
        raise ValueError(tr('细线修正最多两处。'))
    result = []
    for record in records:
        keys = {'version', 'canvas', 'region', 'source_id', 'star_source_ids', 'columns', 'ground_rows', 'sky_rows'}
        if (not isinstance(record, dict) or set(record) != keys
                or type(record['version']) is not int or record['version'] not in (1, 2)):
            raise ValueError(tr('细线修正格式无效。'))
        if not isinstance(record['canvas'], dict):
            raise ValueError(tr('细线修正确认画布无效。'))
        try:
            reference = canvas_from_payload(record['canvas'])
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(tr('细线修正确认画布无效。')) from error
        width, height = reference.size
        region = record['region']
        if (not isinstance(region, list) or len(region) != 4
                or any(type(value) is not int for value in region)):
            raise ValueError(tr('细线修正区域无效。'))
        x0, y0, x1, y1 = region
        if (not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)
                or not 32 <= x1 - x0 <= 1800 or not 32 <= y1 - y0 <= 512):
            raise ValueError(tr('细线修正区域超出有限范围。'))
        source_id = record['source_id']
        star_sources = record['star_source_ids']
        if (not isinstance(star_sources, list) or len(star_sources) != 2
                or any(not isinstance(name, str) or not name.strip() or len(name) > 128 for name in star_sources)
                or len(set(star_sources)) != 2):
            raise ValueError(tr('细线修正需要两张独立原片保护已观测星点。'))
        columns = record['columns']
        ground, sky = record['ground_rows'], record['sky_rows']
        if (not isinstance(source_id, str) or not source_id.strip() or len(source_id) > 128
                or not isinstance(columns, list) or not 2 <= len(columns) <= 16
                or any(type(x) is not int or not x0 <= x < x1 for x in columns)
                or any(b - a < 8 for a, b in zip(columns, columns[1:]))
                or columns[-1] - columns[0] < 40):
            raise ValueError(tr('细线修正来源或横坐标无效。'))
        if not isinstance(ground, list) or not isinstance(sky, list) or not 2 <= len(ground) == len(sky) <= 6:
            raise ValueError(tr('细线修正需要对应的两组原片证据。'))
        for group in (ground, sky):
            if any(not isinstance(rows, list) or len(rows) != len(columns)
                   or any(type(y) is not int or not y0 + 10 <= y < y1 - 10 for y in rows)
                   for rows in group):
                raise ValueError(tr('细线修正纵坐标无效。'))
            values = np.asarray(group)
            if np.any(np.diff(values, axis=0) < 5) or np.any(np.abs(np.diff(values, axis=1)) > .35 * np.diff(columns)):
                raise ValueError(tr('细线修正轨迹不满足细窄连贯结构。'))
        for previous in result:
            left, top, right, bottom = previous['region']
            if previous['canvas'] == record['canvas'] and max(x0, left) < min(x1, right) and max(y0, top) < min(y1, bottom):
                raise ValueError(tr('同一画布的细线修正区域须互相独立。'))
        result.append(copy.deepcopy(record))
    return result


def _rolloff(value):
    t = np.clip(value, 0., 1.)
    return t * t * (3. - 2. * t)


def _transmission(image, expected, y0, support):
    """Estimate narrow measured absorption, excluding adjacent line cores."""
    height, width = support.shape
    along = np.broadcast_to(np.arange(width, dtype=np.float32), (27, width)).copy()
    offset = np.arange(-13, 14, dtype=np.float32)
    bands = []
    evidence = []
    for guide in expected:
        result = np.zeros_like(image)
        bands.append(result)
        rows = offset[:, None] + guide[None, :]
        map_y = np.ascontiguousarray(rows - y0, dtype=np.float32)
        sampled = cv2.remap(image, along, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        visible = cv2.remap(support.astype(np.uint8), along, map_y, cv2.INTER_NEAREST).astype(bool)
        # Along each track, a median retains persistent absorption and rejects
        # isolated points, including stars, without introducing donor texture.
        sampled = median_filter(sampled, size=(1, 17, 1), mode='nearest')
        neighbours = [np.abs(rows - other[None, :]) > 3 for other in expected]
        background = (np.abs(offset)[:, None] >= 4.5) & visible & np.logical_and.reduce(neighbours)
        have_background = np.count_nonzero(background, axis=0) >= 6
        if not have_background.any():
            evidence.append(np.zeros(width, bool))
            continue
        # Missing columns are set to zero afterwards. Supply a finite dummy
        # value for the median to avoid an all-NaN column warning.
        background[0, ~have_background] = True
        reference = np.nanmedian(np.where(background[..., None], sampled, np.nan), axis=0)
        difference = (reference[None, ...] - sampled).max(2)
        near = np.abs(offset)[:, None] <= 2.5
        scores = np.where(near & visible, difference, -1e6)
        well_supported = have_background & (scores.max(0) >= 800) & (reference.min(1) >= 8000)
        evidence.append(well_supported)
        displacement = median_filter(offset[scores.argmax(0)], size=25, mode='nearest')
        trace = guide + displacement
        yy, xx = np.nonzero((np.abs(np.arange(y0, y0 + height)[:, None] - trace) < 3.3)
                            & well_supported & support)
        if not len(xx):
            continue
        locations = yy + y0 - guide[xx] - offset[0]
        indices = np.clip(locations.astype(int), 0, len(offset) - 2)
        fraction = (locations - indices)[:, None]
        value = sampled[indices, xx] * (1. - fraction) + sampled[indices + 1, xx] * fraction
        absorption = np.clip((reference[xx] - value) / np.maximum(6000., reference[xx]), 0., .80)
        weight = _rolloff((3.3 - np.abs(yy + y0 - trace[xx])) / 1.6)
        result[yy, xx] = np.maximum(result[yy, xx], absorption * weight[:, None])
    return bands, np.asarray(evidence)


def _stellar_weight(rgb, observations):
    # A horizontal baseline rejects the line itself. The 2-D response also
    # preserves a compact peak even when its pedestal intersects a wire.
    def residuals(image):
        grey = image.mean(2)
        along = median_filter(grey, size=(1, 13), mode='nearest')
        return grey - along, grey - cv2.GaussianBlur(grey, (0, 0), 1.7)

    neighbour = np.ones((3, 3), np.uint8)
    votes = []
    for source, cover in observations:
        horizontal, compact = residuals(source)
        maximum = cv2.dilate(compact, neighbour)
        candidate = cover & (compact > 1000.) & (compact >= .9 * maximum) & (horizontal > 500.)
        votes.append(candidate)

    horizontal, compact = residuals(rgb)
    strong = (horizontal > 4400.) & (horizontal == cv2.dilate(horizontal, neighbour))
    # Both rays must contain the same compact detail, with at most the local
    # sampling tolerance, before protecting a weaker rendered feature.
    verified = votes[0] & cv2.dilate(votes[1].astype(np.uint8), neighbour).astype(bool)
    verified |= votes[1] & cv2.dilate(votes[0].astype(np.uint8), neighbour).astype(bool)
    close = cv2.dilate(verified.astype(np.uint8), neighbour).astype(bool)
    observed = close & (compact > 700.) & (horizontal > 350.)
    core = cv2.dilate((observed | strong).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 3)
    return _rolloff(distance / 1.15)


def _side_reference(samples, mask):
    available = mask.sum(0) >= 2
    mask[0, ~available] = True
    samples = np.where(mask[..., None], samples, np.nan)
    return np.nanmedian(samples, axis=0), available


def _signed_ghost_profile(sky, rows, cover, guides, fallback_bands):
    """Measure nearby dark lobes and the bright ring in the sky projection."""
    sampled = median_filter(sky, size=(1, 9, 1), mode='nearest')
    for line, (guide, fallback) in enumerate(zip(guides, fallback_bands)):
        distance = rows - guide
        left = (-10 <= distance) & (distance <= -6) & cover
        right = (6 <= distance) & (distance <= 10) & cover
        for other, profile in enumerate(guides):
            if line != other:
                outside_neighbour = np.abs(rows - profile) > 5
                left &= outside_neighbour
                right &= outside_neighbour
        left_rgb, left_support = _side_reference(sampled, left)
        right_rgb, right_support = _side_reference(sampled, right)
        reference = .5 * (left_rgb + right_rgb)
        contrast = (reference - sampled) / np.maximum(reference, 6000)
        factor = _rolloff((5 - np.abs(distance)) / 1.2) * cover
        expanded = np.clip(contrast, -.066, .80) * factor[..., None]
        yield np.where((left_support & right_support)[None, :, None], expanded, fallback)


def _repair_background(rgb, sky, matte, cover, support, owned, width_fade,
                       true_rows, sky_rows, truth_bands, ghost_bands, concordance,
                       observations, origin_y):
    """Replace the measured wire component and preserve observed stellar residuals."""
    from .photographic_mask import _apply_highlight_shoulder
    from .wire_stars import preserve

    weights = [cv2.GaussianBlur(row[None, :].astype(np.float32), (7, 1), 1.3)[0] * row
               for row in concordance]
    truth = np.zeros_like(rgb)
    narrow_ghost = np.zeros_like(rgb)
    ghost = np.zeros_like(rgb)
    rows = (np.arange(rgb.shape[0], dtype=np.float32) + origin_y)[:, None]
    expanded_bands = _signed_ghost_profile(sky, rows, cover, sky_rows, ghost_bands)
    for true_band, ghost_band, expanded, weight in zip(truth_bands, ghost_bands, expanded_bands, weights):
        weight = weight[None, :, None]
        np.maximum(truth, true_band * weight, out=truth)
        np.maximum(narrow_ghost, ghost_band * weight, out=narrow_ghost)
        ghost += expanded * weight

    near_ghost = np.logical_or.reduce([np.abs(rows - line) <= 5 for line in sky_rows])
    clear = (np.maximum(truth, narrow_ghost).max(2) < .005) & cover & ~near_ghost
    softened_rgb = median_filter(rgb, size=(1, 17, 1), mode='nearest')
    background = cv2.GaussianBlur(softened_rgb * clear[..., None], (0, 0), 5)
    background_mass = cv2.GaussianBlur(clear.astype(np.float32), (0, 0), 5)
    background /= np.maximum(background_mass[..., None], .05)
    amount = ((1 - matte) * support * owned * width_fade).astype(np.float32)
    affected = (amount > 0) & np.any(truth != ghost, axis=2)
    if not affected.any():
        return dict(status='insufficient_line_evidence', supported_pixels=0, changed_pixels=0)
    if not np.any(affected & observations[0][1] & observations[1][1]):
        return dict(status='insufficient_star_evidence', supported_pixels=0, changed_pixels=0)

    difference = background * (ghost - truth) * amount[..., None]
    corrected = _apply_highlight_shoulder(rgb, difference)
    background_changed = affected & np.any(np.rint(corrected).clip(0, 65535) != np.rint(rgb).clip(0, 65535), axis=2)
    adjusted_stars = preserve(rgb, corrected, cover, observations,
                              np.asarray(true_rows) - origin_y, np.asarray(sky_rows) - origin_y,
                              background_changed)
    original = rgb[affected]
    replacement = corrected[affected]
    changed = np.any(np.rint(replacement).clip(0, 65535) != np.rint(original).clip(0, 65535), axis=1)
    rgb[affected] = replacement
    return dict(status='applied', supported_pixels=int(affected.sum()), changed_pixels=int(changed.sum()),
                preserved_star_pixels=adjusted_stars)


def _repair(rgb, sky, original, matte, cover, source_support, observations, record, origin):
    x0, y0 = origin
    left, top, right, bottom = record['region']
    height, width = matte.shape
    columns = np.arange(x0, x0 + width)
    rows = np.arange(y0, y0 + height)
    support = cover & source_support
    first, last = record['columns'][0], record['columns'][-1]
    in_span = (columns >= first) & (columns <= last)
    used_columns = in_span & np.any(support & (matte < .98), axis=0)
    if np.count_nonzero(used_columns) < 40:
        return dict(status='insufficient_overlap', supported_pixels=0, changed_pixels=0)

    def guides(group):
        return [np.interp(columns, record['columns'], curve).astype(np.float32) for curve in group]

    true_rows = guides(record['ground_rows'])
    sky_rows = guides(record['sky_rows'])
    truth_bands, true_support = _transmission(original, true_rows, y0, source_support)
    ghost_bands, wrong_support = _transmission(sky, sky_rows, y0, cover)
    concordance = true_support & wrong_support & used_columns
    if np.min(np.mean(concordance[:, used_columns], axis=1)) < .45:
        return dict(status='insufficient_line_evidence', supported_pixels=0, changed_pixels=0)
    width_fade = _rolloff((columns - first) / 25.) * _rolloff((last - columns) / 25.)
    owned = ((rows >= top) & (rows < bottom))[:, None] & in_span[None, :]
    if record['version'] == 2:
        return _repair_background(rgb, sky, matte, cover, support, owned, width_fade, true_rows, sky_rows,
                                  truth_bands, ghost_bands, concordance, observations, y0)
    truth, ghost = np.zeros_like(rgb), np.zeros_like(rgb)
    for truth_band, ghost_band, paired in zip(truth_bands, ghost_bands, concordance):
        weight = cv2.GaussianBlur(paired[None, :].astype(np.float32), (7, 1), 1.3)[0] * paired
        np.maximum(truth, truth_band * weight[None, :, None], out=truth)
        np.maximum(ghost, ghost_band * weight[None, :, None], out=ghost)
    amount = (1. - matte) * width_fade * (owned & support) * _stellar_weight(rgb, observations)
    affected = (amount > 0) & np.any(truth != ghost, axis=2)
    base = rgb[affected]
    strength = amount[affected, None]
    old_absorption = ghost[affected]
    # The ground-side absorption belongs on the same local sky background.
    # First estimate that background in proportion to the observed sky error.
    reference = base / np.maximum(1. - strength * old_absorption, .55)
    from .photographic_mask import _apply_highlight_shoulder
    repaired = _apply_highlight_shoulder(base, reference * (old_absorption - truth[affected]) * strength)
    np.copyto(repaired, base, where=base >= 65000.)
    changed = np.any(np.rint(repaired).clip(0, 65535) != np.rint(base).clip(0, 65535), axis=1)
    rgb[affected] = repaired
    return dict(status='applied', supported_pixels=int(affected.sum()), changed_pixels=int(changed.sum()))


def _sample_bound_sky(item, photo, coords, probability_folder):
    from pathlib import Path

    from .foreground_detail import refine_probability
    from .local_matte import sky_matte, strict_sky_sampling
    from .render_sampling import sample_region

    filename = item['id'] + '-prob.npy'
    if Path(filename).name != filename:
        return None
    path = Path(probability_folder) / filename
    if not path.is_file():
        return None
    probability = np.load(path)
    refined, _ = refine_probability(photo, probability, item['content_role'])
    mask = sky_matte(refined, item)
    image, edge, matte = sample_region(photo, mask, coords, (0., 0., 0.))
    confidence = edge * (matte == 0 if strict_sky_sampling(item) else 1 - matte)
    return image, confidence > .20


def apply(rgb, sky, matte, cover, canvas, records, project, ground, *, probability_folder=None):
    """Recheck each signed repair using sparse source and rendered sky samples."""
    from .astrometry import bound_model
    from .detail_cache import read_pixels
    from .ground_camera import pixels
    from .render_sampling import sample_region

    reports = []
    sources = {item['id']: item for item in project['sources']}
    payload = canvas.payload()
    for record in normalize_records(records):
        source = record['source_id']
        item = sources.get(source)
        star_items = [sources.get(name) for name in record['star_source_ids']]
        if (item is None or source not in ground['poses'] or item['content_role'] != 'mixed'
                or any(star is None or star['content_role'] == 'ground' or not star.get('astrometry')
                       for star in star_items)):
            reports.append(dict(status='source_unavailable', supported_pixels=0, changed_pixels=0))
            continue
        # A proxy cannot reliably resolve an originally one-pixel structure.
        # Native checks and exports use the identical confirmed canvas; a
        # preview can present that native result via the normal reuse path.
        if record['canvas'] != payload:
            reports.append(dict(status='native_canvas_required', supported_pixels=0, changed_pixels=0))
            continue
        use_source_matte = record['version'] == 2
        if use_source_matte and probability_folder is None:
            reports.append(dict(status='insufficient_star_evidence', supported_pixels=0, changed_pixels=0))
            continue
        left, top, right, bottom = record['region']
        x0, x1 = max(0, left - 29), min(canvas.size[0], right + 29)
        y0, y1 = max(0, top - 20), min(canvas.size[1], bottom + 20)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        directions = canvas.pixel_to_sky_points(np.c_[xx.ravel(), yy.ravel()])
        rays = vectors(directions)
        source_rays = np.einsum('ij,kj->ik', rays, np.asarray(ground['poses'][source]), optimize=False)
        coords = pixels(source_rays, ground, source).astype(np.float32).reshape(*xx.shape, 2)
        source_pixels = read_pixels(item['path'])
        no_mask = np.zeros((2, 2), np.float32)
        original, edge, _ = sample_region(source_pixels, no_mask, coords, (0., 0., 0.))
        del source_pixels
        observations = []
        for star in star_items:
            sky_coords = bound_model(star['astrometry'], star['path']).sky_to_pixel_points(directions)
            sky_coords = sky_coords.astype(np.float32).reshape(*xx.shape, 2)
            photo = read_pixels(star['path'])
            if use_source_matte:
                observation = _sample_bound_sky(star, photo, sky_coords, probability_folder)
                if observation is None:
                    break
            else:
                sampled, available, _ = sample_region(photo, no_mask, sky_coords, (0., 0., 0.))
                observation = sampled, available > 1e-5
            observations.append(observation)
            del photo
        if len(observations) != 2:
            reports.append(dict(status='insufficient_star_evidence', supported_pixels=0, changed_pixels=0))
            continue
        roi = np.s_[y0:y1, x0:x1]
        reports.append(_repair(rgb[roi], sky[roi], original, matte[roi], cover[roi], edge > .05,
                               observations, record, (x0, y0)))
    return dict(records=reports, supported_pixels=sum(p['supported_pixels'] for p in reports),
                changed_pixels=sum(p['changed_pixels'] for p in reports))

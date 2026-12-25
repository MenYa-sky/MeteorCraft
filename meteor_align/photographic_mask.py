"""Project-bound soft adjustment of the existing sky/ground photographic mix."""

from .i18n import tr
import math

import cv2
import numpy as np

from .catalog_solver import vectors


MAX_BRUSHES = 24
MIN_RADIUS_PX = 8
MAX_RADIUS_PX = 240


def normalize(record):
    """Return a bounded, JSON-safe non-empty mask, or None for automatic."""
    if record is None:
        return None
    if (not isinstance(record, dict) or set(record) - {'version', 'brushes', 'inputs_digest', 'wire_details', 'source_background', 'coordinate_frame'}
            or type(record.get('version')) is not int or record['version'] != 1):
        raise ValueError(tr('天地蒙版格式无效。'))
    from .relative_panorama import canvas_frame_name

    frame = record.get('coordinate_frame', 'ICRS')
    if not canvas_frame_name(frame):
        raise ValueError(tr('天地蒙版坐标系无效。'))
    digest = record.get('inputs_digest')
    if digest is not None and (not isinstance(digest, str) or len(digest) != 64
                               or any(char not in '0123456789abcdef' for char in digest)):
        raise ValueError(tr('天地蒙版底图绑定无效。'))
    wires = []
    if 'wire_details' in record:
        from .wire_detail import normalize_records
        wires = normalize_records(record['wire_details'])
    background = []
    if 'source_background' in record:
        from .source_background import normalize_records
        background = normalize_records(record['source_background'])
    brushes = record.get('brushes', [] if wires or background else None)
    if not isinstance(brushes, list) or len(brushes) > MAX_BRUSHES:
        raise ValueError(tr("天地蒙版最多保留 {MAX_BRUSHES} 处调整。", MAX_BRUSHES=MAX_BRUSHES))
    clean = []
    for brush in brushes:
        if not isinstance(brush, dict) or set(brush) != {'direction', 'radius_rad', 'bias'}:
            raise ValueError(tr('天地蒙版选区无效。'))
        direction = brush['direction']
        radius, bias = brush['radius_rad'], brush['bias']
        if not isinstance(direction, list) or len(direction) != 3 or any(
            type(value) not in (int, float) or not -2 <= value <= 2
            for value in [*direction, radius, bias]
        ):
            raise ValueError(tr('天地蒙版坐标或强度无效。'))
        if abs(math.hypot(*direction) - 1) > 1e-7 or not 1e-7 <= radius <= .35 or not 0 < abs(bias) <= 1:
            raise ValueError(tr('天地蒙版坐标、半径或强度超出范围。'))
        clean.append(dict(direction=list(map(float, direction)), radius_rad=float(radius), bias=float(bias)))
    if not clean and not wires and not background:
        return None
    normalized = dict(version=1, brushes=clean)
    if 'coordinate_frame' in record:
        normalized['coordinate_frame'] = frame
    if digest is not None:
        normalized['inputs_digest'] = digest
    if wires:
        normalized['wire_details'] = wires
    if background:
        normalized['source_background'] = background
    return normalized


def normalize_for_canvas(record, canvas):
    from .relative_panorama import coordinate_frame

    normalized = normalize(record)
    if normalized and normalized.get('coordinate_frame', 'ICRS') != coordinate_frame(canvas):
        raise ValueError(tr('天地蒙版与当前底图坐标系不一致，请使用当前底图重新编辑蒙版。'))
    return normalized


def brush_at(canvas, roi, size, point, radius_px, bias):
    """Convert a click on the signed native-density detail crop to a sphere."""
    if len(point) != 2 or not np.isfinite(point).all() or np.any(np.asarray(point) < 0) or np.any(np.asarray(point) > 1):
        raise ValueError(tr('请选择检查图内的位置。'))
    if type(radius_px) is not int or not MIN_RADIUS_PX <= radius_px <= MAX_RADIUS_PX:
        raise ValueError(tr('天地蒙版半径超出范围。'))
    w, h = np.asarray(size) - 1
    x, y, width, height = roi
    center = (np.asarray([x, y]) + np.asarray(point) * [width, height]) * (np.asarray(canvas.size) - 1)
    if np.any(center < 0) or np.any(center > np.asarray(canvas.size) - 1):
        raise ValueError(tr('此处位于原尺寸画布之外。'))
    step = np.asarray([width, height]) * (np.asarray(canvas.size) - 1) / [w, h]
    offset = step * radius_px
    probes = np.asarray([center, center + [offset[0], 0], center + [0, offset[1]]])
    directions = vectors(canvas.pixel_to_sky_points(probes))
    radii = 2 * np.arcsin(np.clip(np.linalg.norm(directions[1:] - directions[0], axis=1) / 2, 0, 1))
    brush = dict(direction=directions[0].tolist(), radius_rad=float(np.min(radii)), bias=bias)
    return normalize(dict(version=1, brushes=[brush]))['brushes'][0]


def _circle_bounds(canvas, direction, radius):
    # Available projections are the finite, continuous local Mercator/stereo
    # and finite stereo surround. Project the angular disk perimeter.
    ref = np.eye(3)[np.argmin(np.abs(direction))]
    tangent = np.cross(direction, ref)
    tangent /= np.linalg.norm(tangent)
    transverse = np.cross(direction, tangent)
    angle = np.linspace(0, 2 * np.pi, 129)
    edge = (np.cos(radius) * direction +
            np.sin(radius) * (np.cos(angle[:, None]) * tangent + np.sin(angle[:, None]) * transverse))
    points = np.concatenate((direction[None], edge))
    sky = np.rad2deg(np.c_[np.arctan2(points[:, 1], points[:, 0]), np.arcsin(np.clip(points[:, 2], -1, 1))])
    pixels = canvas.sky_to_pixel_points(sky)
    if not np.isfinite(pixels).all():
        return (0, 0, *canvas.size)
    # Pad the sampled projection before evaluating exact angular weights.
    low = np.floor(pixels.min(axis=0))
    high = np.ceil(pixels.max(axis=0)) + 1
    margin = np.maximum(3., (high - low) / 80)
    x0, y0 = np.clip(low - margin, 0, canvas.size).astype(int)
    x1, y1 = np.clip(high + margin, 0, canvas.size).astype(int)
    return x0, y0, x1, y1


def _low_frequency(sky, ground, valid, sigma, reduction):
    height, width = valid.shape
    right = -width % reduction
    bottom = -height % reduction
    field_size = ((width + right) // reduction, (height + bottom) // reduction)

    def coarse(image):
        if reduction == 1:
            return image
        padded = cv2.copyMakeBorder(image, 0, bottom, 0, right, cv2.BORDER_CONSTANT)
        return cv2.resize(padded, field_size, interpolation=cv2.INTER_AREA)

    def smooth(data, factor):
        return cv2.GaussianBlur(data, (0, 0), max(.7, sigma * factor / reduction))

    # Detect structure on the same preview-scale chart for both draft and
    # native delivery. Native star counts otherwise dominate the estimator
    # after expanding their protection bands to native pixel density.
    weights = coarse(valid.astype(np.float32))
    sky_field = coarse(sky * valid[..., None]) / np.maximum(weights[..., None], 1e-6)
    land_field = coarse(ground * valid[..., None]) / np.maximum(weights[..., None], 1e-6)
    sky_light = sky_field.mean(axis=2)
    land_light = land_field.mean(axis=2)
    local_weight = np.maximum(smooth(weights, .25), 1e-6)
    sky_bg = smooth(sky_light * weights, .25) / local_weight
    land_bg = smooth(land_light * weights, .25) / local_weight
    dark = land_bg - land_light > np.maximum(768, .08 * land_bg)
    stars = ((sky_light - sky_bg > np.maximum(1024, .09 * sky_bg))
             | (land_light - land_bg > np.maximum(1024, .09 * land_bg))
             | (np.maximum(sky_field.max(axis=2), land_field.max(axis=2)) >= 65000))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    protected = cv2.dilate(((weights > 0) & (dark | stars)).astype(np.uint8), kernel) > 0
    safe_weights = weights * ~protected
    support = smooth(safe_weights, 1.)
    difference = smooth((land_field - sky_field) * safe_weights[..., None], 1.) / np.maximum(support[..., None], 1e-6)
    if reduction > 1:
        padded_size = width + right, height + bottom
        difference = cv2.resize(difference, padded_size, interpolation=cv2.INTER_LINEAR)[:height, :width]
        support = cv2.resize(support, padded_size, interpolation=cv2.INTER_LINEAR)[:height, :width]

    # Do not punch holes around stars in the applied correction. The final
    # gate uses real native coverage, independent of structure estimation.
    distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
    shared = np.clip(distance / max(2., sigma * 1.2), 0., 1.)
    fade = shared * shared * (3. - 2. * shared)
    support = np.clip(support / .2, 0., 1.)
    fade *= support * support * (3. - 2. * support)
    return difference, fade


def _apply_highlight_shoulder(rgb, offset):
    """Roll corrections into the channel headroom before 16-bit quantization."""
    # Leave one complete code value below full scale. The positive shoulder
    # joins the linear offset with a matching slope and never crosses its limit.
    headroom = np.maximum(65534. - rgb, 0.)
    knee = .75 * headroom
    bright = offset > knee
    extra = offset[bright] - knee[bright]
    tail = headroom[bright] - knee[bright]
    offset[bright] = knee[bright] + tail * (extra / (tail + extra))

    # Fade darkening smoothly near full scale so previously clipped detail
    # does not turn into a dark point surrounded by an unchanged bright rim.
    darken = offset < 0
    fade = np.clip(headroom[darken] / 4096., 0., 1.)
    offset[darken] *= fade * fade * (3. - 2. * fade)
    return rgb + offset


def apply(rgb, sky, ground, matte, sky_cover, owners, canvas, photographic_mask, terrain_sky=None):
    """Adjust only low-frequency RGB in real shared output coverage, in place."""
    record = normalize_for_canvas(photographic_mask, canvas)
    report = dict(brushes=0, shared_pixels=0, changed_pixels=0)
    if record is None or not record['brushes']:
        return report
    w, h = canvas.size
    sigma = max(1.5, max(w, h) * 5. / 1200.)
    reduction = math.ceil(max(w, h) / 1200.)
    pad = math.ceil(5 * sigma) + 8 + reduction
    regions = []
    for brush in record['brushes']:
        direction = np.asarray(brush['direction'])
        radius = brush['radius_rad']
        bounds = _circle_bounds(canvas, direction, radius)
        if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
            regions.append((bounds, direction, (2 * math.sin(radius / 2)) ** 2, brush['bias']))
    report['brushes'] = len(record['brushes'])
    if not regions:
        return report

    # Keep the extra working memory bounded even when marks are far apart.
    tile_size = 256
    tiles = set()
    for (x0, y0, x1, y1), _, _, _ in regions:
        tiles.update((x, y) for y in range(y0 // tile_size, (y1 - 1) // tile_size + 1)
                     for x in range(x0 // tile_size, (x1 - 1) // tile_size + 1))
    for col, row in sorted(tiles):
        x0, y0 = col * tile_size, row * tile_size
        x1, y1 = min(w, x0 + tile_size), min(h, y0 + tile_size)
        view = np.s_[y0:y1, x0:x1]
        coverage = sky_cover[view] & (owners[view] >= 0) & (matte[view] > 1e-5)
        if terrain_sky is not None:
            coverage &= terrain_sky[view] > .70
        if not coverage.any():
            continue
        yy, xx = np.nonzero(coverage)
        ray = vectors(canvas.pixel_to_sky_points(np.c_[xx + x0, yy + y0]))
        mix = np.zeros(len(ray), np.float32)
        for (left, top, right, bottom), direction, radius_sq, bias in regions:
            if x0 >= right or x1 <= left or y0 >= bottom or y1 <= top:
                continue
            sq = np.sum(np.square(ray - direction), axis=1)
            weight = np.clip(1 - sq / radius_sq, 0, 1)
            weight[~np.isfinite(weight)] = 0
            weight *= weight * (3. - 2. * weight)
            mix += (bias - mix) * weight
        active = mix != 0
        if not active.any():
            continue
        report['shared_pixels'] += int(active.sum())
        yy, xx, mix = yy[active], xx[active], mix[active]
        # Keep the coarse field on a single grid across all native tiles.
        left = max(0, ((x0 - pad) // reduction) * reduction)
        top = max(0, ((y0 - pad) // reduction) * reduction)
        right = min(w, math.ceil((x1 + pad) / reduction) * reduction)
        bottom = min(h, math.ceil((y1 + pad) / reduction) * reduction)
        expanded = np.s_[top:bottom, left:right]
        valid = sky_cover[expanded] & (owners[expanded] >= 0) & (matte[expanded] > 1e-5)
        if terrain_sky is not None:
            valid &= terrain_sky[expanded] > .70
        difference, fade = _low_frequency(sky[expanded], ground[expanded], valid, sigma, reduction)
        loc = (yy + y0 - top, xx + x0 - left)
        old_weight = matte[view][yy, xx]
        amount = np.where(mix < 0, mix * old_weight, mix * (1 - old_weight)) * fade[loc]
        if terrain_sky is not None:
            confidence = np.clip((terrain_sky[view][yy, xx] - .70) / .20, 0., 1.)
            amount *= confidence * confidence * (3. - 2. * confidence)
        target = rgb[view]
        old = target[yy, xx]
        adjusted = _apply_highlight_shoulder(old, difference[loc] * amount[:, None])
        before = np.rint(old).clip(0, 65535)
        after = np.rint(adjusted).clip(0, 65535)
        report['changed_pixels'] += int(np.count_nonzero(np.any(before != after, axis=1)))
        target[yy, xx] = adjusted
    return report

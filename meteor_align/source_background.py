"""Explicit low-frequency recovery from the sampled original ground winner."""

from .i18n import tr
from dataclasses import dataclass, field

import cv2
import numpy as np

from .panorama_target import canvas_from_payload
from .photographic_mask import _apply_highlight_shoulder


_SIGMA = 14.
_PAD = 56
_MAX_REGIONS = 2
_MAX_AREA = 1024 * 1024


def region_at(canvas, roi, size, point, radius_px, strength):
    """Map an explicit click in the signed detail view to a native region."""
    from .photographic_mask import MIN_RADIUS_PX, MAX_RADIUS_PX

    if (type(radius_px) is not int or not MIN_RADIUS_PX <= radius_px <= MAX_RADIUS_PX
            or len(point) != 2 or len(roi) != 4 or len(size) != 2):
        raise ValueError(tr('原片背景选区参数无效。'))
    values = np.asarray([*point, *roi, *size], dtype=float)
    if (not np.isfinite(values).all() or np.any(np.asarray(point) < 0)
            or np.any(np.asarray(point) > 1) or np.any(np.asarray(size) <= 1)
            or min(roi[2:]) <= 0):
        raise ValueError(tr('请选择有效高清图内的位置。'))
    native = np.asarray(canvas.size) - 1
    center = (np.asarray(roi[:2]) + np.asarray(point) * roi[2:]) * native
    radius = np.asarray(roi[2:]) * native / (np.asarray(size) - 1) * radius_px
    low = np.floor(center - radius).astype(int)
    high = (np.ceil(center + radius) + 1).astype(int)
    if np.any(low < 0) or np.any(high > canvas.size):
        raise ValueError(tr('选区靠近画布边缘，请缩小半径或选择更靠内的位置。'))
    record = dict(version=1, canvas=canvas.payload(), region=[*low.tolist(), *high.tolist()], strength=strength)
    return normalize_records([record])[0]


def normalize_records(records):
    """Validate small regions on the exact, confirmed native output chart."""
    if records is None:
        return []
    if not isinstance(records, list) or len(records) > _MAX_REGIONS:
        raise ValueError(tr('同源背景恢复最多保留两处。'))
    result = []
    for record in records:
        if (not isinstance(record, dict) or set(record) != {'version', 'canvas', 'region', 'strength'}
                or type(record['version']) is not int or record['version'] != 1):
            raise ValueError(tr('同源背景恢复记录无效。'))
        payload = record['canvas']
        region = record['region']
        strength = record['strength']
        if (not isinstance(payload, dict) or payload.get('projection') != 'scaled_native_v1'
                or type(strength) not in (int, float) or not 0 <= strength <= 1
                or not isinstance(region, list) or len(region) != 4 or any(type(v) is not int for v in region)):
            raise ValueError(tr('同源背景恢复需要已确认的原尺寸选区及 0–1 的强度。'))
        size = payload.get('size')
        if (not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 2 for v in size)
                or size[0] * size[1] > 100_000_000):
            raise ValueError(tr('同源背景恢复画布尺寸无效。'))
        try:
            canvas = canvas_from_payload(payload).payload()
        except (ValueError, KeyError, AttributeError, TypeError, OverflowError) as error:
            raise ValueError(tr('同源背景恢复画布无效。')) from error
        x0, y0, x1, y1 = region
        width, height = x1 - x0, y1 - y0
        if (canvas != payload or not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1])
                or min(width, height) < 4 or width * height > _MAX_AREA
                or max(width, height) > 2048):
            raise ValueError(tr('同源背景恢复选区超出原尺寸画布或局部处理范围。'))
        result.append(dict(version=1, canvas=canvas, region=list(region), strength=float(strength)))
    return result


@dataclass
class _Window:
    region: list
    strength: float
    bounds: tuple
    winner: np.ndarray
    probability: np.ndarray
    source_valid: np.ndarray
    result_index: int
    before_mask: np.ndarray | None = None

    @property
    def view(self):
        x0, y0, x1, y1 = self.bounds
        return np.s_[y0:y1, x0:x1]


@dataclass
class _Capture:
    requested: int
    windows: list = field(default_factory=list)
    records: list = field(default_factory=list)


def capture_winners(ground_rgb, ground_sky, owners, canvas, records, *, full):
    """Keep only original winner data needed by the selected regions."""
    records = normalize_records(records)
    captured = _Capture(len(records))
    if not records:
        return captured
    w, h = canvas.size
    for record in records:
        region = record['region']
        outcome = dict(region=region, changed_pixels=0)
        captured.records.append(outcome)
        if not full:
            status, reason = 'native_canvas_required', tr('同源背景恢复仅在原尺寸结果计算。')
        elif record['canvas'] != canvas.payload():
            status, reason = 'canvas_changed', tr('原尺寸画布已变化，请重新确认同源背景选区。')
        elif record['strength'] == 0:
            status, reason = 'zero_strength', tr('同源背景恢复强度为零。')
        elif ground_sky is None:
            status, reason = 'missing_evidence', tr('缺少原赢家的天空覆盖证据。')
        else:
            x0, y0, x1, y1 = region
            bounds = (max(0, x0 - _PAD), max(0, y0 - _PAD), min(w, x1 + _PAD), min(h, y1 + _PAD))
            left, top, right, bottom = bounds
            view = np.s_[top:bottom, left:right]
            captured.windows.append(_Window(region, record['strength'], bounds, ground_rgb[view].copy(),
                                            ground_sky[view].copy(), owners[view] >= 0, len(captured.records) - 1))
            continue
        outcome.update(status=status, reason=reason)
    return captured


def capture_base(rgb, captured):
    """Snapshot the same coordinates immediately before the dual-layer edit."""
    for item in captured.windows:
        item.before_mask = rgb[item.view].copy()


def _smooth(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def _correct(item, target, ground, matte, cover):
    x0, y0, x1, y1 = item.region
    left, top, right, bottom = item.bounds
    yy, xx = np.ogrid[top:bottom, left:right]
    ellipse = 1 - ((2 * xx - x0 - x1) / (x1 - x0)) ** 2 - ((2 * yy - y0 - y1) / (y1 - y0)) ** 2
    focus = _smooth(ellipse / .60) * item.strength
    # The original publication Alpha is sky*(1-matte)+matte. Keep this
    # optional color restoration clear of translucent foreground edges.
    opaque = cover | (np.rint(matte * 65535.) == 65535)
    residual = (item.winner - ground) - (target - item.before_mask)
    trusted = (item.source_valid & (item.probability > .95) & (matte >= .995) & opaque
               & np.isfinite(residual).all(axis=2))
    if not (trusted & (focus > 0)).any():
        return None
    confidence = _smooth((item.probability - .95) / .04)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(trusted.astype(np.uint8), connectivity=4)
    # The target is the measured original winner. Subtract the preceding
    # dual-layer adjustment so applying both modes does not double-correct.
    changed = 0
    for label in np.unique(labels[trusted & (focus > 0)]):
        bx, by, width, height, area = map(int, stats[label])
        if area < 16:
            continue
        view = np.s_[max(0, by - 8):min(bottom - top, by + height + 8),
                     max(0, bx - 8):min(right - left, bx + width + 8)]
        component = labels[view] == label
        values = np.where(component, confidence[view], 0.).astype(np.float32)
        weights = cv2.GaussianBlur(values, (0, 0), _SIGMA, borderType=cv2.BORDER_CONSTANT)
        field = cv2.GaussianBlur(np.where(component[..., None], residual[view], 0.) * values[..., None],
                                (0, 0), _SIGMA, borderType=cv2.BORDER_CONSTANT) / np.maximum(weights[..., None], 1e-6)
        distance = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 3)
        strength = focus[view] * _smooth(weights / .65) * _smooth(distance / 8) * confidence[view]
        active = component & (strength > 0)
        patch = target[view]
        prior = patch[active]
        updated = _apply_highlight_shoulder(prior, field[active] * strength[active, None]).astype(
            patch.dtype, copy=False
        )
        changed += int(np.count_nonzero(np.any(
            np.rint(prior).clip(0, 65535) != np.rint(updated).clip(0, 65535), axis=1
        )))
        patch[active] = updated
    return changed


def apply(rgb, ground_rgb, matte, sky_cover, captured):
    """Restore local RGB toward the measured source background in place."""
    records = [dict(row) for row in captured.records]
    report = dict(requested_regions=captured.requested, applied_regions=0, changed_pixels=0,
                  ground_only_pixels=0, records=records)
    initial = []
    for item in captured.windows:
        x0, y0, x1, y1 = item.region
        initial.append(np.rint(rgb[y0:y1, x0:x1]).clip(0, 65535).astype(np.uint16))
    for item in captured.windows:
        if item.before_mask is None:
            raise ValueError(tr('缺少摄影蒙版调整前的同源背景记录。'))
        corrected = _correct(item, rgb[item.view], ground_rgb[item.view], matte[item.view], sky_cover[item.view])
        outcome = records[item.result_index]
        if corrected:
            outcome.update(status='applied', changed_pixels=corrected)
            report['applied_regions'] += 1
        elif corrected is None:
            outcome.update(status='no_support', reason=tr('选区内无可信的同源天空覆盖。'))
        else:
            outcome.update(status='no_change', reason=tr('选区未产生可量化的颜色变化。'))
    masks = []
    for index, item in enumerate(captured.windows):
        x0, y0, x1, y1 = item.region
        view = np.s_[y0:y1, x0:x1]
        active = np.any(np.rint(rgb[view]).clip(0, 65535) != initial[index], axis=2)
        # The second window may overlap the first. Count a final pixel once.
        for prev, prev_active in masks:
            px0, py0, px1, py1 = prev.region
            left, top, right, bottom = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
            if left < right and top < bottom:
                active[top-y0:bottom-y0, left-x0:right-x0] &= ~prev_active[top-py0:bottom-py0, left-px0:right-px0]
        masks.append((item, active))
        report['changed_pixels'] += int(active.sum())
        report['ground_only_pixels'] += int((active & ~sky_cover[view]).sum())
    report['skipped'] = [row for row in records if row['status'] != 'applied']
    return report

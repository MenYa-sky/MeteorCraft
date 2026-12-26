"""Verify original-photo controls and constrain sky-only camera refinement."""

from .i18n import tr
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import re

import numpy as np
import tifffile

from .sky_segment import segment_probability


_CAMERA_FIELD = re.compile(rb' ([A-Za-z]+)([-+=0-9.eE]+)(?= |$)')
_ORIENTATION = (b'y', b'p', b'r')
_LENS_AND_POSITION = (b'f', b'v', b'a', b'b', b'c', b'd', b'e', b'g', b't',
                      b'TrX', b'TrY', b'TrZ', b'Tpy', b'Tpp', b'j')
_CLOSE_CAPTURE_SECONDS = 60
_LONG_CAPTURE_SECONDS = 320


def control_groups(rows):
    """Read ordinary PTO control points, with the smaller image index first."""
    controls = defaultdict(list)
    for row in rows:
        if not row.startswith(b'c '):
            continue
        fields = {field[:1]: field[1:] for field in row.split()[1:]}
        if fields.get(b't', b'0') != b'0':
            continue
        first, second = int(fields[b'n']), int(fields[b'N'])
        left = float(fields[b'x']), float(fields[b'y'])
        right = float(fields[b'X']), float(fields[b'Y'])
        if first < second:
            controls[first, second].append((*left, *right))
        elif first > second:
            controls[second, first].append((*right, *left))
    return controls


def control_rows(controls):
    return [f'c n{i} N{j} x{x:.5f} y{y:.5f} X{u:.5f} Y{v:.5f} t0'.encode()
            for (i, j), points in controls.items() for x, y, u, v in points]


def _cameras(rows):
    return [dict(_CAMERA_FIELD.findall(row)) for row in rows if row.startswith(b'i ')]


def image_sizes(rows):
    return np.array([(int(camera[b'w']), int(camera[b'h'])) for camera in _cameras(rows)])


def _horizontal_fields_of_view(rows):
    cameras = _cameras(rows)
    values = []
    for camera in cameras:
        if camera.get(b'f') != b'0':
            raise ValueError(tr('同名点球面筛选需要直线投影的原片。'))
        value = camera[b'v']
        visited = set()
        while value.startswith(b'='):
            linked = int(value[1:])
            if not 0 <= linked < len(cameras) or linked in visited:
                raise ValueError(tr('相机视场角链接无效。'))
            visited.add(linked)
            value = cameras[linked][b'v']
        field = float(value)
        if not 0 < field < 180:
            raise ValueError(tr('相机视场角无效。'))
        values.append(field)
    return values


def _capture_time(path):
    with tifffile.TiffFile(path) as photo:
        tag = photo.pages[0].tags.get('ExifTag')
        exif = tag.value if tag is not None else None
    if not isinstance(exif, dict):
        return None
    value = exif.get('DateTimeOriginal')
    if not isinstance(value, str):
        return None
    try:
        instant = datetime.strptime(value.strip(), '%Y:%m:%d %H:%M:%S')
    except ValueError:
        return None
    subsecond = str(exif.get('SubsecTimeOriginal', '')).strip()
    fraction = float('0.' + subsecond) if subsecond.isascii() and subsecond.isdecimal() else 0.0
    return (instant - datetime(1970, 1, 1)).total_seconds() + fraction


def _elapsed(first, second):
    if first is None or second is None:
        return None
    return abs(first - second)


def _unit_rays(coords, size, field):
    focal = size[0] / (2 * np.tan(np.deg2rad(field) / 2))
    rays = np.c_[(coords - (size - 1) / 2) / focal, np.ones(len(coords))]
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _rotation(left, right):
    u, _, vt = np.linalg.svd(left.T @ right)
    return (u * [1, 1, np.linalg.det(u @ vt)]) @ vt


def _rotation_errors(left, right, rotation):
    chord = np.linalg.norm(left @ rotation - right, axis=1).clip(0, 2)
    return np.rad2deg(2 * np.arcsin(chord / 2))


def _rotation_inliers(left, right, rng):
    samples = rng.random((32, len(left))).argpartition(3, axis=1)[:, :4]
    best_score = (0, 0.0)
    best_indices = None
    for sample in [np.arange(len(left)), *samples]:
        errors = _rotation_errors(left, right, _rotation(left[sample], right[sample]))
        good = np.flatnonzero(errors < .36)
        if len(good) >= 4:
            score = (len(good), -np.median(errors[good]))
            if score > best_score:
                best_score, best_indices = score, good
    if best_indices is None:
        return np.empty(0, int), np.empty(0)
    errors = _rotation_errors(left, right, _rotation(left[best_indices], right[best_indices]))
    tolerance = min(.55, max(.16, 3 * np.median(errors[best_indices])))
    valid = np.flatnonzero(errors <= tolerance)
    return valid, errors[valid]


def _distributed(points, errors, cap):
    if len(points) <= cap:
        return np.arange(len(points))
    selected = [int(errors.argmin())]
    distance = np.linalg.norm(points - points[selected[0]], axis=1)
    for _ in range(cap - 1):
        priority = distance / (1 + errors)
        priority[selected] = -1
        index = int(priority.argmax())
        selected.append(index)
        distance = np.minimum(distance, np.linalg.norm(points - points[index], axis=1))
    return np.asarray(selected)


def _mask_values(mask, coords, size):
    height, width = mask.shape
    x, y = np.floor((coords + .5) / size * [width, height]).astype(int).T
    return mask[y.clip(0, height - 1), x.clip(0, width - 1)]


def _sky_limit(seconds, ground_count, ground_fractions, left, right):
    if seconds is None:
        return 0 if ground_count >= 4 else 5
    if seconds > _LONG_CAPTURE_SECONDS:
        similar_coverage = abs(ground_fractions[0] - ground_fractions[1]) < .15
        center_gap = np.rad2deg(np.arccos(_rotation(left, right)[2, 2].clip(-1, 1)))
        return 3 if similar_coverage and center_gap < 35 and ground_count < 4 else 0
    if seconds > _CLOSE_CAPTURE_SECONDS and ground_count >= 4:
        return 0
    limit = 5 if seconds > 150 else 8 if seconds > 80 else 12
    return min(limit, 6) if ground_count >= 4 else limit


@dataclass
class ControlGeometry:
    sizes: np.ndarray
    fields_of_view: list
    times: list
    masks: list
    ground_fractions: np.ndarray

    def _rays(self, index, coords):
        return _unit_rays(coords, self.sizes[index], self.fields_of_view[index])

    def _probabilities(self, index, coords):
        return _mask_values(self.masks[index], coords, self.sizes[index])

    def select(self, controls, check):
        """Keep spatially distributed ground and sky inliers with independent checks."""
        rng = np.random.default_rng(230925)
        selected = {}
        for (i, j), coords in sorted(controls.items()):
            check()
            points = np.asarray(coords)
            left, right = points[:, :2], points[:, 2:]
            left_rays, right_rays = self._rays(i, left), self._rays(j, right)
            left_sky, right_sky = self._probabilities(i, left), self._probabilities(j, right)
            seconds = _elapsed(self.times[i], self.times[j])
            ground = (left_sky < .25) & (right_sky < .25)
            sky = (left_sky > .75) & (right_sky > .75)
            kept = []
            for is_sky, agrees in ((False, ground), (True, sky)):
                indices = np.flatnonzero(agrees)
                if len(indices) < 4:
                    continue
                inliers, errors = _rotation_inliers(left_rays[indices], right_rays[indices], rng)
                if len(inliers) < 4:
                    continue
                indices = indices[inliers]
                limit = 18
                if is_sky:
                    limit = _sky_limit(seconds, len(kept), self.ground_fractions[[i, j]],
                                       left_rays[indices], right_rays[indices])
                if limit:
                    kept.extend(points[indices[_distributed(points[indices], errors, limit)]])
            if kept:
                selected[i, j] = kept
        return selected

    def sky_refinement_controls(self, raw_controls, seed_controls, check):
        """Recover strong long-interval sky edges to frames anchored by terrain."""
        sky_only = self.ground_fractions < .01
        fresh = {}
        rng = np.random.default_rng(72503)
        for (i, j), coords in sorted(raw_controls.items()):
            check()
            seconds = _elapsed(self.times[i], self.times[j])
            if sky_only[i] == sky_only[j] or seconds is None or seconds <= _LONG_CAPTURE_SECONDS:
                continue
            fixed = j if sky_only[i] else i
            if self.ground_fractions[fixed] < .10 or len(seed_controls.get((i, j), ())) >= 4:
                continue
            points = np.unique(np.asarray(coords), axis=0)
            sky = ((self._probabilities(i, points[:, :2]) > .8)
                   & (self._probabilities(j, points[:, 2:]) > .8))
            points = points[sky]
            if len(points) < 6:
                continue
            left, right = points[:, :2], points[:, 2:]
            inliers, errors = _rotation_inliers(self._rays(i, left), self._rays(j, right), rng)
            if len(inliers) < 6 or len(inliers) < .60 * len(points):
                continue
            if (np.linalg.norm(np.ptp(left[inliers], axis=0)) < .10 * max(self.sizes[i])
                    or np.linalg.norm(np.ptp(right[inliers], axis=0)) < .10 * max(self.sizes[j])):
                continue
            fresh[i, j] = points[inliers][_distributed(points[inliers], errors, 4)]
        return sky_only, fresh


def load_control_geometry(rows, paths, check, progress):
    fields_of_view = _horizontal_fields_of_view(rows)
    masks, times = [], []
    for number, path in enumerate(paths, 1):
        check()
        progress(tr("按地景与天空核对原片同名点 · {number}/{v1} 张", number=number, v1=len(paths)))
        mask = segment_probability(path)
        if mask is None:
            raise ValueError(tr('没有可用的天空概率图。'))
        masks.append(mask)
        times.append(_capture_time(path))
    ground_fractions = np.array([(mask < .25).mean() for mask in masks])
    return ControlGeometry(image_sizes(rows), fields_of_view, times, masks, ground_fractions)


def verify_geometry(before, after, mobile=None):
    """Verify that Hugin retained all fixed geometry fields and finite angles."""
    original, result = (_cameras(path.read_bytes().splitlines()) for path in (before, after))
    if len(original) != len(result):
        raise ValueError(tr('相机细化改变了照片数量。'))
    for index, (old, new) in enumerate(zip(original, result)):
        fields = _LENS_AND_POSITION
        if mobile is None or not mobile[index]:
            fields += _ORIENTATION
        if any(old.get(field) != new.get(field) for field in fields):
            raise ValueError(tr('相机细化改变了冻结的姿态或镜头参数。'))
        if any(field not in new or not np.isfinite(float(new[field])) for field in _ORIENTATION):
            raise ValueError(tr('相机细化返回无效朝向。'))


def refine_sky_orientation(native, seed, geometry, raw_controls, check):
    rows = seed.read_bytes().splitlines()
    mobile, fresh = geometry.sky_refinement_controls(raw_controls, control_groups(rows), check)
    if not fresh:
        return seed
    rows = [row for row in rows
            if not row.startswith((b'v ', b'#hugin_optimizerMasterSwitch',
                                   b'#hugin_optimizerPhotoMasterSwitch')) and row != b'v']
    first_control = next(index for index, row in enumerate(rows) if row.startswith(b'c '))
    variables = [f'v y{index} p{index} r{index}'.encode() for index in np.flatnonzero(mobile)]
    rows[first_control:first_control] = [*variables, b'v']
    fit_input = native.folder / 'sky-fit-input.pto'
    fit_input.write_bytes(b'\n'.join(rows + control_rows(fresh)) + b'\n')
    result = native.folder / 'sky-fit.pto'
    native.run('sky-fit', 'autooptimiser', '-n', '-o', result, fit_input)
    verify_geometry(seed, result, mobile)
    return result

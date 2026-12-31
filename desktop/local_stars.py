"""Independent local registration for nearly coincident source and reference frames."""
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.spatial import ConvexHull, QhullError, cKDTree


_MAX_ERROR = 3.0
_MIN_STARS = 8
_GEOMETRY_TOLERANCE = 1.5
_MIN_MOVEMENT = .75
_MAX_DECODE_BYTES = 256 * 1024**2


def _check(cancelled):
    if cancelled():
        raise InterruptedError("已停止局部星点核对")


def _result(reason, *, status="uncertain", matrix=None, matches=0, p95=None,
            delta_px=None, cross_px=None):
    return dict(status=status, reason=reason, matrix=matrix, matches=matches, p95=p95,
                delta_px=delta_px, cross_px=cross_px)


def _size(path):
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        if (page.axes != "YXS" or page.shape[2] not in (3, 4)
                or page.dtype.kind != "u" or page.dtype.itemsize not in (1, 2)):
            raise ValueError("照片不是支持的正向 RGB TIFF")
        orientation = page.tags.get("Orientation")
        if orientation and orientation.value != 1:
            raise ValueError("照片不是支持的正向 RGB TIFF")
        return page.shape[1], page.shape[0]


@contextmanager
def _image(path):
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        if page.is_memmappable:
            data = tifffile.memmap(path, page=0, mode="r")
        else:
            if np.prod(page.shape) * page.dtype.itemsize > _MAX_DECODE_BYTES:
                raise ValueError("局部星点核对超出整图解码限制")
            data = page.asarray(maxworkers=2)
        yield data


def _read_mask(path, size):
    if path.suffix.lower() in (".tif", ".tiff"):
        with _image(path) as mask:
            if mask.shape != size[::-1] or mask.dtype.kind != "u":
                raise ValueError("天空遮罩尺寸或格式不符")
            if isinstance(mask, np.memmap):
                return mask
            return np.asarray(mask)
    mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != size[::-1] or mask.dtype.kind != "u":
        raise ValueError("天空遮罩尺寸或格式不符")
    return mask


def _region(region, size):
    polygon = np.asarray(region["polygon"], dtype=np.float64)
    predicted = np.asarray(region["predicted"], dtype=np.float64)
    if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
            or predicted.shape != polygon.shape or not np.isfinite(polygon).all()
            or not np.isfinite(predicted).all()):
        raise ValueError("缺少可核对的球面落点")
    if np.any(polygon < 0) or np.any(polygon > np.asarray(size) - 1):
        raise ValueError("流星选区超出来源画面")
    center = (polygon.min(axis=0) + polygon.max(axis=0)) / 2
    radius = .12 * min(size)
    if np.max(np.linalg.norm(polygon - center, axis=1)) > .55 * radius:
        raise ValueError("选区过宽，超出局部星点核对范围")
    frame_start = np.maximum(0, np.floor(center - radius).astype(int))
    frame_end = np.minimum(size, np.ceil(center + radius).astype(int) + 1)
    x0, y0 = frame_start
    x1, y1 = frame_end
    return polygon, predicted, center, radius, (x0, y0, x1, y1)


def _peaks(cut, origin, center, radius, polygon, mask):
    gray = cut[..., 1].astype(np.float32)
    response = gray - cv2.GaussianBlur(gray, (0, 0), 3.)
    sharp = cv2.GaussianBlur(response, (0, 0), .65)
    sample = response[::5, ::5]
    noise = 1.4826 * float(np.median(np.abs(sample - np.median(sample))))
    y, x = np.nonzero((sharp == cv2.dilate(sharp, np.ones((7, 7), np.uint8)))
                      & (sharp > max(3.5 * noise, np.finfo(np.float32).eps)))
    h, w = gray.shape
    valid = (x >= 4) & (y >= 4) & (x < w - 4) & (y < h - 4)
    valid &= (x + origin[0] - center[0])**2 + (y + origin[1] - center[1])**2 <= radius**2
    if cut.shape[2] == 4:
        valid &= cut[y, x, 3] == np.iinfo(cut.dtype).max
    if mask is not None:
        valid &= mask[y + origin[1], x + origin[0]] > .78 * np.iinfo(mask.dtype).max
    if polygon is not None:
        occupied = np.zeros(gray.shape, dtype=np.uint8)
        outline = np.rint(polygon - origin).astype(np.int32)
        cv2.fillPoly(occupied, [outline], 1)
        occupied = cv2.dilate(occupied, np.ones((9, 9), np.uint8))
        valid &= occupied[y, x] == 0
    x, y = x[valid], y[valid]

    # Limit the influence of dense knots of noise or detail, even in a bright corner.
    tile = max(1., radius / 3)
    counts = {}
    points = []
    dy, dx = np.mgrid[-3:4, -3:4]
    for index in np.argsort(-sharp[y, x], kind="stable"):
        px, py = x[index], y[index]
        cell = (int(px / tile), int(py / tile))
        if counts.get(cell, 0) == 14:
            continue
        patch = response[py-3:py+4, px-3:px+4]
        weight = np.maximum(patch - .16 * patch[3, 3], 0)
        weight_sum = weight.sum()
        if weight_sum <= 0:
            continue
        cx = float(np.sum(weight * dx) / weight_sum)
        cy = float(np.sum(weight * dy) / weight_sum)
        mx = dx - cx
        my = dy - cy
        covariance = np.array([[np.sum(weight * mx * mx), np.sum(weight * mx * my)],
                               [np.sum(weight * mx * my), np.sum(weight * my * my)]]) / weight_sum
        narrow, broad = np.linalg.eigvalsh(covariance)
        if max(abs(cx), abs(cy)) > 1.25 or narrow < .15 or broad > 3.8 * narrow:
            continue
        point = np.array([px + cx, py + cy]) + origin
        if points and np.any(np.linalg.norm(np.asarray(points) - point, axis=1) < 3):
            continue
        points.append(point)
        counts[cell] = counts.get(cell, 0) + 1
    return np.asarray(points).reshape(-1, 2)


def _measure(path, windows, masks, cancelled, *, source):
    with _image(path) as data:
        measurements = []
        for (polygon, _, center, radius, box), mask in zip(windows, masks):
            _check(cancelled)
            x0, y0, x1, y1 = box
            cut = data[y0:y1, x0:x1]
            measurements.append(_peaks(cut, np.array([x0, y0]), center, radius,
                                       polygon if source else None, None if source else mask))
    return measurements


def _neighbors(first, second, movement):
    nearby = cKDTree(second).query_ball_point(first, movement)
    a = np.repeat(np.arange(len(first)), [len(indices) for indices in nearby])
    b = np.fromiter((j for indices in nearby for j in indices), int, count=len(a))
    return a, b


def _mutual_nearest(first, second, offset):
    moved = first + offset
    distance, partner = cKDTree(second).query(moved, k=2)
    reverse_distance, reverse = cKDTree(moved).query(second, k=2)
    a = np.arange(len(first))
    b = partner[:, 0]
    valid = ((distance[:, 0] <= _GEOMETRY_TOLERANCE)
             & (distance[:, 0] < .7 * distance[:, 1])
             & (reverse[b, 0] == a) & (reverse_distance[b, 0] < .7 * reverse_distance[b, 1]))
    return a[valid], b[valid]


def _translation_matches(first, second, movement):
    a, b = _neighbors(first, second, 3 * movement)
    if len(a) < _MIN_STARS:
        return None
    offsets = second[b] - first[a]
    tree = cKDTree(offsets)
    votes = tree.query_ball_point(offsets, _GEOMETRY_TOLERANCE, return_length=True)
    allowed = np.linalg.norm(offsets, axis=1) <= movement
    leader = int(np.argmax(np.where(allowed, votes, 0)))
    if not allowed[leader] or votes[leader] < _MIN_STARS:
        return None
    # Search more widely for rival patterns than for an admissible near-frame solution.
    far = np.linalg.norm(offsets - offsets[leader], axis=1) > _MAX_ERROR
    if np.any(votes[far] >= .65 * votes[leader]):
        return None
    offset = np.median(offsets[tree.query_ball_point(offsets[leader], _GEOMETRY_TOLERANCE)], axis=0)
    return _mutual_nearest(first, second, offset)


def _relative_matches(first, second, movement):
    """Match withheld peaks using only neighborhood vectors in the held-out cells."""
    if min(len(first), len(second)) < _MIN_STARS:
        return None
    a, b = _neighbors(first, second, movement)
    if len(a) < _MIN_STARS:
        return None

    _, neighborhood = cKDTree(first).query(first, k=_MIN_STARS)
    neighbors = first[neighborhood[a, 1:]] - first[a, None]
    expected = second[b, None] + neighbors
    distances, _ = cKDTree(second).query(expected)
    votes = np.count_nonzero(distances <= _GEOMETRY_TOLERANCE, axis=1)
    # Require a distinctive, bidirectional pairing before evaluating reprojection error.
    best_a = np.zeros(len(first), dtype=int)
    best_b = np.zeros(len(second), dtype=int)
    np.maximum.at(best_a, a, votes)
    np.maximum.at(best_b, b, votes)
    top = (votes >= 3) & (votes == best_a[a]) & (votes == best_b[b])
    runner_a = np.zeros_like(best_a)
    runner_b = np.zeros_like(best_b)
    np.maximum.at(runner_a, a[~top], votes[~top])
    np.maximum.at(runner_b, b[~top], votes[~top])
    unique_a = np.bincount(a[top], minlength=len(first)) == 1
    unique_b = np.bincount(b[top], minlength=len(second)) == 1
    valid = top & unique_a[a] & unique_b[b] & (votes > runner_a[a]) & (votes > runner_b[b])
    return a[valid], b[valid]


def _covered(stars, polygon, radius):
    if len(stars) < _MIN_STARS:
        return False
    try:
        hull = ConvexHull(stars)
        halfplanes = hull.equations
    except QhullError:
        return False
    # At the boundary, permit at most one spacing estimated from this sample's
    # density. Each polygon vertex must also have a nearby directly measured star.
    spacing = np.sqrt(hull.volume / len(stars))
    return (np.max(polygon @ halfplanes[:, :2].T + halfplanes[:, 2]) <= spacing
            and np.max(cKDTree(stars).query(polygon)[0]) <= .5 * radius)


def _affine(source, target, center):
    design = np.column_stack((source - center, np.ones(len(source))))
    coeff, _, rank, _ = np.linalg.lstsq(design, target - source, rcond=None)
    transform = np.eye(3)
    transform[:2, :2] += coeff[:2].T
    transform[:2, 2] = coeff[2] - center @ coeff[:2]
    if rank != 3 or np.linalg.norm(coeff[:2], ord=2) > .04:
        return None
    return transform


def _warp(points, matrix):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _local_result(first, second, window, supported, movement):
    polygon, predicted, center, radius, _ = window
    if min(len(first), len(second)) < 2 * _MIN_STARS:
        return _result("选区周围的独立星点不足")
    # A repeating lattice can look unique after splitting it into cells. Reject
    # self-similar fields before matching, without pairing across the two plates.
    if any(_translation_matches(field, field, movement) is None for field in (first, second)):
        return _result("局部亮点呈重复排列，请手工核对")
    # Freeze the same checkerboard of sky cells on both frames before voting.
    # A star crossing a cell boundary is omitted rather than shared between fits.
    def split(points):
        cells = np.floor(points / min(64., radius / 4.)).astype(int)
        fit = cells.sum(axis=1) % 2 == 0
        return points[fit], points[~fit]

    fit_points, holdout_points = split(first)
    fit_targets, target_holdout = split(second)
    if min(map(len, (fit_points, holdout_points, fit_targets, target_holdout))) < _MIN_STARS:
        return _result("独立星组分布不足")
    fit_pair = _translation_matches(fit_points, fit_targets, movement)
    if fit_pair is None:
        return _result("附近星点位移缺少唯一解")
    a, b = fit_pair
    u, v = fit_points[a], fit_targets[b]
    if not _covered(u, polygon, radius):
        return _result("局部拟合星未覆盖流星选区", matches=len(u))
    held_pair = _relative_matches(holdout_points, target_holdout, movement)
    if held_pair is None:
        return _result("独立相对星点对应不足")
    c, d = held_pair
    uh, vh = holdout_points[c], target_holdout[d]
    if not _covered(uh, polygon, radius):
        return _result("独立留出星未覆盖流星选区", matches=len(uh))
    matrix = _affine(u, v, center)
    cross = _affine(uh, vh, center)
    if matrix is None or cross is None:
        return _result("星点无法支持同构图局部映射", matches=len(uh))

    fixed = np.concatenate((np.linalg.norm(v - u, axis=1), np.linalg.norm(vh - uh, axis=1)))
    if np.quantile(fixed, .25) < _MIN_MOVEMENT:
        return _result("星点位移与静止地景无法区分", matches=len(uh))

    errors = np.linalg.norm(_warp(uh, matrix) - vh, axis=1)
    reverse_errors = np.linalg.norm(_warp(u, cross) - v, axis=1)
    mapped = _warp(polygon, matrix)
    p95 = float(max(np.quantile(errors, .95), np.quantile(reverse_errors, .95)))
    cross_mapped = _warp(polygon, cross)
    cross_px = float(np.max(np.linalg.norm(mapped - cross_mapped, axis=1)))
    delta_px = float(np.max(np.linalg.norm(mapped - predicted, axis=1)))
    cross_delta = float(np.max(np.linalg.norm(cross_mapped - predicted, axis=1)))
    metrics = dict(matches=len(uh), p95=p95, delta_px=delta_px, cross_px=cross_px)
    if p95 > _MAX_ERROR or cross_px > _MAX_ERROR:
        return _result("两组局部星点交叉核对超过 3 px", **metrics)
    if max(delta_px, cross_delta) <= _MAX_ERROR:
        return _result("球面落点通过独立星点核对", status="verified", **metrics)
    if min(delta_px, cross_delta) <= _MAX_ERROR:
        return _result("两组星点未一致确认球面偏移", **metrics)
    if supported:
        return _result("球面留出星与独立局部落点不一致", **metrics)
    return _result("双组星点核对支持局部修正", status="corrected", matrix=matrix.tolist(), **metrics)


def check_frame(source: Path, target: Path, regions: list[dict], cancelled) -> list[dict]:
    """Check source polygons against spherical predictions in original pixel coordinates.

    Regions can include a confirmed target-grid sky_mask path (grayscale PNG or TIFF).
    Each result's match count normally refers to the separate relative holdout set.
    Only corrected results carry a source-to-target affine matrix. The function
    abstains outside the near-coincident frame geometry it can validate.
    """
    _check(cancelled)
    if not regions:
        return []
    source, target = Path(source), Path(target)
    try:
        size = _size(source)
        if size != _size(target):
            return [_result("原片和底图网格不同，无法独立核对") for _ in regions]
    except (OSError, ValueError, IndexError):
        return [_result("无法读取正向 RGB TIFF 以核对局部星点") for _ in regions]
    if source == target:
        return [_result("来源与底图相同，缺少独立星点位移") for _ in regions]

    results = [None] * len(regions)
    indices = []
    windows = []
    masks = []
    loaded_masks = {}
    for index, region in enumerate(regions):
        _check(cancelled)
        try:
            window = _region(region, size)
        except (KeyError, TypeError, ValueError):
            results[index] = _result("缺少有效且适合局部核对的流星选区或球面落点")
            continue
        mask = region.get("sky_mask")
        if mask is not None:
            path = Path(mask)
            try:
                if path not in loaded_masks:
                    loaded_masks[path] = _read_mask(path, size)
            except (OSError, ValueError, RuntimeError, cv2.error):
                results[index] = _result("局部星点核对无法读取天空遮罩")
                continue
            mask = loaded_masks[path]
        windows.append(window)
        masks.append(mask)
        indices.append(index)
    if not windows:
        return results

    try:
        first = _measure(source, windows, masks, cancelled, source=True)
        second = _measure(target, windows, masks, cancelled, source=False)
    except InterruptedError:
        raise
    except (OSError, ValueError, RuntimeError, cv2.error):
        for index in indices:
            results[index] = _result("无法读取照片像素以核对局部星点")
        return results

    movement = .012 * min(size)
    for index, a, b, window in zip(indices, first, second, windows):
        _check(cancelled)
        results[index] = _local_result(a, b, window, bool(regions[index].get("supported")), movement)
    _check(cancelled)
    return results

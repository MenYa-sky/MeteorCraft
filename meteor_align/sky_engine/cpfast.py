"""Match overlapping rectilinear panorama frames from the TIFF pixels alone."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass
class _Frame:
    center: np.ndarray
    points: np.ndarray
    rays: np.ndarray
    sift_ids: np.ndarray
    descriptors: np.ndarray
    sift_index: object
    stars: np.ndarray
    triangles: np.ndarray
    patterns: np.ndarray
    pattern_index: object
    corner_radius: float


@dataclass
class _Candidates:
    ia: np.ndarray
    ib: np.ndarray
    weights: np.ndarray
    strong_sift: np.ndarray
    from_stars: np.ndarray


@dataclass
class _Solution:
    rotation: np.ndarray
    distortion: np.ndarray
    rows: np.ndarray
    errors: np.ndarray
    score: float


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _read_gray(path):
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    except (OSError, cv2.error) as exc:
        raise OSError(f"Cannot read TIFF: {path}") from exc
    if image is None:
        raise OSError(f"Cannot decode TIFF: {path}")

    return _scale_bgr(image)

def _scale_bgr(image):
    image = image.astype(np.float32, copy=False)
    if image.ndim == 3:
        image = (
            cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
            if image.shape[2] >= 3
            else image[:, :, 0]
        )
    if image.ndim != 2:
        raise ValueError(f"Unsupported TIFF shape: {path}")

    sample = image[::3, ::3]
    sample = sample[np.isfinite(sample)]
    if not sample.size:
        return np.zeros_like(image)
    low, high = np.percentile(sample, (0.5, 99.8))
    if high <= low:
        high = float(np.max(sample))
    if high <= low:
        return np.zeros_like(image)

    image = np.nan_to_num(image, nan=low, posinf=high, neginf=low)
    scaled = np.clip((image - low) / (high - low), 0.0, 1.0)
    return np.ascontiguousarray(np.arcsinh(7.0 * scaled) / np.arcsinh(7.0),
                                dtype=np.float32)


def _star_points(gray):
    height, width = gray.shape
    if min(height, width) < 15:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.intp)

    small = cv2.GaussianBlur(gray, (0, 0), 0.75)
    background = cv2.GaussianBlur(gray, (0, 0), 2.8)
    band = small - background
    noise = cv2.GaussianBlur(np.abs(gray - small), (0, 0), 5.0)
    floor = max(0.0015, float(np.percentile(noise[::4, ::4], 30)) * 0.7)
    peaks = (
        (band == cv2.dilate(band, np.ones((5, 5), dtype=np.uint8)))
        & (band > 0.0025)
        & (band > 2.7 * (noise + floor))
    )
    peaks[:5, :] = False
    peaks[-5:, :] = False
    peaks[:, :5] = False
    peaks[:, -5:] = False
    yy, xx = np.nonzero(peaks)
    quality = band[yy, xx] / np.sqrt(noise[yy, xx] + floor)

    offsets_y, offsets_x = np.mgrid[-2:3, -2:3]
    tile_size = max(24, int(np.ceil(max(height, width) / 8)))
    points = []
    pattern_ids = []
    tile_counts = {}
    pattern_counts = {}

    for peak in np.argsort(-quality, kind="stable")[:5000]:
        x, y = int(xx[peak]), int(yy[peak])
        tile = (x // tile_size, y // tile_size)
        if tile_counts.get(tile, 0) >= 30:
            continue

        patch = band[y - 2:y + 3, x - 2:x + 3]
        mass = np.maximum(patch - 0.12 * band[y, x], 0.0)
        total = float(mass.sum())
        if total <= 0:
            continue
        dx = float(np.sum(mass * offsets_x) / total)
        dy = float(np.sum(mass * offsets_y) / total)
        if abs(dx) > 0.85 or abs(dy) > 0.85:
            continue

        ox = offsets_x - dx
        oy = offsets_y - dy
        moment_x = float(np.sum(mass * ox * ox) / total)
        moment_y = float(np.sum(mass * oy * oy) / total)
        moment_xy = float(np.sum(mass * ox * oy) / total)
        trace = moment_x + moment_y
        anisotropy = np.hypot(moment_x - moment_y, 2.0 * moment_xy)
        if trace > 0.45 and anisotropy > 0.70 * trace:
            continue

        if len(pattern_ids) < 420 and pattern_counts.get(tile, 0) < 11:
            pattern_ids.append(len(points))
            pattern_counts[tile] = pattern_counts.get(tile, 0) + 1
        points.append((x + dx, y + dy))
        tile_counts[tile] = tile_counts.get(tile, 0) + 1
        if len(points) == 1200:
            break

    return (
        np.asarray(points, dtype=np.float64).reshape(-1, 2),
        np.asarray(pattern_ids, dtype=np.intp),
    )


def _star_patterns(rays, star_ids):
    if len(star_ids) < 3:
        return np.empty((0, 3), dtype=np.intp), np.empty((0, 4), dtype=np.float64)

    stars = rays[star_ids]
    count = min(7, len(stars))
    _, neighbors = cKDTree(stars).query(stars, k=count)
    neighbors = neighbors[:, 1:]
    projected = stars[neighbors]
    dot = np.einsum("nkj,nj->nk", projected, stars)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    tangent = projected - dot[:, :, None] * stars[:, None, :]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1e-12)

    triangles = []
    descriptors = []
    for near, far in combinations(range(count - 1), 2):
        d1, d2 = angle[:, near], angle[:, far]
        ratio = d2 / np.maximum(d1, 1e-12)
        t1, t2 = tangent[:, near], tangent[:, far]
        cosine = np.einsum("ij,ij->i", t1, t2)
        sine = np.einsum("ij,ij->i", np.cross(t1, t2), stars)
        keep = (
            (d1 >= 0.008) & (d2 <= 0.20)
            & (ratio >= 1.10) & (ratio <= 3.1)
            & (np.abs(sine) >= 0.30)
        )
        triangles.append(np.column_stack((
            star_ids[keep], star_ids[neighbors[keep, near]], star_ids[neighbors[keep, far]],
        )))
        descriptors.append(np.column_stack((
            0.85 * np.log(d1[keep]), 1.20 * np.log(ratio[keep]),
            0.65 * cosine[keep], 0.65 * sine[keep],
        )))
    return np.concatenate(triangles), np.concatenate(descriptors)


def _frame(path, focal, sift, clahe):
    gray = _read_gray(path)
    height, width = gray.shape
    center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    display = clahe.apply(np.rint(255.0 * gray).astype(np.uint8))
    keypoints, descriptors = sift.detectAndCompute(display, None)
    points = np.asarray([key.pt for key in keypoints], dtype=np.float64).reshape(-1, 2)

    sift_index = None
    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)
    else:
        descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-12)
        np.sqrt(descriptors, out=descriptors)
        if len(descriptors) >= 2:
            sift_index = cv2.FlannBasedMatcher(
                dict(algorithm=1, trees=4), dict(checks=48)
            )
            sift_index.add([descriptors])
            sift_index.train()

    _, sift_ids = np.unique(np.rint(points * 2.0), axis=0, return_inverse=True)
    star_points, pattern_ids = _star_points(gray)
    stars = np.arange(len(points), len(points) + len(star_points), dtype=np.intp)
    points = np.concatenate((points, star_points))
    xy = (points - center) / focal
    rays = _unit(np.column_stack((xy, np.ones(len(xy)))))
    triangles, patterns = _star_patterns(rays, stars[pattern_ids])
    pattern_index = cKDTree(patterns) if len(patterns) else None
    return _Frame(
        center, points, rays, sift_ids, descriptors, sift_index, stars, triangles,
        patterns, pattern_index, float(np.linalg.norm(center) / focal),
    )


def _sift_neighbors(descriptors, index):
    best = np.full(len(descriptors), -1, dtype=np.intp)
    ratio = np.full(len(descriptors), np.inf)
    for row in index.knnMatch(descriptors, k=2):
        if len(row) != 2 or row[1].distance <= 1e-9:
            continue
        first, second = row
        best[first.queryIdx] = first.trainIdx
        ratio[first.queryIdx] = first.distance / second.distance
    return best, ratio


def _sift_pairs(a, b):
    if a.sift_index is None or b.sift_index is None:
        return []

    use_quick=(getattr(a,'idx',None),getattr(b,'idx',None)) in getattr(a,'eligible',{}) and bool(__import__('os').getenv('QUICK_DIAGNOSTIC'))
    ab, rab = _sift_neighbors(a.descriptors, b.quick if use_quick else b.sift_index)
    ba, rba = _sift_neighbors(b.descriptors, a.quick if use_quick else a.sift_index)
    pairs = {}
    for ia in np.flatnonzero(ab >= 0):
        ib = ab[ia]
        mutual = ba[ib] == ia
        if mutual and max(rab[ia], rba[ib]) < 0.94:
            strong = max(rab[ia], rba[ib]) <= 0.81
            weight = 0.79 + 0.62 * (1.0 - max(rab[ia], rba[ib]))
        elif rab[ia] <= 0.67:
            strong, weight = False, 0.71 + 0.22 * (1.0 - rab[ia])
        else:
            continue
        pairs[(ia, ib)] = (weight, strong)

    for ib in np.flatnonzero(rba <= 0.67):
        ia = ba[ib]
        pairs.setdefault((ia, ib), (0.71 + 0.22 * (1.0 - rba[ib]), False))

    ranked = sorted(
        pairs.items(), key=lambda item: item[1][0] + 0.12 * item[1][1], reverse=True
    )
    seen = set()
    result = []
    for (ia, ib), (weight, strong) in ranked:
        location = (a.sift_ids[ia], b.sift_ids[ib])
        if location not in seen:
            seen.add(location)
            result.append((ia, ib, weight, strong, False))
        if len(result) == 360:
            break
    return result


def _star_pairs(a, b):
    empty_triangles = np.empty((0, 3), dtype=np.intp)
    if a.pattern_index is None or b.pattern_index is None:
        return [], empty_triangles, empty_triangles

    distances, indices = b.pattern_index.query(a.patterns, k=3, distance_upper_bound=0.155)
    left, rank = np.nonzero(np.isfinite(distances))
    if not len(left):
        return [], empty_triangles, empty_triangles

    right = indices[left, rank]
    distance = distances[left, rank]
    quality = np.exp(-0.5 * (distance / 0.077) ** 2) * (1.0 - 0.19 * rank)
    ta, tb = a.triangles[left], b.triangles[right]

    stride = len(b.points)
    keys = (ta * stride + tb).ravel()
    unique, inverse = np.unique(keys, return_inverse=True)
    votes = np.bincount(inverse, weights=np.repeat(quality, 3))
    counts = np.bincount(inverse)
    order = np.argsort(-votes, kind="stable")
    degree_a, degree_b = {}, {}
    result = []
    for index in order:
        if votes[index] < 0.37 or len(result) == 340:
            break
        ia, ib = divmod(int(unique[index]), stride)
        if degree_a.get(ia, 0) >= 3 or degree_b.get(ib, 0) >= 3:
            continue
        weight = 0.63 + 0.39 * (1.0 - np.exp(-votes[index] / 2.1))
        if counts[index] == 1:
            weight *= 0.88
        result.append((ia, ib, weight, False, True))
        degree_a[ia] = degree_a.get(ia, 0) + 1
        degree_b[ib] = degree_b.get(ib, 0) + 1

    triangle_order = np.argsort(-quality, kind="stable")[:480]
    return result, ta[triangle_order], tb[triangle_order]


def _candidates(rows):
    values = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
    return _Candidates(
        values[:, 0].astype(np.intp), values[:, 1].astype(np.intp),
        values[:, 2], values[:, 3].astype(bool), values[:, 4].astype(bool),
    )


def _two_point_rotations(u1, u2, v1, v2, minimum_baseline):
    da = np.linalg.norm(u1 - u2, axis=1)
    db = np.linalg.norm(v1 - v2, axis=1)
    keep = (
        (np.minimum(da, db) >= minimum_baseline)
        & (np.maximum(da, db) < 1.65)
        & (np.abs(da - db) <= 0.010 + 0.052 * np.minimum(da, db))
    )

    def basis(first, second):
        midpoint = _unit(first + second)
        difference = _unit(second - first)
        return np.stack((midpoint, difference, np.cross(midpoint, difference)), axis=2)

    source = basis(u1[keep], u2[keep])
    target = basis(v1[keep], v2[keep])
    return target @ np.swapaxes(source, 1, 2), keep


def _proposals(a, b, candidates, ta, tb, rng):
    u = a.rays[candidates.ia]
    v = b.rays[candidates.ib]
    order = np.argsort(-(candidates.weights + 0.12 * candidates.strong_sift))
    count = len(order)
    samples = np.concatenate((
        order[rng.integers(0, min(64, count), size=(640, 2))],
        order[rng.integers(0, min(180, count), size=(720, 2))],
        rng.integers(0, count, size=(1200, 2)),
    ))
    s, t = samples.T
    rotations, _ = _two_point_rotations(u[s], u[t], v[s], v[t], 0.075)

    if len(ta):
        su, sv = a.rays[ta], b.rays[tb]
        star_rotations, keep = _two_point_rotations(
            su[:, 0], su[:, 2], sv[:, 0], sv[:, 2], 0.028
        )
        middle = np.einsum("nij,nj->ni", star_rotations, su[keep, 1])
        agreement = np.linalg.norm(middle - sv[keep, 1], axis=1) < 0.018
        rotations = np.concatenate((rotations, star_rotations[agreement]))

    if not len(rotations):
        return []

    scores = np.empty(len(rotations))
    weights = candidates.weights + 0.16 * candidates.strong_sift
    coef=(v[:,:,None]*u[:,None,:]).reshape(-1,9).T.copy()
    for start in range(0, len(rotations), 96):
        block = rotations[start:start + 96]
        dots = block.reshape(-1,9)@coef
        error_sq = np.maximum(2.0 * (1.0 - dots), 0.0)
        kernel = np.maximum(1.0 - error_sq / 0.032**2, 0.0)
        scores[start:start + len(block)] = (kernel * kernel) @ weights

    distinct = []
    separation_sq = 8.0 * np.sin(0.020 / 2.0) ** 2
    for index in np.argsort(-scores, kind="stable"):
        if scores[index] < 3.9:
            break
        rotation = rotations[index]
        if all(np.sum((rotation - other) ** 2) > separation_sq for other in distinct):
            distinct.append(rotation)
        if len(distinct) == 8:
            break
    return distinct


def _rays(points, center, focal, distortion, extent):
    observed = (points - center) / focal
    if np.all(distortion == 1.0):
        return _unit(np.column_stack((observed, np.ones(len(points)))))

    # Parameterize the radial derivative on 0 <= r <= extent using quadratic
    # Bernstein coefficients (1, b1, b2). Positive coefficients keep inversion
    # monotone over the entire image while fitting the forward k1/k2 model.
    b1, b2 = distortion
    c1 = 2.0 * (b1 - 1.0)
    c2 = 1.0 - 2.0 * b1 + b2
    k1 = c1 / (3.0 * extent**2)
    k2 = c2 / (5.0 * extent**4)

    rd = np.linalg.norm(observed, axis=1)
    radial = rd.copy()
    for _ in range(11):
        r2 = radial * radial
        residual = radial * (1.0 + r2 * (k1 + k2 * r2)) - rd
        derivative = 1.0 + r2 * (3.0 * k1 + 5.0 * k2 * r2)
        radial = np.clip(radial - residual / derivative, 0.0, extent)

    scale = np.divide(radial, rd, out=np.ones_like(rd), where=rd > 0.0)
    return _unit(np.column_stack((observed * scale[:, None], np.ones(len(points)))))


def _errors(rotation, a_rays, b_rays):
    return np.linalg.norm(a_rays @ rotation.T - b_rays, axis=1)


def _point_cells(points):
    return np.rint(points / 3.0).astype(np.int64)


def _pick(errors, candidates, cells_a, cells_b, tolerance):
    valid = np.flatnonzero(errors <= tolerance)
    ranking = errors[valid] / (candidates.weights[valid] + 0.22)
    order = valid[np.argsort(ranking, kind="stable")]
    used_a, used_b = set(), set()
    chosen = []
    for row in order:
        ca = tuple(cells_a[candidates.ia[row]])
        cb = tuple(cells_b[candidates.ib[row]])
        if ca not in used_a and cb not in used_b:
            chosen.append(row)
            used_a.add(ca)
            used_b.add(cb)
    return np.asarray(chosen, dtype=np.intp)


def _fit(a, b, candidates, rows, rotation, distortion, focal, extent, scale):
    pa = a.points[candidates.ia[rows]]
    pb = b.points[candidates.ib[rows]]
    weights = np.sqrt(candidates.weights[rows])[:, None]
    fit_distortion = len(rows) >= 10
    if fit_distortion:
        start = np.r_[np.zeros(3), distortion]
        lower = [-0.11, -0.11, -0.11, 0.35, 0.35]
        upper = [0.11, 0.11, 0.11, 2.20, 2.20]
    else:
        start = np.zeros(3)
        lower, upper = [-0.11] * 3, [0.11] * 3

    fixed_a = _rays(pa, a.center, focal, distortion, extent)
    fixed_b = _rays(pb, b.center, focal, distortion, extent)

    def residual(parameters):
        adjusted = Rotation.from_rotvec(parameters[:3]).as_matrix() @ rotation
        if fit_distortion:
            radial = parameters[3:]
            left = _rays(pa, a.center, focal, radial, extent)
            right = _rays(pb, b.center, focal, radial, extent)
            geometry = ((left @ adjusted.T - right) * weights).ravel()
            return np.r_[geometry, 0.010 * (radial - 1.0)]
        return ((fixed_a @ adjusted.T - fixed_b) * weights).ravel()

    fitted = least_squares(
        residual, start, bounds=(lower, upper), loss="soft_l1",
        f_scale=scale, max_nfev=26,
    ).x
    refined = Rotation.from_rotvec(fitted[:3]).as_matrix() @ rotation
    return refined, fitted[3:] if fit_distortion else distortion


def _coverage(rays):
    centered = rays - rays.mean(axis=0)
    variance = np.linalg.eigvalsh(centered.T @ centered / len(rays))
    baseline = np.linalg.norm(rays[:, None, :] - rays[None, :, :], axis=2).max()
    return float(baseline), float(np.sqrt(max(variance[-2], 0.0)))


def _refine(a, b, candidates, rotation, focal, extent, cells_a, cells_b):
    ia, ib = candidates.ia, candidates.ib
    distortion = np.ones(2)
    left, right = a.rays[ia], b.rays[ib]
    errors = _errors(rotation, left, right)
    rows = _pick(errors, candidates, cells_a, cells_b, 0.033)
    if len(rows) < 6:
        return None
    span, _ = _coverage(left[rows])
    if span < 0.11:
        return None

    for tolerance, scale in ((0.033, 0.0052), (0.013, 0.0027)):
        rows = _pick(errors, candidates, cells_a, cells_b, tolerance)
        if len(rows) < 6:
            return None
        rotation, distortion = _fit(
            a, b, candidates, rows, rotation, distortion, focal, extent, scale
        )
        left = _rays(a.points[ia], a.center, focal, distortion, extent)
        right = _rays(b.points[ib], b.center, focal, distortion, extent)
        errors = _errors(rotation, left, right)

    core = _pick(errors, candidates, cells_a, cells_b, 0.0075)
    if len(core) < 6:
        return None
    median = float(np.median(errors[core]))
    tolerance = float(np.clip(2.9 * median + 0.0010, 0.0033, 0.0080))
    rows = _pick(errors, candidates, cells_a, cells_b, tolerance)
    if len(rows) < 6:
        return None

    count = len(rows)
    strong = int(np.count_nonzero(candidates.strong_sift[rows]))
    stars = int(np.count_nonzero(candidates.from_stars[rows]))
    median = float(np.median(errors[rows]))
    tight = int(np.count_nonzero(errors[rows] <= 0.0045))
    if tight < max(6, int(np.ceil(0.65 * count))) or median > 0.0041:
        return None

    span_a, minor_a = _coverage(left[rows])
    span_b, minor_b = _coverage(right[rows])
    if min(span_a, span_b) < 0.125 or min(minor_a, minor_b) < 0.010:
        return None

    enough_evidence = (
        (count >= 6 and strong >= 6 and median <= 0.0028 and min(span_a, span_b) >= 0.17)
        or (count >= 9 and strong >= 4)
        or (count >= 11 and stars >= 9 and median <= 0.0032)
        or count >= 14
    )
    if not enough_evidence:
        return None

    score = float(np.sum(
        (0.82 + 0.24 * candidates.weights[rows] + 0.28 * candidates.strong_sift[rows])
        * (1.0 - 0.37 * (errors[rows] / tolerance) ** 2)
    ))
    return _Solution(rotation, distortion, rows, errors[rows], score)


def _guided_stars(a, b, solution, focal, extent):
    if min(len(a.stars), len(b.stars)) < 2:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    left = _rays(a.points[a.stars], a.center, focal, solution.distortion, extent)
    right = _rays(b.points[b.stars], b.center, focal, solution.distortion, extent)
    left = left @ solution.rotation.T
    distances_ab, neighbors_ab = cKDTree(right).query(left, k=2)
    distances_ba, neighbors_ba = cKDTree(left).query(right, k=2)
    nearest = neighbors_ab[:, 0]
    gate = float(np.clip(2.5 * np.median(solution.errors) + 0.0006, 0.0017, 0.0048))
    keep = (
        (neighbors_ba[nearest, 0] == np.arange(len(left)))
        & (distances_ab[:, 0] <= gate)
        & (distances_ab[:, 0] <= 0.60 * distances_ab[:, 1])
        & (distances_ba[nearest, 0] <= 0.60 * distances_ba[nearest, 1])
    )
    return a.stars[keep], b.stars[nearest[keep]]


def _output_points(a, b, candidates, solution, focal, extent, cells_a, cells_b):
    rows = solution.rows
    ia, ib = candidates.ia[rows], candidates.ib[rows]
    weights = candidates.weights[rows]
    strong = candidates.strong_sift[rows]
    star_evidence = candidates.from_stars[rows]
    extra_a, extra_b = _guided_stars(a, b, solution, focal, extent)
    if len(extra_a):
        ia = np.r_[ia, extra_a]
        ib = np.r_[ib, extra_b]
        weights = np.r_[weights, np.full(len(extra_a), 0.94)]
        strong = np.r_[strong, np.zeros(len(extra_a), dtype=bool)]
        star_evidence = np.r_[star_evidence, np.ones(len(extra_a), dtype=bool)]

    combined = _Candidates(ia, ib, weights, strong, star_evidence)
    left = _rays(a.points[ia], a.center, focal, solution.distortion, extent)
    right = _rays(b.points[ib], b.center, focal, solution.distortion, extent)
    errors = _errors(solution.rotation, left, right)
    chosen = _pick(errors, combined, cells_a, cells_b, 0.008)
    chosen = chosen[errors[chosen] <= max(0.0045, np.quantile(solution.errors, 0.90))]

    if len(chosen) < len(rows) and len(chosen) < 8:
        chosen = _pick(errors, combined, cells_a, cells_b, 0.008)

    # Prefer precise pairs, then cover the overlap in both images.
    if len(chosen) > 120:
        u, v = left[chosen], right[chosen]
        precision = np.clip(1.0 - errors[chosen] / 0.009, 0.20, 1.0)
        nearest = np.full(len(chosen), np.inf)
        selected = []
        current = int(np.argmin(errors[chosen]))
        for _ in range(120):
            selected.append(current)
            distance_u = np.sum((u - u[current]) ** 2, axis=1)
            distance_v = np.sum((v - v[current]) ** 2, axis=1)
            nearest = np.minimum(nearest, np.minimum(distance_u, distance_v))
            nearest[current] = -1.0
            current = int(np.argmax(nearest * precision))
        chosen = chosen[selected]

    return (
        np.ascontiguousarray(a.points[ia[chosen]], dtype=np.float64),
        np.ascontiguousarray(b.points[ib[chosen]], dtype=np.float64),
    )


def _match_pair(a, b, focal, rng):
    sift_rows = _sift_pairs(a, b)
    star_rows, triangles_a, triangles_b = _star_pairs(a, b)
    candidates = _candidates(sift_rows + star_rows)
    if len(candidates.ia) < 6:
        return None

    cells_a = _point_cells(a.points)
    cells_b = _point_cells(b.points)
    extent = max(1e-6, 1.60 * max(a.corner_radius, b.corner_radius))
    solutions = []
    for rotation in _proposals(a, b, candidates, triangles_a, triangles_b, rng):
        solution = _refine(a, b, candidates, rotation, focal, extent, cells_a, cells_b)
        if solution is not None:
            solutions.append(solution)
    if not solutions:
        return None

    solutions.sort(key=lambda solution: solution.score, reverse=True)
    best = solutions[0]
    for other in solutions[1:]:
        if other.score < 0.88 * best.score:
            break
        relative = other.rotation @ best.rotation.T
        if Rotation.from_matrix(relative).magnitude() > 0.070:
            return None

    return _output_points(a, b, candidates, best, focal, extent, cells_a, cells_b)


def match(paths, focal):
    """Return (i, j, xy_i, xy_j), with i < j and Nx2 float64 pixel coordinates."""
    focal = float(focal)
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("focal must be finite and positive")

    paths = list(paths)
    if len(paths) < 2:
        return []

    sift = cv2.SIFT_create(nfeatures=4400, contrastThreshold=0.014, edgeThreshold=13)
    clahe = cv2.createCLAHE(clipLimit=1.7, tileGridSize=(8, 8))
    frames = [_frame(path, focal, sift, clahe) for path in paths]

    return batch(frames,focal)

from concurrent.futures import ProcessPoolExecutor
def _prepare(frames):
    global _imgs
    cv2.setNumThreads(1);cv2.setRNGSeed(16)
    _imgs=frames
    for frame in frames:
        if len(frame.descriptors)>=2:
            idx=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
            idx.add([frame.descriptors]);idx.train();frame.sift_index=idx
    if getattr(frames[0],'eligible',{}) and bool(__import__('os').getenv('QUICK_DIAGNOSTIC')):
        for frame in frames:
            if len(frame.descriptors)>=2:
                idx=cv2.FlannBasedMatcher(dict(algorithm=1,trees=2),dict(checks=18))
                idx.add([frame.descriptors]);idx.train();frame.quick=idx
def _do(item):
    i,j,focal=item
    rng=np.random.default_rng(np.random.SeedSequence([1221,i,j]))
    data=_match_pair(_imgs[i],_imgs[j],focal,rng)
    return None if data is None else (i,j,*data)
def batch(frames,focal):
    for a in frames:a.sift_index=None
    jobs=[(i,j,focal) for i,j in combinations(range(len(frames)),2)]
    result=[]
    with ProcessPoolExecutor(max_workers=6,initializer=_prepare,initargs=(frames,)) as pool:
        for ix,got in enumerate(pool.map(_do,jobs,chunksize=3)):
            if ix%100==0:print(ix,len(jobs),len(result),flush=True)
            if got is not None:result.append(got)
    return result

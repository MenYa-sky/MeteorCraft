"""Parallel feature extraction and analytic pair refinement for cpfast."""

import math
import os
import threading
from .parallel import bounded, preview_pool
from types import FunctionType

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import cpfast as cp


_FEATURE_TOOLS = threading.local()
_OFFSETS_Y, _OFFSETS_X = np.mgrid[-2:3, -2:3]
_WORKER = None


_STAR_KERNEL = np.ones((5, 5), dtype=np.uint8)
_FLAT_UNIQUE_INVERSE = np.unique(
    np.zeros((2, 2)), axis=0, return_inverse=True,
)[1].shape == (2,)


def _rank_star_peaks(quality):
    keys = -quality
    limit = 5000
    if keys.size <= 2 * limit:
        return np.argsort(keys, kind="stable")[:limit]

    cutoff = np.partition(keys, limit - 1)[limit - 1]
    if np.isnan(cutoff):
        return np.argsort(keys, kind="stable")[:limit]

    better = np.flatnonzero(keys < cutoff)
    tied = np.flatnonzero(keys == cutoff)[:limit - better.size]
    better = better[np.argsort(keys[better], kind="stable")]
    return np.concatenate((better, tied))


def _sift_pixel_ids(points):
    rounded = points * 2.0
    np.rint(rounded, out=rounded)
    if (
        _FLAT_UNIQUE_INVERSE
        and rounded.size
        and rounded.min() >= 0.0
        and rounded.max() <= 0x7FFF_FFFF
    ):
        packed = rounded[:, 0].astype(np.int64)
        packed <<= 32
        packed |= rounded[:, 1].astype(np.int64)
        return np.unique(packed, return_inverse=True)[1]

    return np.unique(rounded, axis=0, return_inverse=True)[1]

def _star_points(gray):
    height, width = gray.shape
    if min(height, width) < 15:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.intp)

    small = cv2.GaussianBlur(gray, (0, 0), 0.75)
    band = cv2.GaussianBlur(gray, (0, 0), 2.8)
    np.subtract(small, band, out=band)
    np.subtract(gray, small, out=small)
    np.abs(small, out=small)
    noise = cv2.GaussianBlur(small, (0, 0), 5.0)
    del small

    floor = max(0.0015, float(np.percentile(noise[::4, ::4], 30)) * 0.7)
    interior = np.s_[5:-5, 5:-5]
    dilated = cv2.dilate(band, _STAR_KERNEL)
    peaks = band[interior] == dilated[interior]
    del dilated
    peaks &= band[interior] > 0.0025
    yy, xx = np.nonzero(peaks)
    yy += 5
    xx += 5

    amplitudes = band[yy, xx]
    local_noise = noise[yy, xx] + floor
    del noise
    keep = amplitudes > 2.7 * local_noise
    yy, xx = yy[keep], xx[keep]
    quality = amplitudes[keep] / np.sqrt(local_noise[keep])
    ranked = _rank_star_peaks(quality)
    tile_size = max(24, int(np.ceil(max(height, width) / 8)))
    tile_columns = (width + tile_size - 1) // tile_size
    tile_rows = (height + tile_size - 1) // tile_size
    tile_counts = np.zeros(tile_rows * tile_columns, dtype=np.intp)
    pattern_counts = np.zeros_like(tile_counts)
    points = []
    pattern_ids = []

    # Match the reference scalar multiplication in both NumPy 1.x and 2.x.
    cutoff_dtype = np.asarray(0.12 * band.dtype.type(1)).dtype
    for start in range(0, len(ranked), 384):
        block = ranked[start:start + 384]
        x, y = xx[block], yy[block]
        tile = (y // tile_size) * tile_columns + x // tile_size
        active = tile_counts[tile] < 30
        x, y, tile = x[active], y[active], tile[active]
        if not len(x):
            continue

        patches = band[
            y[:, None, None] + _OFFSETS_Y,
            x[:, None, None] + _OFFSETS_X,
        ]
        cutoff = (0.12 * band[y, x].astype(cutoff_dtype, copy=False)).astype(
            band.dtype, copy=False
        )
        mass = np.maximum(patches - cutoff[:, None, None], 0.0)
        total = mass.sum(axis=(1, 2)).astype(np.float64)
        divisor = np.where(total > 0.0, total, 1.0)
        dx = np.sum(mass * _OFFSETS_X, axis=(1, 2)) / divisor
        dy = np.sum(mass * _OFFSETS_Y, axis=(1, 2)) / divisor
        ox = _OFFSETS_X - dx[:, None, None]
        oy = _OFFSETS_Y - dy[:, None, None]
        moment_x = np.sum(mass * ox * ox, axis=(1, 2)) / divisor
        moment_y = np.sum(mass * oy * oy, axis=(1, 2)) / divisor
        moment_xy = np.sum(mass * ox * oy, axis=(1, 2)) / divisor
        trace = moment_x + moment_y
        anisotropy = np.hypot(moment_x - moment_y, 2.0 * moment_xy)
        keep = (
            (total > 0.0)
            & (np.abs(dx) <= 0.85)
            & (np.abs(dy) <= 0.85)
            & ~((trace > 0.45) & (anisotropy > 0.70 * trace))
        )

        for row in np.flatnonzero(keep):
            cell = tile[row]
            if tile_counts[cell] >= 30:
                continue
            if len(pattern_ids) < 420 and pattern_counts[cell] < 11:
                pattern_ids.append(len(points))
                pattern_counts[cell] += 1
            points.append((x[row] + dx[row], y[row] + dy[row]))
            tile_counts[cell] += 1
            if len(points) == 1200:
                break
        if len(points) == 1200:
            break

    return (
        np.asarray(points, dtype=np.float64).reshape(-1, 2),
        np.asarray(pattern_ids, dtype=np.intp),
    )


def _extract(path, focal):
    tools = getattr(_FEATURE_TOOLS, "pair", None)
    if tools is None:
        tools = (
            cv2.SIFT_create(nfeatures=4400, contrastThreshold=0.014, edgeThreshold=13),
            cv2.createCLAHE(clipLimit=1.7, tileGridSize=(8, 8)),
        )
        _FEATURE_TOOLS.pair = tools
    sift, clahe = tools

    gray = cp._read_gray(path)
    height, width = gray.shape
    center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    display = 255.0 * gray
    np.rint(display, out=display)
    display = clahe.apply(display.astype(np.uint8))
    keypoints, descriptors = sift.detectAndCompute(display, None)
    if len(keypoints):
        points = cv2.KeyPoint_convert(keypoints).astype(np.float64).reshape(-1, 2)
    else:
        points = np.empty((0, 2), dtype=np.float64)

    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)
    else:
        totals = descriptors.sum(axis=1, keepdims=True)
        np.maximum(totals, 1e-12, out=totals)
        descriptors /= totals
        np.sqrt(descriptors, out=descriptors)

    sift_ids = _sift_pixel_ids(points)
    star_points, pattern_ids = _star_points(gray)
    stars = np.arange(len(points), len(points) + len(star_points), dtype=np.intp)
    points = np.concatenate((points, star_points))
    xy = (points - center) / focal
    rays = cp._unit(np.column_stack((xy, np.ones(len(xy)))))
    triangles, patterns = cp._star_patterns(rays, stars[pattern_ids])
    pattern_index = cKDTree(patterns) if len(patterns) else None

    # OpenCV matchers are constructed by cp._prepare and reused in each process.
    return cp._Frame(
        center, points, rays, sift_ids, descriptors, None, stars, triangles,
        patterns, pattern_index, float(np.linalg.norm(center) / focal),
    )


def frames(paths, focal,*,on_tail=None):
    """Extract cpfast frames in input order, ready for the pool initializer."""
    focal = float(focal)
    if not np.isfinite(focal) or focal <= 0.0:
        raise ValueError("focal must be finite and positive")

    paths = list(paths)
    cpu_count = os.cpu_count() or 1
    opencv_threads = max(1, cv2.getNumThreads())
    concurrency = int(os.getenv("EXTRACT", "8")) if opencv_threads == 1 else 2
    workers = bounded(min(len(paths), cpu_count, concurrency))
    if workers < 2:
        return [_extract(path, focal) for path in paths]

    # Each thread owns its SIFT and CLAHE instances. OpenCV settings stay fixed.
    with preview_pool(max_workers=workers) as pool:
        out=[]
        for idx,frame in enumerate(pool.map(_extract,paths,(focal for _ in paths)),1):
            out.append(frame)
            if on_tail and idx==max(1,len(paths)-workers):on_tail()
        return out


class _UseReferenceFit(Exception):
    """The analytic fit needs the reference numerical differentiation."""


def _inverse_radii(observed_radius, b1, b2, extent, denom1, denom2):
    k1 = 2.0 * (b1 - 1.0) / denom1
    k2 = (1.0 - 2.0 * b1 + b2) / denom2
    if b1 == 1.0 and b2 == 1.0:
        return observed_radius, k1, k2

    radial = observed_radius.copy()
    for _ in range(11):
        r2 = radial * radial
        residual = radial * (1.0 + r2 * (k1 + k2 * r2)) - observed_radius
        slope = 1.0 + r2 * (3.0 * k1 + 5.0 * k2 * r2)
        updated = np.clip(radial - residual / slope, 0.0, extent)
        if np.array_equal(updated, radial):
            break
        radial = updated
    return radial, k1, k2


def _left_jacobian(rotvec):
    x, y, z = rotvec
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    theta_sq = float(rotvec @ rotvec)
    if theta_sq < 1e-8:
        a = 0.5 - theta_sq / 24.0
        b = 1.0 / 6.0 - theta_sq / 120.0
    else:
        theta = math.sqrt(theta_sq)
        a = (1.0 - math.cos(theta)) / theta_sq
        b = (theta - math.sin(theta)) / (theta_sq * theta)
    return np.eye(3) + a * skew + b * (skew @ skew)


from . import pair_fit
def _fit(*args):
    value=pair_fit.fit(*args)
    return _reference_fit(*args) if value is None else value
def _reference_fit(a, b, candidates, rows, rotation, distortion, focal, extent, scale):
    pa = a.points[candidates.ia[rows]]
    pb = b.points[candidates.ib[rows]]
    count = len(rows)
    weights = np.sqrt(candidates.weights[rows])[:, None]
    fit_distortion = count >= 10

    if fit_distortion:
        start = np.r_[np.zeros(3), distortion]
        lower = [-0.11, -0.11, -0.11, 0.35, 0.35]
        upper = [0.11, 0.11, 0.11, 2.20, 2.20]
        observed = np.concatenate(((pa - a.center) / focal, (pb - b.center) / focal))
        observed_radius = np.linalg.norm(observed, axis=1)
        direction = np.divide(
            observed, observed_radius[:, None], out=np.zeros_like(observed),
            where=observed_radius[:, None] > 0.0,
        )
        direction_sq = np.sum(direction * direction, axis=1)
        denom1 = 3.0 * extent**2
        denom2 = 5.0 * extent**4
    else:
        start = np.zeros(3)
        lower, upper = [-0.11] * 3, [0.11] * 3
        fixed_a = cp._rays(pa, a.center, focal, distortion, extent)
        fixed_b = cp._rays(pb, b.center, focal, distortion, extent)

    last_parameters = None
    last_geometry = None

    def geometry(parameters):
        nonlocal last_parameters, last_geometry
        if last_parameters is not None and np.array_equal(parameters, last_parameters):
            return last_geometry

        adjusted = Rotation.from_rotvec(parameters[:3]).as_matrix() @ rotation
        if fit_distortion:
            radial, k1, k2 = _inverse_radii(
                observed_radius, *parameters[3:], extent, denom1, denom2
            )
            radial_scale = np.divide(
                radial, observed_radius, out=np.ones_like(radial),
                where=observed_radius > 0.0,
            )
            vectors = np.column_stack((observed * radial_scale[:, None], np.ones(2 * count)))
            lengths = np.linalg.norm(vectors, axis=1)
            rays = vectors / lengths[:, None]
            left, right = rays[:count], rays[count:]
            radial_state = (radial, k1, k2, lengths)
        else:
            left, right = fixed_a, fixed_b
            radial_state = None

        last_parameters = parameters.copy()
        last_geometry = (adjusted, left @ adjusted.T, right, radial_state)
        return last_geometry

    def residual(parameters):
        _, transformed, right, _ = geometry(parameters)
        residuals = ((transformed - right) * weights).ravel()
        if fit_distortion:
            return np.r_[residuals, 0.010 * (parameters[3:] - 1.0)]
        return residuals

    def jacobian(parameters):
        adjusted, transformed, _, radial_state = geometry(parameters)
        x, y, z = transformed.T
        neg_skew = np.zeros((count, 3, 3), dtype=np.float64)
        neg_skew[:, 0, 1] = z
        neg_skew[:, 0, 2] = -y
        neg_skew[:, 1, 0] = -z
        neg_skew[:, 1, 2] = x
        neg_skew[:, 2, 0] = y
        neg_skew[:, 2, 1] = -x
        rotation_columns = neg_skew @ _left_jacobian(parameters[:3])

        if not fit_distortion:
            rotation_columns *= weights[:, :, None]
            return rotation_columns.reshape(-1, 3)

        radial, k1, k2, lengths = radial_state
        r2 = radial * radial
        inverse_residual = radial * (1.0 + r2 * (k1 + k2 * r2)) - observed_radius
        saturated = (radial == extent) & (inverse_residual <= 0.0)
        if np.any((~saturated) & (np.abs(inverse_residual) > 2e-11 * max(extent, 1.0))):
            raise _UseReferenceFit

        # Differentiate the forward radial equation at the recovered radius.
        slope = 1.0 + r2 * (3.0 * k1 + 5.0 * k2 * r2)
        factor = np.where(saturated, 0.0, -radial * r2 / slope)
        radius_b1 = factor * (2.0 / denom1 - 2.0 * r2 / denom2)
        radius_b2 = factor * (r2 / denom2)
        ray_radius = np.column_stack((direction, -radial * direction_sq))
        ray_radius /= (lengths * lengths * lengths)[:, None]

        jac = np.empty((3 * count + 2, 5), dtype=np.float64)
        image_jac = jac[:-2].reshape(count, 3, 5)
        image_jac[:, :, :3] = rotation_columns
        for column, radius_derivative in enumerate((radius_b1, radius_b2), start=3):
            ray_derivative = ray_radius * radius_derivative[:, None]
            image_jac[:, :, column] = (
                ray_derivative[:count] @ adjusted.T - ray_derivative[count:]
            )
        image_jac *= weights[:, :, None]
        jac[-2:] = 0.0
        jac[-2, 3] = jac[-1, 4] = 0.010
        return jac

    try:
        result = least_squares(
            residual, start, jac=jacobian, bounds=(lower, upper), loss="soft_l1",
            f_scale=scale, max_nfev=26,
        )
        if result.status > 0:
            adjusted = Rotation.from_rotvec(result.x[:3]).as_matrix() @ rotation
            return adjusted, result.x[3:] if fit_distortion else distortion
    except _UseReferenceFit:
        pass

    return cp._fit(a, b, candidates, rows, rotation, distortion, focal, extent, scale)


def _guided_stars(a, b, solution, focal, extent):
    empty = np.empty(0, dtype=np.intp)
    if min(len(a.stars), len(b.stars)) < 2:
        return empty, empty

    left = cp._rays(a.points[a.stars], a.center, focal, solution.distortion, extent)
    right = cp._rays(b.points[b.stars], b.center, focal, solution.distortion, extent)
    left = left @ solution.rotation.T
    distances_ab, neighbors_ab = cKDTree(right).query(left, k=2)
    gate = float(np.clip(2.5 * np.median(solution.errors) + 0.0006, 0.0017, 0.0048))
    forward = np.flatnonzero(
        (distances_ab[:, 0] <= gate)
        & (distances_ab[:, 0] <= 0.60 * distances_ab[:, 1])
    )
    if not len(forward):
        return empty, empty

    nearest = neighbors_ab[forward, 0]
    targets, inverse = np.unique(nearest, return_inverse=True)
    distances_ba, neighbors_ba = cKDTree(left).query(right[targets], k=2)
    unambiguous = distances_ba[:, 0] <= 0.60 * distances_ba[:, 1]
    keep = (neighbors_ba[inverse, 0] == forward) & unambiguous[inverse]
    return a.stars[forward[keep]], b.stars[nearest[keep]]


def _with_globals(function, **overrides):
    namespace = function.__globals__.copy()
    namespace.update(overrides)
    return FunctionType(
        function.__code__, namespace, function.__name__,
        function.__defaults__, function.__closure__,
    )


def prepare(frames):
    """Initialize one matching process using the cpfast index order and seed."""
    global _WORKER
    cp._prepare(frames)

    # Use the original matching and audit code in private namespaces.
    from .precise_fast import make_refine, proposals
    refine=make_refine(_fit,pair_fit.pick)
    output_points = _with_globals(cp._output_points, _pick=pair_fit.pick, _guided_stars=_guided_stars)
    match_pair = _with_globals(cp._match_pair, _proposals=proposals, _refine=refine, _output_points=output_points)
    _WORKER = _with_globals(cp._do, _match_pair=match_pair)


def do(item):
    """Match one (i, j, focal) job with the original cpfast result contract."""
    pair_fit.calls.counter=[0,0,0]
    worker = cp._do if _WORKER is None else _WORKER
    return worker(item)

def counted(item):
    return do(item),pair_fit.calls.counter

import numpy as np
from . import cpfast as cp


def proposals(a, b, candidates, ta, tb, rng):
    u, v = a.rays[candidates.ia], b.rays[candidates.ib]
    order = np.argsort(-(candidates.weights + 0.12 * candidates.strong_sift))
    count = len(order)
    samples = np.concatenate((
        order[rng.integers(0, min(64, count), size=(640, 2))],
        order[rng.integers(0, min(180, count), size=(720, 2))],
        rng.integers(0, count, size=(1200, 2)),
    ))
    s, t = samples.T
    rotations, _ = cp._two_point_rotations(u[s], u[t], v[s], v[t], 0.075)
    if len(ta):
        su, sv = a.rays[ta], b.rays[tb]
        star_rotations, keep = cp._two_point_rotations(
            su[:, 0], su[:, 2], sv[:, 0], sv[:, 2], 0.028
        )
        middle = np.einsum("nij,nj->ni", star_rotations, su[keep, 1])
        agreement = np.linalg.norm(middle - sv[keep, 1], axis=1) < 0.018
        rotations = np.concatenate((rotations, star_rotations[agreement]))
    if not len(rotations):
        return []

    scores = np.empty(len(rotations))
    weights = candidates.weights + 0.16 * candidates.strong_sift
    coef = (v[:, :, None] * u[:, None, :]).reshape(-1, 9).T.copy()
    for start in range(0, len(rotations), 96):
        block = rotations[start:start + 96]
        work = block.reshape(-1, 9) @ coef
        np.subtract(1.0, work, out=work)
        np.multiply(2.0, work, out=work)
        np.maximum(work, 0.0, out=work)
        np.divide(work, 0.032**2, out=work)
        np.subtract(1.0, work, out=work)
        np.maximum(work, 0.0, out=work)
        np.multiply(work, work, out=work)
        scores[start:start + len(block)] = work @ weights

    distinct = []
    separation_sq = 8.0 * np.sin(0.020 / 2.0) ** 2
    for index in np.argsort(-scores, kind="stable"):
        if scores[index] < 3.9:
            break
        rotation = rotations[index]
        if all(np.sum((rotation - other) ** 2) > separation_sq
               for other in distinct):
            distinct.append(rotation)
        if len(distinct) == 8:
            break
    return distinct


def _spans(rays, threshold):
    if np.any(np.linalg.norm(rays - rays[0], axis=1) >= threshold):
        return True
    distances = np.linalg.norm(rays[:, None, :] - rays[None, :, :], axis=2)
    return distances.max() >= threshold


def _minor(rays):
    centered = rays - rays.mean(axis=0)
    variance = np.linalg.eigvalsh(centered.T @ centered / len(rays))
    return np.sqrt(max(variance[-2], 0.0))


def make_refine(fit, pick):
    def refine(a, b, candidates, rotation, focal, extent, cells_a, cells_b):
        ia, ib = candidates.ia, candidates.ib
        distortion = np.ones(2)
        left, right = a.rays[ia], b.rays[ib]
        errors = cp._errors(rotation, left, right)
        rows = pick(errors, candidates, cells_a, cells_b, 0.033)
        if len(rows) < 6 or not _spans(left[rows], 0.11):
            return None

        pa, pb = a.points[ia], b.points[ib]
        ray_distortion = None
        for stage, scale in enumerate((0.0052, 0.0027)):
            if stage:
                rows = pick(errors, candidates, cells_a, cells_b, 0.013)
                if len(rows) < 6:
                    return None
            rotation, distortion = fit(
                a, b, candidates, rows, rotation, distortion, focal, extent, scale
            )
            if ray_distortion is None or not np.array_equal(distortion, ray_distortion):
                left = cp._rays(pa, a.center, focal, distortion, extent)
                right = cp._rays(pb, b.center, focal, distortion, extent)
                ray_distortion = distortion.copy()
            errors = cp._errors(rotation, left, right)

        core = pick(errors, candidates, cells_a, cells_b, 0.0075)
        if len(core) < 6:
            return None
        median = float(np.median(errors[core]))
        tolerance = float(np.clip(2.9 * median + 0.0010, 0.0033, 0.0080))
        rows = pick(errors, candidates, cells_a, cells_b, tolerance)
        count = len(rows)
        if count < 6:
            return None

        selected_errors = errors[rows]
        median = float(np.median(selected_errors))
        tight = int(np.count_nonzero(selected_errors <= 0.0045))
        if tight < max(6, int(np.ceil(0.65 * count))) or median > 0.0041:
            return None

        strong = int(np.count_nonzero(candidates.strong_sift[rows]))
        stars = int(np.count_nonzero(candidates.from_stars[rows]))
        ordinary = (count >= 14 or (count >= 9 and strong >= 4)
                    or (count >= 11 and stars >= 9 and median <= 0.0032))
        if not ordinary and not (strong >= 6 and median <= 0.0028):
            return None
        span = 0.125 if ordinary else 0.17
        left_rows, right_rows = left[rows], right[rows]
        if not (_spans(left_rows, span) and _spans(right_rows, span)):
            return None
        if min(_minor(left_rows), _minor(right_rows)) < 0.010:
            return None

        weights = 0.82 + 0.24 * candidates.weights[rows] + 0.28 * candidates.strong_sift[rows]
        score = float(np.sum(weights * (1.0 - 0.37 * (selected_errors / tolerance) ** 2)))
        return cp._Solution(rotation, distortion, rows, selected_errors, score)

    return refine

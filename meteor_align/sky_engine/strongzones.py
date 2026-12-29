"""Conservative sky and ground refinement of a shared camera solution.

A complete camera pair is the unit of external validation. Spatial blocks
from the remaining pairs select the correction strength. Complete pairs
can veto that choice and never contribute a fitted constraint to it.
"""

import math
import operator
import warnings
from collections import defaultdict
from typing import NamedTuple

import numpy as np
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from scipy.spatial.transform import Rotation

from . import zones


_MIN_FIT_ROWS = 16
_MIN_AUDIT_ROWS = 24
_MIN_CONTROL_ROWS = 6
_MAX_FIT_ROWS = 256
_STRENGTHS = (0.25, 0.50, 0.75, 1.0)
_ABSOLUTE_PRIOR = 0.055
_NEIGHBOR_PRIOR = 0.018
_MAX_SHIFT = 24.0
_MAX_RMS_SHIFT = 12.0
_MAX_ANGLE = 0.04


class _Observation(NamedTuple):
    i: int
    j: int
    a: np.ndarray
    b: np.ndarray
    confidence: np.ndarray
    cells: np.ndarray

    @property
    def key(self):
        return self.i, self.j

    def take(self, rows):
        return _Observation(
            self.i, self.j, self.a[rows], self.b[rows],
            self.confidence[rows], self.cells[rows],
        )


class _Components:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def root(self, node):
        while node != self.parent[node]:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def join(self, i, j):
        i, j = self.root(i), self.root(j)
        if i == j:
            return False
        if self.size[i] < self.size[j]:
            i, j = j, i
        self.parent[j] = i
        self.size[i] += self.size[j]
        return True


def _radial_limit(k1, k2):
    roots = np.roots((5.0 * k2, 3.0 * k1, 1.0))
    return min(
        (math.sqrt(r.real) for r in roots if r.real > 0 and abs(r.imag) < 1e-12),
        default=math.inf,
    )


def _prepare_masks(masks, n):
    result = []
    for mask in masks:
        if len(result) == n:
            break
        m = None if mask is None else np.asarray(mask)
        if m is None or m.ndim != 2 or not m.size or m.dtype.kind not in "buif":
            result.append(None)
            continue
        scale = 1.0 / 255.0 if m.dtype == np.uint8 and m.max() > 1 else 1.0
        result.append((m, scale))
    result.extend([None] * (n - len(result)))
    return result


def _probability(mask, xy, size):
    values, scale = mask
    p = zones._mask_probability(values, xy, size) * scale
    return np.where((p >= 0) & (p <= 1), p, np.nan)


def _collect(sizes, pairs, masks, f, k1, k2, limit):
    grouped = defaultdict(list)
    n = len(sizes)
    for i, j, x, y in pairs:
        try:
            i, j = operator.index(i), operator.index(j)
        except TypeError:
            continue
        if i == j or not (0 <= i < n and 0 <= j < n):
            continue
        if masks[i] is None or masks[j] is None:
            continue
        if i > j:
            i, j, x, y = j, i, y, x
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2 or x.shape != y.shape:
            continue
        valid = np.all((x >= -0.5) & (x < sizes[i] - 0.5), axis=1)
        valid &= np.all((y >= -0.5) & (y < sizes[j] - 0.5), axis=1)
        if valid.any():
            grouped[i, j].append(np.column_stack((x[valid], y[valid])))

    observations = {"sky": [], "ground": []}
    for (i, j), chunks in sorted(grouped.items()):
        points = np.concatenate(chunks)
        # Duplicate rows, including reversed copies of a pair, get one vote.
        _, first = np.unique(np.rint(4 * points), axis=0, return_index=True)
        points = points[np.sort(first)]
        x, y = points[:, :2], points[:, 2:]
        p = _probability(masks[i], x, sizes[i])
        q = _probability(masks[j], y, sizes[j])
        a, va = zones._rays(x, sizes[i], f, k1, k2, limit)
        b, vb = zones._rays(y, sizes[j], f, k1, k2, limit)
        cells = np.floor(16 * (x + 0.5) / sizes[i]).astype(int)
        cells = 16 * cells[:, 1] + cells[:, 0]
        for name, confidence in (
            ("sky", np.minimum(p, q)),
            ("ground", 1.0 - np.maximum(p, q)),
        ):
            rows = va & vb & (confidence >= 0.80)
            if np.count_nonzero(rows) >= _MIN_CONTROL_ROWS:
                observations[name].append(
                    _Observation(i, j, a[rows], b[rows], confidence[rows], cells[rows])
                )
    return observations


def _reserve_pairs(n, observations):
    eligible = [obs for obs in observations if len(obs.a) >= _MIN_FIT_ROWS]
    forest = _Components(n)
    chords = []
    for obs in sorted(eligible, key=lambda o: (-min(len(o.a), 128), o.key)):
        if not forest.join(obs.i, obs.j) and len(obs.a) >= _MIN_AUDIT_ROWS:
            chords.append(obs)

    # Preserve a training path for every reserved pair before any rotations
    # are measured. Spread the reserved pairs across cameras.
    target = min(len(chords), math.ceil(0.30 * len(eligible)))
    reserved = set()
    degree = np.zeros(n, dtype=int)
    for _ in range(target):
        obs = min(
            chords,
            key=lambda o: (
                int(degree[o.i] > 0) + int(degree[o.j] > 0),
                degree[o.i] + degree[o.j],
                -min(len(o.a), 128),
                o.key,
            ),
        )
        reserved.add(obs.key)
        degree[obs.i] += 1
        degree[obs.j] += 1
        chords = [other for other in chords if other.key != obs.key]
    return reserved


def _split_blocks(obs, rng):
    n = len(obs.a)
    if n < _MIN_FIT_ROWS + _MIN_CONTROL_ROWS:
        return obs, None

    cells, counts = np.unique(obs.cells, return_counts=True)
    desired = max(_MIN_CONTROL_ROWS, math.ceil(n / 5))
    maximum = min(n - _MIN_FIT_ROWS, max(desired, n // 3))
    selected, count = [], 0
    for index in rng.permutation(len(cells)):
        size = int(counts[index])
        if count + size <= maximum:
            selected.append(cells[index])
            count += size
            if count >= desired:
                break
    if count < _MIN_CONTROL_ROWS:
        return obs, None

    hold = np.isin(obs.cells, selected)
    return obs.take(~hold), obs.take(hold)


def _measure_edge(obs, base, f, rng):
    if len(obs.a) > _MAX_FIT_ROWS:
        rows = np.sort(rng.choice(len(obs.a), _MAX_FIT_ROWS, replace=False))
        obs = obs.take(rows)
    try:
        return zones._fit_edge(
            obs.i, obs.j, obs.a, obs.b, obs.confidence, base, f, rng
        )
    except np.linalg.LinAlgError:
        return None


def _motion(base, shift, focal):
    return Rotation.from_rotvec(shift / focal).as_matrix() @ base


def _solve(base, edges, active, groups, focal, f):
    n = len(base)
    movable = np.zeros(n, dtype=bool)
    movable[active] = True
    edges = [e for e in edges if movable[e.i] or movable[e.j]]
    i, j = np.asarray([(e.i, e.j) for e in edges], dtype=int).T
    relative = np.stack([e.rotation for e in edges])
    information = np.stack([e.information for e in edges])
    weights = np.asarray([e.weight for e in edges], dtype=float)
    weights = np.minimum(weights / np.median(weights), 4.0)
    tolerance = np.asarray([e.tolerance for e in edges]) * (focal / f)
    degree = np.zeros(n)
    np.add.at(degree, i, weights)
    np.add.at(degree, j, weights)
    prior = _ABSOLUTE_PRIOR * np.maximum(degree, 1.0)
    smooth = _NEIGHBOR_PRIOR * weights
    identity = np.eye(3)

    xyz = np.arange(3)
    free = (3 * active[:, None] + xyz).ravel()
    ii, jj = 3 * i[:, None] + xyz, 3 * j[:, None] + xyz
    blocks = (4 * len(edges), 3, 3)
    rows = np.broadcast_to(np.concatenate((ii, jj, ii, jj))[:, :, None], blocks)
    cols = np.broadcast_to(np.concatenate((ii, jj, jj, ii))[:, None, :], blocks)
    coordinates = rows.ravel(), cols.ravel()
    diagonal = diags(np.repeat(prior[active], 3), format="csc")

    # Constrain the mean world-space correction separately for each
    # connected training component.
    _, group_index = np.unique(groups, return_inverse=True)
    group_size = np.bincount(group_index)
    gauge = coo_matrix(
        (
            np.repeat(1.0 / group_size[group_index], 3),
            (np.arange(len(free)), (3 * group_index[:, None] + xyz).ravel()),
        ),
        shape=(len(free), 3 * len(group_size)),
    ).tocsc()
    group_members = [active[group_index == g] for g in range(len(group_size))]
    peak_limit = min(_MAX_SHIFT, _MAX_ANGLE * focal)
    rms_limit = min(_MAX_RMS_SHIFT, 0.5 * _MAX_ANGLE * focal)

    def evaluate(shift):
        poses = _motion(base, shift, focal)
        pi, pj = poses[i], poses[j]
        q = focal * Rotation.from_matrix(
            pi @ relative @ pj.transpose(0, 2, 1)
        ).as_rotvec()
        shape = pi @ information @ pi.transpose(0, 2, 1)
        error2 = np.maximum(0, np.einsum("ei,eij,ej->e", q, shape, q))
        scale = np.sqrt(1.0 + error2 / (tolerance * tolerance))
        difference = shift[i] - shift[j]
        cost = np.dot(weights, 2.0 * error2 / (1.0 + scale))
        cost += np.sum(prior[:, None] * shift * shift)
        cost += np.sum(smooth[:, None] * difference * difference)
        return cost, q, shape, scale, difference

    shift = np.zeros((n, 3))
    state = evaluate(shift)
    for _ in range(24):
        cost, q, shape, scale, difference = state
        robust = shape * (weights / scale)[:, None, None]
        link = robust + smooth[:, None, None] * identity
        system = coo_matrix(
            (np.concatenate((link, link, -link, -link)).ravel(), coordinates),
            shape=(3 * n, 3 * n),
        ).tocsr()[free][:, free].tocsc()
        system = bmat(
            [[system + diagonal, gauge], [gauge.T, None]], format="csc"
        )

        force = np.einsum("eij,ej->ei", robust, q)
        force += smooth[:, None] * difference
        rhs = -prior[:, None] * shift
        np.add.at(rhs, i, -force)
        np.add.at(rhs, j, force)
        rhs = np.concatenate((rhs.ravel()[free], np.zeros(gauge.shape[1])))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                solution = spsolve(system, rhs)
        except (MatrixRankWarning, RuntimeError, np.linalg.LinAlgError):
            return None
        if not np.isfinite(solution).all():
            return None

        step = np.zeros_like(shift)
        step[active] = solution[:len(free)].reshape(-1, 3)
        largest = np.linalg.norm(step[active], axis=1).max()
        if largest < 1e-4:
            break
        step *= min(1.0, 5.0 / largest)
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = shift + fraction * step
            for indices in group_members:
                trial[indices] -= trial[indices].mean(axis=0)
                norms = np.linalg.norm(trial[indices], axis=1)
                peak = float(norms.max())
                rms = float(np.sqrt(np.mean(norms * norms)))
                if peak > peak_limit or rms > rms_limit:
                    trial[indices] *= min(
                        peak_limit / max(peak, 1e-12),
                        rms_limit / max(rms, 1e-12),
                    )
            trial_state = evaluate(trial)
            if trial_state[0] < cost - 1e-9:
                shift, state = trial, trial_state
                break
        else:
            break

    return shift


def _errors(obs, poses, focal):
    return focal * np.linalg.norm(
        obs.a @ poses[obs.i].T - obs.b @ poses[obs.j].T, axis=1
    )


class _Metrics(NamedTuple):
    pooled: np.ndarray
    per_pair: np.ndarray


def _metrics(observations, poses, focal):
    errors = [_errors(obs, poses, focal) for obs in observations]
    return _Metrics(
        np.percentile(np.concatenate(errors), (50, 95)),
        np.stack([np.percentile(error, (50, 95)) for error in errors]),
    )


def _score(metrics):
    terms = np.array((1.0, 0.5))
    return float(0.5 * ((metrics.pooled + metrics.per_pair.mean(axis=0)) @ terms))


def _safe_metrics(before, after, outer):
    change = after.pooled - before.pooled
    mean_change = (after.per_pair - before.per_pair).mean(axis=0)
    if outer:
        if change[0] > 1e-8 or change[1] > 1e-8:
            return False
        if mean_change[0] > 0.05 or mean_change[1] > 1e-8:
            return False
        slack = (0.20, 0.30)
    else:
        if change[0] > 0.06 or change[1] > 0.08:
            return False
        if mean_change[0] > 0.10 or mean_change[1] > 0.12:
            return False
        slack = (0.30, 0.45)

    allowed = np.asarray(slack) + np.minimum(0.15, 0.03 * before.per_pair)
    return bool(np.all(after.per_pair - before.per_pair <= allowed))


def _closure_error(edge, poses, focal):
    # Rotation of predicted camera j into measured camera j, expressed in
    # camera i coordinates so the directional information shares its basis.
    i, j = edge.i, edge.j
    mismatch = edge.rotation @ poses[j].T @ poses[i]
    q = Rotation.from_matrix(mismatch).as_rotvec()
    return focal * math.sqrt(max(0.0, float(q @ edge.information @ q)))


def _info():
    return {
        "status": "insufficient_evidence",
        "weight": 0.0,
        "edges": 0,
        "connected": 0,
        "refined": 0,
        "reserved_edges": 0,
        "audit_edges": 0,
        "closed_edges": 0,
    }


def _refine_zone(observations, base, focal, f, seed):
    meta = _info()

    def fallback(status):
        meta["status"] = status
        return base.copy(), meta

    reserved = _reserve_pairs(len(base), observations)
    meta["reserved_edges"] = len(reserved)
    if not reserved:
        return fallback("no_complete_holdout")

    rng = np.random.default_rng(seed)
    edges, controls, audits = [], [], []
    components = _Components(len(base))
    for obs in observations:
        if obs.key in reserved:
            audits.append(obs)
            continue
        if len(obs.a) < _MIN_FIT_ROWS:
            controls.append(obs)
            continue
        training, control = _split_blocks(obs, rng)
        edge = _measure_edge(training, base, f, rng)
        if edge is None:
            controls.append(obs)
            continue
        edges.append(edge)
        components.join(edge.i, edge.j)
        if control is not None:
            controls.append(control)

    meta["edges"] = len(edges)
    closed = [
        obs for obs in audits if components.root(obs.i) == components.root(obs.j)
    ]
    if not closed:
        return fallback("no_supported_loop")

    # Every camera allowed to move has a reserved pair with a usable
    # alternative training path. Other cameras supply fixed boundary poses.
    active = np.array(sorted({node for obs in closed for node in obs.key}))
    active_set = set(active.tolist())
    groups = [components.root(node) for node in active]
    meta["connected"] = sum(components.size[root] for root in set(groups))

    def touches_active(obs):
        return obs.i in active_set or obs.j in active_set

    controls = [obs for obs in controls if touches_active(obs)]
    audits = [obs for obs in audits if touches_active(obs)]
    meta["audit_edges"] = len(audits)
    meta["n"] = sum(len(obs.a) for obs in audits)
    meta["control_n"] = sum(len(obs.a) for obs in controls)

    # A training pair with no unused spatial block can constrain the model,
    # but its fitted rows never contribute to strength selection.
    if meta["control_n"] < 24 or len(controls) < 2:
        return fallback("insufficient_spatial_control")

    shift = _solve(base, edges, active, groups, focal, f)
    if shift is None:
        return fallback("solve_failed")

    local_base = _metrics(controls, base, focal)
    best_score = _score(local_base) - 0.035
    poses, strength = None, 0.0
    for weight in _STRENGTHS:
        proposal = _motion(base, weight * shift, focal)
        metrics = _metrics(controls, proposal, focal)
        rms = np.sqrt(np.mean(np.sum((weight * shift[active]) ** 2, axis=1)))
        score = _score(metrics) + 0.008 * rms
        if score < best_score and _safe_metrics(local_base, metrics, outer=False):
            poses, strength, best_score = proposal, weight, score
    if poses is None:
        return fallback("spatial_control_rejected")

    # Freeze the candidate before examining errors on the complete pairs.
    # Their full residual distributions include large baseline residuals.
    audit_base = _metrics(audits, base, focal)
    audit_after = _metrics(audits, poses, focal)
    meta["base"] = audit_base.pooled.tolist()
    meta["check"] = audit_after.pooled.tolist()
    p95_gain = audit_base.pooled[1] - audit_after.pooled[1]
    minimum_gain = max(0.10, 0.02 * audit_base.pooled[1])
    if (
        not _safe_metrics(audit_base, audit_after, outer=True)
        or p95_gain < minimum_gain
        or _score(audit_after) > _score(audit_base) - 0.05
    ):
        return fallback("complete_holdout_rejected")

    moved = np.linalg.norm(strength * shift, axis=1) > 1e-4
    witnessed = set()
    audit_rng = np.random.default_rng(seed + 1)
    for obs in closed:
        if not (moved[obs.i] or moved[obs.j]):
            continue
        edge = _measure_edge(obs, base, f, audit_rng)
        if edge is None:
            continue
        old = _closure_error(edge, base, focal)
        new = _closure_error(edge, poses, focal)
        bound = edge.tolerance * focal / f
        if new > bound or new > old + 0.15:
            return fallback("loop_closure_rejected")
        meta["closed_edges"] += 1
        witnessed.update(obs.key)
    if not moved.any() or not set(np.flatnonzero(moved)).issubset(witnessed):
        return fallback("insufficient_loop_confirmation")

    result = base.copy()
    result[active] = poses[active]
    norms = np.linalg.norm(strength * shift[active], axis=1)
    meta.update(
        status="refined",
        weight=float(strength),
        refined=int(np.count_nonzero(moved)),
        max_shift=float(norms.max()),
        rms_shift=float(np.sqrt(np.mean(norms * norms))),
    )
    return result, meta


def refine(sizes, focal, pairs, R, f, k1, k2, masks):
    """Return sky rotations, ground rotations and JSON-serializable diagnostics.

    Sizes use (width, height). Masks are sky probabilities. Residuals and
    motion diagnostics use equivalent pixels at focal. Each accepted
    component has zero mean world-space rotation-vector correction.
    """
    base = np.asarray(R, dtype=np.float64)
    info = {
        "anchor": None,
        "gauge": "zero_mean_world_rotation",
        "sky": _info(),
        "ground": _info(),
    }
    try:
        sizes = np.asarray(sizes, dtype=float)
        focal, f, k1, k2 = map(float, (focal, f, k1, k2))
    except (TypeError, ValueError, OverflowError):
        info["sky"]["status"] = info["ground"]["status"] = "invalid_input"
        return base.copy(), base.copy(), info

    if (
        base.ndim != 3 or base.shape[1:] != (3, 3)
        or sizes.shape != (len(base), 2)
        or not np.isfinite(base).all()
        or not np.isfinite(sizes).all()
        or np.any(sizes <= 0)
        or not np.isfinite([focal, f, k1, k2]).all()
        or focal <= 0 or f <= 0
    ):
        info["sky"]["status"] = info["ground"]["status"] = "invalid_input"
        return base.copy(), base.copy(), info

    if len(base) < 3 or masks is None or pairs is None:
        return base.copy(), base.copy(), info

    if (
        not np.allclose(base @ base.transpose(0, 2, 1), np.eye(3), atol=2e-5, rtol=0)
        or not np.allclose(np.linalg.det(base), 1.0, atol=2e-5, rtol=0)
    ):
        info["sky"]["status"] = info["ground"]["status"] = "invalid_rotations"
        return base.copy(), base.copy(), info

    try:
        limit = _radial_limit(k1, k2)
    except (ValueError, OverflowError, np.linalg.LinAlgError):
        info["sky"]["status"] = info["ground"]["status"] = "invalid_distortion"
        return base.copy(), base.copy(), info

    prepared = _prepare_masks(masks, len(base))
    observations = _collect(sizes, pairs, prepared, f, k1, k2, limit)
    sky, info["sky"] = _refine_zone(observations["sky"], base, focal, f, 2713)
    ground, info["ground"] = _refine_zone(
        observations["ground"], base, focal, f, 4021
    )
    return sky, ground, info

"""Refine residual terrain conflicts from disjoint source-ray observations."""
from .i18n import tr
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .scene_graph import camera_rays


_ROBUST_RADIANS = np.deg2rad(.05)
_TRAINING_EXCLUSION_PX = 2.
_MINIMUM_EDGE_POINTS = 20
_SOLVER_INTERIOR_MARGIN_DEG = 1e-7


def _observations(edges, by_id, intrinsics):
    """Keep training endpoints disjoint from the full graph's held-out endpoints."""
    lookup = {name: index for index, name in enumerate(by_id)}
    edge_ids = [(lookup[edge['source_id']], lookup[edge['target_id']]) for edge in edges]
    held = [[] for _ in by_id]
    for (a, b), edge in zip(edge_ids, edges):
        for index, key in ((a, 'check_a'), (b, 'check_b')):
            points = np.asarray(edge[key], float)
            if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
                raise ValueError(tr('检查对应点无效'))
            held[index].extend(points)
    held_trees = [cKDTree(points) for points in held]
    degree = np.bincount(np.ravel(edge_ids), minlength=len(by_id))
    left, right, source, target, weights, counts = [], [], [], [], [], []
    complete = True
    for (a, b), edge in zip(edge_ids, edges):
        train_a, train_b = (np.asarray(edge[key], float) for key in ('train_a', 'train_b'))
        if (train_a.ndim != 2 or train_a.shape[1] != 2 or train_a.shape != train_b.shape
                or len(train_a) < _MINIMUM_EDGE_POINTS
                or not np.isfinite(train_a).all() or not np.isfinite(train_b).all()):
            raise ValueError(tr('训练对应点无效'))
        keep = ((held_trees[a].query(train_a)[0] > _TRAINING_EXCLUSION_PX)
                & (held_trees[b].query(train_b)[0] > _TRAINING_EXCLUSION_PX))
        count = int(np.count_nonzero(keep))
        counts.append(dict(source=edge['source_id'], target=edge['target_id'], input=len(train_a),
                           isolated=count, excluded=len(train_a)-count))
        if not count:
            complete = False
            continue
        left.append(camera_rays(train_a[keep], intrinsics))
        right.append(camera_rays(train_b[keep], intrinsics))
        source.append(np.full(count, a))
        target.append(np.full(count, b))
        normalizer = max(2, degree[a]+degree[b]) * max(count, _MINIMUM_EDGE_POINTS)
        weights.append(np.full(count, np.sqrt(2/normalizer)))
    observations = tuple(map(np.concatenate, (left, right, source, target, weights))) if complete else None
    return edge_ids, observations, counts


def fit_terrain_rays(ground, edges, intrinsics, p95_limit):
    """Fit only ground rotation. The caller must still validate every held-out edge."""
    by_id = sorted({edge[key] for edge in edges for key in ('source_id', 'target_id')})
    anchor = ground['anchor_id']
    if len(by_id) < 2 or anchor not in by_id:
        return None, dict(status='skipped', reason=tr('训练图缺少固定参考姿态'))
    started = perf_counter()
    try:
        edge_ids, observations, counts = _observations(edges, by_id, intrinsics)
    except (KeyError, TypeError, ValueError):
        return None, dict(status='skipped', reason=tr('训练或检查对应点无效'))
    report = dict(
        method='disjoint_training_ray_p95_constraints_v1',
        training_count=sum(row['isolated'] for row in counts),
        excluded_training_count=sum(row['excluded'] for row in counts),
        training_edges=counts, observation_seconds=perf_counter() - started,
    )
    if observations is None:
        return None, dict(report, status='skipped', reason=tr('部分连接没有与检查点分离的训练对应'))
    left, right, source, target, weights = observations
    poses = np.asarray([ground['poses'][key] for key in by_id])
    free = np.flatnonzero(np.array(by_id) != anchor)
    slots = np.full(len(by_id), -1, np.intp)
    slots[free] = np.arange(len(free))
    variables = 3 * len(free)

    def pose(theta):
        current = poses.copy()
        current[free] = Rotation.from_rotvec(theta.reshape(-1, 3)).as_matrix() @ poses[free]
        return current

    observation_starts = np.cumsum([0, *(r['isolated'] for r in counts)])
    rank = np.array([(row['isolated'] - 1) * .95 for row in counts])
    rank_left = np.floor(rank).astype(int)
    rank_right = np.ceil(rank).astype(int)
    fraction = rank - rank_left
    zero = np.zeros(variables)

    def ray_delta(rotations):
        return (np.einsum('ni,nij->nj',left, rotations[source], optimize=False)
                -np.einsum('ni,nij->nj',right, rotations[target], optimize=False))

    # Use the same linear order-statistic definition as np.percentile.
    def quantile_indices(chord):
        return np.array([
            np.argpartition(chord[lo:hi], (first, last))[[first, last]] + lo
            for lo, hi, first, last in zip(observation_starts[:-1],observation_starts[1:],rank_left, rank_right)
        ])

    def angle(chord):
        return np.rad2deg(2*np.arcsin(np.clip(chord * .5, 0, 1)))

    def quantile(chord, indices):
        primary, secondary = angle(chord[indices]).T
        return primary * (1 - fraction) + secondary * fraction

    baseline_train_chord = np.linalg.norm(ray_delta(pose(zero)), axis=1)
    baseline_training = quantile(baseline_train_chord, quantile_indices(baseline_train_chord))
    if not (baseline_training > p95_limit).any():
        return None, dict(report, status='skipped', reason=tr('独立训练域没有超限连接'))
    limit = np.where(baseline_training > p95_limit, baseline_training,
                     np.minimum(p95_limit, baseline_training + .03))
    evaluated_theta = None
    cached = None

    def evaluate(theta):
        nonlocal evaluated_theta, cached
        if np.array_equal(theta, evaluated_theta):
            return cached
        evaluated_theta = theta.copy()
        delta = ray_delta(pose(theta))
        chord = np.linalg.norm(delta, axis=1)
        indices = quantile_indices(chord)
        tails = quantile(chord, indices)
        # Differentiate each SO(3) matrix in three coordinates; propagate
        # the derivative through the objective and active quantile samples.
        step = 1e-6
        deltas = np.zeros((len(poses), 3, 3, 3))
        free_theta = theta.reshape(-1, 3)
        for n, axis in enumerate(np.eye(3) * step):
            positive = Rotation.from_rotvec(free_theta + axis).as_matrix()
            negative = Rotation.from_rotvec(free_theta - axis).as_matrix()
            deltas[free, n] = ((positive - negative) / (2 * step)) @ poses[free]
        da = np.einsum('ni,njik->njk', left, deltas[source], optimize=False)
        db = np.einsum('ni,njik->njk', right, deltas[target], optimize=False)
        scalar_a = np.einsum('nji,ni->nj', da, delta, optimize=False)
        scalar_b = -np.einsum('nji,ni->nj', db, delta, optimize=False)
        q = np.hypot(1, chord / _ROBUST_RADIANS)
        factor = (weights / _ROBUST_RADIANS) ** 2 / q
        cost = np.sum(weights**2 * (q - 1)) + .005 * np.sum(theta * theta) / _ROBUST_RADIANS**2
        gradient = np.array([
            np.bincount(source, weights=factor * scalar_a[:, k], minlength=len(poses))
            +np.bincount(target, weights=factor * scalar_b[:, k], minlength=len(poses))
            for k in range(3)
        ]).T[free].reshape(-1) + .01 * theta / _ROBUST_RADIANS**2
        chosen = chord[indices]
        angle_scale = chosen * np.sqrt(np.maximum(1 - chosen * chosen / 4, 1e-12))
        inverse = np.divide(180 / np.pi, angle_scale, out=np.zeros_like(chosen), where=chosen > 0)
        fractions = np.c_[1 - fraction, fraction] * inverse
        tail_jac = np.zeros((len(edges), variables))
        for n, (a, b) in enumerate(edge_ids):
            for label, derivatives in ((a, scalar_a), (b, scalar_b)):
                slot = slots[label]
                if slot >= 0:
                    tail_jac[n, slot * 3:slot * 3 + 3] = fractions[n] @ derivatives[indices[n]]
        pose_steps = theta.reshape(-1, 3)
        pose_norm = np.linalg.norm(pose_steps, axis=1)
        pose_jac = np.zeros((len(free), variables))
        pose_unit = np.divide(pose_steps, pose_norm[:, None], out=np.zeros_like(pose_steps),
                              where=pose_norm[:, None] > 0)
        diagonal = np.arange(len(free))
        pose_jac.reshape(len(free), len(free), 3)[diagonal, diagonal] = np.rad2deg(pose_unit)
        margins = np.r_[limit - tails, 2 - np.rad2deg(pose_norm)]
        cached = cost, gradient, margins, np.vstack((-tail_jac, -pose_jac)), tails
        return cached

    start = perf_counter()
    # Keep SLSQP's numerical stopping error inside the original caps.
    # Publication still rechecks the exact training constraints below.
    feasibility = {
        'type': 'ineq',
        'fun': lambda x: evaluate(x)[2] - _SOLVER_INTERIOR_MARGIN_DEG,
        'jac': lambda x: evaluate(x)[3],
    }
    try:
        result = minimize(lambda x: evaluate(x)[:2], zero, jac=True, method='SLSQP',
                          constraints=feasibility, options={'maxiter': 500, 'ftol': 1e-9})
    except (FloatingPointError, ValueError):
        return None, dict(report, status='retained_previous', reason=tr('训练约束优化数值失败'),
                          fit_seconds=perf_counter() - start)
    elapsed = perf_counter() - start
    current = pose(result.x)
    _, _, margin, _, final_training=evaluate(result.x)

    shift = float(np.rad2deg(np.linalg.norm(result.x.reshape(-1, 3), axis=1)).max())
    valid = np.isfinite(result.x).all() and np.isfinite(margin).all() and np.isfinite(result.fun)
    feasible = bool(valid and np.min(margin) >= 0 and shift <= 2)
    report.update(
        status='candidate' if result.success and feasible else 'retained_previous',
        reason=None if result.success and feasible else (
            tr('训练约束优化未收敛') if not result.success else tr('训练约束候选不可行')),
        fit_seconds=float(elapsed), optimizer_status=int(result.status),
        iterations=int(result.nit), objective_evaluations=int(result.nfev),
        converged=bool(result.success), feasible=feasible,
        max_adjustment_deg=shift if valid else None,
        max_constraint_violation_deg=max(0., -float(np.min(margin))) if valid else None,
        min_constraint_margin_deg=float(np.min(margin)) if valid else None,
        before_training_over_limit=int((baseline_training > p95_limit).sum()),
        candidate_training_over_limit=int((final_training > p95_limit).sum()) if valid else None,
    )
    for row, before, after, cap in zip(counts, baseline_training, final_training, limit):
        row.update(before_p95_deg=float(before), candidate_p95_deg=float(after) if valid else None,
                   training_cap_deg=float(cap))
    # Even an unpublishable, finite candidate can be checked for diagnostics.
    return (dict(zip(by_id, current)) if valid else None), report

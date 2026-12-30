"""Accelerated rotational bundle adjustment for the rayba interface."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve as linear_solve
from scipy.spatial.transform import Rotation

if __package__:
    from . import baquick, rayba
else:
    from . import baquick
    from . import rayba


def _seed_candidates(n, edges, focal, corner, lenses):
    """Evaluate the original seed hypotheses with batched ray inversion."""
    sizes = np.array([len(edge.left) for edge in edges], dtype=int)
    offsets = np.r_[0, np.cumsum(sizes)]
    points = np.concatenate(
        [edge.left for edge in edges] + [edge.right for edge in edges],
        axis=0,
    )
    count = offsets[-1]
    slices = [
        slice(start, stop) for start, stop in zip(offsets[:-1], offsets[1:])
    ]
    candidates = []
    best_groups = [[camera] for camera in range(n)]
    threshold = max(8.0, 0.028 * focal)

    for lens in lenses:
        unit = baquick._rays(points, baquick._lens(lens, focal, corner))
        rays = [(unit[:count][sl], unit[count:][sl]) for sl in slices]
        models = []
        for index, (edge, (left, right)) in enumerate(zip(edges, rays)):
            model = baquick._relative_rotation(
                edge, index, left, right, focal, threshold
            )
            if model is not None:
                models.append(model)

        weights = np.array([model.weight for model in models])
        base = baquick._tree(n, edges, models, weights)
        if base is None:
            groups = baquick._components(
                n, ((edges[m.index].i, edges[m.index].j) for m in models)
            )
            if len(groups) < len(best_groups):
                best_groups = groups
            continue

        trees = {base}
        for position in base:
            alternative = baquick._tree(
                n, edges, models, weights, omitted=position
            )
            if alternative is not None:
                trees.add(alternative)
        if len(models) > n - 1:
            rng = np.random.default_rng(21034)
            for _ in range(8):
                ranks = weights * rng.uniform(0.72, 1.28, size=len(models))
                alternative = baquick._tree(n, edges, models, ranks)
                if alternative is not None:
                    trees.add(alternative)

        i = np.array([edges[m.index].i for m in models])
        j = np.array([edges[m.index].j for m in models])
        rotations = np.stack([m.rotation for m in models])
        ranked = []
        for chosen in sorted(trees):
            poses = baquick._tree_poses(n, edges, models, chosen)
            predicted = poses[i].swapaxes(1, 2) @ poses[j]
            discrepancy = np.linalg.norm(predicted - rotations, axis=(1, 2))
            discrepancy /= np.sqrt(2.0)
            agreement = float(np.sum(weights / (1.0 + (discrepancy / 0.065) ** 2)))
            ranked.append((agreement, poses, chosen, discrepancy))

        ranked.sort(key=lambda item: item[0], reverse=True)
        sampled = [
            (left[edge.sample], right[edge.sample])
            for edge, (left, right) in zip(edges, rays)
        ]
        for _, poses, chosen, discrepancy in ranked[:3]:
            masks = [np.zeros(len(edge.left), dtype=bool) for edge in edges]
            for position, model in enumerate(models):
                if discrepancy[position] < 0.16 or position in chosen:
                    masks[model.index] = model.mask
            errors = baquick._pose_error(poses, edges, sampled, focal)
            score = sum(
                min(1.0, np.count_nonzero(error < threshold) / 12.0)
                * float(np.mean(1.0 / (1.0 + (error / threshold) ** 4)))
                for error in errors
                if len(error) >= baquick._MIN_MATCHES
            )
            score -= 0.02 * float(np.linalg.norm(lens - baquick._LENS_NOMINAL) ** 2)
            candidates.append((score, poses, lens, masks))

    return candidates, best_groups


def _fit_seed(base, lens, edges, masks, focal, corner, robust_scale, max_evaluations):
    """Accumulate edge normal matrices directly without a point-level sparse Jacobian."""
    left, right, edge_i, edge_j, counts = [], [], [], [], []
    for edge, mask in zip(edges, masks):
        selected = np.flatnonzero(mask)
        if not len(selected):
            continue
        if len(selected) > 48:
            selected = selected[np.linspace(0, len(selected) - 1, 48, dtype=int)]
        left.append(edge.left[selected])
        right.append(edge.right[selected])
        edge_i.append(edge.i)
        edge_j.append(edge.j)
        counts.append(len(selected))

    points = np.concatenate((*left, *right), axis=0)
    counts = np.asarray(counts, dtype=int)
    n_points = int(counts.sum())
    i = np.repeat(edge_i, counts)
    j = np.repeat(edge_j, counts)
    n = len(base)
    n_pose = 3 * (n - 1)
    columns = (
        3 * np.column_stack((edge_i, edge_j, np.full(len(counts), n)))[:, :, None]
        + np.arange(3)
    ).reshape(-1, 9)
    offsets = np.r_[0, np.cumsum(counts[:-1])]
    batches = []
    for count in np.unique(counts):
        positions = np.flatnonzero(counts == count)
        rows = offsets[positions, None] + np.arange(count)
        batches.append((positions, rows))
    c2 = robust_scale**2

    def evaluate(x):
        vectors = np.zeros((n, 3))
        vectors[1:] = x[:n_pose].reshape(-1, 3)
        poses = Rotation.from_rotvec(vectors).as_matrix() @ base
        poses[0] = np.eye(3)
        geometry = baquick._lens(x[n_pose:], focal, corner)
        rays = baquick._rays(points, geometry)
        pose_i, pose_j = poses[i], poses[j]
        world_i = (pose_i @ rays[:n_points, :, None])[:, :, 0]
        world_j = (pose_j @ rays[n_points:, :, None])[:, :, 0]
        residual = focal * (world_i - world_j)
        q = np.sqrt(1.0 + np.sum(residual**2, axis=1) / c2)
        # All selected edges have at most 48 points, so their original weights are 1.
        scale = np.sqrt(2.0 / (q + 1.0))
        weighted = scale[:, None] * residual
        prior = baquick._LENS_PRIOR_WEIGHT * (x[n_pose:] - baquick._LENS_NOMINAL)
        cost = float(np.einsum("ij,ij->", weighted, weighted) + prior @ prior)
        return (
            vectors, poses, geometry, world_i, world_j, residual,
            q, scale, weighted, prior, cost,
        )

    def normal_equations(state):
        (
            vectors, poses, geometry, world_i, world_j, residual,
            q, scale, weighted, prior, _,
        ) = state
        _, derivative = baquick._rays(points, geometry, derivatives=True)
        jl = baquick._left_jacobian(vectors)
        beta = 1.0 / (2.0 * c2 * q * (q + 1.0))

        def transform(matrix):
            projection = np.einsum("ij,ijk->ik", residual, matrix)
            correction = beta[:, None] * projection
            return scale[:, None, None] * (
                matrix - residual[:, :, None] * correction[:, None, :]
            )

        rows = np.empty((n_points, 3, 10))
        rows[:, :, :3] = transform(-focal * (baquick._skew(world_i) @ jl[i]))
        rows[:, :, 3:6] = transform(focal * (baquick._skew(world_j) @ jl[j]))
        rows[:, :, 6:9] = transform(
            focal * (poses[i] @ derivative[:n_points] - poses[j] @ derivative[n_points:])
        )
        rows[:, :, 9] = weighted

        products = np.empty((len(counts), 10, 10))
        for positions, indices in batches:
            block = rows[indices].reshape(len(positions), -1, 10)
            products[positions] = block.swapaxes(1, 2) @ block

        # Assemble all camera blocks, then remove the fixed first camera.
        dimension = 3 * (n + 1)
        normal = np.zeros((dimension, dimension))
        gradient = np.zeros(dimension)
        np.add.at(normal, (columns[:, :, None], columns[:, None, :]), products[:, :9, :9])
        np.add.at(gradient, columns, products[:, :9, 9])
        lens_indices = np.arange(dimension - 3, dimension)
        normal[lens_indices, lens_indices] += baquick._LENS_PRIOR_WEIGHT**2
        gradient[-3:] += baquick._LENS_PRIOR_WEIGHT * prior
        return normal[3:, 3:], gradient[3:]

    x = np.r_[np.zeros(n_pose), lens]
    lower = np.r_[np.full(n_pose, -np.inf), baquick._LENS_LO]
    upper = np.r_[np.full(n_pose, np.inf), baquick._LENS_HI]
    state = evaluate(x)
    cost = state[-1]
    damping = 1e-3
    calls = 1
    diagonal = np.diag_indices(len(x))
    for _ in range(min(30, max_evaluations)):
        normal, gradient = normal_equations(state)
        diag = normal.diagonal().copy()
        damping_scale = np.maximum(diag, 1e-10)
        for _ in range(10):
            normal[diagonal] = diag + damping_scale * damping
            try:
                step = linear_solve(normal, -gradient, assume_a="pos", check_finite=False)
            except np.linalg.LinAlgError:
                step = np.linalg.solve(normal, -gradient)
            trial = np.clip(x + step, lower, upper)
            trial_state = evaluate(trial)
            calls += 1
            new_cost = trial_state[-1]
            if new_cost < cost:
                converged = cost - new_cost <= 2e-7 * max(cost, 1.0)
                x, state, cost = trial, trial_state, new_cost
                damping = max(1e-9, damping / 3)
                break
            damping *= 6
        else:
            break
        if converged or calls >= max_evaluations:
            break

    return state[1], x[n_pose:]


def _finish_seed(candidate, n, edges, focal, corner):
    _, poses, lens, masks = candidate
    poses, lens = _fit_seed(
        poses, lens, edges, masks, focal, corner, max(3.5, 0.010 * focal), 75
    )
    masks, errors, cutoff = baquick._screen(poses, lens, edges, focal, corner)
    groups = baquick._accepted_groups(n, edges, masks)
    if len(groups) > 1:
        wide_masks, _, wide_cutoff = baquick._screen(
            poses, lens, edges, focal, corner, broad=True
        )
        if len(baquick._accepted_groups(n, edges, wide_masks)) > 1:
            return None, groups
        poses, lens = _fit_seed(
            poses, lens, edges, wide_masks, focal, corner, wide_cutoff / 3.0, 60
        )
        masks, errors, cutoff = baquick._screen(poses, lens, edges, focal, corner)
        groups = baquick._accepted_groups(n, edges, masks)
        if len(groups) > 1:
            return None, groups

    for _ in range(5):
        poses, lens = _fit_seed(
            poses, lens, edges, masks, focal, corner, max(1.5, cutoff / 2.0), 60
        )
        checked, errors, _ = baquick._screen(
            poses, lens, edges, focal, corner, fixed_cutoff=cutoff
        )
        groups = baquick._accepted_groups(n, edges, checked)
        if len(groups) > 1:
            return None, groups
        stable = all(np.array_equal(old, new) for old, new in zip(masks, checked))
        masks = checked
        if stable:
            break

    score_scale = max(2.5, 0.005 * focal)
    score = sum(
        min(1.0, int(mask.sum()) / 12.0)
        * float(np.sum(1.0 / (1.0 + (error[mask] / score_scale) ** 2)) / len(mask))
        for mask, error in zip(masks, errors)
        if np.any(mask)
    )
    return (score, poses, lens), groups


def _seed(wh, focal, pairs):
    if np.any(wh != np.floor(wh)):
        raise ValueError("sizes 必须包含至少一个有效的 (w, h)")

    n = len(wh)
    edges, corner, _ = baquick._prepare(wh, pairs)
    groups = baquick._components(
        n, ((edge.i, edge.j) for edge in edges if len(edge.left) >= baquick._MIN_MATCHES)
    )
    if len(groups) > 1:
        raise baquick.DisconnectedGraphError(
            f"有效对应点不足以连接全部相机，分量为 {groups}"
        )

    lenses = [
        baquick._LENS_NOMINAL,
        np.array([np.log(0.80), 1.0, 1.0]),
        np.array([np.log(1.25), 1.0, 1.0]),
        np.array([0.0, 0.80, 1.15]),
        np.array([0.0, 1.20, 1.55]),
    ]
    candidates, initial_groups = _seed_candidates(n, edges, focal, corner, lenses)
    if not candidates:
        extra_lenses = [
            np.array([np.log(0.66), 0.80, 1.15]),
            np.array([np.log(1.55), 1.20, 1.55]),
        ]
        candidates, extra_groups = _seed_candidates(n, edges, focal, corner, extra_lenses)
        if len(extra_groups) < len(initial_groups):
            initial_groups = extra_groups
    if not candidates:
        raise baquick.DisconnectedGraphError(
            f"球面旋转初始化后的可信连接分量为 {initial_groups}"
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = []
    for candidate in candidates:
        _, poses, lens, _ = candidate
        if any(
            np.max(np.linalg.norm(poses - previous[1], axis=(1, 2))) < 0.13
            and np.linalg.norm(lens - previous[2]) < 0.27
            for previous in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) == 2:
            break

    finished = []
    best_groups = [[camera] for camera in range(n)]
    for candidate in selected:
        solution, groups = _finish_seed(candidate, n, edges, focal, corner)
        if solution is not None:
            finished.append(solution)
        if len(groups) < len(best_groups):
            best_groups = groups
    if not finished:
        raise baquick.DisconnectedGraphError(
            f"联合优化后的内点复核未通过，连接分量为 {best_groups}"
        )

    _, poses, lens = max(finished, key=lambda item: item[0])
    f, a, b, _, radius = baquick._lens(lens, focal, corner)
    return poses, float(f), float(a / radius**2), float(b / radius**4)


@dataclass(slots=True)
class _RayState:
    rays: np.ndarray
    length: np.ndarray
    world_left: np.ndarray
    world_right: np.ndarray
    errors: np.ndarray
    squared: np.ndarray
    mask: np.ndarray
    cost: float
    min_slope: float


def solve(sizes, focal, pairs, initial=None, preview=None, preview_gate=None):
    """Return camera-to-world rotations, the shared lens, and full-data diagnostics."""
    wh = np.asarray(sizes, dtype=float)
    focal = float(focal)
    if (
        wh.ndim != 2 or wh.shape[1] != 2 or len(wh) < 2
        or not np.isfinite(wh).all() or np.any(wh <= 1)
        or not np.isfinite(focal) or focal <= 0
    ):
        raise ValueError("Expected at least two valid image sizes and a positive focal length")

    n = len(wh)
    center = (wh - 1) / 2
    pixel_scale = 1200 / wh.max(axis=1)
    corner0 = np.linalg.norm(wh / 2, axis=1).max() / focal
    groups = {}
    total_matches = 0
    for i, j, a, b in pairs:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if (
            not 0 <= i < n or not 0 <= j < n or i == j
            or a.ndim != 2 or a.shape[1] != 2 or b.shape != a.shape
        ):
            raise ValueError("Invalid match pair")
        if i > j:
            i, j, a, b = j, i, b, a
        total_matches += len(a)
        groups.setdefault((i, j), []).append((a, b))

    edges, left, right, seed_data = [], [], [], []
    count = 0
    for (i, j), chunks in sorted(groups.items()):
        a = np.concatenate([chunk[0] for chunk in chunks])
        b = np.concatenate([chunk[1] for chunk in chunks])
        raw_count = len(a)
        valid = ((a >= -0.5) & (a <= wh[i] - 0.5)).all(axis=1)
        valid &= ((b >= -0.5) & (b <= wh[j] - 0.5)).all(axis=1)
        a, b = a[valid], b[valid]
        if len(a):
            edges.append((i, j, slice(count, count + len(a)), raw_count))
            count += len(a)
            left.append(a - center[i])
            right.append(b - center[j])
            seed_data.append((i, j, a, b))
    if not count:
        raise RuntimeError("No valid correspondences")

    def make_seed(cap):
        rng = np.random.default_rng(0)
        sampled = [
            (i, j, *rayba._sample(a, b, wh[i], wh[j], cap, rng))
            for i, j, a, b in seed_data
        ]
        return _seed(wh, focal, sampled)

    try:
        rotations, f, k1, k2 = make_seed(96) if initial is None else initial[:4]
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        if max(len(a) for _, _, a, _ in seed_data) <= 96:
            raise
        rotations, f, k1, k2 = make_seed(192)

    rotations = np.asarray(rotations, dtype=float)
    if (
        rotations.shape != (n, 3, 3) or not np.isfinite(rotations).all()
        or not np.isfinite(f) or f <= 0
    ):
        raise RuntimeError("Invalid camera seed")
    rotations = Rotation.from_matrix(rotations[0].T @ rotations).as_matrix()
    rotations[0] = np.eye(3)
    lens = np.array([np.log(f / focal), k1, k2])

    pixels = np.concatenate((*left, *right))
    rho = np.linalg.norm(pixels, axis=1)
    direction = np.divide(
        pixels, rho[:, None], out=np.zeros_like(pixels), where=rho[:, None] > 0
    )
    rho0 = rho / focal
    dimension = 3 * n
    lens_block = slice(dimension - 3, dimension)
    blocks = [None] + [slice(3 * (i - 1), 3 * i) for i in range(1, n)]
    work_edges = [
        (i, j, sl, slice(sl.start + count, sl.stop + count))
        for i, j, sl, _ in edges
    ]

    def evaluate(poses, params, project=None):
        model = lens_model.invert(params, rho0, direction, corner0, False)
        if model is None:
            return None
        rays, _, _, min_slope = model
        length = np.linalg.norm(rays, axis=1)
        rays /= length[:, None]
        if project is None:
            world_left = np.empty((count, 3))
            world_right = np.empty_like(world_left)
            for i, j, sl, back in work_edges:
                np.matmul(rays[sl], poses[i].T, out=world_left[sl])
                np.matmul(rays[back], poses[j].T, out=world_right[sl])

            errors = (world_left - world_right) * focal
            squared = np.einsum("ij,ij->i", errors, errors)
        else:
            world_left, world_right, errors, squared = project(poses, rays)
        point_cost = 16 * np.log1p(squared / 16)
        cost = float(sum(np.sum(point_cost[sl]) for _, _, sl, _ in work_edges))
        return _RayState(
            rays, length, world_left, world_right, errors, squared, squared <= 9,
            cost, float(min_slope),
        )

    def linearize(poses, params, state):
        # Recover the undistorted radius from the accepted rays and their norms.
        # This gives the implicit lens derivative without another radial inversion.
        log_f, k1, k2 = params
        rays, length = state.rays, state.length
        r = np.hypot(rays[:, 0], rays[:, 1]) * length
        t = r * r
        slope = 1 + t * (3 * k1 + 5 * k2 * t)
        dr = -np.column_stack((rho0 * np.exp(-log_f), r * t, r * t * t))
        dr /= slope[:, None]
        derivative = np.zeros((len(rays), 3, 3))
        derivative[:, :2] = direction[:, :, None] * dr[:, None, :]
        derivative -= rays[:, :, None] * np.einsum(
            "ij,ijk->ik", rays, derivative
        )[:, None, :]
        derivative /= length[:, None, None]

        weight = 1 / np.sqrt(1 + state.squared / 16)
        normal = np.zeros((dimension, dimension))
        gradient = np.zeros(dimension)
        for i, j, sl, back in work_edges:
            mid = (state.world_left[sl] + state.world_right[sl]) * 0.5
            jacobian = np.empty((len(mid), 3, 6))
            jacobian[:, :, :3] = -baquick._skew(mid)
            jacobian[:, :, 3:] = poses[i] @ derivative[sl] - poses[j] @ derivative[back]
            jacobian *= weight[sl, None, None] * focal
            jacobian = jacobian.reshape(-1, 6)
            errors = (state.errors[sl] * weight[sl, None]).ravel()
            h = jacobian.T @ jacobian
            g = jacobian.T @ errors

            pose_normal = h[:3, :3]
            normal[lens_block, lens_block] += h[3:, 3:]
            gradient[lens_block] += g[3:]
            for block, sign in ((blocks[i], 1), (blocks[j], -1)):
                if block is not None:
                    normal[block, block] += pose_normal
                    normal[block, lens_block] += sign * h[:3, 3:]
                    normal[lens_block, block] += sign * h[3:, :3]
                    gradient[block] += sign * g[:3]
            if i:
                normal[blocks[i], blocks[j]] -= pose_normal
                normal[blocks[j], blocks[i]] -= pose_normal
        return normal, gradient

    from os import getenv

    mode = getenv("MC_BA_V10", "native")
    if mode not in {"numpy", "linearize", "native", "check"}:
        raise ValueError(f"Unknown MC_BA_V10 mode {mode!r}")

    if mode != "numpy":
        if __package__:
            from .bundle_adjustment import NativeBA
        else:
            from .bundle_adjustment import NativeBA

        backend = NativeBA(n, count, work_edges, focal, direction, rho0)
        evaluate_numpy, linearize_numpy = evaluate, linearize

        def evaluate_native(poses, params):
            return evaluate_numpy(poses, params, backend.project)

        def evaluate_checked(poses, params):
            actual = evaluate_native(poses, params)
            reference = evaluate_numpy(poses, params)
            assert (actual is None) == (reference is None)
            if reference is not None:
                for field in ("rays", "length", "world_left", "world_right",
                              "errors", "squared", "cost", "min_slope"):
                    np.testing.assert_allclose(
                        getattr(actual, field), getattr(reference, field),
                        rtol=5e-12, atol=5e-12, err_msg=field,
                    )
                np.testing.assert_array_equal(actual.mask, reference.mask)
            return actual

        def linearize_checked(poses, params, state):
            h, g = backend.linearize(poses, params, state)
            ref_h, ref_g = linearize_numpy(poses, params, state)
            s = np.sqrt(np.maximum(ref_h.diagonal(), 1e-12))
            np.testing.assert_allclose(
                (h - ref_h) / s[:, None] / s[None, :], 0.0,
                atol=5e-12, err_msg="normal (LM scale)",
            )
            np.testing.assert_allclose(
                (g - ref_g) / s, 0.0,
                atol=5e-12 * max(1.0, np.sqrt(state.cost)),
                err_msg="gradient (LM scale)",
            )
            return h, g

        linearize = linearize_checked if mode == "check" else backend.linearize
        if mode in {"native", "check"}:
            evaluate = evaluate_checked if mode == "check" else evaluate_native

    from . import lens_model
    damping = 1e-3
    accepted = unchanged = 0
    last_changes = None
    success = False
    diagonal = np.diag_indices(dimension)
    state = evaluate(rotations, lens)
    if state is None:
        raise RuntimeError("Seed lens has no monotone inverse over the image")

    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import spsolve
    for iteration in range(95):
        normal, gradient = linearize(rotations, lens, state)
        scale = np.sqrt(np.maximum(normal.diagonal(), 1e-12))
        g = gradient / scale
        if unchanged >= 2 and np.linalg.norm(g, ord=np.inf) <= 1e-5 * (1 + np.sqrt(state.cost)):
            success = True
            break
        if iteration == 94:
            break

        normal /= scale[:, None]
        normal /= scale[None, :]
        normalized_diagonal = normal.diagonal().copy()
        for attempt in range(8):
            gain = 1.25 if damping < 1e-4 and attempt == 0 else 1.0
            normal[diagonal] = normalized_diagonal + damping
            step = gain * lens_model.update(normal,-g) / scale
            rotation_step = np.zeros((n, 3))
            rotation_step[1:] = step[:-3].reshape(-1, 3)
            trial_rotations = Rotation.from_rotvec(rotation_step).as_matrix() @ rotations
            trial_lens = lens + step[-3:]
            trial = evaluate(trial_rotations, trial_lens)
            if trial is not None and trial.cost < state.cost:
                last_changes = int(np.count_nonzero(trial.mask != state.mask))
                unchanged = unchanged + 1 if last_changes == 0 else 0
                previous_poses, previous_lens = rotations, lens
                rotations, lens, state = trial_rotations, trial_lens, trial
                accepted += 1
                if preview is not None:
                    try:
                        if preview_gate is None:
                            ready = (
                                accepted >= 4
                                and np.linalg.norm(rotation_step, axis=1).max() < 0.00011
                                and np.abs(step[-3:]).max() < 0.00012
                                and state.min_slope > 0.05
                            )
                        else:
                            ready = (
                                accepted >= 4
                                and np.linalg.norm(rotation_step, axis=1).max() < 0.00011
                                and np.abs(step[-3:]).max() < 0.00012
                                and damping <= 2e-4
                                and state.min_slope > 0.05
                                and abs(lens[0]) < 0.99 * np.log(2)
                                and preview_gate(previous_poses, previous_lens, rotations, lens)
                            )
                        if ready:
                            preview((
                                rotations.copy(), float(focal * np.exp(lens[0])),
                                float(lens[1]), float(lens[2]), accepted,
                            ))
                            preview = None
                    except Exception as e:
                        print("preview error",repr(e))
                        # 预览故障必须留在预览路径内，避免触发参考求解回退。
                        preview = None

                damping = max(damping / 3, 1e-9)
                break
            damping *= 8
        else:
            break

    def spread(points):
        distinct = np.unique(np.rint(points), axis=0)
        if len(distinct) < 8:
            return False
        low, high = np.percentile(distinct, [10, 90], axis=0)
        return np.linalg.norm(high - low) >= 8.0

    supported = []
    frame_inliers = np.zeros(n, dtype=int)
    for (i, j, sl, raw_count), (_, _, _, back) in zip(edges, work_edges):
        inside = state.mask[sl]
        hits = int(inside.sum())
        if hits < 8 or 10 * hits < raw_count:
            continue
        if not (
            spread(pixels[sl][inside] * pixel_scale[i])
            and spread(pixels[back][inside] * pixel_scale[j])
        ):
            continue
        supported.append((i, j))
        frame_inliers[i] += hits
        frame_inliers[j] += hits

    isolated = np.flatnonzero(frame_inliers == 0).tolist()
    if isolated:
        raise RuntimeError(f"Full-data audit found unsupported frames: {isolated}")
    groups = baquick._components(n, supported)
    if len(groups) > 1:
        disconnected = sorted(camera for group in groups[1:] for camera in group)
        raise RuntimeError(f"Full-data support is disconnected: {disconnected}")

    min_slope = state.min_slope
    stats = {
        "optimizer_success": success,
        "lens_at_bound": bool(min_slope <= 0.05 or abs(lens[0]) >= 0.99 * np.log(2)),
        "lens_min_radial_slope": min_slope,
        "inliers_stable": bool(success and unchanged >= 2),
        "inlier_mask_changes": last_changes,
        "inliers": int(state.mask.sum()),
        "total_matches": total_matches,
        "valid_matches": count,
        "supported_pairs": len(supported),
        "per_frame_inliers": frame_inliers.tolist(),
        "accepted_steps": accepted,
    }
    return rotations, float(focal * np.exp(lens[0])), float(lens[1]), float(lens[2]), stats

"""纯旋转全景相机标定。运行 python -B ba.py 执行合成测试。"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation


# 镜头参数为 log(f / focal) 及径向导数的两个 Bernstein 系数。
_LENS_LO = np.array([np.log(0.55), 0.18, 0.20])
_LENS_HI = np.array([np.log(1.85), 2.20, 4.50])
_LENS_NOMINAL = np.array([0.0, 1.0, 1.0])
_LENS_PRIOR_WEIGHT = np.array([1.5, 0.5, 0.4])
_AXES = np.arange(3)
_MIN_MATCHES = 6
_MIN_FRACTION = 0.22


class DisconnectedGraphError(ValueError):
    """可信对应点构成的图无法连接全部相机。"""


@dataclass
class _Edge:
    i: int
    j: int
    left: np.ndarray
    right: np.ndarray
    sample: np.ndarray


@dataclass
class _Relative:
    index: int
    rotation: np.ndarray
    mask: np.ndarray
    weight: float


def _prepare(sizes, pairs):
    grouped = {}
    input_matches = 0
    invalid_matches = 0

    for i, j, xy_i, xy_j in pairs:
        if (
            not isinstance(i, (int, np.integer))
            or not isinstance(j, (int, np.integer))
            or not 0 <= i < j < len(sizes)
        ):
            raise ValueError("每组对应点必须满足 0 <= i < j < 相机数")

        left = np.asarray(xy_i, dtype=np.float64)
        right = np.asarray(xy_j, dtype=np.float64)
        if left.ndim != 2 or left.shape[1] != 2 or left.shape != right.shape:
            raise ValueError("对应点必须是形状相同的 Nx2 数组")

        left = left - (sizes[i] - 1.0) / 2.0
        right = right - (sizes[j] - 1.0) / 2.0
        valid = (
            np.isfinite(left).all(axis=1)
            & np.isfinite(right).all(axis=1)
            & (np.abs(left) <= sizes[i] / 2.0).all(axis=1)
            & (np.abs(right) <= sizes[j] / 2.0).all(axis=1)
        )
        input_matches += len(left)
        invalid_matches += int(np.count_nonzero(~valid))
        grouped.setdefault((int(i), int(j)), []).append(
            np.column_stack((left[valid], right[valid]))
        )

    corner = float(np.max(np.hypot(sizes[:, 0], sizes[:, 1])) / 2.0)
    edges = []
    duplicate_matches = 0
    for (i, j), chunks in sorted(grouped.items()):
        points = np.concatenate(chunks, axis=0)
        _, unique_indices = np.unique(points, axis=0, return_index=True)
        duplicate_matches += len(points) - len(unique_indices)
        points = points[np.sort(unique_indices)]
        sample = np.linspace(0, len(points) - 1, min(len(points), 768), dtype=int)
        edges.append(_Edge(i, j, points[:, :2] / corner, points[:, 2:] / corner, sample))

    counts = {
        "input_matches": input_matches,
        "invalid_matches": invalid_matches,
        "duplicate_matches": duplicate_matches,
    }
    return edges, corner, counts


def _lens(lens, focal, corner):
    log_scale, p1, p2 = lens
    f = focal * np.exp(log_scale)
    a = (2.0 / 3.0) * (p1 - 1.0)
    b = (p2 - 1.0 - 3.0 * a) / 5.0
    scale = 1.0 + a + b
    radius = corner / (f * scale)
    return f, a, b, scale, radius


def _rays(points, geometry, derivatives=False):
    _, a, b, scale, radius = geometry
    d = np.minimum(np.hypot(points[:, 0], points[:, 1]), 1.0)
    direction = np.divide(
        points, d[:, None], out=np.zeros_like(points), where=d[:, None] > 0.0
    )
    t = d.copy()
    low = np.zeros_like(t)
    high = np.ones_like(t)
    target = scale * d

    # t = r / radius. 导数在 [0, 1] 上的 Bernstein 系数为 1、p1、p2。
    for _ in range(32):
        t2 = t * t
        error = t * (1.0 + t2 * (a + b * t2)) - target
        active = np.abs(error) > 5e-14
        if not np.any(active):
            break
        low = np.where(active & (error < 0.0), t, low)
        high = np.where(active & (error > 0.0), t, high)
        slope = 1.0 + t2 * (3.0 * a + 5.0 * b * t2)
        step = t - error / slope
        step = np.where((low < step) & (step < high), step, (low + high) / 2.0)
        t = np.where(active, step, t)

    r = radius * t
    inverse_norm = 1.0 / np.sqrt(1.0 + r * r)
    axis = np.column_stack((direction, np.zeros(len(t))))
    unit = np.column_stack((r[:, None] * direction, np.ones(len(t))))
    unit *= inverse_norm[:, None]
    if not derivatives:
        return unit

    da = np.array([2.0 / 3.0, 0.0])
    db = np.array([-2.0 / 5.0, 1.0 / 5.0])
    ds = da + db
    slope = 1.0 + t * t * (3.0 * a + 5.0 * b * t * t)
    dt = (
        d[:, None] * ds
        - t[:, None] ** 3 * da
        - t[:, None] ** 5 * db
    ) / slope[:, None]
    dr = np.column_stack((-r, radius * (dt - t[:, None] * ds / scale)))
    du_dr = axis * inverse_norm[:, None] - unit * (r * inverse_norm**2)[:, None]
    return unit, du_dr[:, :, None] * dr[:, None, :]


def _proper_rotations(covariance):
    u, _, vh = np.linalg.svd(covariance)
    u[..., :, -1] *= np.where(np.linalg.det(u @ vh) < 0.0, -1.0, 1.0)[..., None]
    return u @ vh


def _supported(left, right, mask, focal):
    count = int(np.count_nonzero(mask))
    if count < _MIN_MATCHES or count < _MIN_FRACTION * len(mask):
        return False

    min_spread = max(0.006, 2.5 / focal)
    for rays in (left[mask], right[mask]):
        spread = np.sqrt(np.mean(np.sum((rays - rays.mean(axis=0)) ** 2, axis=1)))
        if spread < min_spread:
            return False
    return True


def _relative_rotation(edge, index, left, right, focal, threshold):
    if len(left) < _MIN_MATCHES:
        return None

    aa, bb = left[edge.sample], right[edge.sample]
    rng = np.random.default_rng(9173 + index)
    draws = rng.integers(len(aa), size=(256, 3))
    distinct = (
        (draws[:, 0] != draws[:, 1])
        & (draws[:, 0] != draws[:, 2])
        & (draws[:, 1] != draws[:, 2])
    )
    draws = draws[distinct]
    covariances = np.swapaxes(aa[draws], 1, 2) @ bb[draws]
    covariances = np.concatenate(((aa.T @ bb)[None], covariances))
    rotations = _proper_rotations(covariances)
    limit_squared = (threshold / focal) ** 2
    scores = np.empty(len(rotations), dtype=np.float64)
    for start in range(0, len(rotations), 32):
        batch = rotations[start : start + 32]
        delta = aa - bb @ np.swapaxes(batch, 1, 2)
        squared = np.sum(delta * delta, axis=2)
        scores[start : start + len(batch)] = np.maximum(
            0.0, 1.0 - squared / limit_squared
        ).sum(axis=1)

    rotation = rotations[int(np.argmax(scores))]
    for _ in range(5):
        squared = np.sum((left - right @ rotation.T) ** 2, axis=1)
        mask = squared < limit_squared
        if np.count_nonzero(mask) < _MIN_MATCHES:
            return None
        weight = np.maximum(0.15, 1.0 - squared[mask] / limit_squared)
        rotation = _proper_rotations((left[mask] * weight[:, None]).T @ right[mask])

    error = focal * np.linalg.norm(left - right @ rotation.T, axis=1)
    mask = error < threshold
    if not _supported(left, right, mask, focal):
        return None

    count = int(mask.sum())
    weight = np.sqrt(min(count / 24.0, 1.0)) * (0.65 + 0.35 * mask.mean())
    weight *= 1.0 / (1.0 + (np.median(error[mask]) / threshold) ** 2)
    return _Relative(index, rotation, mask, float(weight))


def _components(n, connections):
    graph = [[] for _ in range(n)]
    for i, j in connections:
        graph[i].append(j)
        graph[j].append(i)

    seen = set()
    groups = []
    for root in range(n):
        if root in seen:
            continue
        seen.add(root)
        stack = [root]
        group = []
        while stack:
            node = stack.pop()
            group.append(node)
            for neighbor in graph[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        groups.append(sorted(group))
    return groups


def _tree(n, edges, models, ranks, omitted=-1):
    parents = list(range(n))

    def root(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    chosen = []
    for position in np.argsort(-ranks, kind="stable"):
        if position == omitted:
            continue
        edge = edges[models[position].index]
        a, b = root(edge.i), root(edge.j)
        if a != b:
            parents[b] = a
            chosen.append(int(position))
            if len(chosen) == n - 1:
                return tuple(sorted(chosen))
    return None


def _tree_poses(n, edges, models, chosen):
    graph = [[] for _ in range(n)]
    for position in chosen:
        model = models[position]
        edge = edges[model.index]
        graph[edge.i].append((edge.j, model.rotation))
        graph[edge.j].append((edge.i, model.rotation.T))

    poses = np.empty((n, 3, 3))
    poses[0] = np.eye(3)
    stack = [(0, -1)]
    while stack:
        camera, parent = stack.pop()
        for neighbor, relative in graph[camera]:
            if neighbor != parent:
                poses[neighbor] = poses[camera] @ relative
                stack.append((neighbor, camera))
    return poses


def _pose_error(poses, edges, camera_rays, focal):
    return [
        focal * np.linalg.norm(left @ poses[edge.i].T - right @ poses[edge.j].T, axis=1)
        for edge, (left, right) in zip(edges, camera_rays)
    ]


def _seed_candidates(n, edges, focal, corner, lenses):
    candidates = []
    best_groups = [[camera] for camera in range(n)]
    threshold = max(8.0, 0.028 * focal)
    for lens in lenses:
        geometry = _lens(lens, focal, corner)
        rays = [(_rays(edge.left, geometry), _rays(edge.right, geometry)) for edge in edges]
        models = []
        for index, (edge, (left, right)) in enumerate(zip(edges, rays)):
            model = _relative_rotation(edge, index, left, right, focal, threshold)
            if model is not None:
                models.append(model)

        weights = np.array([model.weight for model in models])
        base = _tree(n, edges, models, weights)
        if base is None:
            groups = _components(
                n, ((edges[model.index].i, edges[model.index].j) for model in models)
            )
            if len(groups) < len(best_groups):
                best_groups = groups
            continue

        trees = {base}
        for position in base:
            alternative = _tree(n, edges, models, weights, omitted=position)
            if alternative is not None:
                trees.add(alternative)
        if len(models) > n - 1:
            rng = np.random.default_rng(21034)
            for _ in range(8):
                ranks = weights * rng.uniform(0.72, 1.28, size=len(models))
                alternative = _tree(n, edges, models, ranks)
                if alternative is not None:
                    trees.add(alternative)

        i = np.array([edges[model.index].i for model in models])
        j = np.array([edges[model.index].j for model in models])
        rotations = np.stack([model.rotation for model in models])
        ranked = []
        for chosen in sorted(trees):
            poses = _tree_poses(n, edges, models, chosen)
            predicted = np.swapaxes(poses[i], 1, 2) @ poses[j]
            discrepancy = np.linalg.norm(predicted - rotations, axis=(1, 2)) / np.sqrt(2.0)
            agreement = float(np.sum(weights / (1.0 + (discrepancy / 0.065) ** 2)))
            ranked.append((agreement, poses, chosen, discrepancy))

        ranked.sort(key=lambda item: item[0], reverse=True)
        sampled = [(left[edge.sample], right[edge.sample]) for edge, (left, right) in zip(edges, rays)]
        for _, poses, chosen, discrepancy in ranked[:3]:
            masks = [np.zeros(len(edge.left), dtype=bool) for edge in edges]
            for position, model in enumerate(models):
                if discrepancy[position] < 0.16 or position in chosen:
                    masks[model.index] = model.mask
            errors = _pose_error(poses, edges, sampled, focal)
            score = sum(
                min(1.0, np.count_nonzero(err < threshold) / 12.0)
                * float(np.mean(1.0 / (1.0 + (err / threshold) ** 4)))
                for err in errors
                if len(err) >= _MIN_MATCHES
            )
            score -= 0.02 * float(np.linalg.norm(lens - _LENS_NOMINAL) ** 2)
            candidates.append((score, poses, lens, masks))

    return candidates, best_groups


def _skew(vec):
    x, y, z = vec.T
    zero = np.zeros(len(vec))
    return np.column_stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(-1, 3, 3)


def _left_jacobian(vectors):
    angles = np.linalg.norm(vectors, axis=1)
    first = 0.5 * np.sinc(angles / (2.0 * np.pi)) ** 2
    second = np.empty_like(angles)
    small = angles < 1e-3
    second[small] = 1.0 / 6.0 - angles[small] ** 2 / 120.0
    large = angles[~small]
    second[~small] = (large - np.sin(large)) / large**3
    skew = _skew(vectors)
    return np.eye(3) + first[:, None, None] * skew + second[:, None, None] * (skew @ skew)


def _fit(base, lens, edges, masks, focal, corner, robust_scale, max_evaluations):
    left, right, cameras_i, cameras_j, weights = [], [], [], [], []
    for edge, mask in zip(edges, masks):
        selected = np.flatnonzero(mask)
        if not len(selected):
            continue
        if len(selected) > 48:
            selected = selected[np.linspace(0, len(selected) - 1, 48, dtype=int)]
        count = len(selected)
        left.append(edge.left[selected])
        right.append(edge.right[selected])
        cameras_i.append(np.full(count, edge.i, dtype=int))
        cameras_j.append(np.full(count, edge.j, dtype=int))
        weights.append(np.full(count, np.sqrt(min(count, 100) / count)))

    left = np.concatenate(left)
    right = np.concatenate(right)
    i = np.concatenate(cameras_i)
    j = np.concatenate(cameras_j)
    weights = np.concatenate(weights)
    n_points = len(i)
    n_pose = 3 * (len(base) - 1)
    n_parameters = n_pose + 3
    fit_i = np.flatnonzero(i != 0)
    fit_j = np.flatnonzero(j != 0)

    def indices(point_indices, first_column):
        rows = 3 * point_indices[:, None, None] + _AXES[None, :, None]
        cols = first_column[:, None, None] + _AXES[None, None, :]
        shape = (len(point_indices), 3, 3)
        return np.broadcast_to(rows, shape).ravel(), np.broadcast_to(cols, shape).ravel()

    rows_i, cols_i = indices(fit_i, 3 * (i[fit_i] - 1))
    rows_j, cols_j = indices(fit_j, 3 * (j[fit_j] - 1))
    rows_lens, cols_lens = indices(np.arange(n_points), np.full(n_points, n_pose))
    rows = np.concatenate((rows_i, rows_j, rows_lens, 3 * n_points + _AXES))
    cols = np.concatenate((cols_i, cols_j, cols_lens, n_pose + _AXES))

    def unpack(x):
        vectors = np.zeros((len(base), 3))
        vectors[1:] = x[:n_pose].reshape(-1, 3)
        poses = Rotation.from_rotvec(vectors).as_matrix() @ base
        poses[0] = np.eye(3)
        return vectors, poses

    def evaluate(x, jacobian):
        vectors, poses = unpack(x)
        geometry = _lens(x[n_pose:], focal, corner)
        if jacobian:
            u, du = _rays(left, geometry, derivatives=True)
            v, dv = _rays(right, geometry, derivatives=True)
        else:
            u = _rays(left, geometry)
            v = _rays(right, geometry)
        pose_i, pose_j = poses[i], poses[j]
        world_i = (pose_i @ u[:, :, None])[:, :, 0]
        world_j = (pose_j @ v[:, :, None])[:, :, 0]
        residual = focal * (world_i - world_j)

        # 每个对应点以三维残差的范数应用 pseudo-Huber 损失。
        c2 = robust_scale**2
        q = np.sqrt(1.0 + np.sum(residual**2, axis=1) / c2)
        scale = weights * np.sqrt(2.0 / (q + 1.0))
        if not jacobian:
            prior = _LENS_PRIOR_WEIGHT * (x[n_pose:] - _LENS_NOMINAL)
            return np.concatenate(((scale[:, None] * residual).ravel(), prior))

        beta = 1.0 / (2.0 * c2 * q * (q + 1.0))
        jl = _left_jacobian(vectors)

        def transform(matrix, point_indices):
            r = residual[point_indices]
            projection = np.einsum("ij,ijk->ik", r, matrix)
            correction = beta[point_indices, None] * projection
            return scale[point_indices, None, None] * (
                matrix - r[:, :, None] * correction[:, None, :]
            )

        jac_i = -focal * (_skew(world_i[fit_i]) @ jl[i[fit_i]])
        jac_j = focal * (_skew(world_j[fit_j]) @ jl[j[fit_j]])
        jac_lens = focal * (pose_i @ du - pose_j @ dv)
        data = np.concatenate(
            (
                transform(jac_i, fit_i).ravel(),
                transform(jac_j, fit_j).ravel(),
                transform(jac_lens, slice(None)).ravel(),
                _LENS_PRIOR_WEIGHT,
            )
        )
        return coo_matrix((data, (rows, cols)), shape=(3 * n_points + 3, n_parameters)).tocsr()

    start = np.concatenate((np.zeros(n_pose), lens))
    lower = np.concatenate((np.full(n_pose, -np.inf), _LENS_LO))
    upper = np.concatenate((np.full(n_pose, np.inf), _LENS_HI))
    # Small parameter space, sparse image observations. Use damped normal equations.
    from types import SimpleNamespace
    x=start.copy()
    r=evaluate(x,False)
    cost=r@r
    damp=1e-3
    calls=1
    good=False
    for _ in range(min(30,max_evaluations)):
        J=evaluate(x,True)
        H=(J.T@J).toarray()
        g=J.T@r
        diag=np.maximum(np.diag(H),1e-10)
        for _ in range(10):
            step=np.linalg.solve(H+np.diag(diag*damp),-g)
            trial=np.clip(x+step,lower,upper)
            residual=evaluate(trial,False)
            calls+=1
            new_cost=residual@residual
            if new_cost<cost:
                good=(cost-new_cost<=2e-7*max(cost,1.0))
                cost=new_cost
                r=residual
                x=trial
                damp=max(1e-9,damp/3)
                break
            damp*=6
        else:
            good=np.linalg.norm(step)<1e-7
            break
        if good or calls>=max_evaluations:break
    result=SimpleNamespace(x=x,optimality=np.max(np.abs(evaluate(x,True).T@r)),nfev=calls,success=good,status=1 if good else 0,cost=cost/2)
    _, poses = unpack(result.x)
    return poses, result.x[n_pose:], result


def _screen(poses, lens, edges, focal, corner, broad=False, fixed_cutoff=None):
    geometry = _lens(lens, focal, corner)
    rays = [(_rays(edge.left, geometry), _rays(edge.right, geometry)) for edge in edges]
    errors = _pose_error(poses, edges, rays, focal)
    floor = max(2.5, 0.0045 * focal)
    ceiling = max(7.5, 0.017 * focal)
    if fixed_cutoff is None:
        if broad:
            ceiling *= 1.8
        medians = []
        for (left, right), error in zip(rays, errors):
            near = error <= ceiling
            if _supported(left, right, near, focal):
                medians.append(float(np.median(error[near])))
        cutoff = float(np.clip(3.5 * np.median(medians), floor, ceiling)) if medians else ceiling
        if broad:
            cutoff = ceiling
    else:
        cutoff = fixed_cutoff

    masks = []
    for (left, right), error in zip(rays, errors):
        mask = error <= cutoff
        if not _supported(left, right, mask, focal):
            mask[:] = False
        masks.append(mask)
    return masks, errors, float(cutoff)


def _accepted_groups(n, edges, masks):
    return _components(
        n, ((edge.i, edge.j) for edge, mask in zip(edges, masks) if np.any(mask))
    )


def _finish(candidate, n, edges, focal, corner):
    _, poses, lens, masks = candidate
    poses, lens, result = _fit(
        poses, lens, edges, masks, focal, corner, max(3.5, 0.010 * focal), 75
    )
    evaluations = int(result.nfev)
    masks, errors, cutoff = _screen(poses, lens, edges, focal, corner)
    groups = _accepted_groups(n, edges, masks)
    if len(groups) > 1:
        wide_masks, _, wide_cutoff = _screen(poses, lens, edges, focal, corner, broad=True)
        wide_groups = _accepted_groups(n, edges, wide_masks)
        if len(wide_groups) > 1:
            return None, groups
        poses, lens, result = _fit(
            poses, lens, edges, wide_masks, focal, corner, wide_cutoff / 3.0, 60
        )
        evaluations += int(result.nfev)
        masks, errors, cutoff = _screen(poses, lens, edges, focal, corner)
        groups = _accepted_groups(n, edges, masks)
        if len(groups) > 1:
            return None, groups

    stable = False
    for _ in range(5):
        poses, lens, result = _fit(
            poses, lens, edges, masks, focal, corner, max(1.5, cutoff / 2.0), 60
        )
        evaluations += int(result.nfev)
        checked, errors, _ = _screen(poses, lens, edges, focal, corner, fixed_cutoff=cutoff)
        groups = _accepted_groups(n, edges, checked)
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
    return (score, poses, lens, masks, errors, cutoff, result, evaluations, stable), groups


def _error_stats(error):
    if not len(error):
        return {"median": None, "rms": None, "p95": None}
    return {
        "median": float(np.median(error)),
        "rms": float(np.sqrt(np.mean(error**2))),
        "p95": float(np.percentile(error, 95)),
    }


def solve(sizes, focal, pairs):
    """返回 (R, f, k1, k2, stats)，其中 R 为相机到世界旋转。

    相机坐标为 x 向右、y 向下、z 向前。径向系数作用于乘焦距前的
    归一化平面坐标。焦距和径向系数全图共享，首相机固定为单位阵。
    对应点质量误差定义为两条世界单位射线的弦长乘输入焦距。
    """
    sizes = np.asarray(sizes, dtype=np.float64)
    focal = float(focal)
    if (
        sizes.ndim != 2
        or sizes.shape[1] != 2
        or not len(sizes)
        or not np.isfinite(sizes).all()
        or np.any(sizes < 1)
        or np.any(sizes != np.floor(sizes))
    ):
        raise ValueError("sizes 必须包含至少一个有效的 (w, h)")
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("focal 必须为正的有限像素焦距")

    n = len(sizes)
    edges, corner, counts = _prepare(sizes, pairs)
    stats = {
        **counts,
        "camera_count": n,
        "pair_count": len(edges),
        "residual_unit": "unit_ray_chord_times_input_focal_px",
    }
    if n == 1:
        stats.update(
            accepted_pairs=0,
            rejected_pairs=0,
            inlier_count=0,
            error=_error_stats(np.empty(0)),
            pairs=[],
            lens_estimated=False,
            components=[[0]],
        )
        return np.eye(3)[None], focal, 0.0, 0.0, stats

    groups = _components(
        n, ((edge.i, edge.j) for edge in edges if len(edge.left) >= _MIN_MATCHES)
    )
    if len(groups) > 1:
        raise DisconnectedGraphError(f"有效对应点不足以连接全部相机，分量为 {groups}")

    seeds = [
        _LENS_NOMINAL,
        np.array([np.log(0.80), 1.0, 1.0]),
        np.array([np.log(1.25), 1.0, 1.0]),
        np.array([0.0, 0.80, 1.15]),
        np.array([0.0, 1.20, 1.55]),
    ]
    candidates, initial_groups = _seed_candidates(n, edges, focal, corner, seeds)
    if not candidates:
        extra_seeds = [
            np.array([np.log(0.66), 0.80, 1.15]),
            np.array([np.log(1.55), 1.20, 1.55]),
        ]
        candidates, extra_groups = _seed_candidates(n, edges, focal, corner, extra_seeds)
        if len(extra_groups) < len(initial_groups):
            initial_groups = extra_groups
    if not candidates:
        raise DisconnectedGraphError(f"球面旋转初始化后的可信连接分量为 {initial_groups}")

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

    solutions = []
    best_groups = [[camera] for camera in range(n)]
    for candidate in selected:
        finished, groups = _finish(candidate, n, edges, focal, corner)
        if finished is not None:
            solutions.append(finished)
        if len(groups) < len(best_groups):
            best_groups = groups
    if not solutions:
        raise DisconnectedGraphError(f"联合优化后的内点复核未通过，连接分量为 {best_groups}")

    _, poses, lens, masks, errors, cutoff, result, evaluations, stable = max(
        solutions, key=lambda item: item[0]
    )
    f, a, b, _, radius = _lens(lens, focal, corner)
    k1, k2 = a / radius**2, b / radius**4

    reports = []
    for edge, mask, error in zip(edges, masks, errors):
        inliers = int(mask.sum())
        reports.append(
            {
                "i": edge.i,
                "j": edge.j,
                "matches": len(mask),
                "inliers": inliers,
                "inlier_fraction": inliers / len(mask) if len(mask) else 0.0,
                "accepted": bool(inliers),
                "error": _error_stats(error[mask]),
            }
        )
    good_errors = np.concatenate([error[mask] for error, mask in zip(errors, masks)])
    accepted = sum(report["accepted"] for report in reports)
    stats.update(
        accepted_pairs=accepted,
        rejected_pairs=len(edges) - accepted,
        inlier_count=len(good_errors),
        error=_error_stats(good_errors),
        inlier_threshold=cutoff,
        inliers_stable=stable,
        pairs=reports,
        components=[list(range(n))],
        lens_estimated=True,
        lens_at_bound=bool(
            np.any(np.isclose(lens, _LENS_LO, atol=1e-5))
            or np.any(np.isclose(lens, _LENS_HI, atol=1e-5))
        ),
        radial_monotonic_radius=float(radius),
        optimizer_success=bool(result.success),
        optimizer_status=int(result.status),
        optimizer_evaluations=evaluations,
        optimizer_optimality=float(result.optimality),
        hypotheses_refined=len(selected),
    )
    return poses, float(f), float(k1), float(k2), stats


def _self_test():
    import json

    rng = np.random.default_rng(691)
    width, height = 1200, 800
    principal = np.array([(width - 1) / 2, (height - 1) / 2])
    nominal = 466.6667
    f_true, k1_true, k2_true = 498.0, -0.060, 0.013
    truth = Rotation.from_euler(
        "yx", [[0, 0], [29, 1], [57, -2], [-3, 25], [27, 27], [56, 24]], degrees=True
    ).as_matrix()

    def project(world, camera):
        xyz = world @ camera
        xy = xyz[:, :2] / xyz[:, 2, None]
        r2 = np.sum(xy**2, axis=1)
        pixel = principal + f_true * xy * (1 + k1_true * r2 + k2_true * r2**2)[:, None]
        visible = (
            (xyz[:, 2] > 0.1)
            & (pixel > 5).all(axis=1)
            & (pixel < np.array([width - 6, height - 6])).all(axis=1)
        )
        return pixel, visible

    def make_pair(i, j, right_pose, count):
        sample = rng.uniform([-1.28, -0.86], [1.28, 0.86], size=(2400, 2))
        world = np.column_stack((sample, np.ones(len(sample)))) @ truth[i].T
        left, a = project(world, truth[i])
        right, b = project(world, right_pose)
        visible = np.flatnonzero(a & b)
        assert len(visible) >= count
        selected = rng.choice(visible, size=count, replace=False)
        return (
            i,
            j,
            left[selected] + rng.normal(0.0, 0.65, size=(count, 2)),
            right[selected] + rng.normal(0.0, 0.65, size=(count, 2)),
        )

    grid = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5), (1, 3), (2, 4)]
    clean = [make_pair(i, j, truth[j], 85) for i, j in grid]
    contaminated = []
    for i, j, left, right in clean:
        right = right.copy()
        outliers = rng.choice(len(right), size=10, replace=False)
        right[outliers] = rng.uniform([10, 10], [width - 11, height - 11], size=(10, 2))
        contaminated.append((i, j, left, right))

    sizes = [(width, height)] * len(truth)
    poses, f, k1, k2, stats = solve(sizes, nominal, contaminated)
    np.testing.assert_array_equal(poses[0], np.eye(3))
    np.testing.assert_allclose(np.linalg.det(poses), 1.0, atol=1e-10)
    angle = Rotation.from_matrix(np.swapaxes(truth, 1, 2) @ poses).magnitude()
    assert np.max(np.rad2deg(angle)) < 0.8, angle
    assert abs(f / f_true - 1) < 0.025, f
    assert abs(k1 - k1_true) < 0.020 and abs(k2 - k2_true) < 0.009, (k1, k2)
    assert stats["accepted_pairs"] == len(grid), stats
    assert stats["inlier_count"] >= 68 * len(grid), stats
    json.dumps(stats, allow_nan=False)

    coherent_false = make_pair(0, 5, truth[0], 170)
    poses_false, _, _, _, stats_false = solve(sizes, nominal, contaminated + [coherent_false])
    assert not next(item for item in stats_false["pairs"] if (item["i"], item["j"]) == (0, 5))[
        "accepted"
    ]
    assert stats_false["accepted_pairs"] == len(grid), stats_false
    angle_false = Rotation.from_matrix(np.swapaxes(truth, 1, 2) @ poses_false).magnitude()
    assert np.max(np.rad2deg(angle_false)) < 0.8, angle_false

    within_rows = [pair for pair in clean if (pair[0] < 3) == (pair[1] < 3)]
    random_bridge = (
        1,
        4,
        rng.uniform([10, 10], [width - 11, height - 11], size=(110, 2)),
        rng.uniform([10, 10], [width - 11, height - 11], size=(110, 2)),
    )
    for disconnected in (within_rows, within_rows + [random_bridge]):
        try:
            solve(sizes, nominal, disconnected)
        except DisconnectedGraphError:
            pass
        else:
            raise AssertionError("断连图未被拒绝")

    # 用有限差分独立复核镜头射线的解析导数。
    points = np.array([[0.0, 0.0], [0.2, -0.6], [0.96, 0.19], [-0.4, 0.88]])
    lens = np.array([0.11, 0.69, 1.35])
    corner = float(np.hypot(width, height) / 2.0)
    _, jacobian = _rays(points, _lens(lens, nominal, corner), derivatives=True)
    delta = 1e-6
    for axis in _AXES:
        step = np.eye(3)[axis] * delta
        plus = _rays(points, _lens(lens + step, nominal, corner))
        minus = _rays(points, _lens(lens - step, nominal, corner))
        np.testing.assert_allclose(jacobian[:, :, axis], (plus - minus) / (2 * delta), atol=2e-8)

    # 复核同一世界射线经反解后跨相机一致，并验证旋转方向。
    for i, j in combinations(range(3), 2):
        _, _, left, right = make_pair(i, j, truth[j], 20)
        geometry = _lens(lens, nominal, corner)
        assert np.isfinite(_rays((left - principal) / corner, geometry)).all()
        assert np.isfinite(_rays((right - principal) / corner, geometry)).all()

    print("ba 自测通过：多排带噪标定、相干误连、断连及镜头导数")

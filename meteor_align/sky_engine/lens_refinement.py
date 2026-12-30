from .camera_solver import lib
"""供临时构图使用的纯旋转相机初解，最终状态用全部有效对应点回查。"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve as linear_solve
from scipy.spatial.transform import Rotation

if __package__:
    from . import baquick, rayba
else:
    from . import baquick
    from . import rayba


_SAMPLE_CAP = 80
_PAIR_DRAWS = 192
import ctypes as ct
from pathlib import Path
native=ct.CDLL(str(Path(__file__).with_name('mc_lens_refine.dll')))
I,D,P=ct.c_int,ct.c_double,ct.c_void_p
native.radial6.argtypes=[I,P,P,D,D,D,D,P,P]
native.radial6.restype=None
native.scatter6.argtypes=[I,I,P,P,P,P]
native.scatter6.restype=I

def _coords(points):
    d=np.minimum(np.hypot(points[:,0],points[:,1]),1.0)
    direction=np.divide(points,d[:,None],out=np.zeros_like(points),where=d[:,None]>0.)
    return np.ascontiguousarray(d,float),np.ascontiguousarray(direction,float)

def _rays(coords,geometry,derivatives=False):
    d,direction=coords
    t=np.empty_like(d)
    unit=np.empty((len(d),3))
    _,a,b,scale,radius=geometry
    native.radial6(len(d),d.ctypes.data,direction.ctypes.data,a,b,scale,radius,t.ctypes.data,unit.ctypes.data)
    if not derivatives:return unit
    r=radius*t
    inverse_norm=1./np.sqrt(1.+r*r)
    axis=np.column_stack((direction,np.zeros(len(d))))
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



def _all_rays(samples,geometry):
    points=np.concatenate([x for p in samples for x in p])
    rays=_rays(_coords(points),geometry)
    start=0
    for a,b in samples:
        mid=start+len(a);end=mid+len(b)
        yield rays[start:mid],rays[mid:end]
        start=end



@dataclass
class _Edge:
    i: int
    j: int
    left: np.ndarray
    right: np.ndarray
    raw_count: int


def _prepare(wh, pairs):
    groups = {}
    total = 0
    for i, j, left, right in pairs:
        if (
            not isinstance(i, (int, np.integer))
            or not isinstance(j, (int, np.integer))
            or not 0 <= i < len(wh)
            or not 0 <= j < len(wh)
            or i == j
        ):
            raise ValueError("Invalid match pair indices")
        left = np.asarray(left, dtype=float)
        right = np.asarray(right, dtype=float)
        if left.ndim != 2 or left.shape[1] != 2 or left.shape != right.shape:
            raise ValueError("Match coordinates must have matching Nx2 shapes")
        if i > j:
            i, j, left, right = j, i, right, left
        total += len(left)
        groups.setdefault((i, j), []).append((left, right))

    edges = []
    for (i, j), chunks in sorted(groups.items()):
        left, right = map(np.concatenate, zip(*chunks))
        valid = ((left >= -0.5) & (left <= wh[i] - 0.5)).all(axis=1)
        valid &= ((right >= -0.5) & (right <= wh[j] - 0.5)).all(axis=1)
        if np.count_nonzero(valid) >= 8:
            edges.append(_Edge(i, j, left[valid], right[valid], len(left)))
        elif np.any(valid):
            # 少于八点的边仍参与最终的全量匹配统计。
            edges.append(_Edge(i, j, left[valid], right[valid], len(left)))
    return edges, total


def _sample_edges(edges, wh, center, corner, rng):
    samples = []
    for edge in edges:
        i, j = edge.i, edge.j
        left, right = rayba._sample(
            edge.left, edge.right, wh[i], wh[j], _SAMPLE_CAP, rng
        )
        points = np.column_stack((left, right))
        _, unique = np.unique(points, axis=0, return_index=True)
        points = points[np.sort(unique)]
        samples.append(
            ((points[:, :2] - center[i]) / corner,
             (points[:, 2:] - center[j]) / corner)
        )
    return samples


def _two_ray_basis(summed, difference):
    bisector = summed / np.linalg.norm(summed, axis=1, keepdims=True)
    baseline = difference / np.linalg.norm(difference, axis=1, keepdims=True)
    return np.stack((bisector, baseline, np.cross(bisector, baseline)), axis=-1)


def _relative(index, left, right, focal, cutoff, rng):
    if len(left) < 8:
        return None

    # 两条有足够夹角的单位射线确定一个旋转假设。
    first, second = rng.integers(len(left), size=(2, _PAIR_DRAWS))
    left_sum = left[first] + left[second]
    left_diff = left[first] - left[second]
    right_sum = right[first] + right[second]
    right_diff = right[first] - right[second]
    left_length = np.linalg.norm(left_diff, axis=1)
    right_length = np.linalg.norm(right_diff, axis=1)
    valid = (
        (left_length >= 0.018)
        & (right_length >= 0.018)
        & (np.abs(left_length - right_length) <= 2.0 * cutoff)
        & (np.linalg.norm(left_sum, axis=1) >= 0.018)
        & (np.linalg.norm(right_sum, axis=1) >= 0.018)
    )
    left_basis = _two_ray_basis(left_sum[valid], left_diff[valid])
    right_basis = _two_ray_basis(right_sum[valid], right_diff[valid])
    rotations = np.concatenate((
        baquick._proper_rotations(left.T @ right)[None],
        left_basis @ np.swapaxes(right_basis, 1, 2),
    ))

    limit = cutoff**2
    delta = left - right @ np.swapaxes(rotations, 1, 2)
    squared = np.einsum("hij,hij->hi", delta, delta)
    scores = np.maximum(0.0, 1.0 - squared / limit).sum(axis=1)
    rotation = rotations[int(np.argmax(scores))]
    for _ in range(3):
        delta = left - right @ rotation.T
        squared = np.einsum("ij,ij->i", delta, delta)
        mask = squared <= limit
        if np.count_nonzero(mask) < 8:
            return None
        weights = np.maximum(0.15, 1.0 - squared[mask] / limit)
        rotation = baquick._proper_rotations(
            (left[mask] * weights[:, None]).T @ right[mask]
        )

    delta = left - right @ rotation.T
    squared = np.einsum("ij,ij->i", delta, delta)
    mask = squared <= limit
    if np.count_nonzero(mask) < 8 or not baquick._supported(left, right, mask, focal):
        return None
    weight = np.sqrt(min(int(mask.sum()) / 24.0, 1.0)) * (0.65 + 0.35 * mask.mean())
    weight /= 1.0 + np.median(squared[mask]) / limit
    return baquick._Relative(index, rotation, mask, float(weight))


def _seeds(n, edges, samples, focal, corner, lens, candidate_limit):
    geometry = baquick._lens(lens, focal, corner)
    cutoff = max(0.024, min(0.05, 7.0 / focal))
    rng = np.random.default_rng(9173)
    models = []
    for index, (left, right) in enumerate(_all_rays(samples,geometry)):
        if len(left) < 8:
            continue
        model = _relative(
            index, left, right,
            focal, cutoff, rng,
        )
        if model is not None:
            models.append(model)

    weights = np.array([model.weight for model in models])
    base = baquick._tree(n, edges, models, weights)
    if base is None:
        return

    # 逐条替换基准树边，避免让单个高分误配决定整组相机的方位。
    trees = {base}
    if len(models) > n - 1:
        for position in base:
            tree = baquick._tree(n, edges, models, weights, omitted=position)
            if tree is not None:
                trees.add(tree)

    camera_i = np.array([edges[model.index].i for model in models])
    camera_j = np.array([edges[model.index].j for model in models])
    relative = np.stack([model.rotation for model in models])
    ranked = []
    for tree in sorted(trees):
        poses = baquick._tree_poses(n, edges, models, tree)
        predicted = np.swapaxes(poses[camera_i], 1, 2) @ poses[camera_j]
        error = np.linalg.norm(predicted - relative, axis=(1, 2)) / np.sqrt(2.0)
        score = float(np.sum(weights / (1.0 + (error / 0.055) ** 2)))
        ranked.append((score, poses, error))

    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = []
    for _, poses, error in ranked:
        if any(
            np.max(np.linalg.norm(poses - old, axis=(1, 2))) < 0.10
            for old in selected
        ):
            continue
        masks = [np.zeros(len(left), dtype=bool) for left, _ in samples]
        for model, discrepancy in zip(models, error):
            if discrepancy <= 0.12:
                masks[model.index] = model.mask
        selected.append(poses)
        yield poses, masks
        if len(selected) == candidate_limit:
            break


def _connected(n, edges, masks):
    links = (
        (edge.i, edge.j) for edge, mask in zip(edges, masks) if np.any(mask)
    )
    return len(baquick._components(n, links)) == 1


def _fit(poses, lens, edges, samples, masks, focal, corner, scale, iterations):
    dimension = 3 * len(poses)
    lens_columns = np.arange(dimension - 3, dimension)
    left, right, blocks = [], [], []
    start = 0
    for edge, (a, b), mask in zip(edges, samples, masks):
        i, j = edge.i, edge.j
        count = int(mask.sum())
        if not count:
            continue
        left.append(a[mask])
        right.append(b[mask])
        camera_columns = np.arange(3 * (j - 1), 3 * j)
        active = slice(3, None) if i == 0 else slice(None)
        if i:
            camera_columns = np.r_[np.arange(3 * (i - 1), 3 * i), camera_columns]
        columns = np.r_[camera_columns, lens_columns]
        blocks.append((i, j, slice(start, start + count), active, columns, np.ix_(columns, columns)))
        start += count

    points = _coords(np.concatenate((*left, *right)))
    support=np.full((len(blocks),9),-1,np.int32)
    terms=np.empty((len(blocks),90))
    for idx,(_,_,_,active,columns,_) in enumerate(blocks):
        support[idx,active]=columns
    scale_squared = scale**2
    prior = baquick._LENS_PRIOR_WEIGHT
    nominal = baquick._LENS_NOMINAL

    def evaluate(rotations, params, linearize):
        geometry = baquick._lens(params, focal, corner)
        if linearize:
            rays, derivative = _rays(points, geometry, derivatives=True)
            normal = np.zeros((dimension, dimension))
            gradient = np.zeros(dimension)
            normal[lens_columns, lens_columns] = prior**2
            gradient[lens_columns] = prior**2 * (params - nominal)
        else:
            rays = _rays(points, geometry)
            normal = gradient = None

        cost = float(np.sum((prior * (params - nominal)) ** 2))
        # Process all edge Jacobians in one call without changing the order of sums.
        wi=np.empty((start,3));wj=np.empty_like(wi)
        if linearize:dl=np.empty((start,3,3))
        for i,j,part,*_ in blocks:
            back=slice(start+part.start,start+part.stop)
            wi[part]=rays[part] @ rotations[i].T
            wj[part]=rays[back] @ rotations[j].T
            if linearize:dl[part]=rotations[i] @ derivative[part]-rotations[j] @ derivative[back]
        error=focal*(wi-wj)
        squared=np.einsum('ij,ij->i',error,error)
        loss=np.log1p(squared/scale_squared)
        if linearize:
            weight=1.0/np.sqrt(1.0+squared/scale_squared)
            J=np.empty((start,3,9));rhs=np.empty_like(wi)
            lib.linearize(start,wi.ctypes.data,wj.ctypes.data,dl.ctypes.data,error.ctypes.data,
                          weight.ctypes.data,focal,J.ctypes.data,rhs.ctypes.data)
        for idx,(i,j,part,active,columns,block) in enumerate(blocks):
            cost+=float(scale_squared*loss[part].sum())
            if linearize:
                matrix=np.ascontiguousarray(J[part,:,active]).reshape(-1,len(columns))
                terms[idx,:81].reshape(9,9)[active,active]=matrix.T @ matrix
                terms[idx,81:][active]=matrix.T @ rhs[part].ravel()
        if linearize and not native.scatter6(dimension,len(blocks),support.ctypes.data,terms.ctypes.data,normal.ctypes.data,gradient.ctypes.data):
            raise RuntimeError("invalid sparse support")

        return cost, normal, gradient

    damping = 1e-3
    accepted = 0
    converged = False
    diagonal = np.diag_indices(dimension)
    for _ in range(iterations):
        cost, normal, gradient = evaluate(poses, lens, True)
        column_scale = np.sqrt(np.maximum(normal.diagonal(), 1e-12))
        scaled_gradient = gradient / column_scale
        if np.linalg.norm(scaled_gradient, ord=np.inf) <= 1e-6 * (1.0 + np.sqrt(cost)):
            converged = True
            break
        scaled_normal = normal / column_scale[:, None] / column_scale[None, :]
        for _ in range(5):
            system = scaled_normal.copy()
            system[diagonal] += damping
            step = linear_solve(
                system, -scaled_gradient, assume_a="pos", check_finite=False
            ) / column_scale
            vectors = np.zeros((len(poses), 3))
            vectors[1:] = step[:-3].reshape(-1, 3)
            trial_poses = Rotation.from_rotvec(vectors).as_matrix() @ poses
            trial_lens = np.clip(lens + step[-3:], baquick._LENS_LO, baquick._LENS_HI)
            trial_cost, _, _ = evaluate(trial_poses, trial_lens, False)
            if trial_cost < cost:
                poses, lens = trial_poses, trial_lens
                accepted += 1
                damping = max(1e-9, damping / 3.0)
                converged = cost - trial_cost <= 1e-7 * max(cost, 1.0)
                break
            damping *= 8.0
        else:
            break
        if converged:
            break

    return poses, lens, accepted, converged


def _screen(poses, lens, edges, samples, focal, corner):
    geometry = baquick._lens(lens, focal, corner)
    limit = max(4.5 / focal, 0.007) ** 2
    masks = []
    for edge, (left,right) in zip(edges, _all_rays(samples,geometry)):
        delta = left @ poses[edge.i].T - right @ poses[edge.j].T
        mask = np.einsum("ij,ij->i", delta, delta) <= limit
        if np.count_nonzero(mask) < 8 or not baquick._supported(left, right, mask, focal):
            mask[:] = False
        masks.append(mask)
    return masks


def _spread(points, scale):
    distinct = np.unique(np.rint(points * scale), axis=0)
    if len(distinct) < 8:
        return False
    low, high = np.percentile(distinct, [10, 90], axis=0)
    return np.linalg.norm(high - low) >= 8.0


def _audit(poses, lens, edges, wh, center, corner, focal, total, accepted, converged):
    f, a, b, _, radius = baquick._lens(lens, focal, corner)
    k1, k2 = a / radius**2, b / radius**4
    if not np.isfinite([f, k1, k2]).all() or not np.isfinite(poses).all():
        return None

    spans = np.r_[0, np.cumsum([len(edge.left) for edge in edges])]
    count = int(spans[-1])
    pixels = np.concatenate((
        *(edge.left - center[edge.i] for edge in edges),
        *(edge.right - center[edge.j] for edge in edges),
    ))
    rho = np.hypot(pixels[:, 0], pixels[:, 1])
    direction = np.divide(
        pixels, rho[:, None], out=np.zeros_like(pixels), where=rho[:, None] > 0
    )
    model = rayba._rays(
        np.array([lens[0], k1, k2]), rho / focal, direction, corner / focal,
        jacobian=False,
    )
    if model is None:
        return None

    rays, _, _, min_slope = model
    if not np.isfinite(min_slope) or min_slope <= 0.05:
        return None
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)

    pixel_scale = 1200.0 / wh.max(axis=1)
    frame_inliers = np.zeros(len(poses), dtype=int)
    supported = []
    inliers = 0
    for index, edge in enumerate(edges):
        i, j = edge.i, edge.j
        start, stop = spans[index:index + 2]
        front = slice(start, stop)
        back = slice(count + start, count + stop)
        delta = rays[front] @ poses[i].T - rays[back] @ poses[j].T
        delta *= focal
        mask = np.einsum("ij,ij->i", delta, delta) <= 9.0
        hits = int(mask.sum())
        inliers += hits
        if hits < 8 or 10 * hits < edge.raw_count:
            continue
        if _spread(pixels[front][mask], pixel_scale[i]) and _spread(
            pixels[back][mask], pixel_scale[j]
        ):
            supported.append((i, j))
            frame_inliers[i] += hits
            frame_inliers[j] += hits

    if len(baquick._components(len(poses), supported)) != 1:
        return None

    stats = {
        "optimizer_success": bool(converged),
        "lens_at_bound": bool(
            abs(lens[0]) >= 0.99 * np.log(2.0)
            or np.any(np.isclose(lens, baquick._LENS_LO, atol=1e-5))
            or np.any(np.isclose(lens, baquick._LENS_HI, atol=1e-5))
        ),
        "lens_min_radial_slope": float(min_slope),
        "inliers_stable": False,
        "inlier_mask_changes": None,
        "inliers": inliers,
        "total_matches": total,
        "valid_matches": count,
        "supported_pairs": len(supported),
        "per_frame_inliers": frame_inliers.tolist(),
        "accepted_steps": accepted,
    }
    return poses, float(f), float(k1), float(k2), stats


def solve(sizes, focal, pairs):
    """返回相机到世界旋转、共享镜头和全量诊断。可信支撑不足时返回 None。"""
    wh = np.asarray(sizes, dtype=float)
    focal = float(focal)
    if (
        wh.ndim != 2 or wh.shape[1] != 2 or len(wh) < 2
        or not np.isfinite(wh).all() or np.any(wh <= 1)
        or not np.isfinite(focal) or focal <= 0
    ):
        raise ValueError("Expected at least two valid image sizes and a positive focal length")

    edges, total = _prepare(wh, pairs)
    possible_links = (
        (edge.i, edge.j) for edge in edges
        if len(edge.left) >= 8 and 10 * len(edge.left) >= edge.raw_count
    )
    if len(baquick._components(len(wh), possible_links)) != 1:
        return None

    center = (wh - 1.0) / 2.0
    corner = float(np.hypot(wh[:, 0] / 2.0, wh[:, 1] / 2.0).max())
    samples = _sample_edges(edges, wh, center, corner, np.random.default_rng(0))
    trials = (
        (baquick._LENS_NOMINAL, 2),
        (np.array([np.log(0.82), 0.86, 1.12]), 1),
        (np.array([np.log(1.22), 1.16, 1.38]), 1),
    )
    for seed_lens, candidate_limit in trials:
        for poses, masks in _seeds(
            len(wh), edges, samples, focal, corner, seed_lens, candidate_limit
        ):
            try:
                poses, lens, first_steps, _ = _fit(
                    poses, seed_lens, edges, samples, masks, focal, corner,
                    max(3.0, 0.010 * focal), 9,
                )
                masks = _screen(poses, lens, edges, samples, focal, corner)
                if not _connected(len(wh), edges, masks):
                    continue
                poses, lens, last_steps, converged = _fit(
                    poses, lens, edges, samples, masks, focal, corner,
                    max(1.8, 0.0025 * focal), 6,
                )
                result = _audit(
                    poses, lens, edges, wh, center, corner, focal, total,
                    first_steps + last_steps, converged,
                )
            except np.linalg.LinAlgError:
                continue
            if result is not None:
                return result
    return None

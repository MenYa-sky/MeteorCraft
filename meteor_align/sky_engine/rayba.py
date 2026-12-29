import numpy as np
from scipy.linalg import solve as linear_solve
from scipy.spatial.transform import Rotation

if __package__:
    from . import baquick
else:
    from . import baquick


def _sample(a, b, wh_i, wh_j, cap, rng):
    if len(a) <= cap:
        return a, b

    def cell(x, wh):
        grid = np.clip(np.floor(5 * x / wh).astype(int), 0, 4)
        return 5 * grid[:, 1] + grid[:, 0]

    joint = 25 * cell(a, wh_i) + cell(b, wh_j)
    order = rng.permutation(len(a))
    order = order[np.argsort(joint[order], kind="stable")]
    cells = joint[order]
    index = np.arange(len(a))
    starts = np.maximum.accumulate(
        np.where(np.r_[True, cells[1:] != cells[:-1]], index, 0)
    )
    rank = index - starts
    selected = order[np.lexsort((rng.random(len(a)), rank))[:cap]]
    return a[selected], b[selected]


def _rays(lens, rho0, direction, corner0, jacobian):
    log_f, k1, k2 = lens
    if not np.isfinite(lens).all() or abs(log_f) > np.log(2):
        return None

    # Invert only the branch whose radial slope stays above 0.02.
    roots = np.roots([5 * k2, 3 * k1, 0.98])
    positive = roots.real[(roots.imag == 0) & (roots.real > 0)]
    limit = np.sqrt(positive.min()) if positive.size else np.inf

    def distort(r):
        t = r * r
        return r * (1 + t * (k1 + k2 * t))

    inv_scale = np.exp(-log_f)
    corner = corner0 * inv_scale
    hi = min(limit, max(1.0, corner))
    while distort(hi) < corner:
        if hi == limit:
            return None
        hi = min(2 * hi, limit)

    lo = 0.0
    for _ in range(10):
        mid = (lo + hi) / 2
        if distort(mid) < corner:
            lo = mid
        else:
            hi = mid

    radius_grid = np.linspace(0, hi, 513)
    rho = rho0 * inv_scale
    r = np.interp(rho, distort(radius_grid), radius_grid)
    for _ in range(3):
        t = r * r
        slope = 1 + t * (3 * k1 + 5 * k2 * t)
        r = np.clip(r - (distort(r) - rho) / slope, 0, hi)

    ray = np.column_stack((direction * r[:, None], np.ones_like(r)))
    derivative = None
    if jacobian:
        t = r * r
        slope = 1 + t * (3 * k1 + 5 * k2 * t)
        dr = -np.column_stack((rho, r * t, r * t * t)) / slope[:, None]
        derivative = direction[:, :, None] * dr[:, None, :]

    t = hi * hi
    min_slope = min(1.0, 1 + t * (3 * k1 + 5 * k2 * t))
    if k2 > 0:
        t = np.clip(-3 * k1 / (10 * k2), 0, t)
        min_slope = min(min_slope, 1 + t * (3 * k1 + 5 * k2 * t))
    return ray, derivative, limit, min_slope


def solve(sizes, focal, pairs):
    """Return camera-to-world rotations, the shared lens, and full-data diagnostics."""
    wh = np.asarray(sizes, dtype=float)
    focal = float(focal)
    if (wh.ndim != 2 or wh.shape[1] != 2 or len(wh) < 2
            or not np.isfinite(wh).all() or np.any(wh <= 1)
            or not np.isfinite(focal) or focal <= 0):
        raise ValueError("Expected at least two valid image sizes and a positive focal length")

    n = len(wh)
    center = (wh - 1) / 2
    pixel_scale = 1200 / wh.max(axis=1)
    corner0 = np.linalg.norm(wh / 2, axis=1).max() / focal
    groups = {}
    total_matches = 0
    for i, j, a, b in pairs:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if (not 0 <= i < n or not 0 <= j < n or i == j
                or a.ndim != 2 or a.shape[1] != 2 or b.shape != a.shape):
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

    def seed(cap):
        rng = np.random.default_rng(0)
        sampled = [
            (i, j, *_sample(a, b, wh[i], wh[j], cap, rng))
            for i, j, a, b in seed_data
        ]
        return baquick.solve(sizes, focal, sampled)

    try:
        R, f, k1, k2, _ = seed(96)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        if max(len(a) for _, _, a, _ in seed_data) <= 96:
            raise
        R, f, k1, k2, _ = seed(192)

    R = np.asarray(R, dtype=float)
    if R.shape != (n, 3, 3) or not np.isfinite(R).all() or not np.isfinite(f) or f <= 0:
        raise RuntimeError("Invalid camera seed")
    R = Rotation.from_matrix(R[0].T @ R).as_matrix()
    R[0] = np.eye(3)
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

    def evaluate(rotations, params, linearize=False):
        model = _rays(params, rho0, direction, corner0, linearize)
        if model is None:
            return None
        rays, derivatives, limit, min_slope = model
        f = focal * np.exp(params[0])
        k1, k2 = params[1:]
        mask = np.empty(count, dtype=bool)
        cost = 0.0
        H = np.zeros((dimension, dimension)) if linearize else None
        gradient = np.zeros(dimension) if linearize else None

        length=np.linalg.norm(rays,axis=1)
        rays/=length[:,None]
        if linearize:
            derivative=np.zeros((len(rays),3,3))
            derivative[:,:2]=derivatives
            derivative-=rays[:,:,None]*np.einsum("ij,ijk->ik",rays,derivative)[:,None,:]
            derivative/=length[:,None,None]
            axes=np.eye(3)
        for i,j,sl,_ in edges:
            back=slice(sl.start+count,sl.stop+count)
            a=rays[sl]@rotations[i].T
            b=rays[back]@rotations[j].T
            errors=(a-b)*focal
            sq=np.einsum('ij,ij->i',errors,errors)
            mask[sl]=sq<=9
            cost+=np.sum(16*np.log1p(sq/16))
            if not linearize:continue
            w=1/np.sqrt(1+sq/16)
            # Symmetric tangent plane linearization of angular chord.
            mid=(a+b)*.5
            J=np.empty((len(a),3,6))
            J[:,:,:3]=np.cross(mid[:,None,:],axes[None,:,:])
            J[:,:,3:]=rotations[i]@derivative[sl]-rotations[j]@derivative[back]
            J*=w[:,None,None]*focal
            J=J.reshape(-1,6)
            e=(errors*w[:,None]).ravel()
            h, g = J.T @ J, J.T @ e
            H[lens_block, lens_block] += h[3:, 3:]
            gradient[lens_block] += g[3:]
            for block, sign in ((blocks[i], 1), (blocks[j], -1)):
                if block is not None:
                    H[block, block] += h[:3, :3]
                    H[block, lens_block] += sign * h[:3, 3:]
                    H[lens_block, block] += sign * h[3:, :3]
                    gradient[block] += sign * g[:3]
            if i:
                H[blocks[i], blocks[j]] -= h[:3, :3]
                H[blocks[j], blocks[i]] -= h[:3, :3]

        return float(cost), mask, H, gradient, float(min_slope)

    damping = 1e-3
    accepted = unchanged = 0
    last_changes = None
    success = False
    eye = np.eye(dimension)
    for iteration in range(95):
        state = evaluate(R, lens, linearize=True)
        if state is None:
            raise RuntimeError("Seed lens has no monotone inverse over the image")
        cost, mask, H, gradient, min_slope = state
        scale = np.sqrt(np.maximum(H.diagonal(), 1e-12))
        g = gradient / scale
        if unchanged >= 2 and np.linalg.norm(g, ord=np.inf) <= 1e-5 * (1 + np.sqrt(cost)):
            success = True
            break
        if iteration == 94:
            break
        normal = H / scale[:, None] / scale[None, :]
        for _ in range(8):
            gain = 1.25 if damping < 1e-4 and _ == 0 else 1.0
            step = gain * linear_solve(normal + damping * eye, -g, assume_a="pos",
                                check_finite=False) / scale
            rotation_step = np.vstack((np.zeros((1, 3)), step[:-3].reshape(-1, 3)))
            trial_R = Rotation.from_rotvec(rotation_step).as_matrix() @ R
            trial_lens = lens + step[-3:]
            trial = evaluate(trial_R, trial_lens)
            if trial is not None and trial[0] < cost:
                last_changes = int(np.count_nonzero(trial[1] != mask))
                unchanged = unchanged + 1 if last_changes == 0 else 0
                R, lens = trial_R, trial_lens
                accepted += 1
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

    neighbors = [set() for _ in range(n)]
    frame_inliers = np.zeros(n, dtype=int)
    supported_pairs = 0
    for i, j, sl, raw_count in edges:
        inside = mask[sl]
        hits = int(inside.sum())
        if hits < 8 or 10 * hits < raw_count:
            continue
        back = slice(sl.start + count, sl.stop + count)
        if not (spread(pixels[sl][inside] * pixel_scale[i])
                and spread(pixels[back][inside] * pixel_scale[j])):
            continue
        neighbors[i].add(j)
        neighbors[j].add(i)
        frame_inliers[[i, j]] += hits
        supported_pairs += 1

    isolated = [i for i, adjacent in enumerate(neighbors) if not adjacent]
    if isolated:
        raise RuntimeError(f"Full-data audit found unsupported frames: {isolated}")
    seen, pending = {0}, [0]
    while pending:
        newly_seen = neighbors[pending.pop()] - seen
        seen.update(newly_seen)
        pending.extend(newly_seen)
    if len(seen) != n:
        raise RuntimeError(f"Full-data support is disconnected: {sorted(set(range(n)) - seen)}")

    stats = {
        "optimizer_success": success,
        "lens_at_bound": bool(min_slope <= 0.05 or abs(lens[0]) >= 0.99 * np.log(2)),
        "lens_min_radial_slope": min_slope,
        "inliers_stable": bool(success and unchanged >= 2),
        "inlier_mask_changes": last_changes,
        "inliers": int(mask.sum()),
        "total_matches": total_matches,
        "valid_matches": count,
        "supported_pairs": supported_pairs,
        "per_frame_inliers": frame_inliers.tolist(),
        "accepted_steps": accepted,
    }
    return R, float(focal * np.exp(lens[0])), float(lens[1]), float(lens[2]), stats

"""Fit and sample a native-pixel inverse grid from independently identified stars."""
import base64
from functools import lru_cache
import zlib

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree


class InsufficientCoverage(ValueError):
    """Too few independent correspondences or too little spatial coverage."""


def _check(cancelled):
    if cancelled():
        raise InterruptedError("Hα 配准已停止。")


def _area(points):
    try:
        return ConvexHull(points).volume
    except QhullError:
        return 0.


def _corrector(predict, a, b, size):
    tree = cKDTree(a)
    delta = b - predict(a)

    def corrected(xy):
        distance, index = tree.query(xy, k=32)
        offset = (a[index] - xy[:, None]) / 1000.
        mat = np.concatenate((np.ones((*offset.shape[:2], 1)), offset), axis=2)
        transpose = mat.transpose(0, 2, 1)
        kernel = np.exp(-.5 * (distance / np.maximum(240., .52 * distance[:, -1:]))**2)
        weight = kernel
        values = delta[index]
        for _ in range(4):
            lhs = transpose @ (weight[..., None] * mat)
            rhs = transpose @ (weight[..., None] * values)
            coeff = np.linalg.solve(lhs, rhs)
            weight = kernel / np.maximum(1., np.linalg.norm(mat @ coeff - values, axis=2))
        # Retain coarse geometry where stars give no local displacement evidence.
        radius = max(48., min(size)*.16)
        taper = np.clip(2.-distance[:, 0]/radius, 0., 1.)
        taper = taper*taper*(3.-2.*taper)
        return predict(xy) + taper[:,None]*coeff[:, 0]
    return corrected


def _smooth_residual(predict, a, b, size):
    from scipy.interpolate import RBFInterpolator

    tree = cKDTree(a)
    # Normalize the thin-plate penalty by the measured star spacing.
    spacing = float(np.median(tree.query(a, k=2)[0][:, 1]))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("独立星点间距无效。")
    field = RBFInterpolator(a / spacing, b - predict(a), smoothing=1.)
    radius = min(3. * spacing, min(size) * .16)

    def corrected(xy):
        distance = tree.query(xy)[0]
        weight = np.clip(2. - distance / radius, 0., 1.)
        weight = weight * weight * (3. - 2. * weight)
        return predict(xy) + field(xy / spacing) * weight[:, None]

    return corrected


@lru_cache(maxsize=4)
def _grid(payload, rows, cols):
    if not (isinstance(rows,int) and isinstance(cols,int) and
            2 <= rows <= 324 and 2 <= cols <= 324 and len(payload) < 1_200_000):
        raise ValueError("逆网格尺寸或编码长度无效。")
    expected = rows*cols*8
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(base64.b64decode(payload,validate=True), expected+1)
    except (ValueError,zlib.error) as exc:
        raise ValueError("逆网格数据损坏。") from exc
    if len(raw) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError("逆网格数据长度无效。")
    return np.frombuffer(raw, dtype='<f4').reshape(rows, cols, 2)


def inverse_local(model, x, y):
    """Bilinearly sample the saved inverse. A cell requires four supported vertices."""
    x, y = np.broadcast_arrays(x, y)
    rows, cols = model['shape']
    grid = _grid(model['grid'], rows, cols)
    ox, oy = model['origin']
    step = model['step']
    u, v = (x - ox) / step, (y - oy) / step
    inside = (u >= 0) & (u <= cols-1) & (v >= 0) & (v <= rows-1)
    result = np.full(x.shape + (2,), -1., dtype=np.float32)
    if inside.any():
        u, v = u[inside], v[inside]
        i = np.minimum(u.astype(int), cols-2)
        j = np.minimum(v.astype(int), rows-2)
        dx, dy = (u-i)[:, None], (v-j)[:, None]
        top = grid[j,i]*(1-dx) + grid[j,i+1]*dx
        bottom = grid[j+1,i]*(1-dx) + grid[j+1,i+1]*dx
        sample = top*(1-dy) + bottom*dy
        maximum = np.asarray(model['source_size']) - 1
        # Clamp only subpixel numerical noise along a measured source boundary.
        valid = ((sample >= -.001) & (sample <= maximum+.001)).all(axis=1)
        result[inside] = np.where(valid[:,None], np.clip(sample,0,maximum), -1)
    return result[...,0], result[...,1]


def _mesh(forward, size, target_size, cancelled):
    axes = [np.linspace(0, n-1, max(5, int(np.ceil(n/48))+1)) for n in size]
    source = np.stack(np.meshgrid(*axes), axis=-1)
    targets = []
    for batch in np.array_split(source.reshape(-1, 2), max(1, source.size//2048)):
        _check(cancelled)
        targets.append(forward(batch))
    target = np.vstack(targets).reshape(source.shape)
    # Both triangles of every source cell must retain orientation and nonzero area.
    across = np.diff(target, axis=1)
    down = np.diff(target, axis=0)
    def det(u, v):
        return u[...,0]*v[...,1] - u[...,1]*v[...,0]
    areas = np.stack([det(u,v) for u in (across[:-1], across[1:])
                      for v in (down[:,:-1], down[:,1:])])
    sign = np.sign(np.median(areas))
    if not np.all(areas*sign > 1e-7):
        raise ValueError("局部网格存在折叠或奇点。")
    # Extend the inverse interpolation by tangent planes around the physical edge.
    # Sampling still clips against the original source boundary, pixel by pixel.
    for axis in (0,1):
        def extend(values):
            first, second = np.take(values,[0,1],axis=axis).swapaxes(0,axis)
            prev, last = np.take(values,[-2,-1],axis=axis).swapaxes(0,axis)
            return np.concatenate((np.expand_dims(2*first-second,axis), values,
                                   np.expand_dims(2*last-prev,axis)),axis=axis)
        source = extend(source)
        target = extend(target)
    target = target.reshape(-1,2)
    tri = Delaunay(target)
    indices = tri.simplices
    cols = source.shape[1]
    # Delaunay may bridge a concave boundary. Keep local, oriented triangles only.
    src = source.reshape(-1,2)[indices]
    valid = ((np.ptp(indices//cols, axis=1)<=3) & (np.ptp(indices%cols, axis=1)<=3)
             & (det(src[:,1]-src[:,0], src[:,2]-src[:,0])*sign > 0))
    lower = np.maximum(0, np.floor(target.min(0))).astype(int)
    upper = np.minimum(np.array(target_size)-1, np.ceil(target.max(0))).astype(int)
    if np.any(upper <= lower):
        raise ValueError("网格与参考画布没有重叠。")
    step = max(2, int(np.ceil(max(upper-lower)/320)))
    xs, ys = [np.arange(lo, hi+step, step) for lo,hi in zip(lower,upper)]
    grid = np.full((len(ys),len(xs),2), np.nan, dtype='<f4')
    for start in range(0,len(ys),32):
        _check(cancelled)
        xy = np.stack(np.meshgrid(xs,ys[start:start+32]),axis=-1).reshape(-1,2)
        ids = tri.find_simplex(xy)
        keep = (ids>=0) & valid[ids]
        tf = tri.transform[ids[keep]]
        uv = np.einsum('ijk,ik->ij',tf[:,:2],xy[keep]-tf[:,2])
        addr = np.einsum('ij,ijk->ik',np.column_stack((uv,1-uv.sum(1))),src[ids[keep]])
        grid[start:start+32].reshape(-1,2)[keep] = addr
    # The bilinear inverse determinant is affine within each cell.
    across = np.diff(grid, axis=1)
    down = np.diff(grid, axis=0)
    nodes = np.isfinite(grid).all(axis=2)
    cells = nodes[:-1,:-1] & nodes[1:,:-1] & nodes[:-1,1:] & nodes[1:,1:]
    for horizontal in (across[:-1], across[1:]):
        for vertical in (down[:,:-1], down[:,1:]):
            if np.any(det(horizontal, vertical)[cells]*sign <= 1e-7):
                raise ValueError("保存的逆采样网格存在折叠或奇点。")
    payload = base64.b64encode(zlib.compress(grid.tobytes(), 4)).decode('ascii')
    return dict(kind='local_warp', shape=list(grid.shape[:2]), origin=lower.tolist(),
                step=step, grid=payload, source_size=list(map(int,size)))


def fit_local_warp(predict, size, target_size, a, b, aa, bb, limit, cancelled, *, spherical_retry=False):
    """Compare coarse and corrected solutions using independent native target coordinates."""
    _check(cancelled)
    a,b,aa,bb = (np.asarray(p, dtype=float).reshape(-1,2) for p in (a,b,aa,bb))
    if len(a)<32 or len(aa)<8:
        raise InsufficientCoverage("已确认的训练星或独立核验星不足。")
    if (min(_area(a),_area(aa)) < .02*np.prod(size) or
            _area(bb) < .15*_area(b)):
        raise InsufficientCoverage("训练星或独立核验星空间覆盖不足。")
    if cKDTree(a).query(aa)[0].min()<1 or cKDTree(b).query(bb)[0].min()<1:
        raise ValueError("核验星与训练星重复。")
    limit = min(float(limit), 3.)
    failures = []
    candidates = []
    methods = [('coarse', None), ('local', _corrector)]
    # Reserve the denser solve for failed automatic spherical registrations.
    # Limit the quadratic working set and never fit the independent check stars.
    if spherical_retry and 128 <= len(a) <= 1024:
        methods.append(('local', _smooth_residual))
    for name, factory in methods:
        if factory is _smooth_residual and candidates:
            break
        _check(cancelled)
        try:
            forward = factory(predict, a, b, size) if factory else predict
            expected = forward(aa)
            errors = np.linalg.norm(expected-bb,axis=1)
            p95 = float(np.percentile(errors,95))
            if not np.isfinite(p95) or p95 > limit:
                raise ValueError(f"独立核验 P95 {p95:.2f} px")
            model = _mesh(forward,size,target_size,cancelled)
            addr = np.column_stack(inverse_local(model,*bb.T))
            if np.any(addr < 0):
                raise ValueError("逆采样未覆盖独立核验星")
            # Express the inverse sampling error in original reference pixels.
            errors = np.maximum(errors, np.linalg.norm(expected-forward(addr), axis=1))
            p95 = float(np.percentile(errors,95))
            if p95 <= limit:
                metrics = dict(holdout_stars=len(aa), fit_inliers=len(a),
                    holdout_p95_px=p95, holdout_median_px=float(np.median(errors)),
                    correction_method=name)
                if factory is _smooth_residual:
                    metrics['residual_fit'] = 'thin_plate'
                candidates.append((model, metrics))
            else:
                raise ValueError(f"逆采样 P95 {p95:.2f} px")
        except (np.linalg.LinAlgError, QhullError, ValueError) as exc:
            failures.append(f"{'thin_plate' if factory is _smooth_residual else name}: {exc}")
    if not candidates:
        raise ValueError(f"原尺寸独立核验或逆采样未通过 {limit:g} 像素门槛。" + "；".join(failures))
    return min(candidates,key=lambda candidate: candidate[1]['holdout_p95_px'])

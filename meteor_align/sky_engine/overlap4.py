import numpy as np


def screen_overlap(jobs, sizes, *, native_hits=None, witness_edges=(),
                   R=None, f=None, k1=0.0, k2=0.0, pad_deg=None):
    """sizes 为 (宽, 高)。R 沿用 fusion11.ray 的相机到世界旋转约定。
    pad_deg 为逐图的角误差上界，覆盖姿态、镜头和天空/地面模型偏移。
    native_hits=None 表示 PTGui 调用、解析或图像映射未通过校验。
    """
    jobs = list(jobs)
    if not jobs or R is None or f is None or pad_deg is None:
        return jobs, []

    n = len(sizes)
    hits = {tuple(sorted(edge)) for edge in
            (() if native_hits is None else native_hits)}
    witnesses = {tuple(sorted(edge)) for edge in witness_edges}
    protected = hits | witnesses
    if any(not 0 <= i < j < n for i, j in protected):
        return jobs, []

    sizes = np.asarray(sizes, dtype=float)
    if sizes.shape != (n, 2) or not np.isfinite(sizes).all() or np.any(sizes <= 0):
        return jobs, []

    R = np.asarray(R, dtype=float)
    pad = np.deg2rad(np.asarray(pad_deg, dtype=float))
    if (
        R.shape != (n, 3, 3) or pad.shape != (n,)
        or not np.isfinite(R).all() or not np.isfinite(pad).all()
        or np.any(pad < 0)
        or not np.isfinite([f, k1, k2]).all() or f <= 0
        or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3),
                           rtol=0, atol=1e-6)
        or np.any(np.linalg.det(R) <= 0)
    ):
        return jobs, []

    def quadratic_min(a, b, z):
        value = min(1.0, 1.0 + z * (a + b * z))
        if b > 0:
            root = -a / (2 * b)
            if 0 < root < z:
                value = min(value, 1.0 + root * (a + b * root))
        return value

    half = np.asarray(sizes, dtype=float) / (2 * f)
    radius = np.linalg.norm(half, axis=1).max()
    upper = radius
    # 找到覆盖整幅图角点的逆畸变区间，并验证该区间单调。
    for _ in range(32):
        z = upper * upper
        if quadratic_min(3 * k1, 5 * k2, z) <= 1e-8:
            return jobs, []
        if upper * (1 + z * (k1 + k2 * z)) >= radius:
            break
        upper *= 1.125
    else:
        return jobs, []

    # 用区间内最大的逆径向缩放包住所有像素射线，包括边缘。
    scale = 1.0 / quadratic_min(k1, k2, z)
    corners, planes = [], []
    for (x, y), rotation in zip(half * scale, R):
        c = np.array([[x, y, 1], [x, -y, 1], [-x, y, 1], [-x, -y, 1]])
        p = np.array([[1, 0, x], [-1, 0, x], [0, 1, y], [0, -1, y]])
        corners.append((c / np.linalg.norm(c, axis=1)[:, None]) @ rotation.T)
        planes.append((p / np.linalg.norm(p, axis=1)[:, None]) @ rotation.T)

    corners = np.asarray(corners)
    planes = np.asarray(planes)
    if not np.isfinite(corners).all() or not np.isfinite(planes).all():
        return jobs, []

    def separated(edges):
        for start in range(0, len(edges), 4096):
            i, j = np.asarray(edges[start:start + 4096], dtype=np.intp).T
            margin = pad[i] + pad[j]
            limit = -np.sin(np.minimum(margin, np.pi / 2)) - 1e-9

            def outside(a, b):
                dots = planes[a] @ corners[b].transpose(0, 2, 1)
                return (dots.max(axis=2) < limit[:, None]).any(axis=1)

            axis=R[:,:,2]
            radius=np.arctan(np.linalg.norm(half*scale,axis=1))
            span=radius[i]+radius[j]+margin
            caps=(span<np.pi)&((axis[i]*axis[j]).sum(axis=1)<np.cos(span)-1e-9)
            yield from (caps | ((margin < np.pi / 2) & (outside(i, j) | outside(j, i))))

    if any(separated(sorted(protected))):
        return jobs, []

    keep, deferred = [], []
    for pair, apart in zip(jobs, separated(jobs), strict=True):
        (deferred if apart and pair not in protected else keep).append(pair)
    return keep, deferred

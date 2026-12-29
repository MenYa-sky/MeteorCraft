from math import atan, atan2, asinh, ceil, cos, floor, hypot, inf, pi, sin, sqrt

import numpy as np

TAU = 2 * pi
EPS = 64 * np.finfo(np.float64).eps


def _turn2(k1, k2):
    scale = max(1.0, abs(k1), abs(k2))
    a, b, c = 5 * (k2 / scale), 3 * (k1 / scale), 1 / scale
    if a == 0:
        return -c / b if b < 0 else inf
    disc = b * b - 4 * a * c
    if disc <= 0 or (a > 0 and b >= 0):
        return inf
    root = sqrt(disc)
    return 2 * c / (-b + root) if b <= 0 else (-b - root) / (2 * a)


def _gain_range(lo, hi, k1, k2):
    values = [1 + lo * (k1 + lo * k2), 1 + hi * (k1 + hi * k2)]
    if k2:
        vertex = -k1 / (2 * k2)
        if lo < vertex < hi:
            values.append(1 + vertex * (k1 + vertex * k2))
    return min(values), max(values)


def _radius_bound(target, k1, k2):
    turn = sqrt(_turn2(k1, k2))

    def distorted(radius):
        s = radius * radius
        return radius * (1 + s * (k1 + s * k2))

    hi = min(turn, max(1.0, target))
    while hi < turn and distorted(hi) < target:
        hi = min(turn, 2 * hi)
    if not np.isfinite(hi) or not np.isfinite(distorted(hi)):
        raise ValueError("invalid radial bound")
    if distorted(hi) >= target:
        lo = 0.0
        for _ in range(64):
            mid = (lo + hi) * 0.5
            if distorted(mid) < target:
                lo = mid
            else:
                hi = mid
    return hi * (1 + EPS)


def _gap(lo, hi):
    return max(lo, -hi, 0.0)


def _outside(lo, hi, gain_lo, gain_hi, half_size):
    products = (lo * gain_lo, lo * gain_hi, hi * gain_lo, hi * gain_hi)
    return min(products) > half_size or max(products) < -half_size


def _source_bounds(w, h, rotation, f, k1, k2, mercator):
    # Project 的开区间为 (-1, w) × (-1, h)，这里取其闭包。
    hx, hy = (w + 1) / (2 * f), (h + 1) / (2 * f)
    pad = EPS * max(1.0, hx, hy)
    hx, hy = hx + pad, hy + pad
    radius = _radius_bound(hypot(hx, hy), k1, k2)
    radius2 = radius * radius
    min_gain, _ = _gain_range(0.0, radius2, k1, k2)
    if not np.isfinite(min_gain) or min_gain <= EPS:
        raise ValueError("invalid lens gain")
    ux, uy = min(radius, hx / (min_gain - EPS)), min(radius, hy / (min_gain - EPS))

    center = atan2(rotation[2, 0], rotation[2, 2])
    sn, cs = sin(center), cos(center)
    # xz 平面转到源图中心经线，第三分量保留世界 Y。
    basis = rotation @ np.array([[sn, cs, 0], [0, 0, 1], [cs, -sn, 0]])
    project_y = asinh if mercator else atan
    lon_lo, lon_hi, y_lo, y_hi = inf, -inf, inf, -inf
    stack = [(-ux, ux, -uy, uy, 0)]

    while stack:
        xl, xh, yl, yh, depth = stack.pop()
        s0 = _gap(xl, xh)**2 + _gap(yl, yh)**2
        if s0 > radius2:
            continue
        s1 = min(radius2, max(xl * xl, xh * xh) + max(yl * yl, yh * yh))
        g0, g1 = _gain_range(s0, s1, k1, k2)
        slack = EPS * max(1.0, abs(g0), abs(g1))
        g0, g1 = g0 - slack, g1 + slack
        if (_outside(xl, xh, g0, g1, hx) or _outside(yl, yh, g0, g1, hy)):
            continue

        corners = np.array([[x, y, 1.0] for x in (xl, xh) for y in (yl, yh)])
        q = corners @ basis
        slack = EPS * max(1.0, radius)
        al, bl, vl = q.min(axis=0) - slack
        ah, bh, vh = q.max(axis=0) + slack
        rho0 = hypot(_gap(al, ah), _gap(bl, bh))

        if depth < 6 or (mercator and rho0 == 0):
            if depth >= 24:
                raise ValueError("cannot bound Mercator near pole")
            if xh - xl >= yh - yl:
                mid = (xl + xh) * 0.5
                stack.extend(((xl, mid, yl, yh, depth + 1),
                              (mid, xh, yl, yh, depth + 1)))
            else:
                mid = (yl + yh) * 0.5
                stack.extend(((xl, xh, yl, mid, depth + 1),
                              (xl, xh, mid, yh, depth + 1)))
            continue

        if al <= 0 and bl <= 0 <= bh:
            lo, hi = -pi, pi
        else:
            angles = [atan2(b, a) for a in (al, ah) for b in (bl, bh)]
            lo, hi = min(angles), max(angles)
        lon_lo, lon_hi = min(lon_lo, lo), max(lon_hi, hi)

        if rho0 == 0:
            lo, hi = -pi / 2, pi / 2
        else:
            rho1 = hypot(max(abs(al), abs(ah)), max(abs(bl), abs(bh)))
            slopes = [v / rho for v in (vl, vh) for rho in (rho0, rho1)]
            lo, hi = project_y(min(slopes)), project_y(max(slopes))
        y_lo, y_hi = min(y_lo, lo), max(y_hi, hi)

    return center, center + lon_lo, center + lon_hi, y_lo, y_hi


def canvas(sizes, rotations, f, k1, k2, period, ref_h, *,
           mode="mercator", periodic=False, y_sign=1, fixed_wh=None):
    """返回绝对半开整数框 (x0, y0, x1, y1) 和逐源展开中心。"""
    if mode == "stereo":
        w, h = fixed_wh
        return (0, 0, w, h), None
    rotations = np.asarray(rotations, dtype=np.float64)
    if (mode not in ("mercator", "equirect") or y_sign not in (-1, 1)
            or period <= 0 or ref_h <= 0 or f <= 0
            or not np.isfinite([f, k1, k2]).all()
            or not len(sizes) or rotations.shape != (len(sizes), 3, 3)
            or not np.isfinite(rotations).all()
            or any(min(w, h) <= 0 for w, h in sizes)):
        raise ValueError("invalid canvas parameters")

    c, left, right, low, high = np.asarray([
        _source_bounds(w, h, r, f, k1, k2, mode == "mercator")
        for (w, h), r in zip(sizes, rotations)
    ]).T

    step = TAU / period

    def outer(lo, hi, length):
        center = (length - 1) * 0.5
        return floor(lo / step + center) - 1, ceil(hi / step + center) + 2

    if periodic:
        x0, x1, centers = 0, period, None
    else:
        best = None
        # 枚举最左边的源区间。其余区间各取第一个不早于它的副本。
        for start in np.sort(left):
            shift = TAU * np.ceil((start - left) / TAU - EPS)
            lo, hi = float(np.min(left + shift)), float(np.max(right + shift))
            key = (hi - lo, lo)
            if best is None or key < best[0]:
                best = key, lo, hi, shift
        _, lo, hi, shift = best
        common = TAU * floor(((lo + hi) * 0.5 + pi) / TAU)
        x0, x1 = outer(lo - common, hi - common, period)
        centers = c + shift - common

    a, b = sorted((y_sign * float(low.min()), y_sign * float(high.max())))
    y0, y1 = outer(a, b, ref_h)
    if mode == "equirect":
        center = (ref_h - 1) * 0.5
        y0 = max(y0, ceil(center - period / 4))
        y1 = min(y1, floor(center + period / 4) + 1)
    return (x0, y0, x1, y1), centers


def tight_box(blocks):
    """blocks 依次给出 (绝对 x, 绝对 y, 二维 alpha)。全空返回 None。"""
    result = None
    for x, y, alpha in blocks:
        valid = alpha > 0
        rows = np.flatnonzero(valid.any(axis=1))
        if rows.size:
            cols = np.flatnonzero(valid.any(axis=0))
            box = (x + cols[0], y + rows[0], x + cols[-1] + 1, y + rows[-1] + 1)
            if result is None:
                result = box
            else:
                result = (min(result[0], box[0]), min(result[1], box[1]),
                          max(result[2], box[2]), max(result[3], box[3]))
    return None if result is None else tuple(map(int, result))


def duplicate_cut(alpha, period):
    """可选。输入为包含所有展开列的行带。每行每经度保留最大 alpha。"""
    if period <= 0:
        raise ValueError("invalid period")
    height, width = alpha.shape
    cut = np.zeros(alpha.shape, dtype=bool)
    rows = np.arange(height)
    for residue in range(max(0, min(period, width - period))):
        cols = np.arange(residue, width, period)
        order = np.argsort(abs(2 * cols - (width - 1)), kind="stable")
        cols = cols[order]
        copies = alpha[:, cols]
        remove = copies > 0
        remove[rows, np.argmax(copies, axis=1)] = False
        cut[:, cols] = remove
    return cut


def selftest():
    def yaw(a):
        s, c = sin(a), cos(a)
        return [[c, 0, -s], [0, 1, 0], [s, 0, c]]

    p, ref_h, f = 120, 100, 40
    sizes = [(112, 48)] * 4
    rotations = np.array([yaw(a) for a in (0, pi / 2, pi, -pi / 2)])

    # 真实覆盖超过一周。用同一绝对网格多渲染一圈边框作对照。
    for k1, k2 in ((0, 0), (-0.085, 0.01), (-0.3, 0)):
        box, centers = canvas(sizes, rotations, f, k1, k2, p, ref_h)
        x0, y0, x1, y1 = box
        if k1 == 0:
            assert x1 - x0 >= p + 6
        margin = 5
        gx = np.arange(x0 - margin, x1 + margin)
        gy = np.arange(y0 - margin, y1 + margin)
        lon = (gx - (p - 1) * 0.5) * (TAU / p)
        trig_lon = (gx % p - (p - 1) * 0.5) * (TAU / p)
        lat = np.arctan(np.sinh((gy - (ref_h - 1) * 0.5) * (TAU / p)))
        cos_lat = np.cos(lat)[:, None]
        rays = np.stack((cos_lat * np.sin(trig_lon),
                         np.broadcast_to(np.sin(lat)[:, None], (len(gy), len(gx))),
                         cos_lat * np.cos(trig_lon)), axis=-1)
        valid = np.zeros(rays.shape[:2], dtype=bool)
        for (w, h), r, center in zip(sizes, rotations, centers):
            camera = rays @ r.T
            forward = camera[..., 2] > 0
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                u, v = np.moveaxis(camera[..., :2] / camera[..., 2, None], -1, 0)
                radius2 = u*u + v*v
                gain = 1 + radius2 * (k1 + k2 * radius2)
                delta = lon - center
                valid |= (forward & (delta >= -pi) & (delta < pi)
                          & (radius2 <= _turn2(k1, k2))
                          & (abs(f * u * gain) < (w + 1) / 2)
                          & (abs(f * v * gain) < (h + 1) / 2))
        inner = valid[margin:-margin, margin:-margin]
        assert inner.any() and np.count_nonzero(inner) == np.count_nonzero(valid)
        split = inner.shape[0] // 2
        assert tight_box([(gx[0], gy[0], valid)]) == tight_box([
            (x0, y0, inner[:split]), (x0, y0 + split, inner[split:]),
        ])

    alpha = np.zeros((2, 13), dtype=np.uint8)
    alpha[0, [0, 4, 8, 12]] = [1, 7, 7, 2]
    alpha[1, 12] = 255
    alpha[duplicate_cut(alpha, 4)] = 0
    assert np.array_equal(np.argwhere(alpha), [[0, 4], [1, 12]])
    assert tight_box([(17, -4, alpha)]) == (21, -4, 30, -2)
    assert tight_box([(0, 0, np.zeros((2, 3)))]) is None

    pole = np.array([[[1, 0, 0], [0, 0, -1], [0, 1, 0]]])
    try:
        canvas([(32, 24)], pole, f, 0, 0, p, ref_h)
    except ValueError as exc:
        assert "pole" in str(exc)
    else:
        raise AssertionError("Mercator accepted an unbounded footprint")
    eq, centers = canvas([(32, 24)], pole, f, 0, 0, p, ref_h,
                         mode="equirect", periodic=True)
    assert eq[0] == 0 and eq[2] == p and centers is None
    assert canvas([], [], f, 0, 0, p, ref_h, mode="stereo",
                  fixed_wh=(73, 51)) == ((0, 0, 73, 51), None)
    print("canvas boundary selftest passed")

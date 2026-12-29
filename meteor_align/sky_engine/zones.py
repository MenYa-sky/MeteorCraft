"""Fit separate sky and ground rotations with a shared camera anchor."""

from heapq import heappop, heappush
from typing import NamedTuple

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


class _Edge(NamedTuple):
    i: int
    j: int
    rotation: np.ndarray  # Camera j to camera i.
    information: np.ndarray
    weight: float
    tolerance: float


def _mask_probability(mask, xy, size):
    w, h = size
    mh, mw = mask.shape
    x = np.clip((xy[:, 0] + 0.5) * mw / w - 0.5, 0, mw - 1)
    y = np.clip((xy[:, 1] + 0.5) * mh / h - 0.5, 0, mh - 1)
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, mw - 1), np.minimum(y0 + 1, mh - 1)
    dx, dy = x - x0, y - y0
    top = mask[y0, x0] * (1 - dx) + mask[y0, x1] * dx
    bottom = mask[y1, x0] * (1 - dx) + mask[y1, x1] * dx
    return top * (1 - dy) + bottom * dy


def _rays(xy, size, f, k1, k2, limit):
    p = (xy - (np.asarray(size) - 1) / 2) / f
    rd = np.linalg.norm(p, axis=1)

    def distort(r):
        t = r * r
        return r * (1 + t * (k1 + t * k2))

    lo = np.zeros_like(rd)
    hi = np.full_like(rd, limit) if np.isfinite(limit) else np.maximum(rd, 1)
    if not np.isfinite(limit):
        for _ in range(12):
            short = distort(hi) < rd
            if not short.any():
                break
            hi[short] *= 2

    r = np.minimum(rd, hi)
    for _ in range(16):
        err = distort(r) - rd
        moving = np.abs(err) > 1e-9 * (1 + rd)
        if not moving.any():
            break
        lo = np.where(moving & (err < 0), r, lo)
        hi = np.where(moving & (err > 0), r, hi)
        t = r * r
        slope = 1 + t * (3 * k1 + t * 5 * k2)
        trial = r - err / np.maximum(slope, 1e-12)
        step = np.where((trial > lo) & (trial < hi), trial, (lo + hi) / 2)
        r = np.where(moving, step, r)

    valid = np.abs(distort(r) - rd) <= 1e-6 * (1 + rd)
    scale = np.divide(r, rd, out=np.ones_like(rd), where=rd > 0)
    rays = np.column_stack((p * scale[:, None], np.ones(len(p))))
    return rays / np.linalg.norm(rays, axis=1)[:, None], valid


def _wahba(a, b, weights):
    u, _, vt = np.linalg.svd(np.swapaxes(a * weights[..., None], -1, -2) @ b)
    u[..., :, -1] *= np.expand_dims(np.linalg.det(u @ vt), -1)
    return u @ vt


def _fit_edge(i, j, a, b, confidence, base, f, rng):
    if len(a) < 12:
        return None

    gate2 = 4.0**2

    def error2(m):
        delta = a - b @ np.swapaxes(m, -1, -2)
        return (f * f) * np.sum(delta * delta, axis=-1)

    def best(candidates):
        errors = error2(candidates)
        score = np.maximum(0, 1 - errors / gate2) @ confidence
        index = np.argmax(score)
        return candidates[index], errors[index]

    m, d2 = best(np.stack((_wahba(a, b, confidence), base[i].T @ base[j])))
    if np.count_nonzero(d2 < gate2) < 0.8 * len(a):
        sample = rng.integers(len(a), size=(48, 3))
        hypotheses = _wahba(a[sample], b[sample], confidence[sample])
        m, d2 = best(np.concatenate((m[None], hypotheses)))

    minimum = max(12, int(np.ceil(0.4 * len(a))))
    for attempt in range(4):
        keep = d2 < gate2
        if np.count_nonzero(keep) < minimum:
            return None
        if attempt < 3:
            weights = confidence * np.maximum(0, 1 - d2 / gate2) ** 2
            m = _wahba(a, b, weights)
            d2 = error2(m)

    count = int(np.count_nonzero(keep))
    weights = confidence[keep]
    aa = a[keep]
    information = np.eye(3) - ((aa * weights[:, None]).T @ aa) / weights.sum()
    if np.linalg.eigvalsh(information)[0] < 0.002:
        return None
    median = float(np.sqrt(np.median(d2[keep])))
    weight = min(count, 64) * (count / len(a)) / (1 + median * median)
    return _Edge(i, j, m, information, weight, 2.5 + median)


def _graph(n, edges, keep=None):
    graph = [[] for _ in range(n)]
    for k, edge in enumerate(edges):
        if keep is None or keep[k]:
            graph[edge.i].append((edge.j, k))
            graph[edge.j].append((edge.i, k))
    return graph


def _reachable(graph, root):
    seen, stack = {root}, [root]
    while stack:
        for other, _ in graph[stack.pop()]:
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return seen


def _coverage(graph):
    counts = np.zeros(len(graph), dtype=int)
    for i in range(len(graph)):
        if counts[i] == 0:
            component = _reachable(graph, i)
            counts[list(component)] = len(component)
    return counts


def _solve(base, edges, anchor, f):
    info = {"edges": len(edges), "connected": 0, "refined": 0}
    if anchor is None:
        return base.copy(), dict(info, status="insufficient_evidence")

    n = len(base)
    component = _reachable(_graph(n, edges), anchor)
    if len(component) == 1:
        status = "disconnected" if edges else "insufficient_evidence"
        return base.copy(), dict(info, status=status)

    info["connected"] = len(component)
    edges = [e for e in edges if e.i in component and e.j in component]
    graph = _graph(n, edges)
    i = np.array([e.i for e in edges])
    j = np.array([e.j for e in edges])
    rel = np.stack([e.rotation for e in edges])
    shape = np.stack([e.information for e in edges])
    weight = np.array([e.weight for e in edges])
    tol = np.array([e.tolerance for e in edges])

    def evaluate(poses):
        pi, pj = poses[i], poses[j]
        q = Rotation.from_matrix(pi @ rel @ pj.transpose(0, 2, 1)).as_rotvec()
        w = pi @ shape @ pi.transpose(0, 2, 1)
        err2 = f * f * np.maximum(0, np.einsum("ei,eij,ej->e", q, w, q))
        scale = np.sqrt(1 + err2 / (tol * tol))
        cost = np.dot(weight, 2 * err2 / (1 + scale)) / weight.sum()
        return cost, q, w, scale

    # A strong-edge spanning tree supplies a start even for large drift.
    tree = base.copy()
    known, heap = {anchor}, []
    priority = weight * np.sqrt(np.linalg.eigvalsh(shape)[:, 0])
    for _, k in graph[anchor]:
        heappush(heap, (-priority[k], k, anchor))
    while heap:
        _, k, src = heappop(heap)
        edge = edges[k]
        dst = edge.j if src == edge.i else edge.i
        if dst in known:
            continue
        tree[dst] = tree[src] @ (edge.rotation if src == edge.i else edge.rotation.T)
        known.add(dst)
        for other, next_k in graph[dst]:
            if other not in known:
                heappush(heap, (-priority[next_k], next_k, dst))

    before = evaluate(base)
    start = evaluate(tree)
    poses, state = (tree, start) if start[0] < before[0] else (base.copy(), before)
    xyz = np.arange(3)
    free = (3 * np.array(sorted(component - {anchor}))[:, None] + xyz).ravel()
    ii, jj = 3 * i[:, None] + xyz, 3 * j[:, None] + xyz
    blocks = (4 * len(edges), 3, 3)
    rows = np.broadcast_to(np.concatenate((ii, jj, ii, jj))[:, :, None], blocks)
    cols = np.broadcast_to(np.concatenate((ii, jj, jj, ii))[:, None, :], blocks)
    row_col = (rows.ravel(), cols.ravel())

    for _ in range(12):
        cost, q, w, scale = state
        w = w * (weight / scale)[:, None, None]
        matrix = coo_matrix(
            (np.concatenate((w, w, -w, -w)).ravel(), row_col),
            shape=(3 * n, 3 * n),
        ).tocsr()[free][:, free]
        rhs = np.zeros((n, 3))
        force = np.einsum("eij,ej->ei", w, q)
        np.add.at(rhs, i, -force)
        np.add.at(rhs, j, force)
        step = np.zeros((n, 3))
        step.ravel()[free] = spsolve(matrix + 1e-8 * eye(len(free)), rhs.ravel()[free])
        largest = np.linalg.norm(step, axis=1).max()
        if not np.isfinite(largest) or largest < 1e-6:
            break
        step *= min(1, 0.25 / largest)
        for fraction in (1, 0.5, 0.25, 0.125):
            trial = Rotation.from_rotvec(fraction * step).as_matrix() @ poses
            trial_state = evaluate(trial)
            if trial_state[0] < cost:
                poses, state = trial, trial_state
                break
        else:
            break

    compatible = state[3] <= np.sqrt(2)
    trusted = _reachable(_graph(n, edges, compatible), anchor) - {anchor}
    result = base.copy()
    indices = sorted(trusted)
    result[indices] = poses[indices]
    after = evaluate(result)[0]
    if not trusted or before[0] - after <= max(0.02, 0.01 * before[0]):
        return base.copy(), dict(info, status="kept_base")

    changed = int(np.count_nonzero(
        np.linalg.norm(result - base, axis=(1, 2)) > 1e-6
    ))
    return result, dict(info, status="refined", refined=changed)


def refine(sizes, focal, pairs, R, f, k1, k2, masks):
    """Return sky rotations, ground rotations and JSON-serializable diagnostics."""
    base = np.asarray(R, dtype=np.float64)
    edges = {"sky": [], "ground": []}
    n = len(base)
    if np.isfinite([f, k1, k2]).all() and f > 0 and masks is not None:
        roots = np.roots([5 * k2, 3 * k1, 1])
        limit = min(
            (float(np.sqrt(r.real)) for r in roots if r.real > 0 and abs(r.imag) < 1e-12),
            default=np.inf,
        )
        masks = [None if m is None else np.asarray(m) for m in masks]
        rng = np.random.default_rng(2713)
        for i, j, x, y in pairs:
            if i == j or not (0 <= i < n and 0 <= j < n):
                continue
            if max(i, j) >= len(masks):
                continue
            mi, mj = masks[i], masks[j]
            if mi is None or mj is None or mi.ndim != 2 or mj.ndim != 2:
                continue
            if not mi.size or not mj.size:
                continue
            x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
            si, sj = np.asarray(sizes[i]), np.asarray(sizes[j])
            inside = np.all(
                (x >= -0.5) & (x < si - 0.5) & (y >= -0.5) & (y < sj - 0.5),
                axis=1,
            )
            x, y = x[inside], y[inside]
            pi = _mask_probability(mi, x, si)
            pj = _mask_probability(mj, y, sj)
            probabilities = (
                ("sky", np.minimum(pi, pj)),
                ("ground", 1 - np.maximum(pi, pj)),
            )
            for zone, probability in probabilities:
                ids = np.flatnonzero(probability >= 0.72)
                if len(ids) < 12:
                    continue
                if len(ids) > 256:
                    ids = ids[np.linspace(0, len(ids) - 1, 256, dtype=int)]
                a, va = _rays(x[ids], si, f, k1, k2, limit)
                b, vb = _rays(y[ids], sj, f, k1, k2, limit)
                valid = va & vb
                edge = _fit_edge(
                    i, j, a[valid], b[valid], probability[ids][valid], base, f, rng
                )
                if edge is not None:
                    edges[zone].append(edge)

    sky_graph = _graph(n, edges["sky"])
    ground_graph = _graph(n, edges["ground"])
    sky_count, ground_count = _coverage(sky_graph), _coverage(ground_graph)
    anchor = None
    if edges["sky"] or edges["ground"]:
        anchor = max(
            range(n),
            key=lambda i: (
                min(sky_count[i], ground_count[i]),
                sky_count[i] + ground_count[i],
                len(sky_graph[i]) + len(ground_graph[i]),
                -i,
            ),
        )

    sky, sky_info = _solve(base, edges["sky"], anchor, f)
    ground, ground_info = _solve(base, edges["ground"], anchor, f)
    return sky, ground, {"anchor": anchor, "sky": sky_info, "ground": ground_info}

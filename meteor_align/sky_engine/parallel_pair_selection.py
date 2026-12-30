"""MeteorCraft 图像对预筛与补搜。"""

from .parallel import bounded
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class _Components:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        i, j = self.find(i), self.find(j)
        if i == j:
            return False
        self.parent[j] = i
        return True


def _sample(n, limit):
    count = min(n, limit)
    return np.arange(count, dtype=np.intp) * n // max(1, count)


def _sift_votes(frames):
    n = len(frames)
    parts = [f.descriptors[_sample(len(f.descriptors), 960)] for f in frames]
    owner = np.repeat(np.arange(n), [len(part) for part in parts])
    votes = np.zeros(n * n)
    if not len(owner):
        return votes

    descriptors = np.concatenate(parts).astype(np.float32, copy=False)
    size, dimensions = descriptors.shape
    rng = np.random.default_rng(317)
    projected = descriptors @ rng.standard_normal((dimensions, 56), dtype=np.float32)
    projected -= np.median(projected, axis=0)
    bits = 1 << np.arange(14, dtype=np.int32)

    # 全局倒排桶限制桶内候选，再检查原始 RootSIFT 相似度。
    import ctypes as ct
    from pathlib import Path
    codes=np.ascontiguousarray([(projected[:, start:start + 14] > 0) @ bits for start in range(0,56,14)],dtype=np.int32)
    owner=np.ascontiguousarray(owner,np.int64)
    func=ct.CDLL(str(Path(__file__).with_name('mc_feature_index.dll'))).buckets
    func.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int]
    # at most four slices of n*27/2 usable candidates before deduplication
    dest=np.empty(size*54,np.int64)
    count=func(size,codes.ctypes.data,owner.ctypes.data,dest.ctypes.data,len(dest))
    if count<0: raise RuntimeError("descriptor index failed")
    keys=dest[:count]
    if not count:return votes
    matches = []
    for start in range(0, len(keys), 8192):
        a, b = np.divmod(keys[start:start + 8192], size)
        similarity = np.einsum("ij,ij->i", descriptors[a], descriptors[b])
        keep = similarity > 0.85
        if np.any(keep):
            matches.append((a[keep], b[keep], similarity[keep]))
    if not matches:
        return votes

    a, b, similarity = (np.concatenate(column) for column in zip(*matches))
    ab, ba = a * n + owner[b], b * n + owner[a]
    best = np.zeros(size * n, dtype=np.float32)
    np.maximum.at(best, ab, similarity)
    np.maximum.at(best, ba, similarity)
    mutual = (similarity == best[ab]) & (similarity == best[ba])
    a, b, similarity = a[mutual], b[mutual], similarity[mutual]
    frequency = np.bincount(np.r_[a, b], minlength=size)
    weight = ((similarity - 0.85) / 0.15) ** 2
    weight /= np.sqrt(np.maximum(1.0, np.maximum(frequency[a], frequency[b]) / 4))
    return np.bincount(owner[a] * n + owner[b], weights=weight, minlength=n * n)


def _star_triangles(frame, min_side):
    triangles = np.asarray(frame.triangles, dtype=np.intp).reshape(-1, 3)
    rays = np.asarray(frame.rays)
    stars = np.asarray(frame.stars)
    stars = np.flatnonzero(stars) if stars.dtype == bool else stars.astype(np.intp)
    if len(rays) == len(stars) and len(rays) != len(frame.points):
        lookup = np.full(len(frame.points), -1, dtype=np.intp)
        lookup[stars] = np.arange(len(stars))
        triangles = lookup[triangles]
        triangles = triangles[np.all(triangles >= 0, axis=1)]

    triangles = np.unique(np.sort(triangles, axis=1), axis=0)
    vertices = rays[triangles]
    sides = np.linalg.norm(vertices[:, [1, 2, 0]] - vertices[:, [2, 0, 1]], axis=2)
    order = np.argsort(sides, axis=1)
    sides = np.take_along_axis(sides, order, axis=1)
    keep = (
        (sides[:, 0] >= min_side)
        & (sides[:, 1] > 1.02 * sides[:, 0])
        & (sides[:, 2] > 1.02 * sides[:, 1])
        & (sides[:, 0] + sides[:, 1] > 1.04 * sides[:, 2])
    )
    triangles = np.take_along_axis(triangles[keep], order[keep], axis=1)
    sides = sides[keep]
    sample = _sample(len(triangles), 3000)
    triangles, sides = triangles[sample], sides[sample]

    axis, second = rays[triangles[:, 0]], rays[triangles[:, 1]]
    normal = np.cross(axis, second)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    basis = np.stack((axis, np.cross(normal, axis), normal), axis=2)
    return np.log(sides), basis, triangles[:, 0]


def _anchor_counts(keys, anchors):
    stride = int(anchors.max()) + 1
    unique = np.unique(keys * stride + anchors)
    return np.unique(unique // stride, return_counts=True)


def _star_votes(frames, focal):
    n = len(frames)
    votes = np.zeros(n * n)
    min_side = max(0.006, 6.0 / float(focal))
    parts = [_star_triangles(frame, min_side) for frame in frames]
    sizes = [len(part[0]) for part in parts]
    owner = np.repeat(np.arange(n), sizes)
    if not len(owner):
        return votes

    features, basis, anchors = (np.concatenate(column) for column in zip(*parts))
    offsets = np.cumsum([0, *sizes[:-1]])
    queries = np.concatenate([o + _sample(s, 224) for o, s in zip(offsets, sizes)])
    _, neighbors = cKDTree(features).query( features[queries], k=24, distance_upper_bound=0.13,workers=bounded(3))
    a, b = np.repeat(queries, 24), neighbors.ravel()
    valid = b < len(owner)
    a, b = a[valid], b[valid]
    different = owner[a] != owner[b]
    a, b = a[different], b[different]
    if not len(a):
        return votes

    size = len(owner)
    keys = np.unique(np.minimum(a, b) * size + np.maximum(a, b))
    a, b = np.divmod(keys, size)
    pair = owner[a] * n + owner[b]
    matrices = basis[b] @ basis[a].transpose(0, 2, 1)
    rotations = Rotation.from_matrix(matrices).as_rotvec()

    # 同一旋转需得到双方多颗不同锚星支持。
    for offset in (0.0, 0.5):
        x, y, z = (np.floor(rotations / 0.10 + offset).astype(np.int64) + 32).T
        keys = ((pair * 64 + x) * 64 + y) * 64 + z
        bins, left = _anchor_counts(keys, anchors[a])
        _, right = _anchor_counts(keys, anchors[b])
        support = np.maximum(0, np.minimum(left, right) - 2)
        np.maximum.at(votes, bins // (64 ** 3), support)
    return votes


def select(frames, focal):
    """返回按可靠度排序的首批图像对和候补图像对。"""
    n = len(frames)
    if n < 2:
        return [], []

    from .parallel import preview_pool
    with preview_pool(1) as pool:
        ticket=pool.submit(_sift_votes,frames)
        stars = np.log1p(_star_votes(frames, focal))
        sift = np.log1p(ticket.result())
    evidence = np.maximum(sift, stars) + 0.25 * np.minimum(sift, stars)

    def reliability(pair):
        i, j = pair
        return evidence[i * n + j] + 0.10 / (j - i)

    ranked = sorted(
        ((i, j) for i in range(n) for j in range(i + 1, n)),
        key=reliability,
        reverse=True,
    )
    budget = min(len(ranked), 4 * n)
    if budget == len(ranked):
        return ranked, []

    selected = set()
    seen = [0] * n
    components = _Components(n)
    for i, j in ranked:
        if seen[i] < 3 or seen[j] < 3:
            selected.add((i, j))
            components.join(i, j)
        seen[i] += 1
        seen[j] += 1

    for i, j in ranked:
        if components.join(i, j):
            selected.add((i, j))

    for pair in ranked:
        if len(selected) >= budget:
            break
        selected.add(pair)

    return (
        [pair for pair in ranked if pair in selected],
        [pair for pair in ranked if pair not in selected],
    )


def rescue(n, good, reserve):
    """挑选一批候补。下一轮调用前从 reserve 移除本轮已尝试的对。"""
    edges = {tuple(sorted(pair)) for pair in good}
    pool = list(dict.fromkeys(pair for pair in reserve if pair not in edges))
    if not pool or n < 2:
        return []

    graph = [[] for _ in range(n)]
    components = _Components(n)
    for i, j in edges:
        graph[i].append(j)
        graph[j].append(i)
        components.join(i, j)
    labels = [components.find(i) for i in range(n)]

    entered, low, exited = [-1] * n, [-1] * n, [-1] * n
    bridges = []
    timer = 0

    def visit(i, parent):
        nonlocal timer
        entered[i] = low[i] = timer
        timer += 1
        for j in graph[i]:
            if j == parent:
                continue
            if entered[j] >= 0:
                low[i] = min(low[i], entered[j])
                continue
            visit(j, i)
            low[i] = min(low[i], low[j])
            if low[j] > entered[i]:
                bridges.append(j)
        exited[i] = timer

    for i in range(n):
        if entered[i] < 0:
            visit(i, -1)

    cross = [(i, j) for i, j in pool if labels[i] != labels[j]]
    chosen = {(i, j) for i, j in cross if components.join(i, j)}
    needs = []
    for label in sorted(set(labels)):
        needs.append([p for p in cross if label in (labels[p[0]], labels[p[1]])][:4])
    for child in bridges:
        start, stop = entered[child], exited[child]
        label = labels[child]
        needs.append([
            (i, j) for i, j in pool
            if labels[i] == labels[j] == label
            and ((start <= entered[i] < stop) != (start <= entered[j] < stop))
        ][:2])
    for i, neighbors in enumerate(graph):
        if len(neighbors) < 2:
            needs.append([pair for pair in pool if i in pair][:4])

    budget = min(len(pool), max(6, 2 * n))
    for rank in range(4):
        for choices in needs:
            if len(chosen) >= budget:
                return [pair for pair in pool if pair in chosen]
            if rank < len(choices):
                chosen.add(choices[rank])
    return [pair for pair in pool if pair in chosen]

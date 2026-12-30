from .orb_cl import BatchBest2

from .parallel import preview_pool
from .preview_renderer import I, P, ct, cv2, image, lib, now, np


def hybrid(ps, edges,prepared=None,prime=False,*,extract_workers=3,sources=None):
    ps, edges = list(ps), list(edges)
    dll = lib("mc_orb_features.dll")
    dll.extract.argtypes, dll.extract.restype = [P, I, I, I, ct.POINTER(I)], P
    dll.points.argtypes, dll.points.restype = [P, P, I], I
    dll.verify.argtypes, dll.verify.restype = [P, P, P, I, P], I
    dll.release.argtypes, dll.release.restype = [P], None

    theta = np.arange(16, dtype=np.float32) * (2 * np.pi / 16)
    radii = np.array([2.5, 5, 8.5, 13, 18], np.float32)
    directions = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    offsets = (radii[:, None, None] * directions).reshape(1, 80, 2)
    rng = np.random.default_rng(1221)
    first = rng.integers(80, size=256)
    second = (first + rng.integers(1, 80, size=256)) % 80
    handles = [None] * len(ps)

    def describe(gray, xy):
        if not len(xy):
            return (np.empty((0, 32), np.uint8),)
        smooth = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 1.0)
        views = []
        for scale, turns in ((1.0, range(16)), (0.8, (0,)), (1.25, (0,))):
            grid = xy[:, None, :] + offsets * np.float32(scale)
            samples = cv2.remap(smooth, grid, None, cv2.INTER_LINEAR)
            rings = samples.reshape(-1, 5, 16)
            for turn in turns:
                rotated = np.roll(rings, turn, axis=2).reshape(-1, 80)
                views.append(np.packbits(rotated[:, first] < rotated[:, second], axis=1))
        return tuple(views)

    def extract(item):
        index, path = item
        rgb=image(path)
        if sources is not None:sources[path]=rgb
        source = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        height, width = source.shape
        w, h = max(1, width // 2), max(1, height // 2)
        reduced = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(reduced)
        n = I()
        obj = dll.extract(gray.ctypes.data, w, h, 30000, ct.byref(n))
        handles[index] = obj
        if not obj or n.value < 0:
            raise RuntimeError(("extract", index, n.value))
        xy = np.empty((n.value, 2), np.float32)
        if dll.points(obj, xy.ctypes.data, len(xy)) != len(xy):
            raise RuntimeError(("points", index))
        x, y = xy.astype(np.int32).T
        inside = (x >= 24) & (x < w - 24) & (y >= 24) & (y < h - 24)
        ids = np.flatnonzero(inside)
        if len(ids):
            score = cv2.cornerHarris(gray, 5, 3, 0.04)
            ids = ids[np.argsort(-score[y[ids], x[ids]], kind="stable")]
            tile = (y[ids] * 6 // h) * 8 + x[ids] * 8 // w
            spread = np.concatenate([ids[tile == cell][:28] for cell in range(48)])
            unused = np.ones(len(xy), dtype=bool)
            unused[spread] = False
            ids = np.concatenate((spread, ids[unused[ids]]))[:1350]
        return ids, describe(gray, xy[ids]), np.array([width / w, height / h])

    def candidates(view_hits, ratio):
        hits = np.stack(view_hits, axis=1)
        indices = hits[:, :, :2].reshape(len(hits), -1)
        distances = hits[:, :, 2:].reshape(len(hits), -1)
        rows = np.arange(len(hits))
        best = distances.argmin(axis=1)
        dest = indices[rows, best]
        d1 = distances[rows, best]
        d2 = np.where(indices != dest[:, None], distances, 257).min(axis=1)
        rows = rows[(d1 <= 90) & (d1 < ratio * d2)]
        quality = d1[rows] / d2[rows]
        rows = rows[np.lexsort((d1[rows], quality))]
        _, keep = np.unique(dest[rows], return_index=True)
        rows = rows[np.sort(keep)]
        return rows, dest[rows]

    def pair(index, fallback, view_hits):
        i, j = edges[index]
        a, desc_a, scale_a = features[i]
        b, desc_b, scale_b = features[j]
        if min(len(a), len(b)) < 8:
            return i, j, 0, None
        u, v = candidates(view_hits, 0.88 if fallback else 0.86)
        if len(u) < 8:
            return i, j, 0, None
        ids = np.column_stack((a[u], b[v])).astype(np.int32)
        buf = np.empty((len(ids), 4), np.float32)
        n = dll.verify(handles[i], handles[j], ids.ctypes.data, len(ids), buf.ctypes.data)
        if not 0 <= n <= len(ids):
            raise RuntimeError(("verify", (i, j), n))
        if n < 8:
            return i, j, n, None
        p = (buf[:n, :2] + 0.5) * scale_a - 0.5
        q = (buf[:n, 2:] + 0.5) * scale_b - 0.5
        matrix, mask = cv2.findHomography(p, q, cv2.RANSAC, 5, maxIters=600)
        if matrix is None or mask is None or mask.sum() < 8:
            return i, j, n, None
        keep = mask.ravel().astype(bool)
        p, q = p[keep], q[keep]
        if any(len(np.unique(x, axis=0)) < 8 or np.linalg.norm(np.ptp(x, axis=0)) < 80
               for x in (p, q)):
            return i, j, n, None
        return i, j, n, (i, j, p, q)

    if prime:
        try:
            with preview_pool(max_workers=extract_workers) as pool:
                features = list(pool.map(extract, enumerate(ps)))
        except BaseException:
            _release_handles(dll, handles)
            raise
        start=now()
        ready=BatchBest2(features)
        return features, handles, ready, now()-start
    parent = list(range(len(ps)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    start = now()
    try:
        with preview_pool(5) as pool:
            if prepared is None:features = list(pool.map(extract, enumerate(ps)))
            else:features,handles,ready_batch,device_seconds = prepared.result()
            matched_at = now()
            with (ready_batch if prepared is not None else BatchBest2(features)) as matcher:
                ready=now()
                batches=[]
                def match_batch(batch, fallback=False):
                    jobs = []
                    counts = []
                    for k in batch:
                        i, j = edges[k]
                        a, _, _ = features[i]
                        b, desc_b, _ = features[j]
                        count = 0
                        if min(len(a), len(b)) >= 8:
                            count = len(desc_b) if fallback else 1
                            jobs.extend(((i, 0), (j, view)) for view in range(count))
                        counts.append(count)

                    t=now();scored=iter(matcher.match(jobs));batches.append((len(jobs),now()-t))
                    work = [(k, tuple(next(scored) for _ in range(count)))
                            for k, count in zip(batch, counts)]
                    return list(pool.map(lambda item: pair(item[0], fallback, item[1]), work))

                out = []
                for first in range(0, len(edges), 32):
                    out.extend(match_batch(range(first, min(first + 32, len(edges)))))
                for i, j, _, result in out:
                    if result is not None:
                        parent[root(j)] = root(i)

                pending = [k for k, (i, j, _, result) in enumerate(out)
                           if result is None and root(i) != root(j)]
                for first in range(0, len(pending), 5):
                    batch = [k for k in pending[first:first + 5]
                             if root(edges[k][0]) != root(edges[k][1])]
                    for k, value in zip(batch, match_batch(batch, True)):
                        i, j, n, result = value
                        if result is not None:
                            parent[root(j)] = root(i)
                        if result is not None or n > out[k][2]:
                            out[k] = value
                device=dict(active=matcher.gpu is not None,reason=matcher.fallback_reason,init=ready-matched_at if prepared is None else device_seconds,stall=ready-matched_at,
                            comparisons=sum(n for n,t in batches),compute=sum(t for n,t in batches),verified=matcher.verify)
    finally:
        _release_handles(dll,handles)

    pairs = [result for _, _, _, result in out if result is not None]
    connected = sum(root(i) == root(0) for i in range(len(ps)))
    return pairs, dict(device=device,extract=matched_at - start, match=now() - matched_at,
                       tried=len(edges), counts=[len(ids) for ids, _, _ in features],
                       support=len(pairs), total=sum(n for _, _, n, _ in out),
                       points=sum(len(p) for _, _, p, _ in pairs), connected=connected)

def _release_handles(dll, handles):
    for index, obj in enumerate(handles):
        if obj:
            dll.release(obj)
            handles[index] = None


def discard_prepared(prepared):
    if prepared.cancelled() or prepared.exception() is not None:
        return
    _, handles, batch, _ = prepared.result()
    batch.__exit__()
    if any(handles):
        dll = lib("mc_orb_features.dll")
        dll.release.argtypes, dll.release.restype = [P], None
        _release_handles(dll, handles)


def prepare(ps, executor, *, extract_workers=3,sources=None):
    return executor.submit(
        hybrid, ps, [], prime=True, extract_workers=extract_workers,sources=sources,
    )

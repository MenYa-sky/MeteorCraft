from .parallel import preview_pool
from itertools import combinations
import cv2; from . import fastcp; import numpy as np
def _waves(jobs, width):
    """Keep each retained OpenCV matcher exclusive to one active pair."""
    pending = list(jobs)
    while pending:
        wave, deferred = [], []
        used = set()
        for i, j in pending:
            if len(wave) < width and i not in used and j not in used:
                wave.append((i, j))
                used.update((i, j))
            else:
                deferred.append((i, j))
        yield wave
        pending = deferred


def match(paths, focal, order=None, memo=None):
    """Return ordered (i, j, xy_i, xy_j) tuples with Nx2 float64 pixel arrays."""
    focal = float(focal)
    if not np.isfinite(focal) or focal <= 0.0:
        raise ValueError("focal must be finite and positive")

    paths = list(paths)
    count = len(paths)
    if count < 2:
        return []
    if count>8:raise ValueError('small graph only')
    threads=cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        from . import cpfast as cp
        from . import sift_search as lookup
        global counters
        counters=np.zeros(3,dtype=int)
        cv2.setRNGSeed(16)
        with preview_pool(max_workers=count) as pool:
            tasks=[pool.submit(fastcp._extract,p,focal) for p in paths]
            frames=[]
            for i,t in enumerate(tasks):
                frame=t.result()
                frames.append(frame)
                if len(frame.descriptors)<2:continue
                index=cv2.flann_Index(frame.descriptors,dict(algorithm=1,trees=4))
                frame.sift_index=index
        if callable(order):order=order(frames)
        if memo is not None:
            import copy
            base=cp._star_pairs
            def star_rows(a,b):
                entry=memo.get((a.idx,b.idx))
                if entry is None:return base(a,b)
                view=copy.copy(b)
                view.pattern_index=entry
                return base(a,view)
            for j,frame in enumerate(frames):frame.idx=j
            cp._star_pairs=star_rows
        try:fastcp.prepare(frames)
        finally:
            if memo is not None:cp._star_pairs=base
        from threading import Lock
        locks={id(f.sift_index):Lock() for f in frames}
        def search(desc,index):
            with locks[id(index)]:
                return lookup.raw_neighbors(desc,index)
        previous=cp._sift_neighbors
        results=[]
        try:
            cp._sift_neighbors=search
            with preview_pool(max_workers=min(7,count)) as pool:
                for out,nums in pool.map(fastcp.counted,[(i,j,focal) for i,j in (order if isinstance(order,list) else order.result() if order is not None else combinations(range(count),2))]):
                    counters+=nums
                    if out is not None:results.append(out)
        finally:cp._sift_neighbors=previous
        return sorted(results,key=lambda pair:pair[:2])
    finally:
        cv2.setNumThreads(threads)

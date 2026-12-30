"""Bounded reverse SIFT lookup with native candidate ranking."""
import ctypes as C
import os
from pathlib import Path

import numpy as np

from . import cpfast as cp


_REFERENCE = cp._sift_pairs
_LIMIT = 360
_ROW = np.dtype([
    ("ia", np.intp),
    ("ib", np.intp),
    ("weight", np.float64),
    ("strong", np.bool_),
    ("from_stars", np.bool_),
], align=True)


def _array_arg(dtype):
    return np.ctypeslib.ndpointer(
        dtype=dtype, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED")
    )


_dll = C.CDLL(str(Path(__file__).resolve().parent / "mc_sift_search.dll"))
_rank = _dll.mc_sift_rank
_index = _array_arg(np.intp)
_ratio = _array_arg(np.float64)
_rank.argtypes = [
    _index, _ratio, _index, C.c_ssize_t,
    _index, _ratio, _index, C.c_ssize_t,
    C.c_int, _array_arg(_ROW),
]
_rank.restype = C.c_int


def _native_rank(ab, rab, ba, rba, a, b, *, strong_only=False):
    ids_a = np.require(a.sift_ids, dtype=np.intp, requirements=("C", "A")).ravel()
    ids_b = np.require(b.sift_ids, dtype=np.intp, requirements=("C", "A")).ravel()
    ab = np.require(ab, dtype=np.intp, requirements=("C", "A"))
    ba = np.require(ba, dtype=np.intp, requirements=("C", "A"))
    rab = np.require(rab, dtype=np.float64, requirements=("C", "A"))
    rba = np.require(rba, dtype=np.float64, requirements=("C", "A"))
    if not (ab.shape == rab.shape == ids_a.shape and ba.shape == rba.shape == ids_b.shape):
        raise ValueError("SIFT neighbor arrays and location IDs must have equal lengths")

    out = np.empty(_LIMIT, dtype=_ROW)
    count = _rank(
        ab, rab, ids_a, len(ab), ba, rba, ids_b, len(ba), int(strong_only), out
    )
    if count == -1:
        raise ValueError("SIFT neighbor index is out of range")
    if count == -2:
        raise MemoryError("Native SIFT ranking allocation failed")
    if not 0 <= count <= _LIMIT:
        raise RuntimeError(f"Native SIFT ranking failed with status {count}")
    return out[:count].tolist()


def sift_pairs(a, b):
    if a.sift_index is None or b.sift_index is None:
        return []

    search = cp._sift_neighbors
    ab, rab = search(a.descriptors, b.sift_index)
    nb = len(b.descriptors)
    ordered = np.empty(nb,np.intp)
    bounds = np.empty(nb,np.float64)
    m = _order(len(ab),nb,ab,rab,ordered,bounds)
    ordered = ordered[:m]
    probe = np.sort(ordered)
    if len(probe) < _LIMIT:
        ba, rba = search(b.descriptors, a.sift_index)
        return _native_rank(ab, rab, ba, rba, a, b)

    unseen_floor = np.inf
    if m >= 2*_LIMIT:
        stats[0] += 1
        ba = np.full(nb, -1, dtype=np.intp)
        rba = np.full(nb, np.inf, dtype=np.float64)
        pending = np.ones(nb, dtype=bool)

        cut = max(600,3 * m // 4)
        start = 0
        for stop in (540, cut):
            batch = np.sort(ordered[start:stop])
            ba[batch], rba[batch] = search(b.descriptors[batch], a.sift_index)
            pending[batch] = False
            start = stop

            rows = _native_rank(ab, rab, ba, rba, a, b, strong_only=True)
            if len(rows) == _LIMIT:
                worst = max(max(rab[ia], rba[ib]) for ia, ib, *_ in rows)
                if worst + 1e-12 < bounds[stop]:
                    stats[1] += 1
                    stats[2] += m - stop
                    return rows

        ba[pending], rba[pending] = search(b.descriptors[pending], a.sift_index)
        return _native_rank(ab, rab, ba, rba, a, b)

    if len(probe) == nb:
        ba, rba = search(b.descriptors, a.sift_index)
        return _native_rank(ab, rab, ba, rba, a, b)

    ba = np.full(nb, -1, dtype=np.intp)
    rba = np.full(nb, np.inf, dtype=np.float64)
    ba[probe], rba[probe] = search(b.descriptors[probe], a.sift_index)

    rows = _native_rank(ab, rab, ba, rba, a, b, strong_only=True)
    if len(rows) == _LIMIT and all(row[3] for row in rows):
        worst = max(max(rab[ia], rba[ib]) for ia, ib, *_ in rows)
        if worst + 1e-12 < unseen_floor:
            stats[1]+=1
            stats[2]+=nb-len(probe)
            return rows

    remaining = np.ones(nb, dtype=bool)
    remaining[probe] = False
    ba[remaining], rba[remaining] = search(
        b.descriptors[remaining], a.sift_index
    )
    return _native_rank(ab, rab, ba, rba, a, b)

def check_pair(a, b):
    expected = _REFERENCE(a, b)
    actual = sift_pairs(a, b)
    if actual != expected:
        raise AssertionError("SIFT candidates differ from cpfast baseline")
    return actual


def install(verify=False):
    cp._sift_pairs = check_pair if verify else sift_pairs

from threading import local

_decode = _dll.mc_sift_decode
_decode.argtypes = [
    C.c_size_t,
    np.ctypeslib.ndpointer(np.int32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED")),
    np.ctypeslib.ndpointer(np.float32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED")),
    _index,
    _ratio,
]
_decode.restype = None
_scratch = local()


def raw_neighbors(descriptors, index):
    n = len(descriptors)
    buffers = getattr(_scratch, "buffers", None)
    if buffers is None or len(buffers[0]) < n:
        buffers = (
            np.empty((n, 2), dtype=np.int32),
            np.empty((n, 2), dtype=np.float32),
        )
        _scratch.buffers = buffers

    ids, d2 = index.knnSearch(
        descriptors, 2, buffers[0][:n], buffers[1][:n], dict(checks=48)
    )
    best = np.empty(n, dtype=np.intp)
    ratio = np.empty(n, dtype=np.float64)
    _decode(n, ids, d2, best, ratio)
    return best, ratio

stats=[0,0,0]

_order=C.CDLL(str(Path(__file__).with_name('mc_match_order.dll'))).order
_order.argtypes=[C.c_int,C.c_int,_index,_ratio,_index,_ratio]
_order.restype=C.c_int

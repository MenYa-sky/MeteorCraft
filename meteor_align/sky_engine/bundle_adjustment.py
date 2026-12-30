import ctypes as C
from functools import lru_cache
from pathlib import Path

import numpy as np


def _float64(value):
    return np.require(value, dtype=np.float64, requirements=("C", "A"))


@lru_cache(maxsize=1)
def _dll():
    lib = C.CDLL(str(Path(__file__).resolve().parent / "mc_bundle_adjustment.dll"))
    flags = ("C_CONTIGUOUS", "ALIGNED")
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags=flags)
    indices = np.ctypeslib.ndpointer(dtype=np.uintp, flags=flags)
    size, double = C.c_size_t, C.c_double

    lib.mc_ba_project_v10.argtypes = [size, size, indices, double] + [doubles] * 6
    lib.mc_ba_project_v10.restype = None
    lib.mc_ba_linearize_v10.argtypes = (
        [size, size, size, indices] + [double] * 4 + [doubles] * 11
    )
    lib.mc_ba_linearize_v10.restype = None
    return lib


class NativeBA:
    def __init__(self, n, count, work_edges, focal, direction, rho0):
        self.lib = _dll()
        self.n, self.count, self.focal = n, count, focal
        self.edges = np.array(
            [(i, j, sl.start, sl.stop) for i, j, sl, _ in work_edges],
            dtype=np.uintp,
        )
        self.direction = _float64(direction)
        self.rho0 = _float64(rho0)

    def project(self, poses, rays):
        left = np.empty((self.count, 3), dtype=np.float64)
        right = np.empty_like(left)
        errors = np.empty_like(left)
        squared = np.empty(self.count, dtype=np.float64)
        self.lib.mc_ba_project_v10(
            self.count, len(self.edges), self.edges, self.focal,
            _float64(poses), _float64(rays), left, right, errors, squared,
        )
        return left, right, errors, squared

    def linearize(self, poses, params, state):
        log_f, k1, k2 = params
        dim = 3 * self.n
        normal = np.empty((dim, dim), dtype=np.float64)
        gradient = np.empty(dim, dtype=np.float64)
        self.lib.mc_ba_linearize_v10(
            self.n, self.count, len(self.edges), self.edges,
            self.focal, float(np.exp(-log_f)), float(k1), float(k2),
            _float64(poses), _float64(state.rays), _float64(state.length),
            self.direction, self.rho0, _float64(state.world_left),
            _float64(state.world_right), _float64(state.errors),
            _float64(state.squared), normal, gradient,
        )
        return normal, gradient

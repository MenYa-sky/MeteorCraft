import numpy as np; import ctypes as C; from . import rayba
from pathlib import Path
dll=C.CDLL(str(Path(__file__).with_name("mc_lens_model.dll")))
dll.rays.argtypes=[C.c_int,C.c_double,C.c_double]+[C.c_void_p]*4
dll.step.argtypes=[C.c_int,C.c_void_p,C.c_void_p]
counts=[0,0,0]
def update(a,neg):
    n=len(neg)
    rhs=np.array(neg,dtype=np.float64,order="C",copy=True)
    a=np.ascontiguousarray(a,np.float64)
    if a.shape==(n,n) and rhs.shape==(n,) and dll.step(n,a.ctypes.data,rhs.ctypes.data):
        if np.isfinite(rhs).all() and np.max(np.abs(a@rhs-neg))<1.e-9*(1+np.max(np.abs(neg))):
            counts[1]+=1
            return rhs
    counts[2]+=1
    from scipy.linalg import solve
    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import spsolve
    return spsolve(csc_matrix(a),neg) if n>=96 else solve(a,neg,assume_a="pos",check_finite=False)
def invert(lens, rho0, direction, corner0, jacobian):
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
    if jacobian:return rayba._rays(lens,rho0,direction,corner0,jacobian)
    rho=np.ascontiguousarray(rho,dtype=float)
    dr=np.ascontiguousarray(direction,dtype=float)
    ray=np.empty((len(rho),3),np.float64)
    if dr.shape!=(len(rho),2) or not dll.rays(len(rho),k1,k2,rho.ctypes.data,dr.ctypes.data,radius_grid.ctypes.data,ray.ctypes.data):
        return rayba._rays(lens,rho0,direction,corner0,jacobian)
    counts[0]+=1
    derivative=None
    t = hi * hi
    min_slope = min(1.0, 1 + t * (3 * k1 + 5 * k2 * t))
    if k2 > 0:
        t = np.clip(-3 * k1 / (10 * k2), 0, t)
        min_slope = min(min_slope, 1 + t * (3 * k1 + 5 * k2 * t))
    return ray, derivative, limit, min_slope

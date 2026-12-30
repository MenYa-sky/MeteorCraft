import ctypes as ct
import numpy as np
from pathlib import Path
import threading
dll=ct.CDLL(str(Path(__file__).with_name('mc_pair_fit.dll')))
P=ct.c_void_p
D=ct.c_double
I=ct.c_int
dll.fit_pair.argtypes=[I,P,P,P,P,P,D,D]
dll.pick.argtypes=[I,P,P,P,P,P,P,D,P]
calls=threading.local()
def pick(errors,c,ca,cb,tolerance):
    n=len(errors)
    v=[np.ascontiguousarray(a,dtype=np.float64 if i<2 else np.int64) for i,a in enumerate((errors,c.weights,c.ia,c.ib,ca,cb))]
    rows=np.empty(n,np.int64)
    assert all(a.size==n for a in v[:4]) and all(a.ndim==2 and a.shape[1]==2 for a in v[4:])
    for ids,grid in zip(v[2:4],v[4:]):
        assert not n or (ids.min()>=0 and ids.max()<len(grid))
    count=dll.pick(n,*(a.ctypes.data for a in v),tolerance,rows.ctypes.data)
    if count<0: raise MemoryError()
    calls.counter[0]+=1
    return rows[:count]

def fit(a,b,c,rows,rotation,distortion,focal,extent,scale):
    pa,pb=[np.ascontiguousarray((image.points[ids[rows]]-image.center)/focal,np.float64) for image,ids in ((a,c.ia),(b,c.ib))]
    w=np.ascontiguousarray(np.sqrt(c.weights[rows]),np.float64)
    R=np.array(rotation,dtype=np.float64,order='C',copy=True)
    d=np.array(distortion,dtype=np.float64,order='C',copy=True)
    assert R.size==9 and d.size==2 and pa.shape==pb.shape==(len(rows),2) and w.size==len(rows)
    ok=dll.fit_pair(len(rows),*(x.ctypes.data for x in (pa,pb,w,R,d)),extent,scale)
    if ok and np.isfinite(R).all() and np.isfinite(d).all() and np.all((d>=.35)&(d<=2.2)):
        calls.counter[1]+=1
        return R,d
    calls.counter[2]+=1

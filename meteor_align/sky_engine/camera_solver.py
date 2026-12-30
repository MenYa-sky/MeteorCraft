import ctypes as ct
import numpy as np
from pathlib import Path
lib=ct.CDLL(str(Path(__file__).with_name('mc_camera_solver.dll')))
P,I,D=ct.c_void_p,ct.c_int,ct.c_double
lib.linearize.argtypes=[I,P,P,P,P,P,D,P,P]
lib.linearize.restype=None
lib.countGood.argtypes=[I,P,P,P,P,P,P,D,D,D,D,P]
lib.countGood.restype=I
def accepted(sizes,pairs,s,nom):
    if not pairs:return []
    q,r,a,b=zip(*pairs)
    ends=np.cumsum([len(x) for x in a],dtype='i')
    items=[np.ascontiguousarray(u,t) for u,t in [(s['R'],float),((np.array(sizes)-1)*.5,float),(np.c_[q,r],'i'),(ends,'i'),(np.concatenate(a),float),(np.concatenate(b),float)]]
    assert items[0].shape==(len(sizes),3,3) and items[4].shape==items[5].shape==(ends[-1],2)
    assert np.min(items[2])>=0 and np.max(items[2])<len(sizes)
    hits=np.empty(len(q),'i')
    if lib.countGood(len(q),*[x.ctypes.data for x in items],s['f'],s['k1'],s['k2'],nom,hits.ctypes.data)<0:return None
    return [(i,j) for i,j,n,count in zip(q,r,hits,np.diff(ends,prepend=0)) if n>=8 and n>=.35*count]

"""Stage 2: use PTGui13-recon for the independent priority pass only.
No rejection by the binary detector alone. Full precision pairs still drive the camera fit.
"""
import ctypes as C, time
from pathlib import Path
from .parallel import preview_pool
import numpy as np, cv2
from .read13 import read as image
lib=C.CDLL(str(Path(__file__).with_name('mc_feature_match.dll')))
P,I=C.c_void_p,C.c_int
lib.extract13.argtypes=[P,I,I,I,P,P]
lib.match13.argtypes=[I,P,P,I,P,P,I,P]
lib.verify13.argtypes=[I,P,I]
def verify(n,edges):
    ids=np.ascontiguousarray(edges,np.int32).reshape(-1,2)
    return bool(lib.verify13(n,ids.ctypes.data,len(ids)))
def features(path):
    rgb=image(path)
    src=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h,w=src.shape
    gray=cv2.resize(src,(w//2,h//2),interpolation=cv2.INTER_AREA)
    gray=cv2.createCLAHE(2.,(8,8)).apply(gray)
    cap=1350
    xy=np.empty((cap,2),float)
    desc=np.empty((cap,32),np.uint8)
    n=lib.extract13(gray.ctypes.data,w//2,h//2,cap,xy.ctypes.data,desc.ctypes.data)
    if n<0:raise RuntimeError('extract13 failed')
    return xy[:n],desc[:n],np.array([w/(w//2),h/(h//2)])
def extract(ps):
    t=time.perf_counter()
    with preview_pool(3) as pool:frames=list(pool.map(features,ps))
    return frames,time.perf_counter()-t
def prepare(ps,executor,**kw):return executor.submit(extract,ps)
def discard_prepared(prepared):pass
def hybrid(ps,edges,prepared):
    frames,duration=prepared.result()
    def pair(ij):
        i,j=ij
        a,ad,sc=frames[i]
        b,bd,sd=frames[j]
        out=np.empty((min(len(a),len(b)),4),float)
        n=lib.match13(len(a),a.ctypes.data,ad.ctypes.data,len(b),b.ctypes.data,bd.ctypes.data,
                      12345+i*31+j,out.ctypes.data)
        if n<0:raise RuntimeError('match13 failed')
        if n>=6:return i,j,(out[:n,:2]+.5)*sc-.5,(out[:n,2:]+.5)*sd-.5
    t=time.perf_counter()
    with preview_pool(4) as pool:
        pairs=[p for p in pool.map(pair,edges) if p is not None]
    return pairs,dict(engine='13-recon',extract=duration,match=time.perf_counter()-t,tried=len(edges),
        support=len(pairs),counts=[len(f[0]) for f in frames],points=sum(len(p[2]) for p in pairs),
        full_graph=verify(len(ps),[p[:2] for p in pairs]))

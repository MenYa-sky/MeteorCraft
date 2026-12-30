import ctypes as ct
from pathlib import Path
import numpy as np, cv2, time, json
from .parallel import preview_pool
from itertools import combinations
from PIL import Image
here=Path(__file__).resolve().parent
P=ct.c_void_p;I=ct.c_int;D=ct.c_double
now=time.perf_counter
def lib(name):
    return ct.CDLL(str(here / name))
def image(p):
    with Image.open(p) as im:return np.array(im.convert('RGB'))
def align(ps,edges,limit=900,method='match'):
    dll=lib('mc_orb_features.dll')
    dll.extract.argtypes=[P,I,I,I,ct.POINTER(I)];dll.extract.restype=P
    m=getattr(dll,method)
    m.argtypes=[P,P,P,I];m.restype=I
    dll.release.argtypes=[P];dll.release.restype=None
    def extract(p):
        gray=cv2.cvtColor(image(p),cv2.COLOR_RGB2GRAY)
        g=cv2.createCLAHE(2.2,(8,8)).apply(gray)
        n=I()
        obj=dll.extract(g.ctypes.data,g.shape[1],g.shape[0],limit,ct.byref(n))
        return obj,n.value
    def pair(ij):
        i,j=ij
        buf=np.empty((limit,4),np.float32)
        if not features[i][0] or not features[j][0]:return i,j,0,None
        cnt=m(features[i][0],features[j][0],buf.ctypes.data,limit)
        if cnt<0 or cnt>limit:raise RuntimeError((ij,cnt))
        if cnt<8:return i,j,cnt,None
        a=buf[:cnt,:2].astype(float);b=buf[:cnt,2:].astype(float)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        H,mask=cv2.findHomography(a,b,cv2.RANSAC,4.0,maxIters=500,confidence=.995)
        if H is None or mask.sum()<8:return i,j,cnt,None
        ok=mask.ravel().astype(bool)
        if np.linalg.norm(np.ptp(a[ok],axis=0))<80:return i,j,cnt,None
        return i,j,cnt,(i,j,a[ok],b[ok])
    start=now();features=[]
    with preview_pool(5) as pool:
        try:
            for item in pool.map(extract,ps):features.append(item)
            t=now()
            vals=list(pool.map(pair,edges))
        finally:
            for feat,_ in features:
                if feat:dll.release(feat)
    pairs=[p for i,j,num,p in vals if p is not None]
    used=set([0])
    for _ in ps:
        for i,j,*_ in pairs:
            if i in used or j in used:used.update((i,j))
    return pairs,dict(extract=t-start,match=now()-t,counts=[n for _,n in features],tried=len(vals),total=sum(num for i,j,num,p in vals),support=len(pairs),points=sum(len(a) for i,j,a,b in pairs),connected=len(used))

def preview(ps,R,f,k1,k2,mode,W,H,fov,zones=None,record=False,sources=None):
    imgs=[sources[p] if sources is not None and p in sources else image(p) for p in ps]
    wh=np.array([im.shape[1::-1] for im in imgs],np.int32)
    ptrs=(P*len(ps))(*(im.ctypes.data for im in imgs))
    mats=np.ascontiguousarray(R.transpose(0,2,1),np.float64)
    out=np.zeros((H,W,4),np.uint8)
    dll=lib('mc_mercator_unrolled.dll' if mode=='unrolled' else ('mc_mercator.dll' if mode=='merc' else 'mc_preview_renderer.dll'))
    render=dll.render
    render.argtypes=[P,P,P,I,D,D,D,I,I,I,D,P,P,P,P];render.restype=I
    alts=masks=None
    records=np.zeros((H,W,10),np.float32) if record else None
    if zones:
        prob,sky,ground=zones
        mm=[cv2.resize(cv2.GaussianBlur(np.asarray(p,np.float32),(0,0),2.2),tuple(size)) for size,p in zip(wh,prob)]
        masks=(P*len(ps))(*(m.ctypes.data for m in mm))
        alts=np.ascontiguousarray(np.stack([sky,ground],axis=1).transpose(0,1,3,2),np.float64)
        assert alts.shape==(len(ps),2,3,3) and len(mm)==len(ps)
    status=render(ptrs,wh.ctypes.data,mats.ctypes.data,len(ps),f,k1,k2,dict(equi=0,stereo=1,merc=2,unrolled=2)[mode],W,H,fov,out.ctypes.data,alts.ctypes.data if zones else None,masks,records.ctypes.data if record else None)
    if status!=1:raise RuntimeError('preview '+str(status))
    return (out,records) if record else out

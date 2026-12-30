"""Isolated PT13-recon sphere matcher. All coordinates in the V14 working grid."""
import numpy as np, ctypes as C, time, os
from pathlib import Path
from scipy.spatial import cKDTree
from .parallel import preview_pool
from . import feature_matching; from . import pair_selection; from . import rough
dll=C.CDLL(str(Path(__file__).with_name('mc_spherical_match.dll')))
P=C.c_void_p;I=C.c_int;D=C.c_double
dll.binary.argtypes=[I,P,I,P,P]
dll.consensus.argtypes=[I,I,P,P,D,P]
dll.lift.argtypes=[I,P,D,D,D,D,D,P];dll.lift.restype=None
matrix=np.random.default_rng(1377).standard_normal((128,256)).astype('f')
def lift(x,c,f,k=0,b=0):
 x=np.ascontiguousarray(x,float)
 y=np.empty((len(x),3))
 dll.lift(len(x),x.ctypes.data,*c,f,k,b,y.ctypes.data)
 return y
def prepare(a,f):
 s=a.stars
 # Triangle vertices only provide seeds. Hold back the remaining, generally fainter, stars.
 reserve=np.setdiff1d(s,np.unique(a.triangles))
 idx=np.arange(min(len(a.descriptors),1050))
 desc=a.descriptors[idx]
 desc=desc-desc.mean(axis=1,keepdims=True)
 bits=np.packbits(desc@matrix>0,axis=1)
 return a,bits,lift(a.points,a.center,f),s,cKDTree(a.rays[s]) if len(s) else None,reserve
def fit(a,b):
 u,s,v=np.linalg.svd(a.T@b)
 if np.linalg.det(u@v)<0:u[:,-1]*=-1
 return u@v
def unique(x,y):
 if not len(x):return np.zeros(0,int)
 ids=np.unique(np.rint(x),axis=0,return_index=True)[1]
 return np.sort(ids[np.unique(np.rint(y[ids]),axis=0,return_index=True)[1]])
def match(args):
 i,j,fa,fb,f=args
 a,ad,ar,ai,at,ah=fa;b,bd,br,bi,bt,bh=fb
 # Best constellation seeds in each pair, avoiding a global top-k cut across unrelated photos.
 ta=tb=np.empty(0,int)
 if b.pattern_index is not None and len(a.patterns):
    dist,ids=b.pattern_index.query(a.patterns,k=1,distance_upper_bound=.07)
    order=np.flatnonzero(np.isfinite(dist))
    order=order[np.argsort(dist[order],kind='stable')[:144]]
    ta=a.triangles[order].ravel();tb=b.triangles[ids[order]].ravel()
 out=np.empty((min(len(ad),len(bd)),2),np.int32)
 cnt=dll.binary(len(ad),ad.ctypes.data,len(bd),bd.ctypes.data,out.ctypes.data)
 if cnt<0:raise RuntimeError('13 binary')
 ia=np.r_[ta,out[:cnt,0]];ib=np.r_[tb,out[:cnt,1]]
 if len(ia)<8:return
 u=ar[ia];v=br[ib]
 rot=np.empty((3,3))
 n=dll.consensus(len(u),len(ta),u.ctypes.data,v.ctypes.data,5./f,rot.ctypes.data)
 if n<0:raise RuntimeError('sphere consensus')
 if n<8:return
 err=np.linalg.norm(u@rot-v,axis=1)*f
 keep=np.flatnonzero(err<5)
 keep=keep[unique(a.points[ia[keep]],b.points[ib[keep]])]
 if len(keep)<6:return
 rot=fit(u[keep],v[keep])
 x=a.points[ia[keep]];y=b.points[ib[keep]]
 # Mutual recovery without fitting on held-back stars.
 added=0
 if at is not None and bt is not None:
    dist,dst=bt.query(ar[ai]@rot,distance_upper_bound=3.2/f)
    _,src=at.query(br[bi]@rot.T,distance_upper_bound=3.2/f)
    hits=np.flatnonzero(dst<len(bi));hits=hits[src[dst[hits]]==hits]
    la=ai[hits];lb=bi[dst[hits]]
    good=~np.isin(la,ah)&~np.isin(lb,bh)
    if np.any(good):
        extra=~np.isin(la[good],ia[keep])
        added=int(extra.sum())
        x=np.r_[x,a.points[la[good][extra]]];y=np.r_[y,b.points[lb[good][extra]]]
 ids=unique(x,y);x=x[ids];y=y[ids]
 u=lift(x,a.center,f);v=lift(y,b.center,f)
 for t in (4.,3.):
    sel=np.linalg.norm(u@rot-v,axis=1)*f<t
    if sel.sum()<9:return
    rot=fit(u[sel],v[sel])
 sel=np.linalg.norm(u@rot-v,axis=1)*f<3.
 x=x[sel];y=y[sel]
 if len(x)<10 or min(np.linalg.svd(q-q.mean(0),compute_uv=False)[1] for q in [x,y])<24:return
 if min(np.linalg.norm(np.ptp(q,axis=0)) for q in [x,y])<95:return
 # Distinct faint stars for checking the seed; these are not added to the fit.
 hold=np.empty((0,4))
 if len(ah) and len(bh):
    da,ib=cKDTree(br[bh]).query(ar[ah]@rot,distance_upper_bound=2.2/f)
    db,ia=cKDTree(ar[ah]).query(br[bh]@rot.T,distance_upper_bound=2.2/f)
    hits=np.flatnonzero(ib<len(bh));hits=hits[ia[ib[hits]]==hits]
    if len(hits):hold=np.c_[a.points[ah[hits]],b.points[bh[ib[hits]]]]
 return (i,j,x,y),hold,added

def group(n,edges):
 c=pair_selection._Components(n)
 for i,j in edges:c.join(i,j)
 return [sorted(g) for g in ({i for i in range(n) if c.find(i)==r} for r in sorted(set(c.find(i) for i in range(n))))]
def scan(frames,f,edges,reserve):
 start=time.perf_counter()
 n=len(frames)
 with preview_pool(4) as pool:
    pack=list(pool.map(lambda a:prepare(a,f),frames))
    t=time.perf_counter()
    def measure(todo):
        return [r for r in pool.map(match,[(i,j,pack[i],pack[j],f)for i,j in todo]) if r is not None]
    rows=measure(edges)
    extra=pair_selection.rescue(n,[p[:2] for p,h,c in rows],reserve)
    rescued=measure(extra)
 rows+=rescued
 pairs=[r[0] for r in rows]
 ids=[p[:2] for p in pairs]
 groups=group(n,ids)
 info=dict(engine='13-sphere',extract=t-start,match=time.perf_counter()-t,tried=len(edges)+len(extra),support=len(rows),
    points=sum(len(p[2]) for p in pairs),components=groups,full_graph=feature_matching.verify(n,ids),
    aux_edges=[[i,j,len(x),len(h)] for (i,j,x,y),h,c in rows],rescued=[p[:2] for p,h,c in rescued],
    rescueTried=len(extra),held=sum(len(h)for p,h,c in rows))
 return rows,info
def residual(x,y,i,j,centers,seed,f):
 R,fl,k1,k2=seed[:4]
 a=lift(x,centers[i],fl,k1,k2)@R[i].T
 b=lift(y,centers[j],fl,k1,k2)@R[j].T
 return np.linalg.norm(a-b,axis=1)*f
def assess(rows,seed,sizes,f):
 centers=(np.asarray(sizes)-1)*.5
 good=[];dist=[];held=[];matches=[]
 for (i,j,x,y),h,c in rows:
    d=residual(x,y,i,j,centers,seed,f)
    e=residual(h[:,:2],h[:,2:],i,j,centers,seed,f)
    if (d<2.5).sum()>=8 and (d<2.5).mean()>=.50:
        good.append((i,j));dist.extend(d);held.extend(e)
        matches.append([i,j,len(d),int((d<2.5).sum()),len(e),int((e<2.5).sum())])
 def q(a):return np.percentile(a,[50,95]).tolist() if len(a) else []
 return dict(graph=group(len(sizes),good),accepted=len(good),errors=q(dist),held=len(held),heldErrors=q(held),
             checkedHeld=int((np.asarray(held)<2.5).sum()),pairs=matches)
def seed(rows,sizes,f,info):
 if not info['full_graph']:return
 t=time.perf_counter()
 try:r=rough.solve(sizes,f,[p for p,h,c in rows])
 except (np.linalg.LinAlgError,RuntimeError,ValueError):r=None
 info['solve']=time.perf_counter()-t
 if r is None or r[4]['lens_at_bound'] or r[1]<=0 or not np.isfinite(r[0]).all() or not np.isfinite(r[1:4]).all():return
 check=assess(rows,r,sizes,f)
 info['seedQA']=check
 if len(check['graph'])==1 and check['held']>=12 and check['heldErrors'][1]<2.5:
    return r

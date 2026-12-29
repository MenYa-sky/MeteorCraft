"""Narrow field rescue, no change to the regular matching or blending algorithms."""
from .feature16 import *
from itertools import combinations

def small_fov(sizes,f):
    return bool(np.isfinite(f) and f>0 and max(np.linalg.norm(s) for s in sizes)/f<.26)
def extent(x,size):
    minor,major=spread(x,size)
    hull=cv2.convexHull(np.float32(x/np.asarray(size)))
    area=cv2.contourArea(hull)
    return (minor>=.026 and major>=.08 and area>.017 and
            len(set(map(tuple,np.floor(x/size*[9,7]).astype(int))))>=5)
def err(x,size,tgt,f,R,k1=0.,k2=0.):
    a=rays(x[:,:2],size,f,k1,k2);b=rays(x[:,2:],tgt,f,k1,k2)
    return np.linalg.norm(a@R.T-b,axis=1)*f
def assess(x,size,tgt,f):
    if len(x)<38:return None
    if not np.isfinite(x).all():return None
    # Split complete cells *before* estimating motion. Holdouts never enter bundle adjustment.
    lab=np.floor(x[:,:2]/np.asarray(size)*[13,11]).astype(int)
    hold=(lab@[5,7])%4==0
    train,test=x[~hold],x[hold]
    if min(len(train),len(test))<8:return None
    mask=hom(train,1.7)
    train=train[mask]
    if len(train)<26 or len(train)<.35*(~hold).sum():return None
    if not extent(train[:,:2],size) or not extent(train[:,2:],tgt):return None
    a=rays(train[:,:2],size,f);b=rays(train[:,2:],tgt,f)
    R=fit(a,b)
    u=err(train,size,tgt,f,R)
    if np.median(u)>1.42 or np.quantile(u,.90)>2.75:return None
    if np.arccos(np.clip(R[2,2],-1.,1.))*f < min(size)*.023:return None
    # A false crop, near-duplicate, or repeated 1-D feature is not a pose.
    if np.median(np.linalg.norm(train[:,:2]-train[:,2:],axis=1))<.03*min(size):return None
    valid=err(test,size,tgt,f,R)
    good=valid<2.5
    if good.sum()<8 or good.mean()<.55 or np.median(valid)>1.65:return None
    if len(set(map(tuple,lab[hold][good])))<3:return None
    train=train[u<3.0]
    return train[:160],test
def solve(files,sizes,f,meta):
    if not small_fov(sizes,f):raise RuntimeError('not a narrow field')
    from .narrow16 import pose
    cv2.setRNGSeed(21)
    bank=[sift(p,min(2100,max(1200,int(max(wh)))),'soft',4400) for p,wh in zip(files,sizes)]
    pairs=[];tests=[];seen=[]
    for i,j in combinations(range(len(files)),2):
        seen.append((i,j))
        x=unique(match(bank[i],bank[j],.80))
        trial=assess(x,sizes[i],sizes[j],f)
        if trial is None:continue
        train,test=trial
        pairs.append((i,j,train[:,:2].copy(),train[:,2:].copy()))
        tests.append((i,j,test))
    if not pairs:raise ValueError('长焦缺少可交叉验证的重叠')
    R,ff,a,b,stats=pose(sizes,f,pairs)
    print('tele solve',ff,a,b,stats,flush=True)
    checked=[];okay={0}
    for i,j,x in tests:
        e=err(x,sizes[i],sizes[j],ff,R[j].T@R[i],a,b)
        g=e<2.5
        checked.append(dict(edge=[i,j],total=len(x),consistent=int(g.sum()),p50=float(np.median(e)),p95_inliers=float(np.quantile(e[g],.95)) if g.any() else None))
        if g.sum()<8 or g.mean()<.50 or np.median(e)>1.65:
            raise ValueError('未通过长焦保留点复核 '+str(checked[-1]))
    for _ in sizes:
        for i,j,x in tests:
            if i in okay or j in okay:okay.update((i,j))
    if len(okay)!=len(files):raise ValueError('长焦核验未覆盖全组')
    meta.update(rounds=[dict(jobs=len(seen),weak=[],strong=len(pairs))],paircount=len(pairs),checked=seen,attempted=len(seen),tele_validation=checked)
    return pairs,dict(R=R,f=ff,k1=a,k2=b,stats=stats)

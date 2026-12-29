"""Only for rejected medium-width rectilinear sets. Never give a weak connection a free pass."""
from .feature16 import *
from itertools import combinations
from .tele16 import assess, err
from .narrow16 import pose
import hashlib
def key(b):
    if b is None:raise ValueError("缺少原片特征")
    return hashlib.sha256(b[0].tobytes()).digest()
def features(files,sizes):
    bank=[]
    for path,size in zip(files,sizes):
        cv2.setRNGSeed(21)
        bank.append(sift(path,min(2100,max(1200,int(max(size)))),'soft',4400))
    return bank
def solve(files,sizes,f,meta,banks=None):
    if not(2<=len(files)<=8 and np.isfinite(f) and f>0 and .26<=max(np.linalg.norm(wh) for wh in sizes)/f<.45):raise ValueError('超出中焦试验范围')
    bank=features(files,sizes) if banks is None else banks
    # Stable ordering of spatial samples, without using names, clocks or EXIF model.
    ids=sorted(range(len(bank)),key=lambda i:key(bank[i]))
    if len(set(key(b) for b in bank))!=len(bank):raise ValueError('重复输入')
    pairs=[];tests=[]
    for u,v in combinations(range(len(bank)),2):
        i,j=ids[u],ids[v];X,Y=bank[i],bank[j]
        cv2.setRNGSeed(21)
        a=match(X,Y,.80);b=match(Y,X,.8)[:,[2,3,0,1]]
        if not len(a) or not len(b):continue
        # Common correspondences only. Training and validation use distinct grid cells.
        reverse=set(map(tuple,b))
        x=unique(np.asarray([p for p in a if tuple(p) in reverse]).reshape(-1,4))
        outcome=assess(x,sizes[i],sizes[j],f)
        if outcome is None:continue
        train,val=outcome
        pairs.append((u,v,train[:,:2],train[:,2:]));tests.append((u,v,val))
    if not pairs:raise ValueError('中焦无独立可核的对应')
    R,ff,k,b,stats=pose([sizes[i] for i in ids],f,pairs,mid=True)
    verified=[];observed=set()
    for u,v,test in tests:
        i,j=ids[u],ids[v]
        e=err(test,sizes[i],sizes[j],ff,R[v].T@R[u],k,b)
        good=e<2.5;med=float(np.median(e))
        if good.sum()<8 or good.mean()<.55 or med>1.65:
            raise ValueError('独立留出校验未通过 '+str((i,j,med)))
        verified.append(dict(edge=[i,j],total=len(e),consistent=int(good.sum()),p50=med,p95_inliers=float(np.percentile(e[good],95))))
        observed.update([i,j])
    if observed!=set(ids):raise ValueError("透视图未完全连接")
    links=[]
    for u,v,x,y in pairs:
        i,j=ids[u],ids[v]
        links.append((i,j,x,y) if i<j else (j,i,y,x))
    seen=list(combinations(range(len(ids)),2))
    meta.update(rounds=[dict(jobs=len(seen),weak=[],strong=len(links))],paircount=len(links),checked=seen,attempted=len(seen),tele_validation=verified)
    return sorted(links,key=lambda p:p[:2]),dict(R=R[np.argsort(ids)],f=ff,k1=k,k2=b,stats=stats)

"""RAW-derived TIFF controls. No thumbnails, JPEG coordinates or old cameras.
Indices are normalized to the solver grid at pixel centres."""
from .feature16 import np, cv2, sift, unique, match, hom
from .tele16 import extent
from itertools import combinations
from .parallel import preview_pool
import time
def propose(bank):
    n=len(bank)
    if n<=12:return list(combinations(range(n),2))
    # Vote for non-adjacent partners in the feature database then rematch full descriptor sets.
    samples=[v[1][:1350] for v in bank]
    src=np.repeat(np.arange(n),[len(x) for x in samples])
    cv2.setRNGSeed(128)
    db=cv2.flann_Index(np.vstack(samples),dict(algorithm=1,trees=5))
    edges=set()
    for i,v in enumerate(samples):
        ids,dd=db.knnSearch(v,4,params=dict(checks=56))
        xx=src[ids];good=(xx!=i)&(dd<.34)
        votes=np.bincount(xx[good],minlength=n)
        for j in np.argsort(-votes)[:6]:
            if i!=j and votes[j]>=16:edges.add(tuple(sorted((i,int(j)))))
        for j in range(i+1,min(i+3,n)):edges.add((i,j))
    return sorted(edges)
def describe(files,sizes):
    def work(entry):
        path,size=entry
        cv2.setRNGSeed(21)
        return sift(path,int(np.clip(max(size),1300,2150)),'soft',4800)
    with preview_pool(max_workers=3) as pool:
        data=list(pool.map(work,zip(files,sizes)))
    if any(v is None for v in data):raise ValueError('未找到可用纹理')
    return data
def correspond(files,sizes):
    import hashlib
    bank=describe(files,sizes)
    if len({hashlib.sha256(it[0].tobytes()).digest() for it in bank})!=len(bank):raise ValueError('重复输入')
    ij=propose(bank)
    print('proposed',len(ij),flush=True)
    def one(edge):
        i,j=edge
        cv2.setRNGSeed(21)
        p=unique(match(bank[i],bank[j],.80))
        return (i,j,p) if len(p)>=38 else None
    with preview_pool(max_workers=3) as pool:
        return [v for v in pool.map(one,ij) if v is not None]
def split(p,size):
    label=np.floor((p[:,:2]+.5)/size*[13,11]).astype(int)
    val=(label@[5,7])%4==0
    return p[~val],p[val]
def edge_train(p,size):
    if len(p)<38 or not np.isfinite(p).all():return
    a,hold=split(p,size)
    m=hom(a,1.7)
    a=a[m]
    if len(a)<26 or m.mean()<.35 or not extent(a[:,:2],size) or not extent(a[:,2:],size):return
    return a,hold

"""Use only two real components. If no independent match, remain disconnected."""
from .bridge16 import *
def components(n,pairs):
    groups=[{i} for i in range(n)]
    for i,j,x,y in pairs:
        a=next(g for g in groups if i in g)
        b=next(g for g in groups if j in g)
        if a is not b:a.update(b);groups.remove(b)
    return sorted((sorted(g) for g in groups),key=len)
def bridge(files,sizes,f,pairs,meta):
    from .rayba import solve
    groups=components(len(files),pairs)
    if len(groups)!=2 or len(groups[-1])<4:raise ValueError('分量不足以独立求镜头')
    left,right=groups
    index={i:n for n,i in enumerate(right)}
    rr,ff,a,b,stats=solve([sizes[i] for i in right],f,[(index[i],index[j],x,y) for i,j,x,y in pairs if i in index and j in index])
    if not stats['optimizer_success'] or not stats['inliers_stable'] or stats['lens_at_bound'] or not (.8*f<ff<1.2*f):
        raise ValueError('分量内参不可靠')
    cv2.setRNGSeed(21)
    bank=[sift(p,1750,'soft',4400) for p in files]
    anchors=[];proofs=[];peaks={}
    meta['bridge16']=dict(groups=groups,lens=[float(ff),float(a),float(b)],attempts=len(left)*len(right),trials=proofs)
    for i in left:
        for j in right:
            z=unique(match(bank[i],bank[j],.85))
            if len(z)<6:continue
            # Use the known intrinsic model to verify a pure rotation, not an arbitrary 2D warp.
            A=rays(z[:,:2],sizes[i],ff,a,b);B=rays(z[:,2:],sizes[j],ff,a,b)
            Q=A@A.T-B@B.T
            cand=np.where((abs(Q)*ff<.22).sum(1)>=6)[0]
            if len(cand)<6:continue
            best=[]
            for v in cand:
                idx=np.flatnonzero(abs(Q[v])*ff<.22)
                if len(idx)<6:continue
                rot=fit(A[idx],B[idx])
                good=np.flatnonzero(np.linalg.norm(A@rot.T-B,axis=1)*ff<.83)
                if len(good)>len(best):best=good
            if len(best)<6:
                subset=hom(z,1.25)
                if subset.sum()<6:continue
                rot=fit(A[subset],B[subset])
                best=np.flatnonzero(np.linalg.norm(A@rot.T-B,axis=1)*ff<.83)
            if len(best)<6:continue
            points=z[best]
            if min(spread(points[:,:2],sizes[i])[0],spread(points[:,2:],sizes[j])[0])<.013:continue
            for k in (i,j):
                if k not in peaks:peaks[k]=spots(files[k])
            y,r=expand(points,peaks[i],peaks[j],sizes[i],sizes[j],ff,a,b)
            r['edge']=[i,j];proofs.append(r)
            print('bridge',i,j,r['nfit'],r['test'],flush=True)
            if (r['base'][1]>.8 or min(r['nfit'])<28 or r['test']<15 or r['test']<4*(1+max(r['control']))
                or r['spread'][0]<.028 or r['spread'][1]<.07 or r['testp95']>.43):continue
            proof=np.array(r.pop('observations'))
            anchors.append((i,j,y,proof))
    if not anchors:raise ValueError('跨组星点不足或偏移对照不通过，不能认定相机已连通')
    out=[]
    for i,j,y,h in anchors:
        out.append((i,j,y[:,:2].copy(),y[:,2:].copy()) if i<j else (j,i,y[:,2:].copy(),y[:,:2].copy()))
    def verify(s):
        R=s['R'];first=[]
        for i,j,y,x in anchors:
            sky=lambda p,k:rays(p,sizes[k],s['f'],s['k1'],s['k2'])@R[k].T
            er=np.linalg.norm(sky(x[:,:2],i)-sky(x[:,2:],j),axis=1)*s['f']
            first.append(dict(edge=[i,j],test=len(x),median=float(np.median(er)),p95=float(np.percentile(er,95)),points=x.tolist()))
            if not np.isfinite(er).all() or np.percentile(er,95)>.8:raise ValueError('跨组留出星点复核失败')
        meta['bridge16']['check']=first
    return out,verify

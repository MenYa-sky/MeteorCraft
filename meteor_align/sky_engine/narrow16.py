"""Long-focus constrained fit. Fix the angular scale and use one bounded corner correction."""
from .feature16 import rays, fit, Rotation, np
from scipy.optimize import least_squares

def pose(sizes,f,pairs,*,mid=False):
    n=len(sizes)
    if n<2 or not pairs or f<=0:raise ValueError('missing narrow-field frames')
    radii=np.linalg.norm(np.array(sizes),axis=1)*.5/f
    if max(radii)>(.225 if mid else .13) or np.ptp(radii)>1e-5:raise ValueError('inconsistent field')
    r2=max(radii)**2
    poses={0:np.eye(3)}
    for _ in range(n):
        for i,j,x,y in sorted(pairs,key=lambda p:-len(p[2])):
            if (i in poses)==(j in poses):continue
            Q=fit(rays(x,sizes[i],f),rays(y,sizes[j],f))
            if i in poses:poses[j]=poses[i]@Q.T
            else:poses[i]=poses[j]@Q
    if len(poses)!=n:raise ValueError('长焦缺少可靠的相邻共同区域')
    init=Rotation.from_matrix(np.stack([poses[i] for i in range(1,n)])).as_rotvec().ravel()*f
    ids0,ids1,xx,yy=zip(*pairs)
    i=np.repeat(ids0,[len(x) for x in xx]);j=np.repeat(ids1,[len(y) for y in yy])
    def undist(points,ids):
        p=(np.vstack(points)-(np.array(sizes)[ids]-1)*.5)/f
        rho2=(p*p).sum(1)/r2
        def unit(k):
            m=np.ones(len(p))
            for _ in range(5):m=1/(1+k*rho2*m*m)
            xyz=np.c_[m[:,None]*p,np.ones(len(p))]
            return xyz/np.linalg.norm(xyz,axis=1)[:,None]
        return unit
    A=undist(xx,i);B=undist(yy,j)
    def rot(v):
        return np.concatenate([np.eye(3)[None],Rotation.from_rotvec(v[:-1].reshape((-1,3))/f).as_matrix()])
    def delta(v):
        M=rot(v);k=v[-1]/1000.
        return (np.einsum('nij,nj->ni',M[i],A(k))-np.einsum('nij,nj->ni',M[j],B(k)))*f
    def fit0(v,keep):
        return least_squares(lambda z:np.r_[delta(z)[keep].ravel(),z[-1]/5.],v,
            bounds=(np.r_[np.full(len(init),-np.inf),-14.],np.r_[np.full(len(init),np.inf),14.]),
            loss='soft_l1',f_scale=.65,max_nfev=65)
    start=np.r_[init,0.]
    keep=np.ones(len(i),bool)
    for step in range(6):
        sol=fit0(start,keep)
        err=np.linalg.norm(delta(sol.x),axis=1)
        if not sol.success or np.any(sol.active_mask) or not np.isfinite(err).all():raise ValueError('长焦旋转或畸变未收敛')
        good=err<2.5
        if np.array_equal(keep,good):break
        keep=good;start=sol.x
    else:raise ValueError('长焦内点不稳定')
    for l,h in zip(ids0,ids1):
        select=(i==l)&(j==h)
        if keep[select].mean()<.65 or keep[select].sum()<18:raise ValueError('长焦帧间不一致')
    corner=sol.x[-1]/1000.
    stats=dict(optimizer_success=bool(sol.success),lens_at_bound=bool(sol.active_mask[-1]),
               inliers_stable=bool(np.array_equal(keep,good)),inliers=int(keep.sum()),total_matches=len(i),
               fixed_focal=True,corner=float(corner),steps=step+1,cost=float(sol.cost),p95=float(np.percentile(err,95)))
    return rot(sol.x),f,corner/r2,0.,stats

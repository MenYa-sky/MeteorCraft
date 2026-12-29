from .zones import refine as fit, _mask_probability
from scipy.spatial.transform import Rotation
import numpy as np

def refine(sizes,focal,pairs,R,f,k1,k2,masks):
    def rays(q,size):
        p=(q-(np.array(size)-1)/2)/f
        norm=np.linalg.norm(p,axis=1)
        u=norm.copy()
        for _ in range(10):
            r=u*u
            u-=(u*(1+k1*r+k2*r*r)-norm)/(1+3*k1*r+5*k2*r*r)
        a=np.c_[p*(u/np.maximum(norm,1e-12))[:,None],np.ones(len(u))]
        return a/np.linalg.norm(a,axis=1,keepdims=True)
    train=[];checks=[[],[]]
    for i,j,x,y in pairs:
        rows=(np.arange(len(x))%5==0)
        train.append((i,j,x[~rows],y[~rows]))
        p=_mask_probability(masks[i],x[rows],sizes[i])
        q=_mask_probability(masks[j],y[rows],sizes[j])
        for li,ok in zip(checks,((p>.8)&(q>.8),(p<.2)&(q<.2))):
            if not ok.any():continue
            a=rays(x[rows][ok],sizes[i])
            b=rays(y[rows][ok],sizes[j])
            li.append(np.column_stack([np.full(len(a),i),np.full(len(b),j),a,b]))
    sky,ground,info=fit(sizes,focal,train,R,f,k1,k2,masks)
    def guard(M,control,meta):
        meta['weight']=0.
        if not control:return R.copy()
        X=np.vstack(control)
        i,j=X[:,:2].T.astype(int)
        def error(poses):
            diff=np.einsum('nij,nj->ni',poses[i],X[:,2:5])-np.einsum('nij,nj->ni',poses[j],X[:,5:8])
            return focal*np.linalg.norm(diff,axis=1)
        errs=error(R)
        keep=errs<8
        if keep.sum()<32:return R.copy()
        delta=Rotation.from_matrix(M@R.transpose(0,2,1)).as_rotvec()
        valid=np.linalg.norm(delta,axis=1)>1e-8
        if not valid.any():return R.copy()
        # Minimize a common offset for all supported frames.
        delta[valid]-=np.median(delta[valid],axis=0)
        best=R.copy()
        m0,p0=np.percentile(errs[keep],[50,95]);score=m0+.5*p0
        meta.update(n=int(keep.sum()),base=[float(m0),float(p0)])
        for weight in [.25,.5,.75,1.]:
            T=Rotation.from_rotvec(delta*weight).as_matrix()@R
            new=error(T)[keep]
            med,p95=np.percentile(new,[50,95])
            if p95<=p0 and med<=m0 and med+.5*p95<score-.01:
                score=med+.5*p95;best=T
                meta.update(weight=weight,check=[float(med),float(p95)])
        return best
    return guard(sky,checks[0],info['sky']),guard(ground,checks[1],info['ground']),info

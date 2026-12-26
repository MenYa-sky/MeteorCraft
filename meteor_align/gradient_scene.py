"""Screened gradient-domain correction on a bounded shared reference grid.

Solve RGB log-illumination, using within-source gradients across source seams.
The resulting multiplicative field is sampled by all render sizes; original
stars and edges are never replaced by the low resolution reference pixels.
"""
from .i18n import tr
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import cg


def solve(images,valid,owner,wrap=False,weights=None,reference=None):
    h,w=owner.shape;support=owner>=0;yy,xx=np.nonzero(support)
    if len(xx)<32:return np.zeros((h,w,3),np.float32),dict(applied=False,reason=tr('参考覆盖不足'))
    index=np.full((h,w),-1,np.int32);index[yy,xx]=np.arange(len(xx))
    selected=np.zeros((h,w,3),np.float32);selected[yy,xx]=images[owner[yy,xx],yy,xx]
    if reference is not None:selected=np.asarray(reference,np.float32)
    logs=np.log(np.maximum(images,300.)/65535.)
    base=np.log(np.maximum(selected[support],300.)/65535.)
    rows=[];cols=[];residuals=[];edges=[];seams=[]
    for dy,dx in ((0,1),(1,0)):
        y=yy+dy;x=xx+dx;okay=(y<h)&(x<w)
        if wrap and dx:x%=w;okay=y<h
        a_y=yy[okay];a_x=xx[okay];b_y=y[okay];b_x=x[okay]
        okay=support[b_y,b_x];a_y=a_y[okay];a_x=a_x[okay];b_y=b_y[okay];b_x=b_x[okay]
        a=index[a_y,a_x];b=index[b_y,b_x];sa=owner[a_y,a_x];sb=owner[b_y,b_x]
        va=valid[sa,b_y,b_x];vb=valid[sb,a_y,a_x]
        ga=logs[sa,a_y,a_x]-logs[sa,b_y,b_x];gb=logs[sb,a_y,a_x]-logs[sb,b_y,b_x]
        count=va.astype(np.float32)+vb
        observed=base[a]-base[b]
        desired=np.where((count>0)[:,None],(ga*va[:,None]+gb*vb[:,None])/np.maximum(count[:,None],1),observed)
        if weights is not None:
            common=np.zeros(len(a));gradient=np.zeros((len(a),3))
            for source in range(len(images)):
                weight=np.minimum(weights[source,a_y,a_x],weights[source,b_y,b_x])*valid[source,a_y,a_x]*valid[source,b_y,b_x]
                common+=weight
                gradient+=(logs[source,a_y,a_x]-logs[source,b_y,b_x])*weight[:,None]
            desired=np.where((common>1e-6)[:,None],gradient/np.maximum(common[:,None],1e-6),observed)
        rows.extend([a,b,a,b]);cols.extend([a,b,b,a])
        edges.append((a,b));residuals.append(desired-observed);seams.append((sa!=sb)&(count>0))
    rr=np.concatenate(rows);cc=np.concatenate(cols)
    values=np.concatenate([np.r_[np.ones(len(a)*2),-np.ones(len(a)*2)] for a,b in edges])
    n=len(xx);screen=.001 if weights is not None else .015
    matrix=coo_matrix((values,(rr,cc)),shape=(n,n)).tocsr()+diags(np.full(n,screen))
    rhs=np.zeros((n,3));total_edges=0
    for (a,b),difference,seam in zip(edges,residuals,seams):
        np.add.at(rhs,a,difference);np.add.at(rhs,b,-difference);total_edges+=int(seam.sum())
    if total_edges<8:return np.zeros((h,w,3),np.float32),dict(applied=False,reason=tr('没有需要处理的有效接缝'))
    preconditioner=diags(1/matrix.diagonal());correction=np.zeros((n,3));converged=True
    for ch in range(3):
        correction[:,ch],info=cg(matrix,rhs[:,ch],M=preconditioner,rtol=1e-5,atol=1e-7,maxiter=500)
        converged &= info==0
    correction=np.clip(correction,-.18,.18)
    before=[];after=[]
    for (a,b),difference,seam in zip(edges,residuals,seams):
        before.extend(np.abs(difference[seam]).mean(1));after.extend(np.abs((correction[a]-correction[b]-difference)[seam]).mean(1))
    pre=float(np.mean(before));post=float(np.mean(after))
    accepted=converged and post<pre*.95 and np.isfinite(correction).all()
    field=np.zeros((h,w,3),np.float32)
    if accepted:field[support]=correction
    return field,dict(applied=bool(accepted),converged=bool(converged),seam_edges=total_edges,
        gradient_residual_before=pre,gradient_residual_after=post,max_log_gain=float(abs(field).max()),
        method='screened RGB log-gradient reference solve; original detail retained',screen=screen)

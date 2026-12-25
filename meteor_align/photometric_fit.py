"""Source-coordinate exposure / residual vignette estimation from shared samples.

Inputs must be positive linear-light background samples, never rendered stars.
The caller owns masking, source identity and application of accepted results.
"""
from .i18n import tr
import numpy as np
from scipy.sparse import coo_matrix,vstack,eye
from scipy.sparse.linalg import lsqr


def fit(samples,valid,xy,radial=True):
    n=len(samples);observations=[];pairs=[]
    if n<2:return dict(status='skipped',reason=tr('不足两张重叠素材'))
    for i in range(n):
        for j in range(i+1,n):
            ids=np.flatnonzero(valid[i]&valid[j])
            if len(ids)<80:continue
            # Spatial sampling is fixed before fitting, independent of residuals.
            ids=ids[np.linspace(0,len(ids)-1,min(len(ids),600)).astype(int)]
            pairs.append((i,j,ids))
    if not pairs:return dict(status='skipped',reason=tr('没有足够的共同背景样本'))
    linked={0}
    for _ in range(n):
        for i,j,_ in pairs:
            if i in linked or j in linked:linked.update((i,j))
    if len(linked)<n:return dict(status='skipped',reason=tr('背景重叠不连通，应按连通组分别校正'))
    rows=[];cols=[];values=[];targets=[];held=[];owners=[]
    width=n-1+int(radial)
    for edge,(i,j,ids) in enumerate(pairs):
        for k,index in enumerate(ids):
            a,b=np.asarray(samples[i][index]),np.asarray(samples[j][index])
            if not np.isfinite(np.r_[a,b]).all() or min(a.min(),b.min())<=0:continue
            row=len(targets)
            for source,sign in ((i,1.),(j,-1.)):
                if source:rows.append(row);cols.append(source-1);values.append(sign)
            if radial:
                r=float(np.dot(xy[i][index],xy[i][index])-np.dot(xy[j][index],xy[j][index]))
                rows.append(row);cols.append(n-1);values.append(r)
            targets.append(np.log(b/a));held.append(k%5==0);owners.append(edge)
    if len(targets)<160:return dict(status='skipped',reason=tr('有效背景样本不足'))
    A=coo_matrix((values,(rows,cols)),shape=(len(targets),width)).tocsr();b=np.asarray(targets);held=np.asarray(held);owners=np.asarray(owners)
    train=~held;weights=np.ones(train.sum());x=np.zeros((width,3))
    for _ in range(5):
        weighted=A[train].multiply(np.sqrt(weights)[:,None]);matrix=vstack([weighted,eye(width)*.02]).tocsr()
        for channel in range(3):x[:,channel]=lsqr(matrix,np.r_[b[train,channel]*np.sqrt(weights),np.zeros(width)],atol=1e-9,btol=1e-9,iter_lim=500)[0]
        residual=np.max(abs(A[train]@x-b[train]),axis=1);weights=np.minimum(1.,.05/np.maximum(residual,1e-12))
    if radial:
        # Residual vignetting is a common achromatic lens effect, not a colour gradient.
        k=float(np.median(x[-1]));x[-1]=k
        radii=np.concatenate([np.linalg.norm(p[m],axis=1) for p,m in zip(xy,valid)])
        if k<0 or k>np.log(2) or np.count_nonzero(radii<.4)<40 or np.count_nonzero(radii>.8)<40:
            return dict(status='rejected',reason=tr('暗角方向、幅度或内外圈覆盖不足'))
    else:k=0.
    # Select attenuation using training samples only; large differences are not
    # permission to brighten dark photographs arbitrarily.
    chosen=None
    for strength in (1.,.75,.5,.25,.125,.0625):
        trial=x*strength;exposure=np.vstack([np.zeros(3),trial[:n-1]])
        if max(abs(exposure).max(),abs(exposure+(trial[-1] if radial else 0)).max())>np.log(2):continue
        predicted=A@trial;okay=True;before_edges=[];after_edges=[]
        for edge in range(len(pairs)):
            mask=train&(owners==edge)
            if not mask.any():okay=False;break
            before_edges.append(np.percentile(abs(b[mask]),[50,95]));after_edges.append(np.percentile(abs(predicted[mask]-b[mask]),[50,95]))
        from .photometric_acceptance import assess
        if okay:okay,_=assess(before_edges,after_edges,training=True)
        if okay:chosen=strength;break
    if chosen is None:return dict(status='rejected',reason=tr('训练重叠无法找到安全的有界协调强度'))
    x*=chosen;k=float(x[-1,0]) if radial else 0.
    exposure=np.vstack([np.zeros(3),x[:n-1]])
    check=[];prediction=A@x
    for edge,(i,j,_) in enumerate(pairs):
        mask=held&(owners==edge)
        if mask.sum()<12:return dict(status='rejected',reason=tr('独立验收样本不足'))
        before=np.percentile(abs(b[mask]),[50,95]);after=np.percentile(abs(prediction[mask]-b[mask]),[50,95])
        check.append(dict(a=i,b=j,before=before.tolist(),after=after.tolist()))
    okay,summary=assess([r['before'] for r in check],[r['after'] for r in check])
    if not okay:return dict(status='rejected',reason=tr('独立重叠验收变差'),checks=check,summary=summary)
    return dict(status='accepted',exposure_log=exposure.tolist(),radial_log=k,checks=check,summary=summary,strength=chosen,
                domain='linear-light; normalized sensor radius; reference exposure fixed',max_gain=2.)

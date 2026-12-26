"""Bounded source-space background fusion with a screened gradient prior.

Only shared low-frequency sky measurements are fitted. The gradient penalty
keeps corrections smooth; image gradients, stars, masks and geometry are untouched.
"""
from .i18n import tr
import numpy as np
from scipy.sparse import coo_matrix, vstack, eye
from scipy.optimize import lsq_linear

GRID=9
MAX_LOG_GAIN=.35

def basis(xy,grid=GRID):
    q=np.clip((np.asarray(xy)+1)*(grid-1)/2,0,grid-1-1e-8)
    ij=np.floor(q).astype(int);d=q-ij
    indices=np.stack([ij[:,1]*grid+ij[:,0],ij[:,1]*grid+ij[:,0]+1,
                      (ij[:,1]+1)*grid+ij[:,0],(ij[:,1]+1)*grid+ij[:,0]+1],1)
    weights=np.stack([(1-d[:,0])*(1-d[:,1]),d[:,0]*(1-d[:,1]),
                      (1-d[:,0])*d[:,1],d[:,0]*d[:,1]],1)
    return indices,weights

def evaluate(field,xy):
    values=np.asarray(field)
    grid=values.shape[0]
    if values.shape!=(grid,grid,3):raise ValueError("Invalid source background field")
    indices,weights=basis(xy,grid)
    return (values.reshape(grid*grid,3)[indices]*weights[:,:,None]).sum(1)

def fit(samples,valid,xy):
    n=len(samples);width=n*GRID*GRID
    if n<2:return dict(status='skipped',reason=tr('背景重叠不足'),fields=[])
    rows=[];cols=[];vals=[];targets=[];held=[];edge_ids=[];pairs=[];row_weights=[]
    bb=[basis(p) for p in xy]
    for i in range(n):
        for j in range(i+1,n):
            ids=np.flatnonzero(valid[i]&valid[j])
            if len(ids)<80:continue
            ids=ids[np.linspace(0,len(ids)-1,min(len(ids),400)).astype(int)]
            edge=len(pairs);pairs.append((i,j));weight=np.sqrt(200/len(ids))
            for k,index in enumerate(ids):
                row=len(targets)
                for source,sign in ((i,1.),(j,-1.)):
                    indices,weights=bb[source]
                    rows.extend([row]*4);cols.extend((source*GRID*GRID+indices[index]).tolist());vals.extend((sign*weights[index]).tolist())
                targets.append(np.log(np.maximum(samples[j][index],1e-6)/np.maximum(samples[i][index],1e-6)))
                held.append(k%5==0);edge_ids.append(edge);row_weights.append(weight)
    if not targets:return dict(status='skipped',reason=tr('没有可用背景重叠'),fields=[])
    A=coo_matrix((vals,(rows,cols)),shape=(len(targets),width)).tocsr()
    # Screened Poisson regularization on each source's background field. It
    # solves correction gradients, never replaces the real sky by a flat target.
    rr=[];cc=[];vv=[];row=0
    for s in range(n):
        for y in range(GRID):
            for x in range(GRID):
                for dx,dy in ((1,0),(0,1)):
                    if x+dx>=GRID or y+dy>=GRID:continue
                    rr.extend([row,row]);cc.extend([s*GRID*GRID+y*GRID+x,s*GRID*GRID+(y+dy)*GRID+x+dx]);vv.extend([3.,-3.]);row+=1
    L=coo_matrix((vv,(rr,cc)),shape=(row,width)).tocsr()
    b=np.asarray(targets);held=np.asarray(held);train=~held;edge_ids=np.asarray(edge_ids);base=np.asarray(row_weights)[train];weights=base.copy()
    x=np.zeros((width,3));converged=True
    for _ in range(3):
        matrix=vstack([A[train].multiply(weights[:,None]),L,eye(width)*.5]).tocsr()
        for ch in range(3):
            result=lsq_linear(matrix,np.r_[b[train,ch]*weights,np.zeros(L.shape[0]+width)],bounds=(-MAX_LOG_GAIN,MAX_LOG_GAIN),tol=1e-6,lsmr_tol=1e-6,max_iter=50)
            x[:,ch]=result.x;converged &= result.success
        residual=np.max(abs(A[train]@x-b[train]),1);weights=base*np.sqrt(np.minimum(1.,.035/np.maximum(residual,1e-9)))
    if not converged:return dict(status='rejected',reason=tr('梯度场求解未收敛'),fields=[])
    def checks(trial,mask,tolerance):
        prediction=A@trial;result=[]
        for edge,(i,j) in enumerate(pairs):
            take=mask&(edge_ids==edge)
            before=np.percentile(abs(b[take]),[50,95]);after=np.percentile(abs(prediction[take]-b[take]),[50,95])
            result.append(dict(a=i,b=j,before=before.tolist(),after=after.tolist()))
        from .photometric_acceptance import assess
        okay,summary=assess([r['before'] for r in result],[r['after'] for r in result],training=tolerance==.001)
        return okay,result
    chosen=None;attempts=[]
    for strength in (1.,.5,.25,.125,.0625):
        trial=x*strength
        accepted,report=checks(trial,train,.001)
        from .photometric_acceptance import assess
        _,summary=assess([r['before'] for r in report],[r['after'] for r in report]);attempts.append(dict(strength=strength,**summary))
        if abs(trial).max()<=MAX_LOG_GAIN and accepted:chosen=trial;break
    if chosen is None:return dict(status='rejected',reason=tr('未找到安全背景补偿幅度'),fields=[],attempts=attempts)
    accepted,report=checks(chosen,held,.003)
    return dict(status='accepted' if accepted else 'rejected',reason='' if accepted else tr('独立背景样本验收变差'),
                fields=chosen.reshape(n,GRID,GRID,3).tolist() if accepted else [],checks=report,
                max_log_gain=float(abs(chosen).max()),method='source-space screened gradient background fusion')

"""Fit a small smooth displacement in reduced sensor coordinates. Training controls only."""
import numpy as np
from .feature16 import rays
def basis(x,size,h,w):
    uv=(x+.5)/size*[w-1,h-1]
    q=np.clip(np.floor(uv).astype(int),0,[w-2,h-2])
    a,b=np.clip(uv-q,0,1).T
    out=np.zeros((len(x),w*h))
    out[np.arange(len(x))[:,None],(q[:,0]+q[:,1]*w)[:,None]+[0,1,w,w+1]]=np.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b],1)
    return out
def corrected(sets,size,grid):
    n,h,w,_=grid.shape
    def warp(i,z):return z+basis(z,size,h,w)@grid[i].reshape(-1,2)
    return [(i,j,np.c_[warp(i,m[:,:2]),warp(j,m[:,2:])]) for i,j,m in sets]
def learn(sets,R,size,opt,h=6,w=7):
    n=len(R);u=w*h
    A=[];T=[]
    for i,j,m in sets:
        x,y=m[:,:2],m[:,2:]
        a=np.zeros((len(x),u*n))
        a[:,i*u:i*u+u]=basis(x,size,h,w)
        a[:,j*u:j*u+u]=-basis(y,size,h,w)
        z=rays(y,size,*opt)@R[j].T@R[i]
        t=(z-rays(x,size,*opt))[:,:2]*opt[0]
        A.append(a);T.append(t)
    A=np.vstack(A);T=np.vstack(T)
    mat=np.eye(u).reshape(h,w,u)
    prior=np.eye(u)*.055
    for axis in (0,1):
        for deriv,weight in ((1,.16),(2,.34)):
            D=np.diff(mat,n=deriv,axis=axis).reshape(-1,u)
            prior+=weight*D.T@D
    prior=np.kron(np.eye(n),prior)
    X=np.zeros((n*u,2))
    for it in range(10):
        r=np.linalg.norm(A@X-T,axis=1)
        B=A.T*np.minimum(1.,max(.6,2.4/(it+1))/np.maximum(r,.001))
        X=np.linalg.solve(B@A+prior,B@T)
    g=X.reshape(n,h,w,2)
    if not np.isfinite(g).all() or np.linalg.norm(X,axis=1).max()>9 or max(np.linalg.norm(np.diff(g,axis=ax),axis=-1).max()/dx for ax,dx in ((1,size[1]/(h-1)),(2,size[0]/(w-1))))>.055:
        raise ValueError('局部映射超限')
    return g

def inverse(xy,field,w,h):
    import cv2
    grid=np.asarray(field,dtype=np.float32)
    if grid.shape!=(6,7,2) or not np.isfinite(grid).all() or np.linalg.norm(grid,axis=-1).max()>9.001:
        raise ValueError('invalid sensor correction')
    q=xy.reshape(-1,2).copy()
    # Avoid breakage at noncontiguous ROI boundaries and the OpenCV row limit.
    scale=np.float32([6/w,5/h])
    for start in range(0,len(q),1024*512):
        out=q[start:start+1024*512];ref=out.copy()
        for _ in range(3):
            uv=np.asarray((out+.5)*scale,dtype=np.float32)
            uv=np.pad(uv,((0,-len(uv)%512),(0,0))).reshape(-1,512,2)
            out[:]=ref-cv2.remap(grid,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,2)[:len(out)]
    xy[:]=q.reshape(xy.shape)
def proxies(ps,fields):
    from . import read6; import cv2
    out={}
    for path,field in zip(ps,fields,strict=True):
        z=read6.read(path)
        h,w=z.shape[:2]
        xy=np.indices((h,w),dtype=np.float32)[::-1].transpose(1,2,0).copy()
        inverse(xy,field,w,h)
        out[path]=cv2.remap(z,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return out

def readfield(pack,n):
    if 'field19' not in pack:return None
    g=pack['field19']
    if not 3<=n<=8 or g.shape!=(n,6,7,2) or g.dtype.kind!='f' or not np.isfinite(g).all() or np.linalg.norm(g,axis=3).max()>9.001:
        raise ValueError('局部配准网格与工程不符')
    return g

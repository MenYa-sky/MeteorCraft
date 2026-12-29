import sys,os
import numpy as np
from .compare import rotation
from math import pi
def boundary(sizes,R,f,k1,k2):
    out=[]
    for (w,h),rot in zip(sizes,R):
        x,y=(w+1)/2,(h+1)/2
        rect=np.array([[-x,-y],[x,-y],[x,y],[-x,y],[-x,-y]])/f
        d=np.concatenate([np.linspace(a,b,257,endpoint=False) for a,b in zip(rect,rect[1:])])
        norm=np.linalg.norm(d,axis=1);u=norm.copy()
        for _ in range(20):
            r=u**2
            der=1+3*k1*r+5*k2*r*r
            if np.any(der<.01):raise ValueError('nonmonotone distortion')
            u-=(u*(1+k1*r+k2*r*r)-norm)/der
        if np.max(abs(u*(1+k1*u**2+k2*u**4)-norm))>1.e-6:raise ValueError('inverse')
        out.append(np.c_[d*(u/norm)[:,None],np.ones(len(u))]@rot.T)
    return np.stack(out)
def frame(sizes,R,f,k1,k2,view):
    # Partial panoramas only. Preserve each source's own continuous sheet.
    points=boundary(sizes,R,f,k1,k2)
    theta=np.unwrap(np.arctan2(points[:,:,0],points[:,:,2]),axis=1)
    if np.max(abs(theta[:,0]-theta[:,-1]))>.1:raise ValueError('pole inside footprint')
    centers=np.arctan2(R[:,0,2],R[:,2,2])
    rel=(theta-centers[:,None]+pi)%(2*pi)-pi
    if np.max(np.ptp(rel,axis=1))>=pi:raise ValueError('unsafe near pole')
    # Enumerate meridians through gaps between camera centres, independent of input order.
    choices=[]
    for origin in centers:
        mid=(centers-origin+1.e-10)%(2*pi)+origin-1.e-10
        limits=mid[:,None]+rel
        yaw=-(limits.min()+limits.max())*.5
        if np.max(abs(mid+yaw))>=pi:continue
        choices.append((np.ptp(limits),yaw))
    span,yaw=min(choices)
    if span>np.deg2rad(390):raise ValueError('closed set; keep periodic')
    yaw=(yaw+pi)%(2*pi)-pi
    B=rotation(np.degrees(yaw),0)
    scale=view[1]/(2*pi)
    Y=np.arcsinh(points[:,:,1]/np.hypot(points[:,:,0],points[:,:,2]))
    w=max(view[1],int(np.ceil(span*scale))+16)
    h=max(view[2],int(np.ceil(2*abs(Y).max()*scale))+16)
    if h>2*w:raise ValueError('pole')
    return B,dict(yaw=float(np.degrees(yaw)),angle=float(np.degrees(span)),view=['unrolled',w,h,w*360/view[1]],period=view[1])

def unique(img,period=1600):
    extra=img.shape[1]-period
    remove=np.zeros(img.shape[:2],bool)
    if 0<extra<period:
        a=img[:,:extra,3];b=img[:,period:,3]
        both=(a>0)&(b>0)
        # Of the two sheets sampling the same longitude, keep the interior one.
        left=np.arange(extra)<extra*.5
        remove[:,:extra]=both&left
        remove[:,period:]=both&(~left)
    img[remove]=0
    return remove

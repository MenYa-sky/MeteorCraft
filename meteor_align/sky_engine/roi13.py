"""Equidistant longitude/latitude ROI, with the same calibrated lens branch and coverage as projection_mapper."""
from .projection_mapper import Mapper as Standard
import numpy as np

class Mapper(Standard):
    def __init__(self,images,rotation,geometry,mode,shape,fov,zones):
        self.equi=mode=='equi'
        super().__init__(images,rotation,geometry,'unrolled' if self.equi else mode,shape,fov,zones)
        a,b=geometry[1:]
        roots=np.roots([5*b,3*a,1])
        self.limit=min([float(z.real) for z in roots if z.imag==0 and z.real>0]+[np.inf])

    def project(self,j,l,b,r,e):
        if not self.equi:return super().project(j,l,b,r,e)
        fw,fh,_,hf,f,k1,k2=self.config
        width,height=self.sizes[j]
        h,w=e-b,r-l
        if min(w,h)<=0:raise ValueError('empty viewport')
        xy=np.zeros((h,w,2),np.float32)
        alpha=np.zeros((h,w),np.uint8)
        step=np.radians(hf)/fw
        lon=(np.arange(l,r)-(fw-1)/2)*step
        ax,az=np.sin(lon),np.cos(lon)
        def project(q,m):
            # Fixed 3-vector products. Avoid nested BLAS calls from parallel tile readers.
            x,y,z=(q[:,0]*a+q[:,1]*b+q[:,2]*c for a,b,c in m)
            X=x/np.maximum(z,1e-9); Y=y/np.maximum(z,1e-9)
            rr=X*X+Y*Y
            scale=f*(1+k1*rr+k2*rr*rr)
            return X*scale+(width-1)/2,Y*scale+(height-1)/2,(z>1e-9)&(rr<=self.limit)
        for start in range(0,h,64):
            stop=min(h,start+64)
            lat=(np.arange(start,stop)+b-(fh-1)/2)*step
            ca=np.cos(lat)[:,None]
            ray=np.empty((len(lat),w,3))
            ray[...,0]=ax*ca;ray[...,1]=np.sin(lat)[:,None];ray[...,2]=az*ca
            q=ray.reshape(-1,3)
            sx,sy,ok=project(q,self.R[j])
            ids=np.flatnonzero(ok&(sx>-1)&(sx<width)&(sy>-1)&(sy<height))
            if not len(ids):continue
            x,y=sx[ids],sy[ids]
            if self.mm is not None:
                edge=np.minimum.reduce([x,y,width-1-x,height-1-y])
                use=np.nonzero(edge>2)[0]
                if len(use):
                    t=np.clip((edge[use]-2)/16,0,1)
                    X=x[use];Y=y[use]
                    ix=X.astype(int);iy=Y.astype(int)
                    dx=X-ix;dy=Y-iy
                    m=self.mm[j]
                    sky=((1-dx)*m[iy,ix]+dx*m[iy,ix+1])*(1-dy)+((1-dx)*m[iy+1,ix]+dx*m[iy+1,ix+1])*dy
                    for mat,wt in zip(self.alts[j],(sky*t,(1-sky)*t)):
                        u,v,valid=project(q[ids[use]],mat)
                        ok=valid&(u>=0)&(v>=0)&(u<=width-1)&(v<=height-1)&(wt>=1e-6)
                        x[use[ok]]+=(u-X)[ok]*wt[ok];y[use[ok]]+=(v-Y)[ok]*wt[ok]
            x=x.astype(np.float32);y=y.astype(np.float32)
            fx=np.clip(5*np.minimum(x+.5,width-.5-x)+.5,0,1)
            fy=np.clip(5*np.minimum(y+.5,height-.5-y)+.5,0,1)
            a=fx*fy
            alpha[start:stop].flat[ids]=np.rint(255*a).astype(np.uint8)
            positive=a>0
            xy[start:stop].reshape(-1,2)[ids[positive]]=np.stack((x[positive],y[positive]),1)
        return alpha,xy

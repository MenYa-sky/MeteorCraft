"""Output charts in the existing ICRS canvas contract; no source recalibration."""
from .i18n import tr
import numpy as np
from .panorama import StereoCanvas
from .catalog_solver import vectors

LABELS={'equirectangular':tr('等距柱状展开'),'cylindrical':tr('圆柱投影'),'vertical_mercator':tr('纵向墨卡托'),'rectilinear':tr('直线投影'),'panini':tr('Panini 宽幅投影'),'fisheye':tr('等距鱼眼投影'),'cubemap':tr('高级：立方体六面展开')}
LOCAL=('mercator','stereographic',*LABELS)
SURROUND=('surround',*LOCAL)

class ChartCanvas(StereoCanvas):
    family='equirectangular'
    def sky_to_pixel_points(self,sky):
        v=vectors(np.asarray(sky));a,b,c=v@self.e,v@self.n,v@self.c
        lon=np.arctan2(a,c);lat=np.arctan2(b,np.hypot(a,c));good=np.isfinite(v).all(1)
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            if self.family=='equirectangular':x,y=lon,lat
            elif self.family=='cylindrical':x,y=lon,np.tan(lat);good&=abs(lat)<np.pi/2-1e-8
            elif self.family=='vertical_mercator':x,y=np.arcsinh(a/np.hypot(b,c)),np.arctan2(b,c)
            elif self.family=='rectilinear':x,y=a/c,b/c;good&=c>1e-8
            elif self.family=='panini':x,y=2*np.tan(lon/2),np.tan(lat)/np.cos(lon/2)**2;good&=(abs(lon)<np.pi-1e-8)&(abs(lat)<np.pi/2-1e-8)
            elif self.family=='fisheye':
                r=np.hypot(a,b);theta=np.arctan2(r,c);factor=np.divide(theta,r,out=np.ones_like(r),where=r>1e-12);x,y=a*factor,b*factor;good&=theta<np.pi-1e-8
            else:
                ray=np.c_[a,b,c];axis=np.argmax(abs(ray),axis=1);sign=np.where(ray[np.arange(len(ray)),axis]>=0,1,-1);face=axis*2+(sign<0)
                u=np.zeros(len(ray));t=u.copy()
                for k in range(3):
                    take=axis==k;other=[j for j in range(3) if j!=k];den=abs(ray[take,k]);u[take]=ray[take,other[0]]/den;t[take]=ray[take,other[1]]/den
                x=(face%3)*2+1+np.clip(u,-1,np.nextafter(1.,0));y=-((face//3)*2+1+np.clip(t,-1,np.nextafter(1.,0)))
        xy=np.c_[x,-y];good&=np.isfinite(xy).all(1)&(abs(xy).max(1)<1e6);xy[~good]=np.nan
        return (xy-self.origin)/self.scale

    def pixel_to_sky_points(self,pixels):
        q=np.asarray(pixels)*self.scale+self.origin;x,y=q[:,0],-q[:,1];good=np.isfinite(q).all(1)
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            if self.family=='equirectangular':lon,lat=x,y;good&=(abs(x)<=np.pi)&(abs(y)<=np.pi/2)
            elif self.family=='cylindrical':lon,lat=x,np.arctan(y);good&=abs(x)<=np.pi
            elif self.family=='vertical_mercator':
                a,b,c=np.sinh(np.clip(x,-30,30)),np.sin(y),np.cos(y);lon,lat=np.arctan2(a,c),np.arctan2(b,np.hypot(a,c));good&=(abs(x)<=30)&(abs(y)<=np.pi)
            elif self.family=='rectilinear':lon,lat=np.arctan(x),np.arctan2(y,np.hypot(x,1))
            elif self.family=='panini':lon,lat=2*np.arctan(x/2),np.arctan2(y,1+x*x/4)
            elif self.family=='fisheye':
                r=np.hypot(x,y);factor=np.divide(np.sin(r),r,out=np.ones_like(r),where=r>1e-12);a,b,c=x*factor,y*factor,np.cos(r);lon,lat=np.arctan2(a,c),np.arctan2(b,np.hypot(a,c));good&=r<np.pi
            else:
                xx=np.nan_to_num(x);yy=np.nan_to_num(-y);col=np.floor(xx/2).astype(int);row=np.floor(yy/2).astype(int);face=np.clip(row*3+col,0,5);axis=face//2
                ray=np.zeros((len(x),3));u=xx-col*2-1;t=yy-row*2-1
                for k in range(3):
                    take=axis==k;other=[j for j in range(3) if j!=k];ray[take,k]=np.where(face[take]%2==0,1,-1);ray[take,other[0]]=u[take];ray[take,other[1]]=t[take]
                lon,lat=np.arctan2(ray[:,0],ray[:,2]),np.arctan2(ray[:,1],np.hypot(ray[:,0],ray[:,2]));good&=(xx>=0)&(xx<6)&(yy>=0)&(yy<4)
            v=np.cos(lat)[:,None]*(np.cos(lon)[:,None]*self.c+np.sin(lon)[:,None]*self.e)+np.sin(lat)[:,None]*self.n
            result=np.c_[np.degrees(np.arctan2(v[:,1],v[:,0]))%360,np.degrees(np.arcsin(np.clip(v[:,2],-1,1)))];result[~good]=np.nan
            return result
    def payload(self):
        p=super().payload();p.update(projection=self.family,projection_version=1);return p

CLASSES={key:type('Chart_'+key,(ChartCanvas,),{'family':key}) for key in LABELS}

def canvas_class(projection):
    if projection=='mercator':
        from .local_projection import MercatorCanvas
        return MercatorCanvas
    if projection=='stereographic':return StereoCanvas
    return CLASSES[projection]


def family_of(canvas):
    while hasattr(canvas,'base'):canvas=canvas.base
    return getattr(canvas,'family',None)

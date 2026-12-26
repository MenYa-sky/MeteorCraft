from .i18n import tr
from .image_input import normalize, validate_page
tr("""已校准星空的局部立体投影画布与基础羽化合成。""")
from pathlib import Path
import numpy as np
import cv2
import tifffile
from .catalog_solver import vectors,basis
from .astrometry import bound_model
from .sky_coverage import frame_coverage
from .project import save_project,signature
from .material_roles import require_sky
from .blend_weights import feather_weights


class StereoCanvas:
    def __init__(self,center,origin,scale,size,rotation_deg=0,mirror_x=False):
        self.coordinate_frame='ICRS'
        self.center=list(center);self.origin=np.asarray(origin);self.scale=float(scale);self.size=list(size)
        self.c,self.e,self.n=basis(*center)
        self.rotation_deg=float(rotation_deg)
        angle=np.deg2rad(self.rotation_deg)
        e,n=self.e.copy(),self.n.copy()
        self.e=np.cos(angle)*e-np.sin(angle)*n
        self.n=np.sin(angle)*e+np.cos(angle)*n
        self.mirror_x=bool(mirror_x)
        if self.mirror_x:self.e=-self.e

    def sky_to_pixel_points(self,sky):
        v=vectors(np.asarray(sky));den=1+v@self.c
        with np.errstate(divide='ignore',invalid='ignore'):
            xy=2*np.column_stack((v@self.e,-v@self.n))/den[:,None]
        xy[den<1e-6]=np.nan
        return (xy-self.origin)/self.scale

    def pixel_to_sky_points(self,pixels):
        xy=np.asarray(pixels)*self.scale+self.origin
        r2=(xy*xy).sum(axis=1);den=1+r2/4
        v=((1-r2/4)[:,None]*self.c+xy[:,0,None]*self.e-xy[:,1,None]*self.n)/den[:,None]
        return np.column_stack((np.rad2deg(np.arctan2(v[:,1],v[:,0]))%360,np.rad2deg(np.arcsin(np.clip(v[:,2],-1,1)))))

    def payload(self):
        result=dict(projection='stereographic',frame=self.coordinate_frame,center_deg=self.center,origin_plane=self.origin.tolist(),plane_units='stereographic dimensionless, factor 2',units_per_pixel=self.scale,size=self.size,pixel_convention='0-based_pixel_center')
        if self.rotation_deg:result['rotation_deg']=self.rotation_deg
        if self.mirror_x:result['mirror_x']=True
        return result


class SphericalCanvas:
    """等距经纬投影：左边界赤经 0°，向右增加，上北下南。"""
    def __init__(self,width=2400,*,coordinate_frame='ICRS'):
        if not isinstance(width,int) or width%2 or not 256<=width<=6000:
            raise ValueError(tr('球面画布宽度须为 256–6000 的偶数'))
        self.size=[width,width//2]
        self.coordinate_frame=coordinate_frame

    def sky_to_pixel_points(self,sky):
        sky=np.asarray(sky,dtype=float)
        return np.column_stack(((sky[:,0]%360)/360*self.size[0]-.5,(90-sky[:,1])/180*self.size[1]-.5))

    def pixel_to_sky_points(self,pixels):
        p=np.asarray(pixels,dtype=float)
        return np.column_stack((((p[:,0]+.5)/self.size[0]*360)%360,90-(p[:,1]+.5)/self.size[1]*180))

    def payload(self):
        if self.coordinate_frame != 'ICRS':
            return dict(projection='equirectangular',frame=self.coordinate_frame,size=self.size,
                        longitude_left_edge_deg=0,longitude_increases='right',latitude_top_edge_deg=90,
                        latitude_bottom_edge_deg=-90,pixel_convention='0-based_pixel_center',horizontal_wrap=True)
        return dict(projection='equirectangular',frame='ICRS',size=self.size,ra_left_edge_deg=0,ra_increases='right',dec_top_edge_deg=90,dec_bottom_edge_deg=-90,pixel_convention='0-based_pixel_center',horizontal_wrap=True)


def source_pixels(model,sky):
    """普通镜头只在朝向前半球求值，避免背面投影及残差外推。"""
    if getattr(model, 'coordinate_frame', 'ICRS') != 'ICRS':
        return model.sky_to_pixel_points(sky)
    if model.camera_calibration_profile.base_projection_type!='rectilinear':
        raise ValueError(tr('当前全景采样仅支持已验证的普通镜头模型'))
    center=model.pixel_to_sky((model.image_width_px-1)/2,(model.image_height_px-1)/2)
    front=vectors(sky)@vectors(np.asarray([center]))[0]>1e-6
    coords=np.full((len(sky),2),np.nan)
    ids=np.flatnonzero(front)
    for start in range(0,len(ids),4096):
        chunk=ids[start:start+4096];coords[chunk]=model.sky_to_pixel_points(sky[chunk])
    return coords


def make_canvas(items,width=2400):
    if not items:raise ValueError(tr('没有勾选素材'))
    require_sky(items)
    if not 256<=width<=6000:raise ValueError(tr('工程画布宽度须为 256–6000'))
    covers=[cover for item in items if (cover:=frame_coverage(item))['boundary_icrs_deg']]
    if not covers:raise ValueError(tr('没有可渲染的可信天空覆盖'))
    direction=vectors(np.asarray([r['center_icrs_deg'] for r in covers])).mean(axis=0)
    if np.linalg.norm(direction)<.1:raise ValueError(tr('覆盖过广，局部投影不适用'))
    direction/=np.linalg.norm(direction)
    center=[float(np.rad2deg(np.arctan2(direction[1],direction[0]))%360),float(np.rad2deg(np.arcsin(direction[2])))]
    sky=np.concatenate([r['boundary_icrs_deg'] for r in covers])
    boundary_vectors=vectors(sky)
    if np.min(boundary_vectors@direction)<0:
        # 平均朝向会被局部密集照片拉偏，按整体覆盖寻找最大最小夹角的中心。
        from scipy.optimize import minimize
        fit=minimize(lambda x:-x[3],np.r_[direction,np.min(boundary_vectors@direction)],method='SLSQP',
            constraints=[dict(type='eq',fun=lambda x:np.dot(x[:3],x[:3])-1),
                         dict(type='ineq',fun=lambda x:boundary_vectors@x[:3]-x[3])],
            options=dict(maxiter=100,ftol=1e-9))
        if fit.success and np.isfinite(fit.x).all():
            candidate=fit.x[:3]/np.linalg.norm(fit.x[:3])
            if np.min(boundary_vectors@candidate)>np.min(boundary_vectors@direction):direction=candidate
        center=[float(np.rad2deg(np.arctan2(direction[1],direction[0]))%360),float(np.rad2deg(np.arcsin(direction[2])))]
    # 立体投影在前半球内连续，允许到 90°；原 0.1 阈值会误拒绝接近地平线的有效天空。
    if np.min(boundary_vectors@direction)<0:raise ValueError(tr('覆盖超出当前半球画布；需调整投影中心'))
    canvas=StereoCanvas(center,[0,0],1,[1,1]);xy=canvas.sky_to_pixel_points(sky)
    low=xy.min(axis=0);high=xy.max(axis=0);pad=(high-low)*.02;low-=pad;high+=pad
    scale=(high[0]-low[0])/(width-1);height=int(np.ceil((high[1]-low[1])/scale))+1
    if width*height>24000000:raise ValueError(tr('工程画布过大'))
    return StereoCanvas(center,low,scale,[width,height])

"""投影后的统一画布变换；所有源图和地景使用同一个逆变换。"""
from .i18n import tr
import numpy as np

DEFAULTS=dict(rotation=0.,zoom=1.,vertical=0.,left=0.,right=0.,top=0.,bottom=0.)


class FramedCanvas:
    def __init__(self,base,values):
        self.base=base;self.values={**DEFAULTS,**values};v=self.values
        if set(v)!=set(DEFAULTS) or not np.isfinite(list(v.values())).all():raise ValueError(tr('构图参数无效'))
        if abs(v['rotation'])>180 or not .5<=v['zoom']<=3 or abs(v['vertical'])>50:raise ValueError(tr('旋转、缩放或上下位置超出范围'))
        if any(not 0<=v[k]<=45 for k in ('left','right','top','bottom')):raise ValueError(tr('每边裁剪范围为 0–45%'))
        from .projection_family import family_of
        if family_of(base)=='cubemap' and v!=DEFAULTS:raise ValueError(tr('立方体六面展开保持完整 3:2 排列；请重置裁剪、旋转与缩放，朝向可用球面控制调整。'))
        angle=np.deg2rad(v['rotation']);self.matrix=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        w,h=base.size;self.center=(np.array(base.size)-1)/2
        corners=np.array([[0,0],[w-1,0],[0,h-1],[w-1,h-1]])
        rotated=np.einsum('...j,ij->...i',corners-self.center,self.matrix,optimize=False)
        self.low=rotated.min(0);span=rotated.max(0)-self.low
        # 旋转先容纳完整矩形；缩放和上下平移保持该画布，按用户选择裁边。
        self.frame_center=span/2
        self.shift=np.array([0,v['vertical']/100*span[1]])
        self.crop=np.array([v['left']/100*span[0],v['top']/100*span[1]])
        extent=span*np.array([1-(v['left']+v['right'])/100,1-(v['top']+v['bottom'])/100])
        self.size=(np.ceil(extent).astype(int)+1).tolist()
        if min(self.size)<2 or np.prod(self.size)>6000000:raise ValueError(tr('裁剪画布无效或过大'))

    def from_base(self,p):
        # Fixed 2D transforms should not launch threaded BLAS from a render worker.
        q=np.einsum('...j,ij->...i',np.asarray(p)-self.center,self.matrix,optimize=False)-self.low
        return (q-self.frame_center)*self.values['zoom']+self.frame_center+self.shift-self.crop

    def to_base(self,p):
        q=(np.asarray(p)+self.crop-self.shift-self.frame_center)/self.values['zoom']+self.frame_center+self.low
        return np.einsum('...j,ji->...i',q,self.matrix,optimize=False)+self.center

    @property
    def coordinate_frame(self):
        return getattr(self.base, 'coordinate_frame', 'ICRS')

    def pixel_to_sky_points(self,p):return self.base.pixel_to_sky_points(self.to_base(p))
    def sky_to_pixel_points(self,p):return self.from_base(self.base.sky_to_pixel_points(p))
    def payload(self):return dict(projection='framed_local_v1',frame=self.coordinate_frame,pixel_convention='0-based_pixel_center',base=self.base.payload(),framing=self.values,size=self.size)


def framing_notice(v):
    return tr('缩放、上下移动或裁剪可能截去天空／地景，未来流星也采用相同边界。') if v['zoom']>1 or v['vertical'] or any(v[k] for k in ('left','right','top','bottom')) else tr('当前未主动裁边；空缺保留透明。')

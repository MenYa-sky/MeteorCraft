"""改变采样密度，保留预览画布边界和所有构图变换。"""
from .i18n import tr
import numpy as np


class ScaledCanvas:
    def __init__(self,base,size,*,pixel_cells=False):
        self.base=base
        a=np.asarray(size,float)
        # This object only transforms coordinates. Memory requirements belong
        # to the operation that actually samples pixels.
        if a.shape!=(2,) or not np.isfinite(a).all() or np.any(a<2) or np.any(a>2**31-1) or np.any(a!=np.floor(a)):
            raise ValueError(tr('正式画布宽高须为有效的正整数像素尺寸'))
        self.size=a.astype(int).tolist()
        if not isinstance(pixel_cells,bool):raise ValueError(tr('像元边界缩放标记无效'))
        self.pixel_cells=pixel_cells
        self.offset=.5 if pixel_cells else 0.
        self.ratio=a/np.asarray(base.size) if pixel_cells else (a-1)/(np.asarray(base.size)-1)

    @property
    def coordinate_frame(self):
        return getattr(self.base, 'coordinate_frame', 'ICRS')

    def pixel_to_sky_points(self,p):return self.base.pixel_to_sky_points((np.asarray(p)+self.offset)/self.ratio-self.offset)
    def sky_to_pixel_points(self,p):return (self.base.sky_to_pixel_points(p)+self.offset)*self.ratio-self.offset
    def payload(self):
        result=dict(projection='scaled_native_v1',frame=self.coordinate_frame,pixel_convention='0-based_pixel_center',base=self.base.payload(),size=self.size)
        if self.pixel_cells:result['pixel_cells']=True
        return result

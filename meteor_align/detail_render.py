"""Native-density local inspection from originals, not enlarged preview pixels."""
from .i18n import tr
from pathlib import Path
import json
import numpy as np,cv2,tifffile
from PIL import Image
from .project import save_project,signature
from .relative_panorama import sky_model
from .display_color import display_pixels,tiff_is_linear_srgb,embedded_profile

class DetailCanvas:
    def __init__(self,base,center,density,size=(768,768)):
        self.region_only=True;self.base=base;self.center=np.asarray(center);self.density=density;self.size=list(size)
    @property
    def coordinate_frame(self):
        return getattr(self.base, 'coordinate_frame', 'ICRS')

    def pixel_to_sky_points(self,p):return self.base.pixel_to_sky_points(self.center+(np.asarray(p)-(np.asarray(self.size)-1)/2)/self.density)
    def sky_to_pixel_points(self,p):return (self.base.sky_to_pixel_points(p)-self.center)*self.density+(np.asarray(self.size)-1)/2
    def payload(self):return dict(projection='inspection_roi_v1',frame=self.coordinate_frame,base=self.base.payload(),center=self.center.tolist(),density=self.density,size=self.size)

from .storage import cache_task, persistent_path

def inspection_center(base, request):
    extent = np.asarray(base.size)-1
    point = (base.sky_to_pixel_points([request['sky']])[0] if 'sky' in request
             else np.asarray(request['point'])*extent)
    if not np.isfinite(point).all() or np.any(point < -1.) or np.any(point > extent+1.):
        raise ValueError(tr('所选位置在正式输出画布之外'))
    # An even-sized crop has its center between four output pixel centers.
    return np.floor(np.clip(point, 0, extent) - 255. + 1e-8) + 255.5


def inspection_bounds(base, center):
    left, top = (center - 255.5).astype(int)
    box = (max(left, 0), max(top, 0), min(left + 512, base.size[0]), min(top + 512, base.size[1]))
    return left, top, box


def pad_inspection(pixels, left, top, box):
    """Pad beyond the output canvas with alpha zero."""
    x0, y0, x1, y1 = box
    rgba = np.zeros((512, 512, 4), dtype=np.uint16)
    rgba[y0-top:y1-top, x0-left:x1-left] = pixels
    return rgba


def inspection_pixels(base, center, read):
    left, top, box = inspection_bounds(base, center)
    return pad_inspection(read(box), left, top, box)


def outside_inspection(item,canvas,ground,size):
    """Conservative same-half-plane rejection on a small, padded ROI grid."""
    from .catalog_solver import vectors
    from .ground_camera import pixels
    xx,yy=np.meshgrid(np.linspace(0,canvas.size[0]-1,9),np.linspace(0,canvas.size[1]-1,9));sky=canvas.pixel_to_sky_points(np.c_[xx.ravel(),yy.ravel()]);w,h=size
    def outside(q):
        q=np.asarray(q);valid=np.isfinite(q).all(1)
        if not valid.any():return True
        if not valid.all():return False
        return bool((q[:,0]<-128).all() or (q[:,0]>w+128).all() or (q[:,1]<-128).all() or (q[:,1]>h+128).all())
    if item['content_role']!='ground' and not outside(sky_model(item,ground,canvas).sky_to_pixel_points(sky)):return False
    if item['id'] in ground['poses'] and not outside(pixels(vectors(sky)@np.asarray(ground['poses'][item['id']]).T,ground,item['id'])):return False
    return True


def rank_sources(prepared,report,canvas,terrain=True):
    from .catalog_solver import vectors
    from .ground_camera import pixels
    xx,yy=np.meshgrid(np.linspace(128,639,15),np.linspace(128,639,15));sky=canvas.pixel_to_sky_points(np.c_[xx.ravel(),yy.ravel()]);rank=[]
    for item in prepared['sources']:
        sid=item['id']
        if terrain and sid in report['ground']['poses']:
            q=pixels(vectors(sky)@np.asarray(report['ground']['poses'][sid]).T,report['ground'],sid)
        elif item.get('content_role')!='ground':q=sky_model(item,report['ground'],canvas).sky_to_pixel_points(sky)
        else:continue
        with tifffile.TiffFile(item['path']) as t:h,w=t.pages[0].shape[:2]
        valid=np.isfinite(q).all(1)&(q[:,0]>=0)&(q[:,0]<w)&(q[:,1]>=0)&(q[:,1]<h)
        coverage=float(valid.mean())
        if coverage>0:rank.append(dict(id=sid,coverage=coverage))
    return sorted(rank,key=lambda r:(-r['coverage'],r['id']))

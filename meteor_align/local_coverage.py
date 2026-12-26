"""已渲染局部预览的覆盖与相对投影拉伸；只建议，不改画布。"""
from .i18n import tr
from pathlib import Path
import json
import numpy as np
import tifffile,cv2
from PIL import Image,ImageDraw
from .local_projection import MercatorCanvas
from .panorama import StereoCanvas
from .local_framing import FramedCanvas,DEFAULTS
from .catalog_solver import vectors
from .relative_panorama import sky_model
from .scene_graph import camera_rays
from .project import save_project,signature
from .display_color import display_pixels,is_linear_srgb


def restore_canvas(payload):
    from .panorama_target import canvas_from_payload
    return canvas_from_payload(payload)



def stretch_map(canvas):
    base=getattr(canvas,'base',canvas);w,h=canvas.size;y,x=np.mgrid[:h,:w]
    points=np.c_[x.ravel(),y.ravel()];v=vectors(canvas.pixel_to_sky_points(points))
    projection=base.payload()['projection']
    if projection=='mercator':scale=1/np.sqrt(np.maximum(1-(v@base.n)**2,1e-12))
    elif projection=='stereographic':scale=2/np.maximum(1+v@base.c,1e-12)
    else:
        # Relative angular sampling; chart seams / invalid directions are excluded.
        vx=vectors(canvas.pixel_to_sky_points(points+[.25,0]));vy=vectors(canvas.pixel_to_sky_points(points+[0,.25]))
        area=np.linalg.norm(np.cross(vx-v,vy-v),axis=1)/.25**2
        finite=np.isfinite(area)&(area>1e-15);normal=np.median(area[finite]) if finite.any() else 1.
        scale=np.sqrt(normal/np.maximum(area,1e-15));scale[~finite]=np.inf
    return scale.reshape(h,w)



def analyze_masks(valid,stretch,threshold=2.5):
    if not np.isfinite(threshold) or threshold<=1:raise ValueError(tr('拉伸阈值须大于 1'))
    count=int(valid.sum());high=valid&(stretch>threshold);good=valid&~high
    result=dict(covered_pixels=count,canvas_pixels=valid.size,coverage_fraction=float(count/valid.size),high_stretch_pixels=int(high.sum()),high_stretch_fraction=float(high.sum()/max(count,1)),stretch_threshold=threshold,suggestion=None)
    if not good.any():return result
    # 按有效像素分布估计主体边界，不按照片数，也不保证矩形内部没有缺口。
    y,x=np.nonzero(good)
    left,right=np.quantile(x,[.005,.995]);top,bottom=np.quantile(y,[.005,.995])
    rect=[int(np.floor(left)),int(np.floor(top)),int(np.ceil(right)),int(np.ceil(bottom))]
    inside=np.zeros_like(valid);inside[rect[1]:rect[3]+1,rect[0]:rect[2]+1]=True
    removed=int((valid&~inside).sum());removed_high=int((high&~inside).sum())
    result['suggestion']=dict(rect_px=rect,removed_covered_pixels=removed,removed_covered_fraction=float(removed/max(count,1)),removed_high_stretch_pixels=removed_high,remaining_holes=int((inside&~valid).sum()),method='0.5–99.5 percentiles of covered pixels below stretch threshold; heuristic, may remove real content')
    return result


def sample_outside(recipe,project,report,canvas):
    counts={key:[0,0] for key in ('sky','ground')};w,h=canvas.size
    for item in project['sources']:
        model=None
        if item.get('content_role')=='ground':
            with tifffile.TiffFile(item['path']) as t:sh,sw=t.pages[0].shape[:2]
        else:model=sky_model(item,report['ground'],canvas);sw,sh=model.image_width_px,model.image_height_px
        x,y=np.meshgrid(np.linspace(8,sw-9,30),np.linspace(8,sh-9,20));p=np.c_[x.ravel(),y.ravel()]
        prob=np.load(Path(recipe['probability_folder'])/(item['id']+'-prob.npy'))
        q=np.clip(((p+.5)*np.array(prob.shape[::-1])/[sw,sh]).astype(int),0,np.array(prob.shape[::-1])-1);v=prob[q[:,1],q[:,0]]
        cases=[('sky',v>.8,model.pixel_to_sky_points(p))] if model is not None else []
        if item['id'] in report['ground']['poses']:
            from .ground_camera import rays as ground_rays
            rays=ground_rays(p,report['ground'],item['id'])@np.asarray(report['ground']['poses'][item['id']])
            cases.append(('ground',v<.2,np.c_[np.degrees(np.arctan2(rays[:,1],rays[:,0]))%360,np.degrees(np.arcsin(np.clip(rays[:,2],-1,1)))]))
        for key,mask,sky in cases:
            xy=canvas.sky_to_pixel_points(sky[mask]);outside=(~np.isfinite(xy).all(1))|(xy[:,0]<0)|(xy[:,0]>w-1)|(xy[:,1]<0)|(xy[:,1]>h-1)
            counts[key][0]+=len(xy);counts[key][1]+=int(outside.sum())
    return {k:dict(samples=a,outside=b,fraction=b/max(a,1),scope='per-source region samples; overlaps counted repeatedly, not unique area or meteor count') for k,(a,b) in counts.items()}

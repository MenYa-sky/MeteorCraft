"""复用锁定上游的单帧像素↔ICRS模型；不从相对矩阵伪造天球校准。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

from .image_input import validate_page
from .core import prepare_region
from .project import signature


def model_class():
    upstream = str(Path(__file__).resolve().parents[1] / 'meteor_align' / 'vendor' / 'hgmeteor')
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    from meteoralign.frame_astrometry import FrameAstrometricModel
    return FrameAstrometricModel


def parse_model(payload):
    geometry = payload.get('image_geometry', {})
    if geometry.get('pixel_convention') != '0-based_pixel_center':
        raise ValueError('模型必须声明 0-based_pixel_center 像素坐标约定')
    model = model_class().from_json_payload(payload)
    profile = model.camera_calibration_profile
    if (model.image_width_px,model.image_height_px) != (profile.image_width_px,profile.image_height_px):
        raise ValueError('单帧模型与镜头 Profile 的图像尺寸不一致')
    if not profile.uses_known_projection:
        raise ValueError('当前适配仅接受已知解析投影模型，暂不支持任意锚点插值投影')
    return model


def inspect_model(json_path, image_path, *, allow_alpha=False):
    """Standalone models default to RGB. Reference callers opt into transparent TIFFs."""
    image_signature = signature(image_path)
    payload = json.loads(Path(json_path).read_text(encoding='utf-8-sig'))
    model = parse_model(payload)
    with tifffile.TiffFile(image_path) as image:
        page = image.pages[0]
        validate_page(page, allow_alpha, allow_associated=True)
        if page.shape[:2] != (model.image_height_px,model.image_width_px):
            raise ValueError('模型尺寸与当前 RGB TIFF 不一致；不自动缩放或旋转模型')
    width,height = model.image_width_px,model.image_height_px
    xx,yy = np.meshgrid(np.linspace(0,width-1,9),np.linspace(0,height-1,7))
    points = np.column_stack((xx.ravel(),yy.ravel()))
    sky = model.pixel_to_sky_points(points)
    roundtrip = model.sky_to_pixel_points(sky)
    valid = np.isfinite(sky).all(axis=1)&np.isfinite(roundtrip).all(axis=1)
    if valid.sum()<8:
        raise ValueError('模型有效覆盖不足，无法检查双向映射')
    errors = np.linalg.norm(roundtrip[valid]-points[valid],axis=1)
    if errors.max()>2:
        raise ValueError(f'模型双向往返误差过大：最大 {errors.max():.2f} 像素')
    if signature(image_path) != image_signature:
        raise ValueError('检查期间图像文件发生变化')
    report = dict(size=[width,height],projection=model.camera_calibration_profile.base_projection_type,
                  direction_frame='ICRS',valid_samples=int(valid.sum()),total_samples=len(points),
                  roundtrip_max_px=float(errors.max()),
                  scope='numerical consistency only; not real star calibration accuracy')
    return dict(payload=payload,image_signature=image_signature,origin=str(Path(json_path).resolve()),report=report)


def model_current(record,image_path):
    try:
        return bool(record) and record.get('image_signature') == signature(image_path)
    except OSError:
        return False


def bound_model(record,image_path):
    if not model_current(record,image_path):
        raise ValueError('天球校准模型未导入或输入已变化，请重新导入对应模型')
    if record.get('kind')=='native_panorama_v1':
        from .panorama_target import canvas_from_payload
        if record['payload'].get('frame') != 'ICRS':
            raise ValueError('绝对底图记录需要 ICRS 画布')
        return canvas_from_payload(record['payload'])
    if record.get('kind')=='relative_panorama_target_v1':
        raise ValueError('相对底图的流星后置对齐尚未接入')
    return parse_model(record['payload'])


class SkyMapping:
    def __init__(self,source,target,offset=(0,0)):
        from .relative_panorama import coordinate_frame
        if coordinate_frame(source) != coordinate_frame(target):
            raise ValueError('来源与底图坐标系不一致；相对底图的流星后置对齐尚未接入')
        self.source,self.target,self.offset=source,target,np.asarray(offset)

    def with_offset(self,x,y):
        return SkyMapping(self.source,self.target,(x,y))

    def target_bounds(self,boundary,size):
        # 仅优化本阶段验证的普通镜头模型；鱼眼／柱面等周期或跨域投影保持全画布路径。
        models=(self.source,self.target)
        if any(not hasattr(m,'camera_calibration_profile') for m in models):
            return (0,0,*size)
        if not all(m.camera_calibration_profile.base_projection_type=='rectilinear' and not m.frame_local_residual.enabled for m in models) or not np.isfinite(boundary).all():
            return (0,0,*size)
        low=np.floor(boundary.min(axis=0)-8).astype(int)
        high=np.ceil(boundary.max(axis=0)+9).astype(int)
        return (int(np.clip(low[0],0,size[0])),int(np.clip(low[1],0,size[1])),int(np.clip(high[0],0,size[0])),int(np.clip(high[1],0,size[1])))

    def forward(self,points):
        points=np.asarray(points,dtype=np.float64).reshape(-1,2)
        result=np.empty_like(points)
        for start in range(0,len(points),4096):
            result[start:start+4096]=self.target.sky_to_pixel_points(self.source.pixel_to_sky_points(points[start:start+4096]+self.offset))
        return result

    def inverse(self,points):
        points=np.asarray(points,dtype=np.float64).reshape(-1,2)
        result=np.empty_like(points)
        for start in range(0,len(points),4096):
            result[start:start+4096]=self.source.sky_to_pixel_points(self.target.pixel_to_sky_points(points[start:start+4096]))-self.offset
        return result


def mapping_factory(project):
    target = bound_model(project.get('reference_astrometry'),project['reference'])
    def create(item):
        return SkyMapping(bound_model(item.get('astrometry'),item['path']),target)
    return create


def status_for(item,mapping,target_size):
    prepared = prepare_region(item['path'],mapping,item['polygons'],item['feather_px'],item.get('expansion_px',0))
    boundary=prepared[3]
    width,height=target_size
    invalid=(~np.isfinite(boundary).all(axis=1))|(boundary[:,0]<0)|(boundary[:,0]>width-1)|(boundary[:,1]<0)|(boundary[:,1]>height-1)
    return 'clipped' if invalid.any() else 'inside'


def sky_composite(reference,target_size,item,mapping,source_encoding=None,target_encoding=None):
    """缩略画布坐标先还原到原尺寸，直接按天球模型逆向采样源选区。"""
    prepared=prepare_region(item['path'],mapping,item['polygons'],item['feather_px'],item.get('expansion_px',0))
    premultiplied,alpha,cropped,boundary=prepared
    if source_encoding and target_encoding and source_encoding!=target_encoding:
        from .meteor_background import srgb_to_linear,linear_to_srgb
        straight=np.divide(premultiplied,alpha[:,:,None],out=np.zeros_like(premultiplied),where=alpha[:,:,None]>1e-6)/65535
        if source_encoding=='srgb':straight=srgb_to_linear(straight)
        if target_encoding=='srgb':straight=linear_to_srgb(straight)
        premultiplied=(straight*65535*alpha[:,:,None]).astype(np.float32)
    height,width=reference.shape[:2]
    result=reference.copy()
    x0,y0,x1,y1=cropped.target_bounds(boundary,target_size)
    x0=max(0,int(np.floor((x0+.5)*width/target_size[0]-.5))-1)
    y0=max(0,int(np.floor((y0+.5)*height/target_size[1]-.5))-1)
    x1=min(width,int(np.ceil((x1+.5)*width/target_size[0]-.5))+1)
    y1=min(height,int(np.ceil((y1+.5)*height/target_size[1]-.5))+1)
    if x1<=x0 or y1<=y0:
        return result
    for top in range(y0,y1,32):
        rows=min(32,y1-top)
        yy,xx=np.mgrid[top:top+rows,x0:x1]
        target_pixels=np.column_stack(((xx.ravel()+.5)*target_size[0]/width-.5,(yy.ravel()+.5)*target_size[1]/height-.5))
        coords=cropped.inverse(target_pixels)
        coords[~np.isfinite(coords).all(axis=1)]=-1e6
        coords=coords.astype(np.float32).reshape(rows,x1-x0,2)
        a=cv2.remap(alpha,coords[:,:,0],coords[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        rgb=cv2.remap(premultiplied,coords[:,:,0],coords[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        result[top:top+rows,x0:x1]=result[top:top+rows,x0:x1]*(1-a[:,:,None])+rgb
    return result

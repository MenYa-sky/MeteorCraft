"""The same source calibration, pixel centres and colour transform for every consumer."""
from functools import lru_cache
from pathlib import Path
import numpy as np,tifffile,hashlib,io
from PIL import ImageCms,Image
from meteor_align.panorama_encoding import _profile
from .seam22 import group, apply
from .star_verification import checked, size
@lru_cache(16)
def verified(icc):
    p=ImageCms.ImageCmsProfile(io.BytesIO(icc))
    return ImageCms.getProfileDescription(p).strip(),ImageCms.buildTransform(p,ImageCms.createProfile('sRGB'),'RGB','RGB')
def profile(paths):
    found=None
    for p in paths:
        with tifffile.TiffFile(p) as tf:
            page=tf.pages[0]
            tag=page.tags.get(34675)
            if not tag:raise ValueError('底图原片缺少 ICC，保留原预览并停止色彩交付')
            icc=tag.value
            if found is None:found=_profile(page)[0]
            if icc!=found:raise ValueError('底图原片色彩空间不同，请先统一色彩配置')
    if not found:raise ValueError('没有可用素材')
    return found
def display(a,icc):
    from meteor_align.display_color import display_pixels
    if not icc or a.dtype not in (np.uint8,np.uint16):raise ValueError("无法验证用于显示的色彩数据")
    raw=a.astype(np.uint16)*257 if a.dtype==np.uint8 else a
    return np.ascontiguousarray(display_pixels(raw,False,icc))
def qimage(im,paths):
    from PyQt6.QtGui import QImage
    if im.isNull():return im
    rgb=im.convertToFormat(QImage.Format.Format_RGBA8888)
    h,w=rgb.height(),rgb.width()
    data=np.frombuffer(rgb.constBits().asstring(rgb.sizeInBytes()),np.uint8).reshape(h,w,4)
    pixels=display(data,profile(paths))
    return QImage(pixels.data,w,h,4*w,QImage.Format.Format_RGBA8888).copy()
def plans(b,W,H):
    entries=checked(b)
    if not entries:return {}
    w,h,hf,sc=size(b['args'])
    if (w,h)==(W,H):return group(entries)
    # Lower levels may round the Mercator period, so scale around the true canvas centre.
    scale=size(b['args'],4)[3]/sc if (W,H)==size(b['args'],4)[:2] else W/w
    adjusted=[]
    for r in entries:
        item=dict(r)
        for coord in ['other','xy','center']:
            item[coord]=((np.array(r[coord])+.5-np.array([w,h])*.5)*scale+np.array([W,H])*.5-.5).tolist()
        item['radius']=int(np.ceil(r['radius']*scale))
        item['scale']=scale
        adjusted.append(item)
    return group(adjusted)
def corrections(b,div):
    return plans(b,*size(b['args'],div)[:2])

"""One user-selected set per job. No case-based geometry, solver seeds or previous renders."""
import json, math, os, re
from pathlib import Path
import tifffile

def read_inputs(paths, projection, equiv=None):
    if projection not in ('mercator','surround','equirectangular'):
        raise ValueError('请选择墨卡托、小星球或等距柱状展开')
    files=tuple(Path(x).resolve(strict=True) for x in paths)
    if len(set(files))!=len(files) or len(files)<2:
        raise ValueError('请选择至少两张不同的原片')
    from .lens14 import metadata, grouped, focal5
    spec=[]; sizes=[]; stamps=[]; classes=set()
    for path in files:
        if path.suffix.lower() not in ('.tif','.tiff'):raise ValueError('原片要求 RGB TIFF')
        info=path.stat()
        stamps.append([str(path),info.st_size,info.st_mtime_ns])
        with tifffile.TiffFile(path) as tf:
            row=tf.pages[0]
            if (len(row.shape)!=3 or row.shape[2]!=3 or row.dtype.name not in ('uint8','uint16') or row.photometric!=2
                or row.planarconfig!=1 or int(row.tags.valueof('Orientation',1))!=1):
                raise ValueError(path.name+' 需要正常方向的 8/16 位 RGB 原片，不支持透明成片')
            h,w,_=row.shape
            if min(w,h)<100 or max(w,h)>30000:
                raise ValueError('原片尺寸超出本轮支持范围')
            sizes.append([w,h]); classes.add((min(w,h),max(w,h),row.dtype.name))
            spec.append(metadata(row))
    if len(classes)!=1:raise ValueError('单镜头模型要求相同像素规格，请分组')
    mm=grouped(spec,equiv)
    return dict(version=1,projection=projection,files=stamps,mm=mm,focal=focal5(tuple(n//5*5 for n in sizes[0]),mm),sizes=sizes)

def raw_grid(xy, raw):
    # Each reduced pixel spans W/floor(W/5) and H/floor(H/5). Map centres, not corners.
    import numpy as np
    h,w=raw.shape[:2]
    if w%5==0 and h%5==0:
        xy*=5
        xy+=2
    else:
        xy+=.5
        xy*=np.array([w/(w//5),h/(h//5)],np.float32)
        xy-=.5

def install_reader(module):
    import numpy as np,cv2
    from .image_sampling import reduce5 as standard
    def load(path):
        with tifffile.TiffFile(path) as tf:
            row=tf.pages[0]
            if (len(row.shape)!=3 or row.shape[2]!=3 or row.dtype.name not in ('uint8','uint16')
                or row.photometric!=2 or row.planarconfig!=1 or int(row.tags.valueof('Orientation',1))!=1
                or min(row.shape[:2])<100 or max(row.shape[:2])>30000):
                raise ValueError('原片格式或网格不符合条件')
            rgb=tifffile.memmap(path,mode='r') if row.is_memmappable else row.asarray()
            if rgb.dtype==np.uint8:
                return np.multiply(rgb,257,dtype=np.uint16)
            return np.asarray(rgb,dtype=np.uint16) if not rgb.dtype.isnative else rgb
    def shrink(rgb):
        h,w=rgb.shape[:2]
        if not w%5 and not h%5:return standard(rgb)
        return cv2.resize(rgb,(w//5,h//5),interpolation=cv2.INTER_AREA)
    module.raw=load
    module.reduce5=shrink

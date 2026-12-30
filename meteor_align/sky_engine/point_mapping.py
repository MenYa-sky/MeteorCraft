"""Batch exact centre reads. Do not use reduced proxies to veto borderline stars."""
from pathlib import Path
import ctypes as C
import cv2
import numpy as np
from .seam22 import T
try:
    _lib=C.CDLL(str(Path(__file__).resolve().parent/'mc_point_mapping.dll'))
    _points=_lib.centers25
    _points.argtypes=[C.c_int]*6+[C.c_double]*4+[C.c_void_p]*6
    _points.restype=C.c_int
except (OSError,AttributeError):
    _points=None

def viable(job,cells,stop,*,audit=False):
    m=job.mapper
    if getattr(m,'equi',True) or _points is None:return None
    by_image={}
    outside=set()
    w,h=m.config[:2]
    for c in cells:
        i,j,gx,gy=c
        x,y=gx*128+64,gy*128+64
        if min(x,y)<T or x+T>w or y+T>h:
            outside.add(c)
            continue
        for src in (i,j):by_image.setdefault(src,[]).append(c)
    for src,items in by_image.items():
        for base in range(0,len(items),4096):
            if stop():raise InterruptedError()
            part=items[base:base+4096]
            points=np.ascontiguousarray([(x*128+64,y*128+64) for _,_,x,y in part],np.int32)
            uv=np.zeros((len(part),1,2),'f')
            a=np.zeros(len(part),'B')
            sky=m.mm[src] if m.mm is not None else None
            ok=_points(len(part),*m.sizes[src],*m.config,m.R[src].ctypes.data,
                       m.alts[src].ctypes.data if sky is not None else None,
                       sky.ctypes.data if sky is not None else None,points.ctypes.data,uv.ctypes.data,a.ctypes.data)
            if not ok:return None
            good=a>0
            if sky is not None:
                good &= cv2.remap(sky,uv,None,cv2.INTER_LINEAR).ravel()>=.9299
            if audit:
                from .find25 import center_pass
                for (x,y),passed in zip(points,good):
                    assert center_pass(job,src,int(x),int(y))==passed
            outside.update(c for c,flag in zip(part,good) if not flag)
    return set(cells)-outside

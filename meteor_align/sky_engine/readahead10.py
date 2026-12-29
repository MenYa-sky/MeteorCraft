"""Windows test: prefetch only the sampled source bounding rectangle plus bilinear taps."""
import ctypes as ct
from ctypes import wintypes
import numpy as np
import cv2
class Span(ct.Structure):
    _fields_=[('start',ct.c_void_p),('bytes',ct.c_size_t)]
def hint(raw,xy,valid):
    left,right,_,_=cv2.minMaxLoc(xy[...,0],mask=valid)
    top,bottom,_,_=cv2.minMaxLoc(xy[...,1],mask=valid)
    h,w=raw.shape[:2]
    y0=max(0,int(top)-1);y1=min(h,int(bottom)+3)
    x0=max(0,int(left)-1);x1=min(w,int(right)+3)
    if y1<=y0 or x1<=x0 or not raw.flags.c_contiguous:return
    fn=getattr(ct.WinDLL('kernel32'),'PrefetchVirtualMemory',None)
    if fn is None:return
    fn.argtypes=[wintypes.HANDLE,ct.c_size_t,ct.POINTER(Span),wintypes.DWORD]
    start=raw.ctypes.data+y0*raw.strides[0]+x0*raw.strides[1]
    size=(x1-x0)*raw.strides[1]
    spans=(Span*(y1-y0))(*(Span(start+i*raw.strides[0],size) for i in range(y1-y0)))
    try:return bool(fn(-1,len(spans),spans,0))
    except OSError:return False

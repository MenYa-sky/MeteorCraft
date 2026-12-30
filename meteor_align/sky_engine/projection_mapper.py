import ctypes as C, os
from pathlib import Path
import cv2,numpy as np
_dll=C.CDLL(str(Path(__file__).with_name("mc_projection_map.dll")))
fun=_dll.render7
fun.argtypes=[C.c_int]*9+[C.c_double]*4+[C.c_void_p]*5+[C.c_int]
fun.restype=C.c_int

class Mapper:
 def __init__(self,images,rotation,geometry,mode,shape,fov,zones):
    if mode not in ('stereo','unrolled'):raise ValueError(mode)
    from .guards7 import validate_solution
    validate_solution(len(images),rotation,*geometry)
    self.R=np.ascontiguousarray(rotation.transpose(0,2,1),np.float64)
    self.config=(*shape,int(mode=='stereo'),fov,*geometry)
    self.sizes=[im.shape[1::-1] for im in images]
    self.threads=int(os.getenv('MAP_THREADS','8'))
    self.alts=self.mm=None
    if zones is not None:
        prob,sky,ground=zones
        self.alts=np.ascontiguousarray(np.stack([sky,ground],axis=1).transpose(0,1,3,2),np.float64)
        if self.alts.shape!=(len(images),2,3,3) or not np.isfinite(self.alts).all() or len(prob)!=len(images):raise ValueError("invalid zones")
        self.mm=[cv2.resize(cv2.GaussianBlur(np.asarray(p,np.float32),(0,0),2.2),size) for size,p in zip(self.sizes,prob)]
 def project(self,j,l,b,r,e):
    h,w=e-b,r-l
    alpha=np.zeros((h,w),np.uint8)
    xy=np.zeros((h,w,2),np.float32)
    if not fun(w,h,*self.sizes[j],l,b,*self.config,self.R[j].ctypes.data,
        self.alts[j].ctypes.data if self.alts is not None else None,
        self.mm[j].ctypes.data if self.mm is not None else None,xy.ctypes.data,alpha.ctypes.data,self.threads):
        raise RuntimeError('map7 failed')
    return alpha,xy

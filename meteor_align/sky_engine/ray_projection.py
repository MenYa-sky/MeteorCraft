import ctypes as ct
from pathlib import Path
import numpy as np
import sys
from . import mapview
dll=ct.CDLL(str(Path(__file__).resolve().with_name('mc_ray_projection.dll')))
dll.project.argtypes=[ct.c_void_p]*2+[ct.c_int]*4+[ct.c_double]*4+[ct.c_void_p]*3
dll.project.restype=ct.c_int
rays_count=0
def native_map(source,rays):
 H,W=rays.shape[:2];h,w=source.pixels.shape[:2]
 m=np.ascontiguousarray(source.world_to_camera,dtype=np.float64)
 x=np.ascontiguousarray(rays,dtype=np.float64)
 assert x.shape==(H,W,3) and m.shape==(3,3)
 out=np.empty((H,W,2),np.float32);facing=np.empty((H,W),np.float64);bb=np.empty(5,np.int32)
 ok=dll.project(x.ctypes.data,m.ctypes.data,H,W,w,h,source.focal,source.k1,source.k2,source.turn_radius_squared,out.ctypes.data,facing.ctypes.data,bb.ctypes.data)
 global rays_count
 rays_count+=int(bb[4])
 if not ok:return
 t,b,l,r=bb[:4];roi=np.s_[t:b,l:r]
 return roi,out[roi],facing[roi]

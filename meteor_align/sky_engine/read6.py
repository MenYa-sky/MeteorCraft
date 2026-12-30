import numpy as np,cv2,os,time,tifffile,threading
from .image_sampling import reduce5
from functools import lru_cache
import ctypes as ct
from .image_sampling import _dll
store={};metrics={};tiles={}
@lru_cache(None)
def lock(p):return threading.Lock()
capture=False
def raw(p):
 with tifffile.TiffFile(p) as tf:
    im=tf.pages[0]
    assert im.shape in ((6000,4000,3),(4000,6000,3)) and im.dtype==np.uint16 and im.photometric==2 and im.tags.get('Orientation',1)==1 and im.planarconfig==1
    return tifffile.memmap(p,mode='r') if im.is_memmappable else im.asarray()
def read(p):
 with lock(p):
    if p not in store:
        t=time.perf_counter()
        a=raw(p)
        if os.getenv('CVBASE'):
            out=cv2.resize(a,(a.shape[1]//5,a.shape[0]//5),interpolation=cv2.INTER_AREA)
        else:
            out=reduce5(a)
        b=np.empty(out.shape,np.uint8)
        _dll.mc_gray16_u8(out.ctypes.data,b.ctypes.data,out.size)
        if capture:tiles[p]=cv2.resize(a,(320,320))
        metrics[p.name]=(a.shape,a.nbytes,time.perf_counter()-t)
        store[p]=b
    return store[p]
def gray(p):
 from . import cpfast
 return cpfast._scale_bgr(cv2.cvtColor(read(p),cv2.COLOR_RGB2BGR))
def infer(ps):
 from meteor_align import sky_segment as seg
 masks=[]
 for p in ps:
    rgb=(tiles.pop(p) if p in tiles else cv2.resize(raw(p),(320,320))).astype(np.float32)/65535
    blob=((rgb-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype('float32')
    with seg._lock:mask=seg._infer(blob,True)
    assert seg._valid_mask(mask)
    masks.append(mask.copy())
 return np.stack(masks)

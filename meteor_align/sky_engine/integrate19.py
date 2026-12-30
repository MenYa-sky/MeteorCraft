"""Read-only use of existing MeteorCraft seam and multiband modules on identical projected pixels."""
import sys,os
from pathlib import Path
import time,json,cv2,numpy as np
from PIL import Image
from . import coordinates; from . import read6 as read13; from . import preview_renderer as K
from meteor_align.automatic_seams import optimize
from meteor_align.viewport_blend import blend_window
clock=time.perf_counter
from .parallel import preview_pool
from collections import deque
def ordered_layers(ps,R,lens,zones,cut,h,w,field=None,proxy=None):
 # Each worker holds at most one raw TIFF, one map and one accumulator.
 # The main thread consumes them in input order. No worker touches owner or seams.
 workers=min(3,max(1,int(os.getenv("MC5_JOBS","3"))))
 def build(j):
    path=ps[j]
    zz=tuple(v[j:j+1] for v in zones) if zones else None
    start=clock()
    a,coords=coordinates.preview([path],R[j:j+1],*lens,zones=zz,record=True,sources=read13.store if field is None else proxy)
    img=a[:h]; img[cut[:h]]=0
    mask=img[:,:,3]>0
    if os.getenv('MC5_SHADOW'):
        ref=K.preview([path],R[j:j+1],*lens,zones=zz)[:h]
        ref[cut[:h]]=0
        assert np.array_equal(ref,img),(path,'map difference')
    y,x=np.nonzero(mask)
    xy=coords[y,x,:2].astype(np.float32)
    del coords
    tmap=clock()
    layer=np.zeros((h,w,4),np.uint16)
    raw=read13.raw(path) if len(y) else None
    tload=clock()
    if raw is not None:
        if field is not None:
            from .local19 import inverse
            inverse(xy,field[j],raw.shape[1]//5,raw.shape[0]//5)
            from .job13 import raw_grid
            raw_grid(xy,raw)
            np.clip(xy,0,[raw.shape[1]-1,raw.shape[0]-1],out=xy)
        else:xy=xy*5+2
        if len(y)>200:assert np.ptp(xy,axis=0).max()>10
        assert np.max(xy[:,0])<raw.shape[1]+3 and np.max(xy[:,1])<raw.shape[0]+3
        padded=np.pad(xy,((0,(-len(xy))%512),(0,0)),mode='edge').reshape(-1,512,2)
        acc=np.zeros(padded.shape[:2]+(3,),np.uint32)
        grid=np.empty_like(padded)
        for dy in (-1.65,0,1.65):
            for dx in (-1.65,0,1.65):
                np.add(padded,np.float32([dx,dy]),out=grid)
                acc+=cv2.remap(raw,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        layer[y,x,:3]=((acc.reshape(-1,3)[:len(x)]+4)//9).astype(np.uint16)
        layer[y,x,3]=img[y,x,3].astype(np.uint16)*257
        # Full check as in the original comparison.
        if len(y)>10000:
            at=(y,x)
            assert np.median(np.abs(img[at][:,:3].astype(float)-layer[at][:,:3]/257.))<6
    return mask,layer,[tmap-start,tload-tmap,clock()-tload]
 with preview_pool(workers) as pool:
    ring=deque()
    for j in range(len(ps)):
        ring.append(pool.submit(build,j))
        if len(ring)==workers:yield ring.popleft().result()
    while ring:yield ring.popleft().result()

def integrate(name,src,p,cut,args,zones,t,field=None,proxy=None,*,completed=None):
 h,w=src.shape[:2]
 ps,R,*lens=args
 base=src
 setup=clock()
 valid=base[:,:,3]>0
 owner=np.where(valid,p[:,:,0],-1).astype(np.int32)
 layers=[];masks=[];images=[]
 perf=[]
 stamp=clock()
 for mask,layer,part in ordered_layers(ps,R,lens,zones,cut,h,w,field,proxy):
    perf.append(part)
    layers.append((0,0,layer));masks.append(mask);images.append(layer[:,:,:3])
 assert np.array_equal(np.logical_or.reduce(masks),valid)
 t1=clock()
 mc,log=optimize(images,masks,owner)
 t2=clock()
 out=blend_window(layers,mc,0,0,lambda:False)
 t3=clock()
 if os.getenv('DIRECT'):name+='-raw'
 out=np.rint(out/257.).astype(np.uint8)
 assert np.array_equal(base[:,:,3],out[:,:,3])
 completed(args,zones,mc,masks,field,out)

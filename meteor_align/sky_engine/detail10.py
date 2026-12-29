from .period16 import pixels as period_px, mercator_scale
"""Native-sized local sampling from the restored P6 geometry. Never opens a rendered image."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
import cv2,numpy as np,tifffile
from meteor_align.project import signature
from meteor_align.partitioned_panorama import HALO
from .io8 import check
from .roi13 import Mapper
from .job13 import raw_grid
from meteor_align.viewport_blend import blend_window
from math import ceil
from . import read6
class Detail:
 def __init__(self,model,size,paths):
    from .order18 import for_render
    self.model=for_render(model)
    from .output22 import profile, plans
    self.profile=profile(paths)
    self.plans=plans(self.model,*size)
    self.paths=paths
    self.size=size
    self.signatures=tuple(map(signature,paths))
    self.raw={}
    self.mapper=None
    self._check_sources(lambda:False)
 def _check_sources(self,cancel):
    check(cancel)
    if list(map(signature,self.paths))!=[p[:3] for p in self.model['identity']['sources']]:raise ValueError('changed original')
 def _crop_box(self,tile,bounds,box):
    l,t=bounds[:2];x,y,r,b=box
    return tile[y-t:b-t,x-l:r-l]
 def render(self,directory,box,cancel,budget,*,observe,include_margin):
    start=clock()
    self._check_sources(cancel)
    paths,R,f,k1,k2,mode,w,h,hf=self.model['args']
    W,H=self.size
    if mode=='stereo':sc=W/w;HF=hf
    else:
        sc=mercator_scale(f,w,h,hf,W,H)
        HF=W*360/(period_px(w,hf)*sc)
    masks=self.model['masks']
    mc=self.model['mc']
    if self.mapper is None:
        sizes=[]
        for path in paths:
            with tifffile.TiffFile(path) as tf:
                page=tf.pages[0]
                sizes.append(np.empty((page.imagelength//5,page.imagewidth//5),np.uint8))
        self.mapper=Mapper(sizes,R,(f,k1,k2),mode,(W,H),HF,self.model['zones'])
    self.mapper.threads=2
    x,y,right,bottom=box
    l=max(0,(x-HALO)//64*64);b=max(0,(y-HALO)//64*64)
    r=min(W,ceil((right+HALO)/64)*64);e=min(H,ceil((bottom+HALO)/64)*64)
    xx=np.clip(((np.arange(l,r)+.5-W*.5)/sc+w*.5).astype(int),0,w-1)
    yy=np.clip(((np.arange(b,e)+.5-H*.5)/sc+h*.5).astype(int),0,h-1)
    own=mc[yy[:,None],xx[None,:]]
    layers=[(0,0,np.empty((0,0,4),np.uint16))]*len(paths)
    ids=[j for j,mask in enumerate(masks) if mask[max(0,yy[0]-3):yy[-1]+5,max(0,xx[0]-3):xx[-1]+5].any()]
    touched=[]
    from meteor_align.viewport_blend import _feed_area
    from threading import Lock,BoundedSemaphore
    import os
    samples=[]
    lock=Lock()
    gates=BoundedSemaphore(max(1,min(4,int(os.getenv('P10_READERS','4')))))
    # An owner always needs the same 64px phase and pyramid apron as blend_window.
    # Missing neighbour colours require the original full-window distance transform.
    def project(j,rect=None):
        check(cancel)
        ts=clock()
        u,v,U,V=rect or (0,0,r-l,e-b)
        a,xy=self.mapper.project(j,l+u,b+v,l+U,b+V)
        if rect and not a.all():
            check(cancel)
            u,v=0,0
            a,xy=self.mapper.project(j,l,b,r,e)
            rect=None
        col,row,ww,hh=cv2.boundingRect(a)
        if not ww:return j,None
        sl=np.s_[row:row+hh,col:col+ww]
        xy=xy[sl]
        lay=np.empty((hh,ww,4),np.uint16)
        check(cancel)
        tm=clock()
        with gates:
            check(cancel)
            ts_io=clock()
            raw=read6.raw(paths[j])
            if self.model.get('field19') is not None:
                from .local19 import inverse
                inverse(xy,self.model['field19'][j],raw.shape[1]//5,raw.shape[0]//5)
            raw_grid(xy,raw)
            if self.plans:
                from .output22 import apply
                apply(xy,a[sl],self.plans,j,l+u+col,b+v+row)
            tr=clock()
            advised=None
            if os.name=='nt' and os.getenv('P10_HINT','1')=='1' and isinstance(raw,np.memmap) and mode=='stereo':
                from .readahead10 import hint
                advised=hint(raw,xy,a[sl])
            th=clock()
            check(cancel)
            lay[:,:,:3]=cv2.remap(raw,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        lay[:,:,3]=a[sl].astype(np.uint16)*257
        with lock:samples.append((j,ww*hh,tm-ts,tr-ts_io,th-tr,clock()-th,rect is not None,ts_io-tm,advised))
        return j,(u+col,v+row,lay)
    prep=clock()
    direct=set(np.unique(own).tolist())
    primary=[j for j in ids if j in direct]
    narrow=(not self.plans and mode=='stereo' and direct.issubset(primary))
    with ThreadPoolExecutor(max_workers=4) as pool:
        def load(j):
            return project(j,_feed_area((own==j).astype(np.uint8)) if narrow else None)
        def collect(indices,fn):
            for j,piece in pool.map(fn,indices):
                check(cancel)
                if piece is not None:
                    layers[j]=piece
                    touched.append(j)
        collect(primary,load)
        if len(ids)>len(primary) or narrow:
            complete=np.zeros_like(own,dtype=bool)
            for j in touched:
                u,v,lay=layers[j]
                sl=np.s_[v:v+lay.shape[0],u:u+lay.shape[1]]
                complete[sl]|=(own[sl]==j)&(lay[...,3]==65535)
            if not complete.all():
                # The fallback owner may need pixels anywhere. Restore untrimmed layers.
                if narrow:
                    touched.clear()
                    collect(ids,project)
                else:collect([j for j in ids if j not in direct],project)
    observe('per_frame',samples)
    mapped=clock()
    self._check_sources(cancel)
    observe('inputs',touched)
    out=blend_window(layers,own,0,0,cancel)
    self._check_sources(cancel)
    observe('timings',[prep-start,mapped-prep,clock()-mapped,len(ids)])
    if mode=='unrolled' and W>round(period_px(w,hf)*sc):
        from .wrap24 import trim
        trim(out[y-b:bottom-b,x-l:right-l],box,self.mapper,masks,(w,h),(W,H),sc,period_px(w,hf)*sc,cancel)
        self._check_sources(cancel)
    if getattr(self,'native16',False):return out[y-b:bottom-b,x-l:right-l].copy()
    from .output22 import display
    rgb=out[y-b:bottom-b,x-l:right-l]
    return box, display(rgb,self.profile)

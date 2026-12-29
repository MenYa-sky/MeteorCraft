from .period16 import pixels as period_px
from pathlib import Path
import os,time,json,cv2,numpy as np
from . import read6 as read13
from meteor_align.viewport_blend import blend_window
clock=time.perf_counter
from . import canvas0
from .roi13 import Mapper
from .job13 import raw_grid
from meteor_align.render_resources import available_memory,process_memory
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from meteor_align.performance import workers
from .io8 import publish, check, band as stripe
from math import pi,tan,radians
from meteor_align.partitioned_panorama import HALO


def _open_sources(paths, stack, workspace, cancel):
    """Map original TIFFs directly. Bound retained decoded RGB for compressed/8-bit input."""
    budget = min(256 * 1024**2, (available_memory() or 0) // 16)
    sources = []
    folder = None
    for i, path in enumerate(paths):
        check(cancel)
        image = read13.raw(path)
        if not isinstance(image, np.memmap):
            if image.nbytes <= budget:
                budget -= image.nbytes
            else:
                if folder is None:
                    folder = Path(stack.enter_context(TemporaryDirectory(dir=workspace)))
                backing = folder / f'{i}.rgb'
                image.tofile(backing)
                image = np.memmap(backing, dtype=image.dtype, mode='r', shape=image.shape)
        if isinstance(image, np.memmap):
            stack.callback(image._mmap.close)
        sources.append(image)
    return sources


def _run_tiles(pool, columns, lanes, compute, store, cancel):
    """Refill the first free slot. Only the caller writes the disjoint output rectangles."""
    pending = set()
    columns = iter(columns)
    elapsed = 0.
    try:
        while True:
            while len(pending) < lanes:
                x = next(columns, None)
                if x is None:
                    break
                check(cancel)
                pending.add(pool.submit(compute, x))
            if not pending:
                return elapsed
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            while ready:
                elapsed += store(ready.pop())
    finally:
        for job in pending:
            job.cancel()


def export(k,tag,args,zones,mc,masks,cancel=lambda:False,progress=lambda *a:None,validate=lambda:None,div=4,destination=None,field=None,plans=None,*,workspace=None,dimensions=None):
 t=clock()
 ps,R,f,k1,k2,mode,w,h,hf=args
 from .output22 import profile, apply
 icc=profile(ps)
 stereo=mode=='stereo'
 if destination is None or workspace is None:raise ValueError('需要独立输出位置')
 if div not in (1,4):raise ValueError("scale")
 check(cancel)
 log={'band_lanes':[]}
 limit=max(1,min(int(os.getenv("P9_LANES","4")), (os.cpu_count() or 2)//4))
 P=round(2*pi*f*5/div)
 if stereo:
    W=H=round(4*f*5*tan(radians(hf)/4)/div)
    sc=W/w;HF=hf
 else:
    sc=P/period_px(w,hf)
    W=round(sc*w);H=round(sc*h);HF=W*360/P
 if dimensions is not None:
    W,H=dimensions
    if stereo:sc=W/w;HF=hf
    else:
        from .period16 import mercator_scale
        sc=mercator_scale(f,w,h,hf,W,H)
        P=period_px(w,hf)*sc
        HF=W*360/P
 def xs(a):return (a-W*.5)/sc+w*.5
 def ys(a):return (a-H*.5)/sc+h*.5
 print(k,'output',W,H,sc,flush=True)
 def inputs(l,b,r,e):
    x1,x2=max(0,int(xs(l))-3),min(w,int(xs(r))+4)
    y1,y2=max(0,int(ys(b))-3),min(h,int(ys(e))+4)
    return [j for j,m in enumerate(masks) if m[y1:y2,x1:x2].any()]
 def tile(l,b,r,e):
    xx=np.clip(xs(np.arange(l,r)+.5).astype(int),0,w-1)
    yy=np.clip(ys(np.arange(b,e)+.5).astype(int),0,h-1)
    own=mc[yy[:,None],xx[None,:]]
    layers=[(0,0,np.empty((0,0,4),np.uint16))]*len(ps)
    for j in inputs(l,b,r,e):
        check(cancel)
        a,xy=mapper.project(j,l,b,r,e)
        x,y,ww,hh=cv2.boundingRect(a)
        if not ww:continue
        sl=np.s_[y:y+hh,x:x+ww]
        xy=xy[sl]
        if field is not None:
            from .local19 import inverse
            inverse(xy,field[j],raw[j].shape[1]//5,raw[j].shape[0]//5)
        raw_grid(xy,raw[j])
        if plans:apply(xy,a[sl],plans,j,l+x,b+y)
        lay=np.empty((hh,ww,4),np.uint16)
        def sample(src):
            lay[:,:,:3]=cv2.remap(src,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        if isinstance(raw[j],np.memmap) and raw[j].flags.c_contiguous:
            with stripe(raw[j],0,len(raw[j]),'r') as im:sample(im)
        else:sample(raw[j])
        lay[:,:,3]=a[sl].astype(np.uint16)*257
        layers[j]=(x,y,lay)
    t3=clock()
    out=blend_window(layers,own,0,0,cancel)
    return out,clock()-t3
 T=1792;blend=0;boxes=[];drops=0
 final=destination
 fixed=mode in ('stereo','equi')
 with publish(final,workspace,fixed or dimensions is not None,H,W,cancel,validate,icc) as (stage,crop), ExitStack() as stack, ThreadPoolExecutor(max_workers=limit) as pool:
    # Keep one pool, but reassess usable memory only between fully drained
    # bands. No worker can observe a change in mapper.threads mid-projection.
    raw=_open_sources(ps,stack,workspace,cancel)
    mapper=Mapper([np.empty((im.shape[0]//5,im.shape[1]//5),np.uint8) for im in raw],R,(f,k1,k2),mode,(W,H),HF,zones)
    t1=t2=clock()
    for y in range(0,H,T):
        check(cancel)
        n=workers(1250*1024**2,limit=limit)
        mapper.threads=max(1,8//n)
        log['band_lanes'].append(n)
        y1=min(y+T,H)
        with stripe(stage,y,y1) as section:
            # Only the consumer touches the output mapping. In-flight tiles are bounded.
            def compute(x):
                check(cancel)
                x1=min(x+T,W)
                l,b=max(x-HALO,0),max(y-HALO,0)
                a,bs=tile(l,b,min(W,x1+HALO),min(H,y1+HALO))
                return x,x1,a[y-b:y1-b,x-l:x1-l].copy(),bs
            def store(job):
                x,x1,rgba,bs=job.result()
                check(cancel)
                section[:,x:x1]=rgba
                return bs
            blend+=_run_tiles(pool,range(0,W,T),n,compute,store,cancel)
            if not fixed and W>P:
                band=section
                dup=canvas0.duplicate_cut(band[:,:,3],int(round(P)))
                drops+=int(dup.sum());band[dup]=0;del band
            box=None if fixed else canvas0.tight_box([(0,y,section[:,:,3])])
            if box:boxes.append(box)
        progress('全尺寸重投影与多频段融合',min(98,round(98*y1/H)))
        print(k,y1,'/',H,round(clock()-t,2),round(blend,2),flush=True)
    t4=clock()
    if not fixed and not boxes:raise ValueError('empty output')
    x0,y0,x1,y1=(0,0,W,H) if fixed else (min(a for a,b,c,d in boxes),min(b for a,b,c,d in boxes),max(c for a,b,c,d in boxes),max(d for a,b,c,d in boxes))
    if dimensions is not None:x0,y0,x1,y1=0,0,W,H
    if dimensions is None and not fixed and min(x0,y0,W-x1,H-y1)<=0:raise ValueError('unsafe bounds')
    crop[:]=[x0,y0,x1,y1]
 t5=clock()
 meta=dict(corrected_sources=len(plans or {}),icc=__import__("hashlib").sha256(icc).hexdigest(),div=div,lanes=max(log["band_lanes"]),memory=process_memory(),tag=tag,view=[mode,W,H,HF],period=P,box=[x0,y0,x1,y1],scale=sc,drops=drops,prepare=t1-t,seams=t2-t1,warp_and_blend=t4-t2,blend=blend,write=t5-t4,seconds=t5-t,log=log)

 return meta

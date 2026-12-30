"""Bounded verification in camera space. Plan keys include all active transforms and seam owners."""
import ctypes as C
from pathlib import Path
import json,math,time,hashlib,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2,tifffile
from .period16 import pixels
from .roi13 import Mapper
from .seam22 import blocks, measure, propose, preflight, check, raw_grid, mono, high, shape, feature
from . import read6
clock=time.perf_counter
here=Path(__file__).resolve().parent
dll=C.CDLL(str(here/'mc_star_verify.dll'))
ptr=C.c_void_p
dll.refine.argtypes=[ptr,ptr,C.c_int,ptr,ptr]
dll.star.argtypes=[ptr,C.c_int,ptr]
dll.planet.argtypes=[ptr,C.c_int,C.c_double,C.c_double,C.c_double,ptr]
dll.planet.restype=None
def metrics(a):
    gray=mono(a)
    gray=np.ascontiguousarray(np.clip(gray-np.median(gray),0,65535),np.uint16)
    out=np.zeros(4)
    assert gray.shape[0]==gray.shape[1] and dll.star(gray.ctypes.data,len(gray),out.ctypes.data)==1
    return out
def ncc(a,b,xy):
    def f(im):
        g=cv2.GaussianBlur(mono(im),(0,0),.75)
        return np.ascontiguousarray((g-g.min())/max(np.ptp(g),1),'f')
    # LocalNccPeak rounds its two centres. Sample around their actual subpixel
    # coordinates so the returned offset is the residual, not the rounding error.
    a,b=[cv2.getRectSubPix(f(im),(23,23),tuple(pt)) for im,pt in zip((a,b),xy)]
    q=np.full(4,11.,'d')
    assert a.shape==b.shape==(len(a),len(a)) and q.size==4 and np.all((q>=8)&(q<len(a)-8))
    out=np.zeros(6)
    rc=dll.refine(a.ctypes.data,b.ctypes.data,len(a),q.ctypes.data,out.ctypes.data)
    if rc<0:raise RuntimeError('PT13 NCC')
    return out, bool(rc and min(out[:2])>.66 and np.linalg.norm(out[2:4]+out[4:])<.45 and np.linalg.norm(out[2:4])<.85)
def size(args,div=1):
    ps,R,f,a,b,mode,w,h,hf=args;P=round(10*math.pi*f/div)
    if mode=='stereo':
        W=round(20*f*math.tan(math.radians(hf)/4)/div)
        return W,W,hf,W/w
    sc=P/pixels(w,hf);W=round(w*sc)
    return W,round(h*sc),W*360/P,sc
class Job:
    def __init__(self,b):
        self.args=b['args'];self.owner=b['mc']; self.zones=b['zones']
        ps,R,f,a,c,m,w,h,hf=self.args
        self.paths=ps
        W,H,F,self.scale=size(self.args)
        self.center=np.array([W,H])/2-.5;self.pc=np.array([w,h])/2-.5
        shapes=[]
        for path in ps:
            with tifffile.TiffFile(path) as tf:shapes.append(np.empty(tuple(v//5 for v in tf.pages[0].shape[:2]),np.uint8))
        self.mapper=Mapper(shapes,R,(f,a,c),m,(W,H),F,self.zones)
        self.mapper.threads=1
    def pair(self,r,raw):
        center=np.rint(r['center']).astype(int);l,b=center-25
        result=[]
        for src in (r['anchor'],r['moving']):
            mask,g=self.mapper.project(src,l,b,l+51,b+51)
            raw_grid(g,raw[src])
            result.append(cv2.remap(raw[src],g,None,cv2.INTER_LINEAR))
        return ncc(*result,np.array([r['xy'],r['other']])-[l,b])
def key(b):
    h=hashlib.sha256(b'projection-22-v5')
    for a in [b['mc'],b['args'][1],b.get('field19'),*(b['zones'] or ())]:
        if a is not None:h.update(np.ascontiguousarray(a).view('B'))
    h.update(np.ascontiguousarray(b['masks'],dtype='B'))
    h.update(json.dumps([b['args'][2:],[p.stat().st_size for p in b['args'][0]]]).encode())
    return h.hexdigest()
def plan(b,stop=lambda:False):
    t=clock();sig=key(b)
    if b.get('field19') is not None:return dict(sig=sig,active=[],reason='separate field in use',seconds=0)
    job=Job(b);raw=[read6.raw(v) for v in job.paths]
    cells=blocks(job)
    def task(c):
        if stop():raise InterruptedError()
        return measure(job,raw,c)
    with ThreadPoolExecutor(4) as pool:rows=[r for r in pool.map(task,cells) if r]
    p=propose(job,dict(rows=rows))
    t1=clock()
    approved=[];details=[]
    for r in p:
        if stop():raise InterruptedError()
        test=preflight(job,raw,r)
        if isinstance(test,str):continue
        r['residual']=test
        r['radius']=int(np.ceil(3.5+2.36*np.linalg.norm(np.subtract(r['other'],r['xy']))))
        nc,passed=job.pair(r,raw)
        test=check(job,raw,r)
        if test=='safe':
            a=preflight(job,raw,r)
            if isinstance(a,str):test=a
            else:
                r['residual']=a
                if passed:approved.append(r)
        if passed and test in ('neighbour','core'):
            from .rescue22 import alternative
            alt=alternative(job,raw,r)
            if alt and alt.get('balanced') and min(nc[:2])>.87:
                approved.append(alt);test='symmetric'
        details.append(dict(record=r,ncc=nc.tolist(),pass13=passed,gate=test))
    if key(b)!=sig:raise ValueError('stale input')
    return dict(sig=sig,active=approved,seconds=clock()-t,find=t1-t,blocks=len(cells),checks=details)
def compact(data):
    return {k:data[k] for k in ('sig','active')}
def checked(b):
    data=b.get('verified22')
    if not data:return []
    if data['sig']!=key(b):raise ValueError('校正依据与画布、接缝或来源不符')
    for r in data['active']:
        if not (0<=r['moving']<len(b['args'][0]) and 0<=r['anchor']<len(b['args'][0]) and r['anchor']!=r['moving'] and 0<r['radius']<=50 and np.isfinite([r['center'],r['xy'],r['other']]).all() and np.linalg.norm(np.subtract(r['xy'],r['other']))<=11.51):raise ValueError('越界的局部校正')
        W,H,_,_=size(b['args'])
        x,y=r['center']
        if not (0<=x<W and 0<=y<H and np.allclose(r['center'],.5*np.add(r['xy'],r['other']),rtol=0,atol=.001)):
            raise ValueError('校正位置与同名星不符')
    return data['active']

"""Two-source local trial. Only the original is blended until a split is confirmed.
Data is private to a single candidate, including any different-radius retries.
"""
import numpy as np
import cv2
from .seam22 import high, shape, group, apply, raw_grid, preflight, blend_window

class Trial:
    def __init__(self,job,raw,r,stop):
        self.j=job
        self.raw=raw
        self.stop=stop
        self.prepared={}
        self.first=None
        self.rendered=0
        x,y=np.rint(r['center']).astype(int)
        l,b=(np.array([x,y])//64)*64-128
        self.l,self.b=l,b
        side=320
        xx=np.rint((np.arange(side)+l-job.center[0])/job.scale+job.pc[0]).astype(int)
        yy=np.rint((np.arange(side)+b-job.center[1])/job.scale+job.pc[1]).astype(int)
        self.target=job.owner[np.clip(yy,0,job.owner.shape[0]-1)[:,None],np.clip(xx,0,job.owner.shape[1]-1)[None,:]]
        self.crop=np.s_[y-b-64:y-b+64,x-l-64:x-l+64]
        self.layers=[(0,0,np.empty((0,0,4),np.uint16))]*len(raw)
        self.points=[np.array(r[key])-[x-64,y-64] for key in ('xy','other')]
        Y,X=np.indices((128,128))
        self.dist=lambda z:np.hypot(X-z[0],Y-z[1])
        self.dmid=self.dist((self.points[0]+self.points[1])*.5)
    def abort(self):
        if self.stop():raise InterruptedError()
    def prepare(self,src):
        self.abort()
        if src not in self.prepared:
            m,g=self.j.mapper.project(src,self.l,self.b,self.l+320,self.b+320)
            raw_grid(g,self.raw[src])
            self.prepared[src]=m,g
        return self.prepared[src]
    def layer(self,src,trial=None):
        m,g=self.prepared[src]
        if trial is not None:
            # apply mutates a sampling grid. Every retry starts from the pristine coordinates.
            g=g.copy()
            apply(g,m,group([trial]),src,self.l,self.b)
        im=np.empty((320,320,4),np.uint16)
        im[:,:,:3]=cv2.remap(self.raw[src],g,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        im[:,:,3]=m.astype('uint16')*257
        return (0,0,im)
    def blend(self,layers):
        self.abort()
        self.rendered+=1
        return high(blend_window(layers,self.target,0,0,self.stop)[self.crop])
    def original(self,r):
        # Retrying the same star can change radius, so repeat coverage/third source checks.
        local=self.dmid<=r['radius']+5
        own=self.target[self.crop]
        pair=(r['anchor'],r['moving'])
        if np.any(local & (own!=pair[0]) & (own!=pair[1])):return 'junction'
        for src in pair:
            if not self.prepare(src)[0][self.crop][local].all():return 'edge'
        if self.first is None:
            for src in pair:self.layers[src]=self.layer(src)
            self.first=self.blend(self.layers)
    def corrected(self,r):
        layers=self.layers.copy()
        if r.get('balanced'):layers[r['anchor']]=self.layer(r['anchor'],r)
        layers[r['moving']]=self.layer(r['moving'],r)
        return self.blend(layers)

def check(ctx,r):
    reason=ctx.original(r)
    if reason:return reason
    first=ctx.first
    A,B=ctx.points
    dist=ctx.dist

    # Demand that the output actually shows two peaks from this matched pair.
    noise=1.4826*np.median(abs(first-np.median(first)))+1
    def nearest(h,p):
        v,u=np.where((h==cv2.dilate(h,np.ones((3,3),'B')))&(dist(p)<3.25)&(h>2.6*noise))
        if not len(u):return
        m=np.argmin(dist(p)[v,u])
        return np.array([u[m],v[m]])
    a,bp=nearest(first,A),nearest(first,B)
    if a is None or bp is None or np.linalg.norm(a-bp)<2.85:return 'unsplit'
    am,bm=first[tuple(a[::-1])],first[tuple(bp[::-1])]
    if min(am,bm)<.28*max(am,bm):return 'weak'
    last=ctx.corrected(r)
    target_star=(A+B)*.5 if r.get('balanced') else A
    anew=nearest(last,target_star)
    if anew is None or np.linalg.norm(anew-target_star)>1.35:return 'unstable'
    c,d=shape(last,*anew),shape(first,*a)
    if c is None or d is None or c[3] or c[2]>d[2]*1.13:return 'core'
    if last[tuple(anew[::-1])]<.78*max(am,bm):return 'dim'
    # Detect displaced, lost or newly split neighbours in both directions, down to faint stars.
    nearby=(np.minimum(dist(A),dist(B))>8.0)&(dist((A+B)*.5)<r['radius']+9)
    for img,out in ((first,last),(last,first)):
        v,u=np.where(nearby&(img==cv2.dilate(img,np.ones((3,3),'B')))&(img>5.4*noise))
        for xx1,yy1 in zip(u,v):
            sh=shape(img,xx1,yy1);sh2=shape(out,xx1,yy1)
            if sh is None or sh2 is None:return 'neighbour'
            if np.linalg.norm(sh[:2]-sh2[:2])>1.45 or (img is first and not sh[3] and sh2[3]):return 'neighbour'
            ratio=out[yy1-1:yy1+2,xx1-1:xx1+2].max()/img[yy1,xx1]
            if not .7<ratio<1.4:return 'neighbour'
    return 'safe'

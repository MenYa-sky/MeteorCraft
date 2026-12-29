"""Cache only the overlapping projection of nearby cells during one sky pass."""
import numpy as np
import cv2
from .seam22 import T, peaks, paired, raw_grid

def blocks(job):
    # Keep the same 0.5 pixel convention and intentionally ignore the exterior seam.
    a=job.owner
    tables=[]
    for ax,neighbour in enumerate((a[:-1,1:],a[1:,:-1])):
        cur=a[1:,1:]
        v,u=np.nonzero((cur!=neighbour)&(cur>=0)&(neighbour>=0))
        i,j=cur[v,u],neighbour[v,u]
        pos=np.column_stack((u+1.,v+1.))
        pos[:,1-ax]-=.5
        g=np.rint((pos-job.pc)*job.scale+job.center).astype(int)//128
        tables.append(np.column_stack((np.minimum(i,j),np.maximum(i,j),g)))
    return sorted(set(map(tuple,np.concatenate(tables).tolist())))

def groups(cells):
    # Contiguous batches share the exact 128 grid phase. Bound both memory and overdraw.
    indices=sorted(range(len(cells)),key=lambda i:(cells[i][:2],cells[i][2]//3,cells[i][3]//3))
    batch=[]
    for idx in indices:
        i,j,x,y=cells[idx]
        key=i,j,x//3,y//3
        if batch and key!=prev:
            yield batch
            batch=[]
        batch.append((idx,cells[idx]));prev=key
    if batch:yield batch

def center_pass(job,src,x,y):
    # Same projection, no file read. Keep borderline samples for full precision remap.
    m,g=job.mapper.project(src,x,y,x+1,y+1)
    if not m[0,0]:return False
    sky=job.mapper.mm
    return sky is None or cv2.remap(sky[src],g,None,cv2.INTER_LINEAR)[0,0]>=.9299

def batch(job,raw,work,stop):
    if stop():raise InterruptedError()
    eligible=[]
    for idx,(i,j,gx,gy) in work:
        x,y=gx*128+64,gy*128+64
        if min(x,y)<T or x+T>2*job.center[0]+1 or y+T>2*job.center[1]+1:continue
        if job.centers is not None:
            if (i,j,gx,gy) not in job.centers:continue
        elif not center_pass(job,i,x,y) or not center_pass(job,j,x,y):continue
        eligible.append((idx,x,y))
    if not eligible:return [],0,0
    _,xs,ys=zip(*eligible)
    l,t,r,b=min(xs)-T,min(ys)-T,max(xs)+T,max(ys)+T
    cost=(r-l)*(b-t)
    if len(eligible)>1 and cost>=len(eligible)*(2*T)**2:
        # Rare diagonally opposite cells in a tile: don't render the intervening gap.
        a,n,c=batch(job,raw,work[:len(work)//2],stop)
        bb,m,d=batch(job,raw,work[len(work)//2:],stop)
        return a+bb,n+m,c+d
    maps=[]
    for src in (i,j):
        if stop():raise InterruptedError()
        v,g=job.mapper.project(src,l,t,r,b)
        sky=job.mapper.mm
        prob=None if sky is None else cv2.remap(sky[src],g,None,cv2.INTER_LINEAR)
        raw_grid(g,raw[src])
        maps.append((v,g,prob))
    res=[]
    for idx,x,y in eligible:
        if stop():raise InterruptedError()
        rect=np.s_[y-T-t:y+T-t,x-T-l:x+T-l]
        masks=[]
        for v,g,prob in maps:
            valid=v[rect]
            if not valid[T,T] or np.count_nonzero(valid)<valid.size*.7:break
            if prob is not None:
                p=prob[rect]
                if p[T,T]<.93:break
                valid=valid.copy()
                valid[p<.90]=0
            masks.append(cv2.erode(valid,np.ones((9,9),'B')))
        if len(masks)!=2:continue
        both=masks[0]&masks[1]
        stars=[]
        for src,(_,g,_) in zip((i,j),maps):
            a=peaks(cv2.remap(raw[src],g[rect],None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
            u,w=np.rint(a[:,:2]).astype(int).T
            stars.append(a[both[w,u]>0])
        corr=paired(*stars)
        if corr is None:continue
        row=candidates(job,(i,j),np.array([x,y]),both,*corr)
        if row is not None:res.append((idx,row))
    return res,len(eligible),cost

def candidates(job,pair,center,both,va,vb,delta,dv,err):
    # Only postpone work. propose() retains every exact criterion, order and tie break.
    med=float(np.median(err))
    if job.zones is None and (len(delta)<38 or med>.43):return
    L=center-T
    pos=np.rint((va[:,:2]+vb[:,:2])*.5).astype(int)
    inside=np.all((pos>=T-66)&(pos<T+66),axis=1)
    shift=np.linalg.norm((vb[:,:2]+L)-(va[:,:2]+L),axis=1)
    possible=inside&(shift>1.59)&(shift<11.51)
    possible&=(np.minimum(va[:,2],vb[:,2])>=6)&(np.maximum(va[:,2],vb[:,2])>=8)
    possible&=(va[:,3]>.58*vb[:,3]-1e-8)&(va[:,3]<1.70*vb[:,3]+1e-8)
    possible&=(va[:,2]>.24*vb[:,2]-1e-8)&(va[:,2]<4.2*vb[:,2]+1e-8)
    ids=np.flatnonzero(possible)
    if not len(ids):return
    # Stars farther than the allowed ownership depth cannot reach the other image.
    # The true depth and overlap rules are evaluated again by the unchanged proposal pass.
    i,j=pair
    dist=cv2.distanceTransform(np.uint8(both>0),cv2.DIST_L2,5)
    items=[]
    for idx in ids:
        a,b=va[idx],vb[idx]
        x,y=pos[idx]
        P=a[:2]+L;Q=b[:2]+L
        m=np.linalg.norm(Q-P)
        R=round(10+3.2*m)
        if float(dist[y,x])<R+m+3:continue
        mid=((P+Q)*.5-job.center)/job.scale+job.pc
        u,v=np.rint(mid).astype(int)
        radius=int(np.ceil(R/job.scale+.5))
        if min(u,v,job.owner.shape[1]-u,job.owner.shape[0]-v)<=radius:continue
        z=job.owner[v-radius:v+radius+1,u-radius:u+radius+1]
        if not (np.any(z==i) and np.any(z==j)) or np.any((z!=i)&(z!=j)):continue
        skip=np.linalg.norm(va[:,:2]-a[:2],axis=1)>13
        if skip.sum()<9:continue
        design=np.c_[va[skip,:2]-a[:2],np.ones(skip.sum())]
        prior=np.linalg.lstsq(design,delta[skip],rcond=None)[0][-1]
        if np.linalg.norm(a[:2]+prior-b[:2])>1.0:continue
        items.append([*P,*Q,*prior,float(dist[y,x]),*a[2:],*b[2:],int(skip.sum())])
    if items:return dict(pair=[i,j],center=center.tolist(),n=len(delta),dv=dv.tolist(),err=med,items=items)

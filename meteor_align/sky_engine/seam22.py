"""Only live measurements from an uncropped on-sensor projection. Derived from stage 21 gates."""
import numpy as np,cv2
from scipy.spatial import cKDTree
from .job13 import raw_grid
from meteor_align.viewport_blend import blend_window
T=144

def peaks(z):
    z=cv2.cvtColor(z,cv2.COLOR_RGB2GRAY).astype('f')
    h=cv2.GaussianBlur(z,(0,0),.8)-cv2.GaussianBlur(z,(0,0),4.)
    n=1.4826*np.median(np.abs(h[::2,::2]))+1
    y,x=np.where((h==cv2.dilate(h,np.ones((5,5),'B')))&(h>5*n)&(z<64100))
    ok=(x>6)&(y>6)&(x<z.shape[1]-7)&(y<z.shape[0]-7)
    x=x[ok];y=y[ok];sel=np.argsort(-h[y,x])[:240];x=x[sel];y=y[sel]
    if len(x)<1:return np.empty((0,4))
    yy,xx=np.mgrid[-4:5,-4:5].reshape(2,-1)
    m=np.maximum(0,h[y[:,None]+yy,x[:,None]+xx]-.16*h[y,x,None])*(xx**2+yy**2<=16)
    m/=np.maximum(1,m.sum(1,keepdims=True))
    dx=m@xx;dy=m@yy
    width=2.355*np.sqrt(np.maximum(0,(m@(xx**2+yy**2)-dx**2-dy**2)/2))
    return np.c_[x+dx,y+dy,h[y,x]/n,width][(width>1.35)&(width<4.85)&(np.hypot(dx,dy)<1.3)]

def paired(a,b):
    if min(len(a),len(b))<10:return
    A=cKDTree(a[:,:2]);B=cKDTree(b[:,:2])
    c=A.sparse_distance_matrix(B,16,output_type='ndarray')
    if len(c)<10:return
    v=b[c['j'],:2]-a[c['i'],:2]
    hist=np.zeros((35,35),'f');x,y=np.rint(v).astype(int).T
    np.add.at(hist,(y+17,x+17),1)
    _,_,_,loc=cv2.minMaxLoc(cv2.GaussianBlur(hist,(5,5),1.))
    dv=np.subtract(loc,17)
    seed=np.linalg.norm(v-dv,axis=1)<4.5
    if seed.sum()<10:return
    M,_=cv2.estimateAffine2D(a[c['i'][seed],:2],b[c['j'][seed],:2],ransacReprojThreshold=1.0,maxIters=450,confidence=.999,refineIters=12)
    if M is None or np.linalg.norm(M[:,:2]-np.eye(2))>.06:return
    mA=a[:,:2]@M[:,:2].T+M[:,2]
    dd,ib=B.query(mA,k=2)
    rr,ia=cKDTree(mA).query(b[:,:2],k=2)
    q=ib[:,0]
    m=(dd[:,0]<1.1)&(dd[:,1]>3)&(rr[q,1]>3)&(ia[q,0]==np.arange(len(a)))
    va=a[m];vb=b[q[m]]
    if len(va)<10 or len(va)<.28*min(len(a),len(b)):return
    delta=vb[:,:2]-va[:,:2]
    err=np.linalg.norm(vb[:,:2]-mA[m],axis=1)
    if np.median(err)>.55 or np.ptp(va[:,:2],0).min()<65:return
    return va,vb,delta,np.median(delta,0),err

def blocks(job):
    a=job.owner
    cells={}
    for ax in (0,1):
        b=np.roll(a,1,axis=ax)
        y,x=np.where((a!=b)&(a>=0)&(b>=0))
        for v,u in zip(y,x):
            if not (v and u):continue
            i,j=sorted((int(a[v,u]),int(b[v,u])))
            p=np.array([u,v],float);p[1-ax]-=.5
            X,Y=np.rint((p-job.pc)*job.scale+job.center).astype(int)
            cells.setdefault((i,j,X//128,Y//128),0)
    return sorted(cells)

def measure(job,raw,cell):
    i,j,gx,gy=cell
    center=np.array([gx*128+64,gy*128+64]);L=center-T;R=center+T
    if np.any(L<0) or np.any(R>2*job.center+1):return
    stars=[];safe=[]
    for src in (i,j):
        valid,xy=job.mapper.project(src,*L,*R)
        if valid[T,T]==0 or np.count_nonzero(valid)<valid.size*.7:return
        sky=job.mapper.mm
        if sky is not None:
            prob=cv2.remap(sky[src],xy,None,cv2.INTER_LINEAR)
            if prob[T,T]<.93:return
            valid[prob<.90]=0
        safe.append(cv2.erode(valid,np.ones((9,9),'B')))
        raw_grid(xy,raw[src])
        image=cv2.remap(raw[src],xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        a=peaks(image)
        stars.append(a)
    both=safe[0]&safe[1]
    for m,z in enumerate(stars):
        x,y=np.rint(z[:,:2]).astype(int).T
        stars[m]=z[both[y,x]>0]
    pair=paired(*stars)
    if pair is None:return
    va,vb,delta,dv,err=pair
    dist=cv2.distanceTransform(np.uint8(both>0),cv2.DIST_L2,5)
    # Record support independently from whether a star is suitable for adjustment.
    items=[]
    for n,(a,b) in enumerate(zip(va,vb)):
        x,y=np.rint((a[:2]+b[:2])*.5).astype(int)
        if not (T-66<=x<T+66 and T-66<=y<T+66):continue
        skip=np.linalg.norm(va[:,:2]-a[:2],axis=1)>13
        if skip.sum()<9:continue
        design=np.c_[va[skip,:2]-a[:2],np.ones(skip.sum())]
        M=np.linalg.lstsq(design,delta[skip],rcond=None)[0]
        prior=M[-1]
        if np.linalg.norm(a[:2]+prior-b[:2])>1.0:continue
        items.append([*(a[:2]+L),*(b[:2]+L),*prior,float(dist[y,x]),*a[2:],*b[2:],int(skip.sum())])
    return dict(pair=[i,j],center=center.tolist(),n=len(delta),dv=dv.tolist(),err=float(np.median(err)),items=items)

def propose(job,data):
    records=[]
    for r in data['rows']:
        i,j=r['pair']
        if job.zones is None and (r['n']<38 or r['err']>.43):continue
        for a in r['items']:
            P=np.array(a[:2]);Q=np.array(a[2:4]);D=Q-P
            m=np.linalg.norm(D)
            if not 1.6<=m<=11.5 or min(a[7],a[9])<6 or max(a[7],a[9])<8:continue
            if not .58<a[8]/a[10]<1.70 or not .24<a[7]/a[9]<4.2:continue
            if np.linalg.norm(a[4:6]-D)>.68:continue
            R=round(10+3.2*m)
            if a[6]<R+m+3:continue
            # Nearest-owner distance is measured to the rectangular boundary of an owner pixel.
            C=(P+Q)*.5
            mid=(C-job.center)/job.scale+job.pc
            u,v=np.rint(mid).astype(int)
            radius=int(np.ceil(R/job.scale+.5))
            if min(u,v,job.owner.shape[1]-u,job.owner.shape[0]-v)<=radius:continue
            z=job.owner[v-radius:v+radius+1,u-radius:u+radius+1]
            if not (np.any(z==i) and np.any(z==j)) or np.any((z!=i)&(z!=j)):continue
            def depth(pt,src):
                y,x=np.where(z!=src)
                g=(pt-job.center)/job.scale+job.pc
                return np.linalg.norm(np.maximum(0,abs(np.c_[x+u-radius,y+v-radius]-g)-.5),axis=1).min()*job.scale
            l1,l2=depth(P,i),depth(Q,j)
            if max(l1,l2)>m+4:continue
            # One stable anchor per pair of detections. If one already owns the whole core, leave it fixed.
            keep=bool(l1>l2) if abs(l1-l2)>1.0 else bool(a[7]>=a[9])
            A,B=(P,Q) if keep else (Q,P)
            risk=(1+min(l1,l2))/(1+max(l1,l2)) if min(l1,l2)==0 else 2
            records.append(dict(risk=risk,anchor=i if keep else j,moving=j if keep else i,xy=A.tolist(),other=B.tolist(),center=C.tolist(),radius=R,support=a[-1],snr=max(a[7],a[9]),prior=(np.array(a[4:6])*(1 if keep else -1)).tolist()))
    # Never compound corrections; resolve neighbours once for the entire canvas before tiling.
    keep=[]
    if records:
        tree=cKDTree([r['center'] for r in records])
        locked=set()
        for n in sorted(range(len(records)),key=lambda n:-records[n]['risk']*np.sqrt(records[n]['snr'])):
            if n in locked:continue
            r=records[n]
            keep.append(r)
            for z in tree.query_ball_point(r['center'],r['radius']+48):
                if np.linalg.norm(np.subtract(records[z]['center'],r['center']))<=records[z]['radius']+r['radius']+3:locked.add(z)
    return keep

def apply(xy,valid,plans,src,l,b):
    h,w=xy.shape[:2]
    for r in plans.get(src,()):
        x,y=r['center'];x-=l;y-=b
        R=r['radius']
        x0,y0=int(x)-R,int(y)-R
        x1,y1=x0+2*R+2,y0+2*R+2
        if x0<0 or y0<0 or x1>w or y1>h:continue
        if not valid[y0:y1,x0:x1].all():continue
        v,u=np.mgrid[y0:y1,x0:x1].astype('f')
        dx,dy=np.subtract(r['other'],r['xy'])
        # Preserve a rigid core up to 7.5 px when there is room for a smooth transition.
        # Keep at least 1.86 times the displacement for the taper (plus rounding).
        m=np.hypot(dx,dy)
        s=r.get('scale',1.)
        if R<3.5*s+2.36*m:continue
        core=max(3.5*s+.5*m,min(7.5*s+.5*m,R-s-1.86*m))
        t=np.clip((R-np.hypot(u-x,v-y))/(R-core),0,1).astype('f')
        wt=t*t*(3-2*t)
        # Bilinear interpolation of the geometric map only, preserving the raw sampling precision.
        U=u+wt*dx;V=v+wt*dy
        X=U.astype(np.int32);Y=V.astype(np.int32)
        if X.min()<0 or Y.min()<0 or X.max()+1>=w or Y.max()+1>=h:continue
        rx=(U-X).astype('f')[:,:,None];ry=(V-Y).astype('f')[:,:,None]
        target=xy[y0:y1,x0:x1]
        new=(1-ry)*((1-rx)*xy[Y,X]+rx*xy[Y,X+1])+ry*((1-rx)*xy[Y+1,X]+rx*xy[Y+1,X+1])
        target[wt>0]=new[wt>0]

def group(records):
    d={}
    for r in records:
        if r.get('balanced'):
            for key,source in [('xy','anchor'),('other','moving')]:
                step=dict(r,xy=r['center'],other=r[key])
                d.setdefault(r[source],[]).append(step)
        else:d.setdefault(r['moving'],[]).append(r)
    return d

def mono(a):
    return cv2.cvtColor(a[:,:,:3],cv2.COLOR_RGB2GRAY).astype('f')

def high(a):
    a=mono(a)
    return cv2.GaussianBlur(a,(0,0),.75)-cv2.GaussianBlur(a,(0,0),4.2)

def shape(h,x,y):
    cut=h[y-8:y+9,x-8:x+9]
    v,u=np.unravel_index(np.argmax(cut[5:12,5:12]),(7,7))
    v+=5;u+=5
    val=cut[v,u]
    if val<1:return
    yy,xx=np.indices((17,17));r2=(xx-u)**2+(yy-v)**2
    m=np.maximum(cut-.15*val,0)*(r2<=16)
    mass=m.sum()
    if mass<=0:return
    xx0,yy0=np.sum(xx*m)/mass,np.sum(yy*m)/mass
    fwhm=2.355*np.sqrt(np.sum(m*((xx-xx0)**2+(yy-yy0)**2))/(2*mass))
    peaks=(cut==cv2.dilate(cut,np.ones((3,3),'B')))&(r2>=10)&(r2<=49)&(cut>.40*val)
    return np.array([xx0-8,yy0-8,fwhm,int(peaks.any())])

def feature(z,t=40):
    a=high(z);sh=shape(a,t,t)
    if sh is None:return None
    yy,xx=np.indices(a.shape)
    hv=float(a[t-3:t+4,t-3:t+4].max())
    v=a[(xx-t-sh[0])**2+(yy-t-sh[1])**2<=36]
    return dict(d=sh[:2].round(4).tolist(),width=round(sh[2],3),double=int(sh[3]),flux=int(np.maximum(v,0).sum()),peak=round(hv,1))

def preflight(j,raw,r):
    x,y=np.rint(r['xy']).astype(int)
    dx,dy=np.rint(np.subtract(r['other'],[x,y])).astype(int)
    a=r['radius']+14;t=70
    imgs=[]
    for src in [r['anchor'],r['moving']]:
        m,g=j.mapper.project(src,x-t,y-t,x+t,y+t)
        raw_grid(g,raw[src])
        imgs.append(cv2.remap(raw[src],g,None,cv2.INTER_LINEAR))
        if src==r['moving']:
            apply(g,m,group([r]),src,x-t,y-t)
            imgs.append(cv2.remap(raw[src],g,None,cv2.INTER_LINEAR))
    A,B,C=imgs
    def at(im,u=0,v=0):return feature(im[t-40+v:t+40+v,t-40+u:t+40+u])
    f,b,z=at(A),at(B,dx,dy),at(C)
    if any(v is None for v in (f,b,z)):return 'ambiguous'
    if f['double'] or b['double'] or z['double']:return 'nearby'
    if not (.50<f['width']/b['width']<1.75 and .81<z['width']/b['width']<1.22):return 'shape'
    if not (.84<z['flux']/max(1,b['flux'])<1.16):return 'flux'
    before=np.linalg.norm(np.subtract(f['d'],b['d'])-[dx,dy])
    after=np.linalg.norm(np.subtract(f['d'],z['d']))
    if not after<min(.48,.33*before):return 'residual'
    # If a second isolated bright peak is being pulled through the taper, preserve the original pair.
    h=high(B); yy,xx=np.indices(h.shape)
    R=np.hypot(xx-t-dx,yy-t-dy)
    noise=np.median(abs(h))*1.4826+1
    near=(R>7)&(R<a-9)&(h==cv2.dilate(h,np.ones((5,5),'B')))&(h>max(.48*b['peak'],10*noise))
    # Only guard stars capable of entering a contributing mask, including displaced cores and support.
    if near.any():
        yy,xx=np.where(near)
        step=np.linspace(0,1,5)
        d=np.subtract(r['other'],r['xy'])
        pts=np.c_[xx+x-t,yy+y-t][:,None,:]-step[None,:,None]*d
        uv=(pts-j.center)/j.scale+j.pc
        floor=np.rint(uv).astype(int)
        for xx0 in (-1,0,1):
            for yy0 in (-1,0,1):
                q=floor+[xx0,yy0]
                owned=j.owner[q[:,:,1],q[:,:,0]]==r['moving']
                dist=np.linalg.norm(np.maximum(0,abs(uv-q)-.5),axis=2)*j.scale
                if np.any(owned & (dist<5.5)):return 'crowded'
    return [round(before,4),round(after,4)]

def check(j,raw,r):
    x,y=np.rint(r['center']).astype(int)
    l,b=(np.array([x,y])//64)*64-128
    side=320
    xx=np.rint((np.arange(side)+l-j.center[0])/j.scale+j.pc[0]).astype(int)
    yy=np.rint((np.arange(side)+b-j.center[1])/j.scale+j.pc[1]).astype(int)
    target=j.owner[np.clip(yy,0,j.owner.shape[0]-1)[:,None],np.clip(xx,0,j.owner.shape[1]-1)[None,:]]
    al,mo=r['anchor'],r['moving']
    crop=np.s_[y-b-64:y-b+64,x-l-64:x-l+64]
    own=target[crop]
    Y,X=np.indices((128,128))
    def dist(z):return np.hypot(X-z[0],Y-z[1])
    A,B=[np.array(r[key])-[x-64,y-64] for key in ('xy','other')]
    local=dist((A+B)*.5)<=r['radius']+5
    if np.any(local & (own!=al)&(own!=mo)):return 'junction'
    layers=[(0,0,np.empty((0,0,4),np.uint16))]*len(raw)
    for src in (al,mo):
        mask,g=j.mapper.project(src,l,b,l+side,b+side)
        if not mask[crop][local].all():return 'edge'
        raw_grid(g,raw[src])
        def src_image():
            im=np.empty((side,side,4),np.uint16)
            im[:,:,:3]=cv2.remap(raw[src],g,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            im[:,:,3]=mask.astype('uint16')*257
            layers[src]=(0,0,im)
        src_image()
        if src==al and r.get('balanced'):
            original=layers[src]
            apply(g,mask,group([r]),al,l,b)
            src_image()
            corrected=layers[src]
            layers[src]=original
        if src==mo:
            def rendered():return high(blend_window(layers,target,0,0,lambda:False)[crop])
            first=rendered()
            if r.get('balanced'):layers[al]=corrected
            apply(g,mask,group([r]),mo,l,b)
            src_image()
            last=rendered()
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

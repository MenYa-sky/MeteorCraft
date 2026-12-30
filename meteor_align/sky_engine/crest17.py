"""Refine a mountain overlap only when independent measurements support the correction.
Geometry only. Never change image intensities, coverage, seams, or the blender."""
from .feature16 import np, cv2, rays, Rotation
from scipy.ndimage import gaussian_filter1d,median_filter
from .job13 import raw_grid
import tifffile
def measure(luma,alpha):
    smooth=cv2.GaussianBlur(luma,(0,0),3.)
    v=-cv2.Sobel(smooth,cv2.CV_32F,0,1)
    v[cv2.erode(alpha,np.ones((45,21),'uint8'))==0]=-1.e4
    x=np.arange(luma.shape[1])
    y=np.argmax(v[45:-45],0)+45
    keep=(smooth[y-14,x]>18)&(smooth[y+14,x]>2)&(smooth[y-14,x]-smooth[y+14,x]>12)&(v[y,x]>0)
    return y,keep
def test(files,sizes,pose,view,model,zones,q,diagnostics=False):
    from .projection_mapper import Mapper
    what,w,h,angle=view
    f,a,b=(model[k] for k in ('f','k1','k2'))
    sc=round(10*np.pi*f)/round(w*360/angle)
    i,j=q['edge'];ppm=sc*w/np.deg2rad(angle);ww,hh=round(w*sc),round(h*sc)
    if what!='unrolled' or sc<4 or not np.array_equal(zones[1][i],zones[2][i]) or not np.array_equal(pose[i],zones[1][i]):return zones,dict(reason='preexisting correction')
    x0=(q['x']+q['dx'])*sc/q['scale'];y0=(q['y']+q['dy'])*sc/q['scale']
    span=int(min(680,max(.085*ppm,q['support']*sc/q['scale'])))
    box=(max(0,round(x0-span)),max(0,round(y0-span*.56)),min(ww,round(x0+span)),min(hh,round(y0+span*.56)))
    l,t,r,z=box
    if (r-l)<280 or (z-t)<160:return zones,dict(reason='small')
    sources=[np.empty((h0,w0),np.uint8)for w0,h0 in sizes]
    def sample(k,zone):
        mapper=Mapper(sources,pose,(f,a,b),what,(ww,hh),ww*360./(sc*round(w*360/angle)),zone)
        mapper.threads=2
        alpha,xy=mapper.project(k,*box)
        pic=tifffile.imread(files[k]);raw_grid(xy,pic)
        pix=cv2.cvtColor(cv2.remap(pic,xy,None,cv2.INTER_LINEAR),cv2.COLOR_RGB2GRAY).astype('f')
        if pic.dtype==np.uint16:pix/=257.
        pix[alpha<=0]=0.
        return pix,alpha
    img0,img1=sample(i,zones),sample(j,zones)
    y0a,ma=measure(*img0);y1a,mb=measure(*img1)
    x=np.arange(len(ma));valid=ma&mb
    joint=valid&(abs(y1a-y0a)<=12)
    if joint.sum()<140 or joint.sum()<valid.sum()*.94:return zones,dict(reason='not one contour',n=int(joint.sum()),all=int(valid.sum()))
    def step(im,y):
        a=cv2.GaussianBlur(im,(11,5),2.,sigmaY=1.)
        vals=a[y[None,:]+np.arange(-14,15)[:,None],x[None,:]]
        n=len(vals);k=np.arange(1,n)[:,None]
        score=(np.cumsum(vals,0)[:-1]-k*vals.mean(0))*np.sqrt(n/(k*(n-k)))
        return y+np.argmax(score[5:-5],axis=0)-8.5
    alt0=step(img0[0],y0a);alt1=step(img1[0],y1a)
    idx=x[joint]
    # Keep spatial blocks out of the estimator, never change the support set for a candidate.
    hold=joint&(((x+l)//16%4)==1)
    train=joint&~hold&(abs(alt0-y0a)<2.5)&(abs(alt1-y1a)<2.5)
    if hold.sum()<35 or train.sum()<110:return zones,dict(reason='few independent points')
    def ray(xx,yy):
        lon=(xx-(ww-1)/2)/ppm;lat=(yy-(hh-1)/2)/ppm
        return np.array([np.sin(lon)/np.cosh(lat),np.tanh(lat),np.cos(lon)/np.cosh(lat)])
    maxmove=min(3.,ppm*.0006)
    axis=np.cross(ray(x0,y0),ray(x0,y0+maxmove))
    # The two equal poses contain no prior local adjustment.
    # Use existing two-pose interpolation only in the measured ridge strip.
    height,width=zones[0][i].shape
    yy,xx=np.indices((height,width));pix=(np.stack([xx.ravel(),yy.ravel()],1)+.5)*np.array(sizes[i])/[width,height]-.5
    direction=rays(pix,sizes[i],f,a,b)@pose[i].T
    X=ppm*np.arctan2(direction[:,0],direction[:,2])+(ww-1)/2-l
    Y=ppm*np.arctanh(np.clip(direction[:,1],-.999999,.999999))+(hh-1)/2-t
    ridge=np.interp(X,idx,median_filter(y0a[idx],9))
    vertical=np.clip((90-abs(Y-ridge))/45,0.,1.)
    dx=(y1a-y0a)*.5+(alt1-alt0)*.5
    shift=gaussian_filter1d(np.where(train,np.clip(dx,-maxmove,maxmove),0.),8)/np.maximum(.15,gaussian_filter1d(train.astype(float),8))
    shift[~np.isfinite(shift)]=0
    offset=vertical*np.interp(X,x,shift,left=0.,right=0.)

    attempts=[]
    for ratio in [1.,.8,.6,.4,.2]:
        zone=tuple(q.copy() for q in zones)
        zone[1][i]=Rotation.from_rotvec(axis*ratio).as_matrix()@pose[i];zone[2][i]=Rotation.from_rotvec(-axis*ratio).as_matrix()@pose[i]
        zone[0][i]=.5+.5*offset.reshape(height,width)/maxmove
        trial=sample(i,zone)
        yy2,ok=measure(*trial)
        before=abs(y1a-y0a);after=abs(y1a-yy2)
        def summary(mask):
            return dict(n=int(mask.sum()),lost=int((mask&~ok).sum()),old=np.percentile(before[mask],[50,95,100]).tolist(),new=np.percentile(after[mask],[50,95,100]).tolist())
        row=dict(box=box,fit=int(train.sum()),all=summary(joint),check=summary(hold),strip=summary(joint&(x>=idx[-1]-.20*np.ptp(idx))),maxmove=maxmove)
        success=(not row['all']['lost'] and row['all']['new'][0]<row['all']['old'][0] and row['all']['new'][1]<=row['all']['old'][1] and row['all']['new'][2]<=row['all']['old'][2] and row['check']['new'][1]<=row['check']['old'][1] and row['strip']['new'][1]<row['strip']['old'][1])
        row.update(accepted=bool(success))
        if diagnostics:print(ratio,row['all']['lost'],row['all']['new'],row['strip']['new'],[int(k) for k in x[joint&~ok]],flush=True)
        attempts.append(row)
        if success:
            row['gain']=ratio
            return zone,row
    return zones,dict(accepted=False,attempts=attempts)

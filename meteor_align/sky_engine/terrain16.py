"""Independent mountain silhouette measurements on the actual shared projections.
No editing, no seam changes. Widths derive from the plate scale and camera coverage.
"""
import numpy as np,cv2,sys,json,tifffile
from scipy.ndimage import median_filter,gaussian_filter1d
from scipy.spatial.transform import Rotation
from .job13 import raw_grid
def collect(files,sizes,pose,frame,f,a,b,zones,left,right,verbose=False):
    from .projection_mapper import Mapper
    model,w,h,hf=frame
    if model!='unrolled':return []
    inputs=[np.empty(wh[::-1],dtype='u1') for wh in sizes]
    args=(inputs,pose,(f,a,b),model)
    thumb=Mapper(*args,(w,h),hf,zones)
    thumb.threads=2
    # Find a skyline in each camera, following a transition between sky and terrain.
    p=zones[0]
    cache={}
    def contour(i):
        if i in cache:return cache[i]
        mask,xy=thumb.project(i,0,0,w,h)
        pix=cv2.remap(cv2.resize(p[i],tuple(map(int,sizes[i]))),xy,None,1)
        y,x=np.nonzero((pix[1:]<.5)&(pix[:-1]>=.5)&(mask[1:]>0)&(mask[:-1]>0))
        cache[i]=np.array([x,y]).T
        return cache[i]
    scale=round(min(5600,f*5)*np.deg2rad(hf)/w)
    if scale<4:return []
    real=Mapper(*args,(w*scale,h*scale),hf,zones);real.threads=2
    ppm=(w*scale/np.radians(hf))
    span=int(round(.040*ppm))
    def edge(i,x0,x1,y0,y1):
        valid,xy=real.project(i,x0,y0,x1,y1)
        mask=cv2.remap(cv2.resize(p[i],tuple(map(int,sizes[i]))),xy,None,1)
        img=tifffile.imread(files[i])
        raw_grid(xy,img)
        im=cv2.remap(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY),xy,None,cv2.INTER_LINEAR).astype('f')
        if img.dtype==np.uint16:im/=257.
        del img
        # High-contrast top edge of contiguous dark foreground. No sky points or zero padding.
        smooth=cv2.GaussianBlur(im,(0,0),3.1)
        g=-cv2.Sobel(smooth,cv2.CV_32F,0,1)
        score=g*np.exp(-4*(mask-.5)**2)
        score[cv2.erode(valid,np.ones((33,5),'uint8'))==0]=0
        score[:28,:]=0;score[-28:,:]=0
        cols=np.arange(x1-x0)
        row=np.argmax(score,axis=0).clip(26,len(score)-27)
        diff=smooth[row-18,cols]-smooth[row+18,cols]
        ok=(diff>11.)&(smooth[row+18,cols]>1.2)&(score[row,cols]>1.3)
        smoothrow=median_filter(row,15)
        ok&=abs(row-smoothrow)<5
        return np.where(ok,smoothrow.astype(float)+y0,np.nan)
    results=[]
    for i in left:
        if not len(contour(i)):continue
        for j in right:
            if pose[i,:,2]@pose[j,:,2]<.6:continue
            A,B=contour(i),contour(j)
            if min(len(A),len(B))<16:continue
            low=max(A[:,0].min(),B[:,0].min());high=min(A[:,0].max(),B[:,0].max())
            if high-low<14:continue
            ia=A[(A[:,0]>=low)&(A[:,0]<=high),1];ib=B[(B[:,0]>=low)&(B[:,0]<=high),1]
            if min(len(ia),len(ib))<12 or abs(np.median(ia)-np.median(ib))*scale>span:continue
            mid=np.median(np.r_[ia,ib])*scale
            x0=max(0,low*scale-span);x1=min(w*scale,(high+1)*scale+span)
            y0=max(0,int(mid)-span*2);y1=min(h*scale,int(mid)+span*2)
            if (x1-x0)*(y1-y0)>6000000:continue
            u=edge(i,x0,x1,y0,y1);v=edge(j,x0,x1,y0,y1)
            candidates=[]
            cols=np.flatnonzero(np.isfinite(u))
            for dx in range(-span,span+1):
                xx=cols[(cols+dx>=0)&(cols+dx<len(v))]
                xx=xx[np.isfinite(v[xx+dx])]
                # Hold out alternating 48px blocks, validate after shift selection.
                fit=xx[(xx//48)%3!=0]
                if len(fit)<max(120,.20*min(np.isfinite(u).sum(),np.isfinite(v).sum())):continue
                dy=v[fit+dx]-u[fit]
                q=np.percentile(dy,[10,50,90])
                if abs(q[1])>span:continue
                candidates.append((float(q[2]-q[0]),dx,float(q[1]),xx))
            if not candidates:continue
            cost,dx,dy,xx=min(candidates,key=lambda t:(t[0],-len(t[-1])))
            ok=[z[1] for z in candidates if abs(z[1]-dx)<=12 and z[0]<=cost+1]
            dx=int(round(float(np.median(ok))))
            cost,dx,dy,xx=min(candidates,key=lambda t:(abs(t[1]-dx),t[0]))
            alt=min((z[0] for z in candidates if abs(z[1]-dx)>span*.24),default=0)
            hold=xx[(xx//48)%3==0]
            if len(hold)<48:continue
            residual=abs(v[hold+dx]-u[hold]-dy)
            p95=float(np.percentile(residual,95))
            # Reject badly localized ridges, straight lines, and textureless ambiguous solutions.
            accepted=bool(alt>cost+2 and cost<=7 and p95<=6 and np.ptp(xx)>.032*ppm)
            info=dict(edge=[int(i),int(j)],scale=scale,ppm=float(ppm),dx=dx,dy=dy,cost=cost,alt=alt,p95=p95,hold=len(hold),support=len(xx),accepted=accepted,x=float(x0+np.median(xx)),y=float(np.nanmedian(u[xx])))
            if verbose:print(info,flush=True)
            results.append(info)
    return results

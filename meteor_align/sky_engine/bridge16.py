"""Cross-component checks on independently measured peaks. Coordinates are reduced, not raw."""
from .feature16 import *
def spots(file):
    g,size=read_image(file,1968)
    smooth=cv2.GaussianBlur(g,(0,0),.8)
    a=smooth-cv2.GaussianBlur(g,(0,0),2.8)
    sigma=max(.22,np.median(abs(a))*1.4826)
    y,x=np.nonzero((a>max(3.,4.*sigma))&(a==cv2.dilate(a,np.ones((5,5),'uint8'))))
    mask=(x>=3)&(y>=3)&(x<g.shape[1]-3)&(y<g.shape[0]-3)
    y,x=y[mask],x[mask]
    keep=np.argsort(-a[y,x])[:4800]
    x=x[keep];y=y[keep]
    dx,dy=np.meshgrid(np.arange(-2,3),np.arange(-2,3))
    q=a[y[:,None]+dy.ravel(),x[:,None]+dx.ravel()]
    q=np.maximum(0,q-.15*a[y,x,None])
    norm=q.sum(1)
    pts=np.c_[x+q@dx.ravel()/norm,y+q@dy.ravel()/norm]
    return (pts+.5)*size/g.shape[::-1]-.5
def independent(a,init):
    return cKDTree(init).query(a)[0]>3.
def lookup(ca,cb,ax,bx,R,f,t):
    b=ca@R.T
    dist,j=cKDTree(cb).query(b)
    back=cKDTree(b).query(cb)[1]
    i=np.flatnonzero((dist*f<t)&(back[j]==np.arange(len(b))))
    return np.c_[ax[i],bx[j[i]]],dist[i]*f
def expand(seed,ax,bx,sizeA,sizeB,f,k1=0.,k2=0.):
    ra=lambda x:rays(x,sizeA,f,k1,k2)
    rb=lambda x:rays(x,sizeB,f,k1,k2)
    a=ra(seed[:,:2]);b=rb(seed[:,2:]);R=fit(a,b)
    ax=ax[independent(ax,seed[:,:2])];bx=bx[independent(bx,seed[:,2:])]
    ra0=ra(ax);rb0=rb(bx)
    hold=(np.floor(ax/[31,23]).astype(int)@[3,5])%4==1
    r={'n':len(seed),'base':np.round(np.percentile(np.linalg.norm(a@R.T-b,axis=1)*f,[50,90]),3).tolist()}
    counts=[]
    for t in [1.6,.85,.48]:
        p,e=lookup(ra0[~hold],rb0,ax[~hold],bx,R,f,t)
        counts.append(len(p))
        if len(p)<5:break
        R=fit(np.r_[a,ra(p[:,:2])],np.r_[b,rb(p[:,2:])])
    check,err=lookup(ra0[hold],rb0,ax[hold],bx,R,f,.5)
    control=[len(lookup(ra0[hold],rb0,ax[hold],bx,Rotation.from_rotvec([0.,j/f,0.]).as_matrix()@R,f,.5)[0]) for j in [-17,-7,7,17]]
    r.update(observations=check.tolist(),nfit=counts,test=len(check),control=control,spread=spread(p[:,:2],sizeA),testp95=float(np.percentile(err,95)) if len(err) else None)
    return np.r_[seed,p],r

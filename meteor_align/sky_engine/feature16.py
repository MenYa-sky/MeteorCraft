"""Image-only correspondence probes. All reported points are pixel centres on the solver grid."""
import numpy as np,cv2,tifffile
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
def read_image(file,width):
    with tifffile.TiffFile(file) as tf:
        page=tf.pages[0]; h,w=page.shape[:2]
        data=tifffile.memmap(file,mode='r') if page.is_memmappable else page.asarray()
        rgb=cv2.resize(data,(width,round(width*h/w)),interpolation=cv2.INTER_AREA)
        grey=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    return grey,np.array([w//5,h//5],float)
def sift(file,width,mode='soft',limit=5500):
    pix,grid=read_image(file,width)
    if mode=='dark':
        # A narrow contrast window on both sides of the local background.
        hp=pix-cv2.GaussianBlur(pix,(0,0),8)
        pix=np.clip(110+hp*(39/max(np.median(abs(hp)),.001)),0,255).astype('uint8')
        pix=cv2.GaussianBlur(pix,(3,3),.6)
    else:
        lo,hi=np.percentile(pix,[.3,99.9])
        pix=np.clip((pix-lo)*(244/max(1,hi-lo)),0,255).astype('uint8')
        if mode=='soft':pix=cv2.createCLAHE(3,(12,8)).apply(pix)
    k,d=cv2.SIFT_create(nfeatures=limit,contrastThreshold=.009).detectAndCompute(pix,None)
    if d is None:return None
    xy=(np.array([z.pt for z in k])+.5)*grid/pix.shape[::-1]-.5
    desc=np.sqrt(d/np.maximum(d.sum(axis=1,keepdims=True),1))
    return xy,desc,cv2.flann_Index(desc,dict(algorithm=1,trees=4))
def match(a,b,ratio=.79,mutual=True):
    if a is None or b is None:return np.empty((0,4))
    ids,dist=b[2].knnSearch(a[1],2,params=dict(checks=64))
    i=np.flatnonzero(dist[:,0]<(ratio**2)*dist[:,1])
    j=ids[i,0]
    if mutual and len(i):
        ids2,dist2=a[2].knnSearch(b[1][j],2,params=dict(checks=64))
        ok=(ids2[:,0]==i)&(dist2[:,0]<.9**2*dist2[:,1]);i=i[ok];j=j[ok]
    order=np.argsort(dist[i,0]/np.maximum(dist[i,1],1e-9))
    return np.c_[a[0][i],b[0][j]][order]
def unique(x,dist=2.):
    if len(x)<2:return x
    taken=set();keep=[]
    for i,p in enumerate(x):
        parts=[(j,*np.floor(p[j:j+2]/dist).astype(int)) for j in [0,2]]
        if not any(t in taken for t in parts):
            keep.append(i);taken.update(parts)
    return x[keep]
def rays(xy,size,f,k1=0,k2=0):
    p=(xy-(np.asarray(size)-1)*.5)/f
    r=np.linalg.norm(p,axis=1)
    u=r.copy()
    for _ in range(7):
        v=u*u
        u-=(u*(1+k1*v+k2*v*v)-r)/(1+3*k1*v+5*k2*v*v)
    unit=np.c_[p*(u/np.maximum(r,1e-12))[:,None],np.ones(len(p))]
    return unit/np.linalg.norm(unit,axis=1)[:,None]
def fit(a,b):
    u,s,v=np.linalg.svd(b.T@a)
    return u@np.diag([1,1,np.linalg.det(u@v)])@v
def spread(xy,size):
    if len(xy)<3:return 0,0
    m=xy/np.array(size);e=np.sqrt(np.maximum(0,np.linalg.eigvalsh(np.cov(m.T))))
    return float(e[0]),float(e[1])
def hom(x,t=1.2):
    if len(x)<6:return np.zeros(len(x),bool)
    H,m=cv2.findHomography(x[:,:2],x[:,2:],cv2.USAC_MAGSAC,t,maxIters=4000,confidence=.999)
    if H is None:return np.zeros(len(x),bool)
    return m.ravel()>0

"""Additional spatially balanced evidence for texture-poor RAW overlaps."""
import numpy as np,cv2
from .feature16 import read_image, match, unique, spread, hom
from .matches18 import edge_train, split
def local(p,width,mode):
    pix,grid=read_image(p,width)
    pix=np.log(1.+pix)
    band=pix-cv2.GaussianBlur(pix,(0,0),9.)
    dev=cv2.GaussianBlur(np.abs(band),(0,0),12.)
    src=np.clip(128+band*32/np.maximum(dev,.0015),0,255).astype(np.uint8)
    if mode==1:src=cv2.GaussianBlur(src,(3,3),.7)
    key,D=cv2.SIFT_create(nfeatures=18000,contrastThreshold=.012).detectAndCompute(src,None)
    if D is None:return None
    if D is None or len(key)<4:return None
    xy=(np.array([t.pt for t in key])+.5)*grid/src.shape[::-1]-.5
    lab=np.floor((xy+.5)/grid*[12,10]).astype(int)
    inds=[];cnt={}
    for k in np.argsort([-q.response for q in key]):
        cell=tuple(lab[k]);n=cnt.get(cell,0)
        if n<85:inds.append(k);cnt[cell]=n+1
    D=D[inds];desc=np.sqrt(D/np.maximum(D.sum(axis=1,keepdims=True),1))
    cv2.setRNGSeed(21)
    return xy[inds],desc,cv2.flann_Index(desc,dict(algorithm=1,trees=4))
def enrich(paths,size,edges,suspect,mode=1):
    points={};out={}
    required=sorted({idx for ij in suspect for idx in ij})
    for i in required:points[i]=local(paths[i],int(max(size)*1.3),mode)
    base={(i,j):m for i,j,m in edges}
    for i,j in suspect:
        if points[i] is None or points[j] is None:continue
        a=unique(match(points[i],points[j],.8))
        b=base.get((i,j),np.empty((0,4)))
        m=unique(np.vstack([b,a]))
        tr,val=split(m,size)
        u=tr[hom(tr,1.7)]
        if len(u)>10:print('regions',i,j,len(a),len(u),len(tr),len(val),spread(u[:,:2],size),bool(edge_train(m,size) is not None),flush=True)
        out[i,j]=m
    return out

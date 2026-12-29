"""Two-domain registration for a component whose only verified tie is astronomical.
Keep the lens, projection, original seam finder and multiband blender intact.
The segmentation here supplies geometric interpolation weights only.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .terrain16 import collect

def align(files,sizes,pose,view,model,zones,pairs,bridge):
    left,right=bridge['groups']
    mask,sky,ground=zones
    f,a,b=(model[k] for k in ['f','k1','k2'])
    proof=collect(files,sizes,pose,view,f,a,b,zones,left,right)
    bridge['terrain_trials']=proof
    trusted=[p for p in proof if p['accepted']]
    if not trusted:
        if proof:raise ValueError('地景无法可靠校正，请复核跨组轮廓')
        return pose,zones
    q=max(trusted,key=lambda row:row['support'])
    ppm=q['ppm']
    if any(np.hypot(v['dx']-q['dx'],v['dy']-q['dy'])>6 for v in trusted):
        raise ValueError('山脊方位互不一致')
    if np.hypot(q['dx'],q['dy'])<4:return pose,zones
    if np.hypot(q['dx'],q['dy'])>.0175*ppm:raise ValueError('地景偏移超出局部校正范围')
    _,w,h,_=view
    def vector(x,y):
        lon=(x-(w*q['scale']-1)/2)/ppm
        yy=(y-(h*q['scale']-1)/2)/ppm
        return np.array([np.sin(lon)/np.cosh(yy),np.tanh(yy),np.cos(lon)/np.cosh(yy)])
    ray=vector(q['x'],q['y']);target=vector(q['x']+q['dx'],q['y']+q['dy'])
    axis=np.cross(ray,target);sine=np.linalg.norm(axis)
    M=Rotation.from_rotvec(axis*np.arcsin(sine)/sine).as_matrix()
    assert np.linalg.norm(M@ray-target)<1.e-9
    # Only apply when the bridge stars and the island's internal overlaps
    # occupy distinct strips and agree on which side contains ground.
    weights=np.asarray(mask).copy();S=sky.copy();G=ground.copy();P=pose.copy()
    protected=set()
    separation=[]
    for i in left:
        linked=[];own=[]
        for m,n,x,y in pairs:
            if i!=m and i!=n:continue
            j=n if i==m else m
            (own if j in left else linked).extend(x if i==m else y)
        if not linked:continue
        protected.add(i)
        if not own:raise ValueError('跨区照片缺少内部控制点')
        own=np.asarray(own);linked=np.asarray(linked)
        height,width=weights[i].shape
        rows=((linked[:,1]+.5)*height/sizes[i][1]).astype(int).clip(0,height-1)
        cols=((linked[:,0]+.5)*width/sizes[i][0]).astype(int).clip(0,width-1)
        if np.quantile(weights[i,rows,cols],.05)<.95:
            raise ValueError('跨区关联并非独立的星空观测')
        y0=float(np.max(linked[:,1])+8);y1=float(np.min(own[:,1])-8)
        if y1-y0<max(5.*np.arcsin(sine)*f,.1*sizes[i][1]):raise ValueError('星地控制点没有独立过渡带')
        t=np.clip((((np.arange(height)+.5)*sizes[i][1]/height-.5)-y0)/(y1-y0),0.,1.)
        weights[i]=(1.-t*t*(3.-2.*t))[:,None]
        S[i]=pose[i];G[i]=M@ground[i]
        separation.append(dict(index=i,from_y=y0,to_y=y1))
    if not protected or any(r['edge'][0] in protected for r in trusted):raise ValueError('地景约束与保留星点冲突')
    for i in set(left)-protected:
        P[i]=M@pose[i];S[i]=M@sky[i];G[i]=M@ground[i]
    bridge['terrain_applied']=dict(rotated=sorted(set(left)-protected),interpolation=separation,angle=float(np.degrees(np.arcsin(sine))),rotation=M.tolist())
    from .crest17 import test as refine_crest
    revised,record=refine_crest(files,sizes,P,view,model,(weights,S,G),q)
    bridge['crest17']=record
    return P,revised

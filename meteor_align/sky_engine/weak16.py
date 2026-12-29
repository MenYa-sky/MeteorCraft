"""A fragile single baseline can connect a dark island on terrain while leaving the sky disconnected."""
from .rescue16 import bridge, components
from .feature16 import rays, np

def split_weak(files,sizes,f,pairs,meta):
    n=len(files)
    group=components(n,pairs)
    if len(group)!=1:return pairs,None
    options=[]
    for position,(i,j,x,y) in enumerate(pairs):
        if len(x)>=20:continue
        rest=pairs[:position]+pairs[position+1:]
        cutting=components(n,rest)
        if len(cutting)==2 and len(cutting[0])>=3 and len(cutting[1])>=4:options.append(position)
    if len(options)!=1:return pairs,None
    position=options[0]
    i,j,x,y=pairs[position]
    rest=pairs[:position]+pairs[position+1:]
    report={}
    try:
        extra,verify=bridge(files,sizes,f,rest,report)
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as issue:
        meta['weak_retry']=str(issue)
        return pairs,None
    if not extra:return pairs,None
    meta.update(report)
    meta['bridge16']['old_edge']=dict(edge=[i,j],x=x.tolist(),y=y.tolist())
    return sorted(rest+extra,key=lambda z:z[:2]),verify

def check_ground(bridge,pose,model,sizes):
    if 'old_edge' not in bridge:return
    old=bridge['old_edge']
    i,j=old['edge']
    def unit(k,field):
        return rays(np.asarray(old[field]),sizes[k],model['f'],model['k1'],model['k2'])@pose[k].T
    d=np.linalg.norm(unit(i,'x')-unit(j,'y'),axis=1)*model['f']
    old.update(median=float(np.median(d)),inliers=int((d<2.5).sum()))
    if not np.isfinite(d).all() or np.median(d)>2.5:
        raise ValueError('新姿态与独立地景点冲突，保留原工程')

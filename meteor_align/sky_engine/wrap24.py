"""Use the same alpha winner at duplicate longitudes in a partial Mercator viewport.
Only projects masks for the corresponding small strip; never reads the distant colour data.
"""
import numpy as np
from .io8 import check
def trim(patch,box,mapper,masks,preview,canvas,scale,period,cancel):
    x,y,right,bottom=box;W,H=canvas
    P=int(round(period))
    if P>=W or (x>=W-P and right<=P):return
    if P<1 or abs(P-period)>1e-5 or W>2*P:
        raise ValueError('无法安全核对重叠经度，请切换到原生倍率')
    w,h=preview
    t=max(0,int((y-H/2)/scale+h/2)-3)
    b=min(h,int((bottom-H/2)/scale+h/2)+5)
    for delta in (P,-P):
        lo=max(x,-delta);hi=min(right,W-delta)
        if hi<=lo:continue
        start,stop=lo+delta,hi+delta
        l=max(0,int((start-W/2)/scale+w/2)-3)
        r=min(w,int((stop-W/2)/scale+w/2)+5)
        alpha=np.zeros((bottom-y,stop-start),'B')
        for idx,m in enumerate(masks):
            if not m[t:b,l:r].any():continue
            check(cancel)
            projected,_=mapper.project(idx,start,y,stop,bottom)
            np.maximum(alpha,projected,out=alpha)
        cols=np.arange(lo,hi)
        other=np.abs(2*(cols+delta)-(W-1))
        own=np.abs(2*cols-(W-1))
        preferred=(other<own)|((other==own)&(delta<0))
        peer=alpha.astype(np.uint16)*257
        section=patch[:,lo-x:hi-x];current=section[:,:,3]
        remove=(peer>current)|((peer==current)&preferred[None,:])
        section[remove]=0
    check(cancel)

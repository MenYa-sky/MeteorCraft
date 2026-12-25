"""Conservative local background offset, estimated outside meteor selections.

Inputs are geometrically aligned linear RGB in [0,1]. No spatial resampling,
alpha changes, multiplicative contrast scaling or pointwise base replacement.
"""
from .i18n import tr
import numpy as np
import cv2


def srgb_to_linear(rgb):
    rgb=np.asarray(rgb,dtype=np.float32)
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)


def linear_to_srgb(rgb):
    rgb=np.maximum(np.asarray(rgb,dtype=np.float32),0)
    return np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)


def fit_background_offset(source,base,valid,selection):
    """Use cell medians and robust planar regression; withhold every fifth cell."""
    if source.shape!=base.shape or source.shape[:2]!=selection.shape or valid.shape!=selection.shape:
        raise ValueError(tr('背景匹配输入画布尺寸不一致'))
    yy,xx=np.nonzero(selection)
    if not len(xx):raise ValueError(tr('流星选区为空'))
    h,w=selection.shape
    x0=max(0,int(xx.min())-65);x1=min(w,int(xx.max())+66)
    y0=max(0,int(yy.min())-65);y1=min(h,int(yy.max())+66)
    local=selection[y0:y1,x0:x1].astype('uint8')
    excluded=cv2.dilate(local,np.ones((17,17),np.uint8))>0
    usable=valid[y0:y1,x0:x1]&~excluded
    a=source[y0:y1,x0:x1];b=base[y0:y1,x0:x1]
    usable &= np.isfinite(a).all(axis=2)&np.isfinite(b).all(axis=2)
    usable &= (a.max(axis=2)<.95)&(b.max(axis=2)<.95)
    center=np.array([(x0+x1-1)/2,(y0+y1-1)/2]);scale=max(x1-x0,y1-y0)/2
    design=[];values=[]
    for top in range(0,y1-y0,12):
        for left in range(0,x1-x0,12):
            m=usable[top:top+12,left:left+12]
            if m.sum()<60:continue
            sy,sx=np.nonzero(m)
            position=np.array([x0+left+sx.mean(),y0+top+sy.mean()])
            design.append([1,*((position-center)/scale)])
            # Median backgrounds independently: star brightness differs by exposure.
            values.append(np.median(b[top:top+12,left:left+12][m],axis=0)-np.median(a[top:top+12,left:left+12][m],axis=0))
    X=np.asarray(design);Y=np.asarray(values)
    if len(X)<20 or np.linalg.matrix_rank(X)<3:raise ValueError(tr('选区外有效背景不足，保留原图层等待人工处理'))
    hold=np.arange(len(X))%5==0;coeff=np.zeros((3,3));train=~hold
    if np.linalg.cond(X[train])>30:raise ValueError(tr('背景样本分布不充分，拒绝外推'))
    for channel in range(3):
        weights=np.ones(train.sum())
        for _ in range(8):
            coeff[:,channel]=np.linalg.lstsq(X[train]*weights[:,None]**.5,Y[train,channel]*weights**.5,rcond=None)[0]
            residual=Y[train,channel]-X[train]@coeff[:,channel]
            sigma=max(1.4826*np.median(np.abs(residual-np.median(residual))),1e-5)
            weights=np.minimum(1,1.5*sigma/np.maximum(np.abs(residual),1e-8))
    predicted=X[hold]@coeff
    original=np.median(np.abs(Y[hold]),axis=0);remaining=np.median(np.abs(Y[hold]-predicted),axis=0)
    if np.any(remaining>original+1e-4):raise ValueError(tr('背景保留样本未改善，拒绝采用'))
    return dict(coefficients=coeff.tolist(),center=center.tolist(),scale=scale,
        sample_cells=len(X),heldout_cells=int(hold.sum()),before_median_abs=original.tolist(),after_median_abs=remaining.tolist(),
        method='linear RGB additive plane from selection-excluded cell medians; robust fit; fixed heldout cells')


def offsets_at(record,x,y):
    coords=np.column_stack((np.ones(len(x)),(x-record['center'][0])/record['scale'],(y-record['center'][1])/record['scale']))
    return coords@np.asarray(record['coefficients'])


def apply_protected_offset(rgb,delta):
    """Common RGB weight preserves saturated input colours; no hard clipping."""
    rgb=np.asarray(rgb,dtype=np.float64);delta=np.asarray(delta,dtype=np.float64)
    weight=np.clip((1-rgb.max(axis=1))/.2,0,1)
    limits=np.ones_like(rgb)
    np.divide(1-rgb,delta,out=limits,where=delta>0)
    np.divide(-rgb,delta,out=limits,where=delta<0)
    weight=np.minimum(weight,np.clip(limits.min(axis=1),0,1))
    return rgb+delta*weight[:,None],weight

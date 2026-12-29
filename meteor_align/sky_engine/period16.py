"""Read the Mercator longitude period from the saved canvas. Never guess from lens or file."""
from math import isfinite
def pixels(w,hf):
    if not (isfinite(w) and w>0 and isfinite(hf) and hf>0):
        raise ValueError('无效的画布尺寸和视角')
    value=360.*w/hf
    n=round(value)
    if n<1 or abs(value-n)>1e-5:
        raise ValueError('全周像素密度无法验证')
    return n

def mercator_scale(f,w,h,hf,W,H):
    from math import pi
    step=pixels(w,hf)
    for div in (1,4):
        p=round(10*pi*f/div)
        scale=p/step
        if (round(scale*w),round(scale*h))==(W,H):
            return scale
    # Preview multiples use their own exact grid, independent of export density.
    return W/w

"""Build the settled overview in the source ICC, using the solved chart and seams."""
from io import BytesIO
import numpy as np


def render(model, original, cancelled):
    import cv2
    import tifffile
    from meteor_align.sky_engine import job13, read6
    from meteor_align.sky_engine.order18 import for_render
    from meteor_align.sky_engine.roi13 import Mapper
    from meteor_align.sky_engine.local19 import inverse
    from meteor_align.sky_engine.output22 import plans, apply
    from meteor_align.viewport_blend import blend_window

    job13.install_reader(read6)
    b=for_render(model)
    paths,rotation,f,k1,k2,mode,w,h,hf=b['args']
    if original.shape!=(h,w,4) or original.dtype!=np.uint16:
        raise ValueError('概览与解算尺寸不符')
    shapes=[]
    for p in paths:
        with tifffile.TiffFile(p) as tif:
            y,x=tif.pages[0].shape[:2]
            shapes.append(np.empty((y//5,x//5),np.uint8))
    mapper=Mapper(shapes,rotation,(f,k1,k2),mode,(w,h),hf,b['zones'])
    corrections=plans(b,w,h)
    layers=[]
    for j,p in enumerate(paths):
        if cancelled():
            raise InterruptedError('已停止拼接')
        alpha,xy=mapper.project(j,0,0,w,h)
        x,y,r,t=cv2.boundingRect(alpha)
        layer=np.empty((t,r,4),np.uint16)
        if r and t:
            region=np.s_[y:y+t,x:x+r]
            grid=xy[region]
            reduced=read6.reduce5(read6.raw(p))
            if b.get('field19') is not None:
                inverse(grid,b['field19'][j],*reduced.shape[1::-1])
            apply(grid,alpha[region],corrections,j,x,y)
            layer[...,:3]=cv2.remap(reduced,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            # Integrate the projected footprint instead of point-sampling stars.
            # Do not interpolate coordinates through invalid pixels at the rim.
            inside=cv2.erode(alpha[region],np.ones((3,3),np.uint8),
                             borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
            dense=cv2.resize(grid,(2*r,2*t),interpolation=cv2.INTER_LINEAR)
            samples=cv2.remap(reduced,dense,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            layer[inside,:3]=cv2.resize(samples,(r,t),interpolation=cv2.INTER_AREA)[inside]
            del dense,samples
            layer[...,3]=alpha[region].astype(np.uint16)*257
        layers.append((x,y,layer))
    rendered=blend_window(layers,b['mc'],0,0,cancelled)
    # Keep the exact coverage and hence the validated framing and crop.
    use=(original[...,3]>0)&(rendered[...,3]>0)
    original[use,:3]=rendered[use,:3]
    return original


def rebuild(data, preview, paths, cancelled, progress):
    import cv2
    try:
        return _rebuild(data,preview,paths,cancelled,progress)
    except (MemoryError,cv2.error) as exc:
        if isinstance(exc,cv2.error) and exc.code!=cv2.Error.StsNoMem:
            raise
    if cancelled():
        raise InterruptedError('已停止拼接')
    progress('内存不足，沿用快速概览，成片仍从原片重算')
    return data,preview


def _rebuild(data, preview, paths, cancelled, progress):
    import tifffile
    from meteor_align import native29
    from meteor_align.render_resources import available_memory
    from meteor_align.sky_engine.output22 import profile

    model=native29.load(data,paths,preview)
    expected=profile(paths)
    w,h=model['args'][6:8]
    # Bound peak layers, dense maps, blend pyramid, and one decoded TIFF.
    largest=0
    for path in paths:
        with tifffile.TiffFile(path) as tif:
            page=tif.pages[0]
            if page.bitspersample!=16:
                return data,preview
            largest=max(largest,page.nbytes)
    needed=largest+w*h*(320+len(paths)*10)
    try:
        free=available_memory() or 0
    except OSError:
        free=0
    if needed>free//3:
        raise MemoryError()
    progress('按原片色彩配置生成 16 位概览')
    with tifffile.TiffFile(BytesIO(preview)) as tif:
        if tif.pages[0].tags.valueof(34675)!=expected:
            raise ValueError('拼接概览色彩配置不一致')
        pixels=tif.asarray()
    import panorama_detail
    extra=panorama_detail.make(data,paths,pixels,cancelled,progress)
    result=pixels if extra else render(model,pixels,cancelled)
    stream=BytesIO()
    tifffile.imwrite(stream,result,photometric='rgb',extrasamples='unassalpha',
                     metadata=None,iccprofile=expected,extratags=[extra] if extra else None)
    image=stream.getvalue()
    head=native29.head(data)
    updated=native29.encode(model,head['sources'],image)
    native29.load(updated,paths,image)
    return updated,image

"""Source-encoded, display-only detail inside the signed native overview TIFF."""
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
import struct
import numpy as np

TAG=65087
HEADER=struct.Struct('<8s4I')
MAGIC=b'MC4xRGB1'
LIMIT=176 << 20


def detail(page):
    tag=page.tags.get(TAG)
    if tag is None or tag.dtype!=7 or not HEADER.size<tag.count<=LIMIT+HEADER.size:
        return None
    try:
        payload=tag.value
    except MemoryError:
        return None
    if not isinstance(payload,bytes) or len(payload)!=tag.count:
        return None
    magic,w,h,y,rows=HEADER.unpack_from(payload)
    if (magic!=MAGIC or w!=page.imagewidth*4 or h!=page.imagelength*4
            or not 0<rows<=h-y or w*rows*8!=len(payload)-HEADER.size):
        return None
    return y,np.frombuffer(payload,dtype='<u2',offset=HEADER.size).reshape(rows,w,4)


def attachment(raw, overview):
    """Keep coverage from the solver. Only integrate completely covered samples."""
    import cv2
    h,w=overview.shape[:2]
    rows=np.flatnonzero(overview[...,3].any(axis=1))
    if not rows.size:
        return None
    y=max(0,int(rows[0])-2)*4
    end=min(h,int(rows[-1])+3)*4
    if (end-y)*w*4*8>LIMIT:
        return None
    # Store a normalized texture, cropped vertically only. Its logical
    # canvas and the alpha used for framing stay at the original size.
    dense=cv2.resize(raw,(4*w,4*h),interpolation=cv2.INTER_AREA)[y:end]
    reduced=cv2.resize(raw,(w,h),interpolation=cv2.INTER_AREA)
    valid=(reduced[...,3]>=65470)&(overview[...,3]==65535)
    overview[valid,:3]=reduced[valid,:3]
    blob=HEADER.pack(MAGIC,4*w,4*h,y,end-y)+dense.tobytes()
    return (TAG,7,len(blob),blob,False)


def make(data, paths, overview, cancelled, progress):
    """Use the same native fusion as export, once per stitch, never while dragging."""
    import tifffile
    from meteor_align import native29
    from meteor_align.sky_engine import render10
    from meteor_align.render_resources import available_memory
    from meteor_align.storage import config
    from export_fast import _Canvas

    h,w=overview.shape[:2]
    width,height=native29.head(data)['native']
    if (max(w,h)>2048 or width<4*w or height<4*h or width*height>235_000_000
            or config().get('performance_mode')=='eco'):
        return None
    try:
        free=available_memory() or 0
    except OSError:
        return None
    if width*height*8+w*h*400>free//5:
        return None
    # Never let a preview create a raw export or an unbudgeted decode spill.
    for path in paths:
        with tifffile.TiffFile(path) as tif:
            if not tif.pages[0].is_memmappable:
                return None
    canvas=_Canvas((width,height),16,{},render10)
    @contextmanager
    def publish(final,work,fixed,rows,cols,cancel,validate,icc):
        if not fixed or (cols,rows)!=(width,height) or not icc:
            raise ValueError('星点概览与原生网格不符')
        pixels=np.empty((rows,cols,4),np.uint16)
        crop=[]
        yield pixels,crop
        if crop!=[0,0,cols,rows]:
            raise ValueError('星点概览覆盖区域有误')
        validate()
        if cancel():
            raise InterruptedError('已停止拼接')
        canvas.raw=pixels
    progress('从原片生成高密度星点概览')
    with TemporaryDirectory(prefix='stars87-') as work:
        try:
            render10.publish,render10.stripe=publish,canvas.stripe
            native29.render_file(data,paths,(width,height),Path(work),lambda _:None,cancelled)
        finally:
            render10.publish,render10.stripe=canvas.fallback,canvas.band
    return attachment(canvas.raw,overview)


def attach(image,layer):
    from PyQt6.QtGui import QImage
    if layer is None:
        return 0
    offset,pixels=layer
    rows,cols=pixels.shape[:2]
    aux=QImage(pixels.data,cols,rows,cols*8,QImage.Format.Format_RGBA64)
    if aux.isNull():
        return 0
    # QImage references the numpy storage until ViewUpload copies the data.
    image.detail=(offset,aux,pixels)
    return aux.sizeInBytes()


def resolve(pixels,layer,spec,wrap):
    """Run the same 16-tap shader without display conversion on release."""
    if layer is None:
        return None
    from PyQt6.QtGui import QImage
    from device import Device
    h,w=pixels.shape[:2]
    device=None
    try:
        image=QImage(pixels.data,w,h,w*8,QImage.Format.Format_RGBA64)
        if attach(image,layer):
            device=Device(None)
            return device.source_frame(image,spec,wrap)
    except (OSError,ValueError,MemoryError):
        return None
    finally:
        if device is not None:
            device.close()


def integrate_cpu(rgba,layer,mx,my,wrap,*,start=0,stop=None):
    """Bounded CPU alternative. Do not interpolate coordinates through a seam."""
    import cv2
    offset,detail_pixels=layer
    h,w=rgba.shape[:2]
    if max(w,h)*4>=32767:
        return
    stop = h if stop is None else stop
    for y in range(start,stop,64):
        end=min(y+64,stop)
        top,bottom=max(y-1,0),min(end+1,h)
        def dense(grid):
            z=cv2.resize(grid[top:bottom],(4*w,4*(bottom-top)),interpolation=cv2.INTER_LINEAR)
            return z[(y-top)*4:(end-top)*4]*4+1.5
        xmap=dense(mx)
        ymap=dense(my)-offset
        valid=np.ones((end-y,w),bool)
        if wrap:
            xmap%=detail_pixels.shape[1]
            span=xmap.reshape(end-y,4,w,4)
            valid=np.ptp(span,axis=(1,3))<detail_pixels.shape[1]/2
        samples=cv2.remap(detail_pixels,xmap,ymap,cv2.INTER_LINEAR)
        result=cv2.resize(samples,(w,end-y),interpolation=cv2.INTER_AREA)
        block=rgba[y:end]
        use=valid&(block[...,3]==65535)&(result[...,3]>=65470)
        block[use,:3]=result[use,:3]

"""Read-only TIFF inspection for display validation. No project or backend I/O."""
import math
from threading import Event
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QColorSpace, QImage, QPainter
import tifffile

from tiff_reader import MAX_DECODE_BYTES, TiffRaster

TILE = 512
F = QImage.Format
LINEAR = QColorSpace(QColorSpace.NamedColorSpace.SRgbLinear)


def rgba16(samples, profile, *, linear_premultiplied=True):
    height, width = samples.shape[:2]
    values = samples.astype(np.uint16, copy=False)
    if samples.dtype.itemsize == 1:
        values *= 257
    gray = values.ndim == 2 or values.shape[2] in (1, 2)
    alpha = values.ndim == 3 and values.shape[2] in (2, 4)
    if profile.colorModel() == QColorSpace.ColorModel.Gray:
        channel = values if values.ndim == 2 else values[..., 0]
        channel = np.ascontiguousarray(channel)
        image = QImage(channel.data, width, height, width * 2, F.Format_Grayscale16)
    else:
        pixels = np.empty((height, width, 4), np.uint16)
        rgb = values[..., None] if values.ndim == 2 else values[..., :1 if gray else 3]
        pixels[..., :3] = rgb
        pixels[..., 3] = values[..., -1] if alpha else 65535
        image = QImage(pixels.data, width, height, width * 8, F.Format_RGBA64)
    image.setColorSpace(profile)
    result = image.convertedToColorSpace(LINEAR, F.Format_RGBA64)
    if result.isNull():
        raise ValueError("ICC 颜色变换失败")
    # An identity color conversion may return a shallow copy of the QImage
    # over the local NumPy buffer. Own those pixels before leaving this scope.
    if int(result.constBits()) == int(image.constBits()):
        result = result.copy()
    if alpha and profile.colorModel() == QColorSpace.ColorModel.Gray:
        bits = result.bits()
        bits.setsize(result.sizeInBytes())
        np.frombuffer(bits, np.uint16).reshape(height, width, 4)[..., 3] = values[..., -1]
    if alpha and linear_premultiplied:
        # The native compositor samples premultiplied linear values.
        result = result.convertToFormat(F.Format_RGBA64_Premultiplied)
        if not result.reinterpretAsFormat(F.Format_RGBA64):
            raise ValueError("预览透明通道转换失败")
    return result


def _profile(raster):
    if raster.linear_srgb:
        return QColorSpace(QColorSpace.NamedColorSpace.SRgbLinear), "线性 sRGB"
    if not raster.icc:
        return QColorSpace(QColorSpace.NamedColorSpace.SRgb), "无 ICC，按 sRGB 预览"
    profile = QColorSpace.fromIccProfile(raster.icc)
    if (not profile.isValid() or
            profile.colorModel() not in ((QColorSpace.ColorModel.Rgb, QColorSpace.ColorModel.Gray)
                                         if raster.gray else (QColorSpace.ColorModel.Rgb,))):
        raise ValueError("嵌入的 ICC 与 TIFF 颜色通道不兼容")
    return profile, profile.description() or "嵌入 ICC"


def requires_bounded_thumbnail(path):
    with tifffile.TiffFile(path, mode="r") as tif:
        return tif.pages[0].nbytes > MAX_DECODE_BYTES


def bounded_thumbnail(path, size, *, cancelled=None):
    raster = TiffRaster(path)
    profile, _ = _profile(raster)
    scale = min(1., size[0] / raster.width, size[1] / raster.height)
    # Leave multiple source samples per output pixel for smooth thumbnail scaling.
    step = max(1, int(1 / (2 * scale)))
    stored, _ = raster.read(raster.image_box, step, cancelled=cancelled)
    linear = rgba16(raster.straight16(stored), profile, linear_premultiplied=False)
    srgb = QColorSpace(QColorSpace.NamedColorSpace.SRgb)
    image = linear.convertedToColorSpace(srgb, F.Format_ARGB32_Premultiplied)
    image = image.scaled(max(1, round(raster.width * scale)), max(1, round(raster.height * scale)),
                         Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    if not raster.alpha:
        return image
    composite = QImage(image.size(), F.Format_RGB32)
    composite.fill(QColor("#131313"))
    painter = QPainter(composite)
    for y in range(0, image.height(), 16):
        for x in range((y // 16 + 1) % 2 * 16, image.width(), 32):
            painter.fillRect(x, y, 16, 16, QColor("#090909"))
    painter.drawImage(0, 0, image)
    painter.end()
    composite.setColorSpace(srgb)
    return composite


class TiffSource:
    def __init__(self, path, cancelled=None):
        self.raster = raster = TiffRaster(path)
        self.path, self.uid = raster.path, raster.uid
        self.width, self.height = raster.width, raster.height
        self.bits = raster.dtype.itemsize * 8
        self.profile, self.profile_label = _profile(raster)
        self.step = max(1, math.ceil(max(self.width, self.height) / 2048))
        stored, self.content = raster.read(raster.image_box, self.step, content=True, cancelled=cancelled)
        samples = raster.straight16(stored)
        # Histogram samples use the normalized source values, before ICC conversion.
        stride = max(1, math.ceil(max(samples.shape[:2]) / 512))
        reduced = samples[::stride, ::stride]
        if reduced.ndim == 2:
            reduced = reduced[..., None]
        if raster.alpha:
            rgb = reduced[reduced[..., -1] != 0, :-1]
        else:
            rgb = reduced.reshape(-1, reduced.shape[-1])
        rgb = rgb >> 8
        self.hist = np.array([np.bincount(v, minlength=256) for v in rgb.T])
        self.gray_hist = (self.hist if raster.gray else
                          np.bincount(np.rint((rgb * [.2126, .7152, .0722]).sum(1)).astype(int),
                                      minlength=256)[None, :])
        self.overview = rgba16(samples, self.profile)
        self.check()
        self.cost = self.overview.sizeInBytes()
        # Keep source samples for the framing pass on native-size RGBA16
        # overviews. Unknown ICCs retain the normal Qt color-managed texture.
        self.framing_encoding = 0
        if self.step == 1 and raster.alpha and self.bits == 16 and samples.shape[2] == 4:
            from color_management import encoding
            self.framing_encoding = encoding(self.profile, raster.icc)
            if self.framing_encoding:
                samples = np.ascontiguousarray(samples)
                self.framing_overview = QImage(samples.data, self.width, self.height,
                                               self.width*8, F.Format_RGBA64).copy()
                self.cost += self.framing_overview.sizeInBytes()
                from panorama_detail import detail,attach
                try:
                    with tifffile.TiffFile(path) as tif:
                        layer=detail(tif.pages[0])
                    self.cost+=attach(self.framing_overview,layer)
                except MemoryError:
                    pass
                self.check()

    def check(self):
        self.raster.check()

    def raw_region(self, box, step=1, cancelled=None):
        samples, _ = self.raster.read(box, step, cancelled=cancelled)
        return self.raster.straight16(samples)

    def image_region(self, box, step=1, *, linear_premultiplied=True, cancelled=None):
        return rgba16(self.raw_region(box, step, cancelled), self.profile,
                      linear_premultiplied=linear_premultiplied)

    def tile(self, key, cancelled=None):
        level, _, _ = key
        u, v, w, h = tile_extent(self, key)
        return self.image_region((u, v, u + w, v + h), level, cancelled=cancelled)


def tile_extent(src,key):
    level,x,y=key
    u,v=max(0,x-level),max(0,y-level)
    return u,v,min(src.width,x+(TILE+1)*level)-u,min(src.height,y+(TILE+1)*level)-v


def plan(src,rect,viewport):
    x,y,w,h=rect
    scale=w/src.width
    level=2**max(0,math.floor(math.log2(1/scale)))
    if level >= src.step:
        return []
    span=TILE*level
    x0=max(0,math.floor(-x/scale/span)*span)
    y0=max(0,math.floor(-y/scale/span)*span)
    x1=min(src.width,math.ceil((viewport[0]-x)/scale))
    y1=min(src.height,math.ceil((viewport[1]-y)/scale))
    keys=[(level,u,v) for v in range(y0,y1,span) for u in range(x0,x1,span)]
    keys.sort(key=lambda k: (x+(k[1]+span/2)*scale-viewport[0]/2)**2+
                           (y+(k[2]+span/2)*scale-viewport[1]/2)**2)
    return keys


class Neighbours(QObject):
    """Direction-biased, byte-limited cache. Only the GUI thread changes ownership."""
    done = pyqtSignal(object,object)
    prepared = pyqtSignal(object)

    def __init__(self,parent):
        super().__init__(parent)
        self.pool=ThreadPoolExecutor(max_workers=3,thread_name_prefix='TIFF preview')
        self.done.connect(self.accept,Qt.ConnectionType.QueuedConnection)
        self.frames={}
        self.jobs={}
        self.order=()
        self.attempted=set()
        self.burst=False
        self.closed=False

    def configure(self,order,burst,old=None):
        self.order=order
        self.burst=burst
        for path in list(self.jobs):
            if path not in order:
                future=self.jobs.pop(path)
                future.stop_read.set()
                future.cancel()
        self.attempted.intersection_update(order)
        if old is not None and old.path in order:self.frames[old.path]=old
        self.trim()

    def trim(self):
        available=(192 if self.burst else 128)<<20
        kept={}
        for path in self.order:
            frame=self.frames.get(path)
            if frame and frame.cost<=available:
                kept[path]=frame
                available-=frame.cost
        self.frames=kept

    def fill(self):
        for path in self.order:
            if len(self.jobs)>=(3 if self.burst else 2):break
            if path in self.frames or path in self.attempted:continue
            self.attempted.add(path)
            stop=Event()
            future=self.pool.submit(TiffSource,path,stop.is_set)
            future.stop_read=stop
            self.jobs[path]=future
            def complete(job,p=path):
                if not self.closed and not job.cancelled():self.done.emit(p,job)
            future.add_done_callback(complete)

    def accept(self,path,future):
        # A matching job can move to the foreground before this signal arrives.
        if self.jobs.get(path) is not future:return
        self.jobs.pop(path)
        if future.exception() is None:
            self.frames[path]=future.result()
            self.trim()
            if path in self.frames:self.prepared.emit(path)
        self.fill()

    def close(self):
        self.closed=True
        self.configure((),False)
        self.pool.shutdown(wait=False,cancel_futures=True)


class TileLoader(QObject):
    ready = pyqtSignal(int,object,object)
    changed = pyqtSignal()
    switched = pyqtSignal()
    error = pyqtSignal()
    def __init__(self,parent=None):
        super().__init__(parent)
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='TIFF')
        self.neighbours=Neighbours(self)
        self.dwell=QTimer(self)
        self.dwell.setSingleShot(True)
        self.dwell.timeout.connect(self.changed)
        self.playing=False
        self.source=None
        self.ticket=0
        self.memory=OrderedDict()
        self.pending={}
        self.loading=False
        self.problem=''
        self.prefetch_hits=0
        self.detail_progress=None
        self.ready.connect(self.accept,Qt.ConnectionType.QueuedConnection)

    def cancel_pending(self):
        self.ticket+=1
        self.detail_progress=None
        for job in list(self.pending.values()):
            if hasattr(job,'stop_read'):job.stop_read.set()
            job.cancel()
        self.pending.clear()
        self.loading=False
        self.problem=''

    def reset(self):
        self.cancel_pending()
        self.neighbours.configure((),False)
        self.dwell.stop()
        self.playing=False
        self.memory.clear()
        self.source=None

    def watch(self,key,future):
        ticket=self.ticket
        self.pending[key]=future
        def complete(job):
            if not job.cancelled() and ticket==self.ticket:
                self.ready.emit(ticket,key,job.exception() or job.result())
        future.add_done_callback(complete)

    def queue(self,key,fn,*args):
        self.watch(key,self.pool.submit(fn,*args))

    def switch(self,source):
        # Commit the overview and its cache together, on the GUI thread.
        self.memory.clear()
        self.source=source
        self.loading=False
        self.switched.emit()
        self.changed.emit()

    def open(self,path,order=()):
        path=Path(path)
        cache=self.neighbours
        in_flight=cache.jobs.pop(path,None)
        ready=cache.frames.pop(path,None)
        if self.source and self.source.path==path:ready=self.source
        cache.configure(order,self.playing,self.source)
        # Keep the displayed image (including completed tiles) until the
        # replacement can be rendered. Discard all previous ticket results.
        self.cancel_pending()
        self.loading=True
        if ready and ready.path==path:
            try:ready.check()
            except (ValueError,OSError):pass
            else:
                self.prefetch_hits+=1
                self.switch(ready)
                return
        if in_flight:
            # Promote the exact request, including its cancellation token.
            self.watch(None,in_flight)
            return
        ticket=self.ticket
        self.queue(None,TiffSource,path,lambda: ticket!=self.ticket)

    def accept(self,ticket,key,value):
        if ticket!=self.ticket:
            return
        self.pending.pop(key,None)
        if isinstance(value,Exception):
            self.cancel_pending()
            self.problem=str(value) or type(value).__name__
            self.error.emit()
        elif key is None:
            try:value.check()
            except (ValueError,OSError) as error:
                self.cancel_pending()
                self.problem=str(error)
                self.error.emit()
                return
            self.switch(value)
            return
        else:
            self.memory[key]=value
            while len(self.memory)>96:
                self.memory.popitem(last=False)
        self.changed.emit()

    def paint(self,gpu,rect,bounds=None):
        src=self.source
        w,h=gpu.dims
        bounds=bounds or (0,0,w,h)
        gpu.layer((src.uid,'overview'),src.overview,rect,bounds)
        x,y,width,height=rect
        s=width/src.width
        left,top,right,bottom=bounds
        wanted=plan(src,(x-left,y-top,width,height),(right-left,bottom-top))[:80]
        frozen=self.loading or bool(self.problem) or self.playing or self.dwell.isActive()
        if not frozen:
            for key in list(self.pending):
                if key not in wanted and self.pending[key].cancel():
                    self.pending.pop(key)
        loaded=sum(key in self.memory for key in wanted)
        self.detail_progress=(loaded,len(wanted)) if not frozen and loaded<len(wanted) else None
        for key in wanted:
            if key not in self.memory:
                if not frozen and key not in self.pending and len(self.pending)<6:
                    self.queue(key,src.tile,key,lambda ticket=self.ticket: ticket!=self.ticket)
                continue
            self.memory.move_to_end(key)
            level,u,v=key
            a,b,tw,th=tile_extent(src,key)
            clip=(max(bounds[0],x+s*u),max(bounds[1],y+s*v),min(bounds[2],x+s*min(src.width,u+TILE*level)),min(bounds[3],y+s*min(src.height,v+TILE*level)))
            gpu.layer((src.uid,key),self.memory[key],(x+s*a,y+s*b,s*tw,s*th),clip,mip=False)

    def close(self):
        self.reset()
        self.neighbours.close()
        self.pool.shutdown(wait=False,cancel_futures=True)

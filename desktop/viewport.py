"""Native Qt viewport. Texture content, overlay and camera transforms are independent."""
import time
from collections import defaultdict
from PyQt6.QtCore import Qt, QRectF, QPointF, QTimer, QEvent
from PyQt6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen, QFont
from PyQt6.QtWidgets import QWidget
from device import Device
from tiles import TileLoader
from localization import tr

GOLD='#efb96b'


def pen(color,width=1,dash=False):
    result=QPen(QColor(color),width,Qt.PenStyle.DashLine if dash else Qt.PenStyle.SolidLine)
    result.setCosmetic(True)
    return result


def clamp(v,a,b):
    return min(max(v,a),b)


class Viewport(QWidget):
    def __init__(self,host):
        super().__init__(host)
        self.host=host
        self.gpu=None
        self.native=QGuiApplication.platformName()=='windows'
        self.frame_timer=QTimer(self)
        self.frame_timer.setSingleShot(True)
        self.frame_timer.timeout.connect(self.present_native)
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        if self.native:self.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.cams=defaultdict(lambda:[0.,0.,0.])
        self.camera_dpr=self.devicePixelRatioF()
        self.views={}
        self.cursor_pos=None
        self.clear_gesture()
        self.loader=TileLoader(self)
        self.loader.changed.connect(self.update)
        self.loader.switched.connect(self.file_ready)
        self.loader.error.connect(self.host.sync_photo)
        self.loader.neighbours.prepared.connect(self.prepared)
        self.file_path=None
        self.displayed_uid=None
        self.warmed_uid=None
        self.last_error=''
        self.recovered_error=''
        self.timings=[]
        self.input_at=None
        self.first=None
        self.last_zoom=-1

    def update(self,*args):
        if self.native:
            if not self.frame_timer.isActive():self.frame_timer.start(0)
        else:super().update(*args)

    def present_native(self):
        if self.isVisible() and not self.host.closing:self.paintEvent(None)

    def showEvent(self,event):
        self.update()

    def resizeEvent(self,event):
        self.update()

    def event(self,event):
        handled=super().event(event)
        if event.type()==QEvent.Type.DevicePixelRatioChange and hasattr(self,'camera_dpr'):
            self.sync_dpi()
            if self.native:QTimer.singleShot(0,self.sync_native_geometry)
            self.update()
        return handled

    def sync_native_geometry(self):
        # A screen transition can leave a native child at the old pixel size
        # without a QWidget resize when logical layout is unchanged.
        handle=self.windowHandle()
        if self.isVisible() and handle and handle.geometry()!=self.geometry():
            handle.setGeometry(self.geometry())
            self.update()

    def sync_dpi(self):
        """Explicit zoom is in image pixels per physical display pixel."""
        ratio=self.devicePixelRatioF()
        if ratio==self.camera_dpr:return
        factor=self.camera_dpr/ratio
        self.camera_dpr=ratio
        def scaled(camera):
            return [v*factor for v in camera] if camera[0] else camera
        for key,cam in self.cams.items():self.cams[key]=scaled(cam)
        if getattr(self,'keep_camera',None):
            *cam,width=self.keep_camera
            self.keep_camera=(*scaled(cam),width)
        pano=getattr(self,'panorama',None)
        if pano and pano.frame_camera:pano.frame_camera=scaled(pano.frame_camera)
        self.views.clear()

    def paintEngine(self):
        return None if getattr(self,'native',False) else super().paintEngine()

    def clear_gesture(self):
        self.drag=None
        self.points=[]
        self.stroke=[]
        self.region=None

    def open_file(self,path,order):
        self.file_path=path
        self.clear_gesture()
        self.loader.open(path,order)
        if self.loader.loading:self.host.sync_photo()
        self.update()

    def prepared(self,path):
        neighbours=self.loader.neighbours
        if self.host.inspection:
            self.host.inspection.thumbnail(neighbours.frames[path])
        if path==self.host.waiting_for and self.loader.playing:
            # A frame missed its deadline. Show it now rather than waiting
            # another whole interval, then resume the regular cadence.
            self.host.play_timer.start(34)
            self.host.play_step()
        elif neighbours.order and path==neighbours.order[0]:self.warm_next()

    def warm_next(self):
        neighbours=self.loader.neighbours
        if not neighbours.order or self.loader.loading or not self.gpu or not self.gpu.handle:return
        src=neighbours.frames.get(neighbours.order[0])
        if not src or src.uid==self.warmed_uid:return
        # The D3D11 immediate context belongs to this thread. Only submit one
        # speculative overview, after the displayed frame has been presented.
        try:
            self.gpu.cache((src.uid,'overview'),src.overview)
            self.warmed_uid=src.uid
        except OSError:
            # Speculation is optional. Retry under normal device recovery on demand.
            self.warmed_uid=None

    def file_ready(self):
        self.clear_gesture()
        self.displayed_uid=None
        self.reset('file')
        self.host.sync_photo()

    def leave_file(self):
        if self.file_path:
            self.file_path=None
            self.host.restore_layout()
            self.loader.reset()
            self.displayed_uid=self.warmed_uid=None
            self.clear_gesture()
            self.reset('file')
            self.update()

    def reset(self,key):
        self.cams.pop(key,None)
        self.update()

    def fit_width(self,width):
        return width

    def content_bounds(self,key):
        src=self.loaders[key].source
        return getattr(src,'content',(0,0,*self.dimensions(key)))

    def geometry_for(self,key):
        keys=self.keys()
        width=self.width()/len(keys)
        height=self.height()
        left=width*keys.index(key)
        w,h=self.dimensions(key)
        z,dx,dy=self.cams[key]
        if not z:
            l,t,r,b=self.content_bounds(key)
            z=min(self.fit_width(width)/(r-l),height/(b-t))
            dx,dy=(w-l-r)*z/2,(h-t-b)*z/2
        return (left+(width-w*z)/2+dx,(height-h*z)/2+dy,z,dx,dy,left,width)

    def zoom(self,factor,key=None,point=None):
        key=key or self.keys()[-1]
        x,y,r,dx,dy,left,width=self.geometry_for(key)
        if not factor:self.reset(key);return
        px,py=(point.x(),point.y()) if point else (left+width/2,self.height()/2)
        z=clamp(factor,.00001,32)
        self.cams[key]=[z,dx+(px-x)*(1-z/r)+(self.dimensions(key)[0]/2)*(z-r),
                           dy+(py-y)*(1-z/r)+(self.dimensions(key)[1]/2)*(z-r)]
        self.update()

    def key_at(self,point):
        keys=self.keys()
        return keys[0] if point.x()<self.width()/2 else keys[-1]

    def image_point(self,key,point):
        x,y,z,*_=self.geometry_for(key)
        return [(point.x()-x)/z,(point.y()-y)/z]

    def wheelEvent(self,e):
        key=self.key_at(e.position())
        self.input_at=time.perf_counter()
        self.zoom(self.geometry_for(key)[2]*1.16**(e.angleDelta().y()/120),key,e.position())
        e.accept()

    def mousePressEvent(self,e):
        if e.button() in (Qt.MouseButton.LeftButton,Qt.MouseButton.MiddleButton):
            key=self.key_at(e.position())
            _,_,z,dx,dy,*_=self.geometry_for(key)
            self.drag=('pan',key,e.position(),dx,dy,z)

    def mouseMoveEvent(self,e):
        if not self.drag or self.drag[0]!='pan':return
        _,key,origin,dx,dy,z=self.drag
        if key not in self.keys():return
        self.input_at=time.perf_counter()
        diff=e.position()-origin
        if diff.manhattanLength()>=2:self.cams[key]=[z,dx+diff.x(),dy+diff.y()]
        self.update()

    def mouseReleaseEvent(self,e):
        self.drag=None

    def mouseDoubleClickEvent(self,e):
        if self.host.tool=='manual':
            if len(self.points)>=3:self.finish_poly()
        elif not self.host.tool:
            key=self.key_at(e.position())
            self.zoom(0 if self.cams[key][0] else 1/self.devicePixelRatioF(),key)

    def recreate(self,force=False):
        self.warmed_uid=None
        hwnd=int(self.winId()) if self.native else 0
        if self.gpu and self.gpu.hwnd!=hwnd:
            self.gpu.close()
            self.gpu=None
        if self.gpu:
            self.gpu.create(force)
        else:self.gpu=Device(hwnd,force)
        if self.gpu.warp and not force:
            self.host.warp=True
            self.host.notice('显卡设备不可用 · 已切换 WARP 软件绘制')

    def paintEvent(self,e):
        self.frame_timer.stop()
        if self.host.closing or self.width()<4 or self.height()<4:return
        try:
            if (not self.gpu or not self.gpu.handle or self.native and self.gpu.hwnd!=int(self.winId())):
                self.recreate(self.host.warp)
            self.render()
            frame=self.gpu.read() if not self.native and self.gpu.frames else None
            self.last_error=''
        except OSError as error:
            self.last_error=str(error)
            try:
                self.recreate(True)
                self.render()
                frame=self.gpu.read() if not self.native and self.gpu.frames else None
                self.host.warp=True
                self.recovered_error=self.last_error
                self.last_error=''
                self.host.notice('设备已恢复 · WARP 软件绘制')
            except OSError as failure:
                self.last_error=str(failure)
                if not getattr(self,'reported_failure',False):
                    self.reported_failure=True
                    from PyQt6.QtWidgets import QMessageBox
                    self.warning=QMessageBox(QMessageBox.Icon.Critical,'MeteorCraft',
                        '硬件与 WARP 初始化失败，请检查组件和驱动。\n'+str(failure),parent=self.host)
                    self.warning.open()
                self.host.setWindowTitle('画布初始化失败 · 请检查原生组件和显卡驱动')
                return
        self.reported_failure=False
        if frame is not None:
            p=QPainter(self)
            p.drawImage(self.rect(),frame)
            p.end()

    def shutdown(self):
        self.frame_timer.stop()
        self.loader.close()
        if self.gpu:self.gpu.close()

    def render(self):
        self.sync_dpi()
        if self.native:self.sync_native_geometry()
        ratio=self.devicePixelRatioF()
        # Qt rounds positive half-pixels up when sizing the child HWND.
        w,h=int(self.width()*ratio+.5),int(self.height()*ratio+.5)
        self.gpu.begin(w,h)
        ink=QImage(w,h,QImage.Format.Format_ARGB32_Premultiplied)
        ink.fill(0)
        ink.setDevicePixelRatio(ratio)
        p=QPainter(ink)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setFont(QFont('Microsoft YaHei UI',9))
            for key in self.keys():self.paint_view(p,key,ratio)
            if len(self.keys())==2:p.fillRect(self.width()//2-1,0,3,self.height(),QColor('#060709'))
            if self.host.drop_active:
                p.setPen(QPen(QColor('#ff604e'),2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(self.rect().adjusted(1,1,-1,-1))
                self.badge(p,self.width()/2,self.height()/2,'松开以导入照片并选择用途','#f5f6f8',center=True)
            elif self.host.toast:self.badge(p,self.width()/2,self.height()-53,self.host.toast,'#f5f6f8',center=True)
        finally:
            p.end()
        self.gpu.present(ink)
        if self.loader.source and not self.loader.loading and not self.loader.problem:
            src=self.loader.source
            if self.displayed_uid!=src.uid or not self.file_path and self.loader.neighbours.order:
                self.displayed_uid=src.uid
                self.loader.neighbours.fill()
                self.warm_next()
        if self.first is None:self.first=time.perf_counter()
        if self.input_at is not None:
            self.timings.append(1000*(time.perf_counter()-self.input_at))
            self.timings=self.timings[-1024:]
            self.input_at=None

    def badge(self,p,x,y,text,color='#e5e7ea',right=False,center=False):
        text=tr(text)
        width=p.fontMetrics().horizontalAdvance(text)+16
        x=x-width if right else x-width/2 if center else x
        p.save()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#db101115'))
        box=QRectF(x,y,width,24)
        p.drawRoundedRect(box,3,3)
        p.setPen(QColor(color))
        p.drawText(box,Qt.AlignmentFlag.AlignCenter,text)
        p.restore()

    def paint_view(self,p,key,dpr):
        h=self.host
        x,y,z,dx,dy,left,width=self.geometry_for(key)
        end=left+width
        self.views[key]=(x,y,z,dx,dy)
        if key==self.keys()[-1]:
            zoom=round(z*100*dpr)
            if hasattr(h,'zoom_label'):h.zoom_label.setText(f'{zoom}%')
        if key=='file':
            src=self.loader.source
            problem=self.loader.problem
            pending=self.loader.loading
            name=p.fontMetrics().elidedText(self.file_path.name,Qt.TextElideMode.ElideMiddle,max(50,int(width)-285))
            if not src:
                self.badge(p,width/2,self.height()/2,('读取失败 · ' if problem else '正在读取 · ')+name,
                           GOLD if problem else '#d7d9dc',center=True)
                return
            self.loader.paint(self.gpu,tuple(k*dpr for k in (x,y,z*src.width,z*src.height)))
            if h.gridLines:
                p.setPen(pen('#88ffffff'))
                tw,th=src.width*z,src.height*z
                for f in (1/3,2/3):
                    p.drawLine(QPointF(x+tw*f,y),QPointF(x+tw*f,y+th))
                    p.drawLine(QPointF(x,y+th*f),QPointF(x+tw,y+th*f))
            current=f'{src.path.name}   ·   {src.width} × {src.height}   ·   {src.bits} 位   ·   {src.profile_label}'
            self.badge(p,12,10,p.fontMetrics().elidedText(current,Qt.TextElideMode.ElideMiddle,int(width)-42))
            if problem or pending:
                message='读取失败 · ' if problem else '正在读取 · '
                self.badge(p,12,self.height()-36,message+name+'    ·    当前画面暂时保留',GOLD)
            else:
                self.badge(p,12,self.height()-36,'只读 TIFF    ← / → 换片    '+('Esc 退出专注' if h.focused else 'F 专注'))
            return

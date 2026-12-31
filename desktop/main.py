"""Single-window MeteorCraft desktop shell."""
from localization import tr
import ctypes
from ctypes.wintypes import MSG, RECT
import os
from functools import partial
from pathlib import Path
import sys
import traceback

# Match the stable Windows Qt runtime's MSVC initialization order.
_msvc=ctypes.WinDLL('msvcp140.dll',winmode=0x0200|0x0800)
from PyQt6.QtCore import QEvent, Qt, QTimer, QLibraryInfo, qVersion
from PyQt6.QtGui import QCursor, QFontDatabase, QIcon
from PyQt6.QtWidgets import (QApplication, QWidget, QMenu, QMessageBox, QVBoxLayout,
    QLineEdit, QAbstractSpinBox, QAbstractSlider, QComboBox, QFileDialog)
from art import DESIGN, PAGES, icon
from device import CACHE
from model import Session
from viewport import Viewport, clamp
from inspection import Inspection
from chrome import Chrome, Histogram, Grip, K, STYLE, surface
if __name__=='__main__':sys.modules['main']=sys.modules[__name__]


def Window(warp=False):
    from workbench import ProcessingWindow
    return ProcessingWindow(warp)


def application():
    from app_runtime import prepare_profile
    prepare_profile()
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontCreateNativeWidgetSiblings)
    app=QApplication([sys.argv[0]])
    if qVersion()!='6.9.2':raise RuntimeError('请通过项目专用入口使用 Qt 6.9.2')
    app.setLibraryPaths([QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)])
    app.setApplicationName('MeteorCraft')
    if app.platformName()=='offscreen':
        for face in ['segoeui.ttf','segoeuib.ttf','msyh.ttc','msyhbd.ttc','consola.ttf']:
            QFontDatabase.addApplicationFont(str(Path(os.environ['WINDIR'])/'Fonts'/face))
    app.setStyle('Fusion')
    from preferences import read
    from localization import install_language
    from theme import install_theme
    prefs=read()
    install_theme(app,prefs['theme'])
    install_language(app,prefs['language'])
    return app


class StudioFrame(QWidget,Session,Chrome):
    processing=True
    viewport_type=Viewport
    icon=staticmethod(icon)
    def __init__(self,warp=False):
        super().__init__()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setObjectName('studio')
        self.setStyleSheet(STYLE+'#studio{background:#101113;}')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setWindowIcon(QIcon(str(DESIGN/'assets/meteorcraft-icon.svg')))
        area=self.screen().availableGeometry()
        self.setMinimumSize(min(800,area.width()),min(480,area.height()))
        self.resize(min(1536,area.width()),min(864,area.height()))
        self.init_state()
        self.warp=warp
        self.small_left=self.closing=False
        self.toast=''
        self.files=[]
        self.file_index=0
        self.inspection=None
        self.previews={}
        self.preview_uids={}
        self.direction=1
        self.held=0
        self.waiting_for=None
        self.hold_timer=QTimer(self)
        self.hold_timer.setSingleShot(True)
        self.hold_timer.timeout.connect(self.begin_playback)
        self.play_timer=QTimer(self)
        self.play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.play_timer.timeout.connect(self.play_step)
        self.parts=[]
        self.task=None
        self.history=[]
        self.canvas=self.viewport_type(self)
        self.grip=Grip(self)
        self.scope=Histogram(self)
        self.init_dividers()
        self.blink=QTimer(self)
        self.blink.timeout.connect(self.blink_step)
        self.job_timer=QTimer(self)
        self.job_timer.timeout.connect(self.run_task)
        self.rebuild=QTimer(self)
        self.rebuild.setSingleShot(True)
        self.rebuild.timeout.connect(self.populate)
        self.dismiss=QTimer(self)
        self.dismiss.setSingleShot(True)
        self.dismiss.timeout.connect(lambda:self.notice(''))
        self.populate()

    def showEvent(self,event):
        super().showEvent(event)
        if not getattr(self,'watching_screen',False) and self.windowHandle():
            self.windowHandle().screenChanged.connect(self.screen_changed)
            self.watching_screen=True

    def screen_changed(self,screen):
        if screen:QTimer.singleShot(0,self.fit_available_screen)

    def fit_available_screen(self):
        if self.closing or not self.isVisible() or not self.screen():return
        area=self.screen().availableGeometry()
        self.setMinimumSize(min(800,area.width()),min(480,area.height()))
        if self.isMaximized() or self.isFullScreen() or self.isMinimized():return
        if self.width()>area.width() or self.height()>area.height():
            bounds=self.geometry()
            bounds.setSize(bounds.size().boundedTo(area.size()))
            bounds.moveLeft(max(area.left(),min(bounds.left(),area.right()+1-bounds.width())))
            bounds.moveTop(max(area.top(),min(bounds.top(),area.bottom()+1-bounds.height())))
            self.setGeometry(bounds)

    def resizeEvent(self,event):
        self.arrange()
        def breakpoint(size):
            w,h=size.width(),size.height()
            return (self.card_width(w,h),w<1280,w<=1160,w<=1000,w<=860,
                    h<=720,h<=810,h>875,w>=1680 and h>=950,w>=1800 and h>=1000)
        if breakpoint(event.oldSize())!=breakpoint(event.size()) and hasattr(self,'rebuild'):
            self.refresh()

    def toggle_maximized(self):
        if self.isMaximized():self.showNormal()
        else:self.showMaximized()

    def sync_maximize(self):
        text=tr('还原' if self.isMaximized() else '最大化')
        self.max_button.setToolTip(text)
        self.max_button.setAccessibleName(text)
        self.max_button.update()

    def changeEvent(self,event):
        super().changeEvent(event)
        if event.type()==QEvent.Type.WindowStateChange and hasattr(self,'max_button'):
            self.sync_maximize()

    def mousePressEvent(self,event):
        # Child buttons consume their own presses. The free parts of the
        # shared header are native drag targets, including when maximized.
        if event.button()==Qt.MouseButton.LeftButton and self.top.geometry().contains(event.pos()):
            self.windowHandle().startSystemMove()
        else:super().mousePressEvent(event)

    def mouseDoubleClickEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and self.top.geometry().contains(event.pos()):
            self.toggle_maximized()
        else:super().mouseDoubleClickEvent(event)

    def nativeEvent(self,event_type,message):
        if event_type==b'windows_generic_MSG':
            msg=MSG.from_address(int(message))
            if msg.message==0x0084 and not self.isMaximized():  # WM_NCHITTEST
                rect=RECT()
                if ctypes.windll.user32.GetWindowRect(ctypes.c_void_p(msg.hWnd),ctypes.byref(rect)):
                    x=ctypes.c_short(msg.lParam).value
                    y=ctypes.c_short(msg.lParam>>16).value
                    border=round(5*self.devicePixelRatioF())
                    col=0 if x<rect.left+border else 2 if x>=rect.right-border else 1
                    row=0 if y<rect.top+border else 2 if y>=rect.bottom-border else 1
                    hit=((13,12,14),(10,0,11),(16,15,17))[row][col]
                    if hit:return True,hit
        return False,0

    def resize_nodes(self,width):
        self.ha_width=None if width is None else clamp(width,272,self.max_node_width)
        self.arrange()

    def populate(self):
        if self.closing:return
        app=QApplication.instance()
        app.removeEventFilter(self)
        try:self.replace_panels()
        finally:app.installEventFilter(self)

    def replace_panels(self):
        old=self.parts
        photo=bool(self.canvas.file_path)
        self.grid=None
        if photo:
            self.inspection=view=Inspection(self)
            left,right,tray=view.left,view.right,view.tray
        else:
            self.inspection=None
            left,right,tray=self.processing_panels()
            if self.meta:
                right.deleteLater()
                right=self.metadata()
            if self.page==0 and self.view[0]:
                import real_source
                self.grid=real_source.grid(self)
            for box in (left,right,tray,self.grid):
                if box is not None:box.setEnabled(not self.task)
        for w in old:
            w.hide()
            w.deleteLater()
        self.chrome()
        def panel(name,child,color='#232426'):
            box=surface(name,color)
            v=QVBoxLayout(box)
            v.setSizeConstraint(QVBoxLayout.SizeConstraint.SetNoConstraint)
            v.setContentsMargins(0,0,0,0)
            v.addWidget(child)
            return box
        self.left=panel('leftPanel',left)
        self.right=panel('rightPanel',right)
        if self.width()>=1680 and self.height()>=950:
            self.right.setStyleSheet(self.right.styleSheet()+
                'QCheckBox,QComboBox,QPushButton,QSpinBox,QLabel[info="true"]{font-size:13px;}')
            self.left.setStyleSheet(self.left.styleSheet()+'QLabel[info="true"]{font-size:13px;}')
        self.tray=panel('tray',tray,'#1e1f21')
        self.tray.layout().setContentsMargins(0,2,0,0)
        self.parts=[self.top,self.command,self.nav,self.left,self.right,self.player,self.tray]
        if self.grid:self.parts.append(self.grid)
        for w in self.parts:
            w.setParent(self)
            for field in w.findChildren(QLineEdit):field.setAcceptDrops(False)
        self.arrange()
        self.scope.update()
        self.canvas.update()

    def refresh(self):
        if not self.closing:self.rebuild.start(0)

    def redraw(self):
        self.sync_status()
        self.canvas.update()

    def notice(self,text):
        self.toast=text
        self.canvas.update()
        if text:
            self.dismiss.start(3000)
            if self.grid:self.sync_status()
        else:self.sync_status()

    def popup(self,items):
        m=QMenu(self)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        for text,slot in items:
            if not text:m.addSeparator()
            else:
                a=m.addAction(tr(text))
                if slot:a.triggered.connect(lambda checked=False,fn=slot:fn())
                else:a.setEnabled(False)
        from PyQt6.QtWidgets import QAbstractButton
        origin=getattr(self,'_menu_origin',None) or self.sender()
        if not isinstance(origin,QAbstractButton) or not origin.isVisible():
            m.popup(QCursor.pos())
            return
        def release():
            from PyQt6 import sip
            if sip.isdeleted(origin):return
            origin.setDown(False)
            origin.setAttribute(Qt.WidgetAttribute.WA_UnderMouse,False)
            QApplication.sendEvent(origin,QEvent(QEvent.Type.Leave))
            origin.update()
        m.aboutToHide.connect(release)
        m.popup(origin.mapToGlobal(origin.rect().bottomLeft()))

    def edits(self):
        import real_meteor
        can_vote=self.page==3 and not self.task and not self.canvas.file_path and not self.tool
        self.popup([('撤销\tCtrl+Z',self.undo if self.undo_stack or self.canvas.panorama.changing else None),
                    ('重做\tCtrl+Y',partial(self.undo,True) if self.redo_stack and not self.canvas.panorama.changing else None),
                    ('',None),('全部保留',partial(real_meteor.batch,self,1) if can_vote else None),
                    ('全部排除',partial(real_meteor.batch,self,2) if can_vote else None)])

    def workspaces(self):
        self.popup([(name,partial(self.go,i)) for i,name in enumerate(PAGES)]+
                   [('',None),('重置工作区',self.reset_layout)])

    def options(self):
        self.popup([('画布模式\tF',partial(self.toggle,'focused')),('三分构图参考线\tG',partial(self.toggle,'gridLines')),
                    ('左侧面板',partial(self.toggle,'show_left')),('检查器',self.inspector),
                    ('底部操作区',partial(self.toggle,'show_tray')),
                    ('',None),('重新初始化 D3D11',partial(self.recover,False)),('使用 WARP 软件绘制',partial(self.recover,True))])

    def recover(self,warp=False):
        try:
            self.canvas.recreate(warp)
            self.warp=self.canvas.gpu.warp
            self.notice('已启用 WARP 软件绘制' if self.warp else 'D3D11 已重新初始化')
        except OSError as error:self.notice(str(error))

    def reset_layout(self):
        self.stop_tools()
        if self.canvas.file_path:self.canvas.reset('file')
        else:
            self.ha_width=None
            self.positions.clear()
            self.canvas.cams.clear()
        self.focused=self.meta=self.small_left=False
        self.show_left=self.show_right=self.show_tray=True
        self.refresh()

    def toggle_metadata(self):
        self.meta=not self.meta
        self.show_right=True
        self.small_left=False
        self.refresh()

    def inspector(self):
        self.show_right=self.meta or not self.show_right or self.small_left
        self.meta=self.small_left=False
        self.refresh()

    def toggle(self,name):
        if name=='show_left' and self.width()<=1000:
            self.small_left=not self.small_left
            self.show_left=True
        else:
            active=not getattr(self,name)
            if name in ('wipe','mask'):self.stop_tools()
            setattr(self,name,active)
        self.refresh()

    def toggle_blink(self):
        start=not self.blink.isActive()
        self.stop_tools()
        if start:
            self.blink.start(550)
            self.blink_step()
        self.refresh()

    def blink_step(self):
        self.holding=not self.holding
        self.canvas.update()

    def zoom_menu(self):
        self.popup([('适应有效图像',partial(self.set_zoom,0)),('完整图像范围',partial(self.fit_image,False)),
                    ('填满视口',partial(self.fit_image,True))]+[(f'{v}%',partial(self.set_zoom,v)) for v in (25,50,75,100,150,200,400)])

    def fit_image(self,fill):
        c=self.canvas
        key=c.keys()[-1]
        w,h=c.dimensions(key)
        l,t,r,b=c.content_bounds(key) if fill else (0,0,w,h)
        z=(max if fill else min)(c.width()/len(c.keys())/(r-l),c.height()/(b-t))
        c.cams[key]=[z,(w-l-r)*z/2,(h-t-b)*z/2]
        c.update()

    def set_zoom(self,v):
        if self.page==3 and self.view[3]==0 and not self.canvas.file_path:self.follow=False
        if v==100 and not self.canvas.file_path and self.canvas.zoom_native():return
        self.canvas.zoom(v/100/self.canvas.devicePixelRatioF())

    def resume_item(self):
        if not self.files:return []
        return [('继续查看 TIFF',lambda:self.inspect_files(self.files,self.file_index))]

    def browse(self):
        folder=Path.home()/'Pictures'
        paths,_=QFileDialog.getOpenFileNames(self,tr('只读检查 TIFF（可多选）'),str(folder) if folder.exists() else '','TIFF (*.tif *.tiff)')
        if paths:self.inspect_files([Path(p) for p in paths])

    def inspect_files(self,paths,index=0):
        if not paths or self.task:return
        if getattr(getattr(self.canvas,'panorama',None),'changing',False):
            self.notice('请先确认构图或撤销调整')
            return
        if self.tool=='manual' and self.canvas.points:
            self.notice('请先闭合选区或按 Esc 退出')
            return
        self.release_arrows()
        if not self.canvas.file_path:
            fields=('focused','meta','small_left','show_left','show_right','show_tray','gridLines')
            self.canvas.clear_document()
            self.before_inspect={k:getattr(self,k) for k in fields}
            self.stop_tools()
            self.focused=self.meta=self.small_left=self.gridLines=False
            self.show_left=self.show_right=self.show_tray=True
        if paths is not self.files:
            self.files=[Path(p).absolute() for p in paths]
            self.previews.clear()
            self.preview_uids.clear()
        self.inspection=None
        self.toast=''
        self.refresh()
        self.select_file(index,force=True)

    def neighbours(self):
        offsets=(1,2,3,4,5,6,-1,-2) if self.canvas.loader.playing else (1,2,-1,3)
        indices=(self.file_index+n*self.direction for n in offsets)
        return tuple(self.files[i] for i in indices if 0<=i<len(self.files))

    def select_file(self,index,force=False,playback=False):
        if not 0<=index<len(self.files):return
        if not force and (not self.canvas.file_path or
                          index==self.file_index and not self.canvas.loader.problem):return
        if self.canvas.loader.playing and not playback:self.release_arrows()
        self.direction=-1 if not force and index<self.file_index else 1
        self.file_index=index
        self.canvas.open_file(self.files[index],self.neighbours())

    def press_arrow(self,direction,repeat):
        if repeat:
            if self.held==direction and not self.play_timer.isActive():self.begin_playback()
            return
        self.release_arrows()
        self.held=direction
        self.advance(direction)
        self.hold_timer.start(230)

    def begin_playback(self):
        if not self.held or not self.canvas.file_path:return
        self.hold_timer.stop()
        self.direction=self.held
        loader=self.canvas.loader
        loader.playing=True
        loader.neighbours.configure(self.neighbours(),True)
        if not loader.loading:loader.neighbours.fill()
        self.play_timer.start(34)
        self.play_step()

    def play_step(self):
        # Never advance beyond a photo that has not been presented yet.
        loader=self.canvas.loader
        if not self.held or loader.loading:return
        if loader.problem:
            self.release_arrows()
            return
        if not loader.source or self.canvas.displayed_uid!=loader.source.uid:return
        index=self.file_index+self.held
        if not 0<=index<len(self.files):return
        if self.files[index] in loader.neighbours.jobs:
            self.waiting_for=self.files[index]
            return
        self.waiting_for=None
        self.select_file(index,playback=True)

    def release_arrows(self):
        self.hold_timer.stop()
        self.play_timer.stop()
        self.held=0
        self.waiting_for=None
        loader=self.canvas.loader
        if loader.playing:
            loader.playing=False
            loader.neighbours.configure(self.neighbours(),False)
            loader.dwell.start(160)
            self.canvas.update()

    def restore_layout(self):
        self.release_arrows()
        for key,value in self.before_inspect.items():setattr(self,key,value)
        self.inspection=None

    def return_to_project(self):
        self.canvas.leave_file()
        self.canvas.clear_document()
        self.refresh()

    def index_total(self):
        return self.file_index,len(self.files)

    def advance(self,delta):
        if self.canvas.file_path:
            i,total=self.index_total()
            j=clamp(i+delta,0,total-1)
            if j!=i:self.select_file(j)
        elif self.tool=='manual' and self.canvas.points:self.notice('请先闭合选区或按 Esc 退出')


    def sync_photo(self):
        if not self.inspection:return
        self.inspection.sync()
        idx,total=self.index_total()
        self.index_label.setText(tr(f'{idx+1:02d} / {total:02d}'))

    def escape(self):
        if self.canvas.file_path:
            self.release_arrows()
            if self.focused:self.toggle('focused')
        elif self.tool or self.mask or self.wipe or self.blink.isActive():
            self.stop_tools()
            self.refresh()
        elif self.focused:self.toggle('focused')
        elif self.grid:self.mode(0)

    def eventFilter(self,obj,e):
        t=e.type()
        if t==QEvent.Type.WindowDeactivate and obj is self:self.release_arrows()
        if t==QEvent.Type.WindowDeactivate and obj is self and not self.blink.isActive():
            self.holding=False
            self.canvas.update()
        if t not in (QEvent.Type.KeyPress,QEvent.Type.KeyRelease) or not isinstance(obj,QWidget) or obj.window()!=self:return False
        k=e.key()
        if self.canvas.file_path and k in (K.Key_Left,K.Key_Right):
            direction=1 if k==K.Key_Right else -1
            if t==QEvent.Type.KeyRelease:
                if not e.isAutoRepeat() and self.held==direction:self.release_arrows()
            elif not e.modifiers():self.press_arrow(direction,e.isAutoRepeat())
            else:return False
            return True
        if k==K.Key_Space and t==QEvent.Type.KeyRelease and self.holding and not self.blink.isActive() and not e.isAutoRepeat():
            self.holding=False
            self.canvas.update()
            return True
        if t!=QEvent.Type.KeyPress:return False
        project_key=(e.modifiers()&Qt.KeyboardModifier.ControlModifier and k in (K.Key_S,K.Key_N,K.Key_O))
        if isinstance(obj,(QLineEdit,QAbstractSpinBox,QComboBox)) and not project_key:return False
        if k==K.Key_Escape:self.escape();return True
        ctrl=e.modifiers()&Qt.KeyboardModifier.ControlModifier
        shift=e.modifiers()&Qt.KeyboardModifier.ShiftModifier
        if e.modifiers()&Qt.KeyboardModifier.AltModifier:return False
        if isinstance(obj,(Grip,QAbstractSlider)) and not ctrl and k in (K.Key_Left,K.Key_Right,K.Key_Home,K.Key_End,K.Key_Return,K.Key_Enter):return False
        if e.isAutoRepeat() and k not in (K.Key_Left,K.Key_Right):return False
        if ctrl:
            if k==K.Key_N:return self.new_processing() or True
            if k==K.Key_O:return self.open_slot() or True
            if self.canvas.file_path:
                if k==K.Key_I:self.browse();return True
                return False
            keys={K.Key_S:self.save_as if shift else self.save_project,K.Key_I:self.import_menu,
                  K.Key_Z:partial(self.undo,bool(shift)),K.Key_Y:partial(self.undo,True)}
        else:
            keys={K.Key_Left:partial(self.advance,-1),K.Key_Right:partial(self.advance,1),
                  K.Key_0:partial(self.set_zoom,0),K.Key_1:partial(self.set_zoom,100),K.Key_Question:self.help}
            keys[K.Key_G]=partial(self.toggle,'gridLines')
            keys[K.Key_F]=partial(self.toggle,'focused')
            if not self.canvas.file_path:
                if self.page>=2:keys[K.Key_B]=self.toggle_blink
                if shift and self.page in (2,3) and k==K.Key_B:
                    from native_review import blink
                    blink(self)
                    return True
                if self.page and k==K.Key_Space and not self.blink.isActive():
                    self.holding=True
                    self.canvas.compare_image(self.doc['base'] and self.doc['base']['path'],None)
                    self.canvas.update()
                    return True
                if self.page==3:
                    keys.update({K.Key_A:partial(self.vote,1),K.Key_X:partial(self.vote,2),K.Key_U:partial(self.vote,0),
                        K.Key_N:self.next_pending})
                    if self.tool=='manual':keys[K.Key_Return]=keys[K.Key_Enter]=self.canvas.finish_poly
        if k not in keys:return False
        keys[k]()
        return True

    def closeEvent(self,e):
        if not self.confirm_leave():e.ignore();return
        import preferences
        preferences.remember_page(self)
        if getattr(self,"remember_window",False):
            preferences.window_settings().setValue("mainWindow/geometry",self.saveGeometry())
        self.closing=True
        if hasattr(self,'sky_worker'):self.sky_worker.cancel(quiet=True)
        if hasattr(self,'classifier'):self.classifier.cancel(closing=True)
        if hasattr(self,'recovery_timer'):
            self.recovery_timer.stop()
        self.release_arrows()
        QApplication.instance().removeEventFilter(self)
        for t in [self.dismiss,self.job_timer,self.rebuild,self.blink]:t.stop()
        self.canvas.shutdown()
        if hasattr(self,'release_project'):self.release_project()
        e.accept()


if __name__=='__main__':
    app=None
    def report(kind,value,tb):
        try:
            CACHE.mkdir(exist_ok=True,parents=True)
            with (CACHE/'desktop.log').open('a',encoding='utf8') as output:
                traceback.print_exception(kind,value,tb,file=output)
        except OSError:pass
        if sys.stderr:traceback.print_exception(kind,value,tb)
        if app and not app.property('errorShown'):
            app.setProperty('errorShown',True)
            QTimer.singleShot(0,lambda:QMessageBox.warning(None,'MeteorCraft','界面异常，详情见 '+str(CACHE/'desktop.log')))
    sys.excepthook=report
    app=application()
    window=Window('--warp' in sys.argv)
    # Release child processes and Python-backed icon engines while Qt is still alive.
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    import preferences
    from PyQt6.QtCore import QByteArray
    window.remember_window=True
    geometry=preferences.window_settings().value("mainWindow/geometry")
    if isinstance(geometry,QByteArray) and window.restoreGeometry(geometry):window.show()
    else:window.showMaximized()
    if '--project' in sys.argv:
        args=sys.argv[sys.argv.index('--project')+1:]
        if args:QTimer.singleShot(0,lambda:window.open_slot(args[0]))
    code=app.exec()
    from processing import drain
    drain()
    from theme import themed_icon
    from art import _render_icon
    themed_icon.cache_clear()
    _render_icon.cache_clear()
    sys.exit(code)

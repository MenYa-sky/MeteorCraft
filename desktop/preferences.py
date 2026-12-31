"""User preferences. Workers receive an immutable, job-specific 1.3.1 configuration."""
import json
from PyQt6.QtWidgets import (QDialog,QFormLayout,QSpinBox,QLabel,QDialogButtonBox,
                             QPushButton,QMessageBox,QTabWidget,QWidget,QVBoxLayout)
from processing import STORE,ROOT,write_json
from controls import ComboBox,CheckBox

from app_runtime import SETTINGS
FILE=SETTINGS/'preferences.json'
DEFAULT=dict(performance_mode='auto',max_workers=4,gpu_sky=True,wheel_detail=True,press_loupe=True,
             cache_mb=1024,logs_mb=200,auto_sky=True,recovery=True,
             show_names=True,guides=False,luminance=False,theme='dark',language='zh')
MODES={'auto':'自动','eco':'省资源','custom':'自定义'}
LIMITS={'max_workers':(1,32),'cache_mb':(10,4768),'logs_mb':(10,4768)}
BACKEND=('performance_mode','max_workers','gpu_sky','wheel_detail','press_loupe','cache_mb','logs_mb')


def window_settings():
    from PyQt6.QtCore import QSettings
    return QSettings(str(SETTINGS/"window.ini"), QSettings.Format.IniFormat)


def page_key(path):
    from hashlib import sha256
    return "pages/"+sha256(str(path.resolve()).casefold().encode()).hexdigest()


def remember_page(h):
    if getattr(h,"last_save",None) and not h.canvas.file_path:
        window_settings().setValue(page_key(h.last_save),h.page)


def read():
    result=DEFAULT.copy()
    try:
        record=json.loads(FILE.read_bytes())
        for key,value in record.items():
            if key not in result or type(value)!=type(result[key]):continue
            if key in LIMITS and not LIMITS[key][0]<=value<=LIMITS[key][1]:continue
            if key=='performance_mode' and value not in MODES:continue
            if key=='theme' and value not in ('dark','light'):continue
            if key=='language' and value not in ('zh','en'):continue
            result[key]=value
    except (ValueError,OSError,AttributeError):pass
    return result


def worker_limit(prefs):
    # Same CPU reserve and 512 MiB default job estimate as 1.3.1 performance.workers.
    import os,ctypes
    mode=prefs['performance_mode']
    if mode=='eco':return 1
    cpu=os.cpu_count() or 2
    requested=prefs['max_workers'] if mode=='custom' else min(8,cpu//2)
    memory=(ctypes.c_ulonglong*8)()
    memory[0]=ctypes.sizeof(memory)
    if os.name!='nt' or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):return 1
    free=memory[2]
    return max(1,min(cpu-1,requested,(free-max(2<<30,free//4))//(512<<20)))


def configure(job,prefs):
    folder=job/'config'
    folder.mkdir()
    write_json(folder/'storage.json',{key:prefs[key] for key in BACKEND})
    return str(folder)


def diagnostics(host):
    import platform,sys,shutil
    from PyQt6.QtCore import QT_VERSION_STR,PYQT_VERSION_STR
    from processing import BASELINE
    from resources import FILES,checked
    from uuid import uuid4
    report=dict(version='1.4.0',engine=BASELINE,python=sys.version.split()[0],qt=QT_VERSION_STR,
                pyqt=PYQT_VERSION_STR,system=platform.platform(),warp=host.warp,
                free_bytes=shutil.disk_usage(STORE).free,preferences=host.preferences,resources={})
    for name in FILES:
        try:checked(name)
        except (ValueError,OSError):report['resources'][name]=False
        else:report['resources'][name]=True
    path=STORE/'diagnostics'/(uuid4().hex+'.json')
    path.parent.mkdir(exist_ok=True,parents=True)
    write_json(path,report)
    return path


def show(host):
    from diagnostics_ui import add_tools
    from theme import apply_theme
    from localization import set_language
    from PyQt6.QtWidgets import QApplication
    dlg=QDialog(host)
    dlg.setWindowTitle('工作区设置')
    outer=QVBoxLayout(dlg)
    outer.setContentsMargins(16,12,16,14)
    outer.setSpacing(12)
    tabs=QTabWidget()
    tabs.setStyleSheet('QTabWidget::pane{border:1px solid #141517}'
                       'QTabBar::tab{background:#252628;padding:9px 14px;color:#bfc1c4;border-bottom:2px solid #141517}'
                       'QTabBar::tab:selected{color:white;border-bottom-color:#ff604e}')
    outer.addWidget(tabs)
    def section(title):
        page=QWidget()
        tabs.addTab(page,title)
        layout=QFormLayout(page)
        layout.setContentsMargins(16,16,16,16)
        layout.setSpacing(10)
        return layout
    form=section('工作区')
    fields={}
    for key,title,value in [('show_names','在缩略图下显示文件名',not host.hide_names),
                            ('guides','显示三分构图参考线',host.gridLines),
                            ('luminance','直方图仅显示亮度',not host.scope.rgb)]:
        field=fields[key]=CheckBox(title)
        field.setChecked(value)
        form.addRow(field)
    workspace=form
    form=section('处理与性能')
    mode=ComboBox()
    mode.addItems(MODES.values())
    mode.setCurrentIndex(list(MODES).index(host.preferences['performance_mode']))
    form.addRow('处理模式',mode)
    for key,name in [('max_workers','最大并发数'),('cache_mb','算法缓存上限 · MiB'),('logs_mb','算法日志上限 · MiB')]:
        field=fields[key]=QSpinBox()
        field.setRange(*LIMITS[key])
        field.setValue(host.preferences[key])
        form.addRow(name,field)
    workers=fields['max_workers']
    custom=workers.value()
    def update_workers(i):
        nonlocal custom
        if workers.isEnabled():custom=workers.value()
        workers.setEnabled(i==2)
        workers.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows if i==2 else QSpinBox.ButtonSymbols.NoButtons)
        workers.setValue(custom if i==2 else worker_limit(dict(performance_mode=list(MODES)[i])))
    mode.currentIndexChanged.connect(update_workers)
    update_workers(mode.currentIndex())
    for key,name in [('gpu_sky','天空分割使用 DirectML，设备不可用时使用 CPU'),
                     ('auto_sky','采用底图后在后台生成缺失的天空遮罩'),
                     ('wheel_detail','滚轮放大时加载高清原片'),('press_loupe','长按使用高清圆镜'),
                     ('recovery','自动保存本机恢复副本')]:
        field=fields[key]=CheckBox(name)
        field.setChecked(host.preferences[key])
        (workspace if key in ('wheel_detail','press_loupe','recovery') else form).addRow(field)
    form.addRow(QLabel('项目总缓存上限 5 GB  ·  处理设置从下一项任务生效'))
    form=section('外观与语言')
    theme=ComboBox()
    theme.addItems(['深色','浅色'])
    theme.setCurrentIndex(int(host.preferences['theme']=='light'))
    language=ComboBox()
    language.addItems(['简体中文','English'])
    language.setCurrentIndex(int(host.preferences['language']=='en'))
    form.addRow('主题',theme)
    form.addRow('语言 / Language',language)
    form=section('诊断与存储')
    usage=add_tools(host,dlg,form)
    tabs.currentChanged.connect(lambda i:usage() if i==3 else None)
    def report():
        try:path=diagnostics(host)
        except OSError as exc:QMessageBox.warning(dlg,'诊断失败',str(exc))
        else:QMessageBox.information(dlg,'本机诊断',str(path))
    generate=QPushButton('保存本机诊断信息…')
    generate.clicked.connect(report)
    form.addRow(generate)
    buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText('应用')
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
    reset=buttons.addButton('重置工作区',QDialogButtonBox.ButtonRole.ResetRole)
    def reset_layout():
        dlg.reject()
        host.reset_layout()
    reset.clicked.connect(reset_layout)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    outer.addWidget(buttons)
    dlg.resize(556,414)
    if dlg.exec():
        values={k:f.value() if k in LIMITS else f.isChecked() for k,f in fields.items()}
        values['performance_mode']=list(MODES)[mode.currentIndex()]
        if mode.currentIndex()!=2:values['max_workers']=custom
        values['theme']=('dark','light')[theme.currentIndex()]
        values['language']=('zh','en')[language.currentIndex()]
        try:
            FILE.parent.mkdir(exist_ok=True,parents=True)
            write_json(FILE,values)
        except OSError as exc:QMessageBox.warning(host,'偏好设置',str(exc));return
        host.preferences=values
        set_language(values['language'])
        from localization import tr
        host.scope.setToolTip(tr('单击切换 RGB 与亮度直方图 · 当前图像采样'))
        from chrome import Grip
        for grip in host.findChildren(Grip):
            grip.setToolTip(tr('拖动或左右方向键调宽 · 双击或 Home 复位'))
        apply_theme(QApplication.instance(),values['theme'])
        host.hide_names=not values['show_names']
        host.gridLines=values['guides']
        host.scope.rgb=not values['luminance']
        host.scope.update()
        host.refresh()
        host.notice('偏好设置已保存')

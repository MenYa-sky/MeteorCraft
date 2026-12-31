"""Non-activating desktop checks. All mouse/key input is delivered to Qt objects."""
from time import perf_counter
start=perf_counter()
import os
import sys
from pathlib import Path
import argparse
import json

ap=argparse.ArgumentParser()
ap.add_argument('--native',action='store_true')
ap.add_argument('--layout',action='store_true')
ap.add_argument('--interaction',action='store_true')
ap.add_argument('--capture',nargs=5,type=Path,metavar='PROJECT',help='One real Lab JSON for each of the five workspaces')
ap.add_argument('--photos',type=Path)
ap.add_argument('--scale',type=float,default=1)
args=ap.parse_args()
os.environ['QT_QPA_PLATFORM']='windows' if args.native else 'offscreen'
os.environ['QT_SCALE_FACTOR']=str(args.scale)

from main import application,Window,CACHE,Qt,K
from PyQt6.QtCore import QEvent,QPoint,QPointF
from PyQt6.QtGui import QMouseEvent,QWheelEvent,QImage,QColorSpace
from PyQt6.QtWidgets import QAbstractButton,QComboBox,QFrame,QScrollArea
from PyQt6.QtTest import QTest
from processing import fresh,stamp
import task_center,project_session
out=CACHE.parent/'stage82'/'desktop'
task_center.RECORDS=out/'tasks'
project_session.HOME=out/'recovery'
import preferences
preferences.STORE=out/'settings'
from tiles import plan,rgba16,TiffSource
from device import Device
import numpy as np
import tifffile

app=application()
def report_exception(kind,value,tb):
    import traceback
    traceback.print_exception(kind,value,tb,file=sys.stdout)
    os._exit(2)
sys.excepthook=report_exception
w=Window()
w.preferences.update(auto_sky=False,recovery=False)
c=w.canvas
w.confirm_leave=lambda:True
if args.native:
    w.setWindowFlag(Qt.WindowType.Tool)
    w.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
    w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    w.move(-18000,-18000)
w.resize(1920,1080)
w.show()
out.mkdir(parents=True,exist_ok=True)
metrics={}


def wait(condition,timeout=6):
    end=perf_counter()+timeout
    while not condition():
        if perf_counter()>end:raise AssertionError((w.page,w.view,w.toast,c.last_error))
        QTest.qWait(2)


def flush():
    wait(lambda:not w.rebuild.isActive())
    for _ in range(3):app.processEvents()
    QTest.qWait(8)
    assert not c.last_error,c.last_error


def key(code,widget=None,ctrl=False):
    QTest.keyClick(widget or c,code,Qt.KeyboardModifier.ControlModifier if ctrl else Qt.KeyboardModifier.NoModifier)
    flush()


def click(name,parent):
    b=parent.findChild(QAbstractButton,name)
    assert b and b.isEnabled(),name
    b.click()
    flush()


def mouse(widget,kind,x,y):
    pos=QPointF(x,y)
    b=Qt.MouseButton.LeftButton
    empty=Qt.MouseButton.NoButton
    app.sendEvent(widget,QMouseEvent(kind,pos,widget.mapToGlobal(pos),
        empty if kind==QEvent.Type.MouseMove else b,empty if kind==QEvent.Type.MouseButtonRelease else b,Qt.KeyboardModifier.NoModifier))


def drag(widget,a,b):
    mouse(widget,QEvent.Type.MouseButtonPress,*a)
    mouse(widget,QEvent.Type.MouseMove,*b)
    mouse(widget,QEvent.Type.MouseButtonRelease,*b)
    flush()


def wheel(x,y,delta):
    pos=QPointF(x,y)
    app.sendEvent(c,QWheelEvent(pos,c.mapToGlobal(pos),QPoint(),QPoint(0,delta),
        Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.ScrollUpdate,False))


def stats(values):
    return [round(float(v),2) for v in np.percentile(values,[50,95,100])]


def window_controls():
    assert w.windowFlags() & Qt.WindowType.FramelessWindowHint
    assert w.frameGeometry().size()==w.geometry().size()
    assert w.caption.geometry().right()==w.width()-1
    assert w.actions.geometry().right()<w.caption.x()
    assert w.menus.geometry().right()<w.actions.x()
    assert w.top.isVisible() and w.caption.isVisible()
    for i,name in enumerate(('minimize','maximize','close')):
        control=w.caption.findChild(QAbstractButton,'window_'+name)
        assert control and control.x()==46*i and control.height()==w.top.height()
    if args.native:
        import ctypes
        from ctypes.wintypes import HWND,RECT
        u=ctypes.windll.user32
        hwnd=HWND(int(w.winId()))
        r=RECT()
        assert u.GetWindowRect(hwnd,ctypes.byref(r))
        for x,y,expected in [(r.left+1,r.top+1,13),(r.right-2,r.top+1,14),
                             (r.left+1,r.bottom-2,16),(r.right-2,r.bottom-2,17)]:
            assert u.SendMessageW(hwnd,0x84,0,(x&65535)|(y<<16))==expected


def check_dividers(image=None):
    x,y,width,height=c.geometry().getRect()
    bottom=w.player.geometry().bottom()+1
    expected={
        'title':(0,w.top.height()-1,w.width(),1),
        'command':(0,y-2,w.width(),2),
        'player':(x,y+height,width,1),
    }
    if w.left.isVisible():expected['left']=(x-2,y,2,bottom-y)
    if w.right.isVisible():expected['right']=(x+width,y,2,bottom-y)
    if w.tray.isVisible():expected['tray']=(0,bottom,w.width(),2)
    if w.nav.isVisible():expected['nav']=(0,w.nav.y(),w.width(),2)
    if w.page==3 and w.view[3]==1 and not c.file_path:
        expected['dual']=(x+width//2,y+height+1,2,w.player.height()-1)
    assert {k for k,v in w.dividers.items() if v.isVisible()}==set(expected)
    for name,rect in expected.items():
        line=w.dividers[name]
        assert line.geometry().getRect()==rect and line.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        if image is None:continue
        a,b,l,t=rect
        color={'title':'#0d0e10','nav':'#0e0f11'}.get(name,'#101113')
        for j in range(b,b+t):
            for i in range(a,a+l):
                if name=='right' and w.grip.isVisible() and w.grip.geometry().contains(i,j):continue
                assert image.pixelColor(i,j).name()==color,(name,i,j,image.pixelColor(i,j).name())
    if image is not None and w.scope.isVisible():
        for j in range(w.scope.y(),w.scope.y()+2):
            assert image.pixelColor(12,j).name()=='#101113'


def layouts():
    records={}
    for width,height,ref in [(2560,1305,(304,82,1894,939)),(1920,1080,(304,82,1254,731)),
                             (1536,864,(270,77,932,542)),(1366,768,(240,69,829,467)),(1280,720,(225,66,763,438))]:
        w.resize(width,height)
        flush()
        boxes=[]
        for i in range(5):
            click(f'workspace{i}',w.pages)
            window_controls()
            assert w.page==i and w.grip.isVisible()==(i==2)
            boxes.append(c.geometry().getRect())
            check_dividers()
            assert w.scope.height()=={2560:274,1920:260,1536:196,1366:154,1280:120}[width]
            assert w.scope.isVisible()
            if i==2:
                assert w.grip.width()==12
                seams=w.tray.findChildren(QFrame,'haDivider')
                assert len(seams)==3
                for seam,fraction in zip(seams,(.20,.58,.82)):
                    assert abs(seam.mapTo(w,QPoint()).x()+2-width*fraction)<=1
                    assert seam.width()==2 and seam.height()==w.tray.height()-2
            assert not w.segments.isHidden()
            assert w.pages.children()[1].x()==0
            if args.native:
                import ctypes
                from ctypes.wintypes import HWND,RECT
                r=RECT()
                assert ctypes.windll.user32.GetClientRect(HWND(int(c.winId())),ctypes.byref(r))
                assert c.gpu.dims==(r.right,r.bottom),(c.gpu.dims,r.right,r.bottom)
            else:assert c.gpu.dims==tuple(int(t*c.devicePixelRatioF()+.5) for t in (c.width(),c.height()))
            if width in (2560,1366) and not args.native:
                assert w.grab().save(str(out/f'empty-{width}-{args.scale}-{i}.jpg'),'JPG',94)
            if i==2:
                original=w.right.width()
                key(K.Key_Left,w.grip)
                assert c.width()==boxes[-1][2]-10
                w.resize_nodes(640)
                flush()
                check_dividers()
                assert w.right.width()>original
                w.toggle_metadata()
                flush()
                assert c.geometry().getRect()==boxes[0] and not w.grip.isVisible()
                w.toggle_metadata()
                flush()
                assert c.width()<boxes[0][2]
                key(K.Key_Home,w.grip)
                assert c.geometry().getRect()==boxes[0]
        assert len(set(boxes))==1,boxes
        assert max(abs(a-b) for a,b in zip(boxes[0],ref))<=1,boxes
        records[str(width)]=boxes[0]
    metrics['layout']=records
    w.go(3)
    flush()
    for flag in ('show_tray','show_left','show_right','focused'):
        for _ in range(2):
            w.toggle(flag)
            flush()
            check_dividers()
    metrics['dividers']='ok'


def capture(projects):
    from real_alpha import _RealGraph
    assert not args.native and w.devicePixelRatioF()==1
    folder=out/'real-v21'
    folder.mkdir(exist_ok=True)
    w.resize(2560,1305)
    records=[]
    handle=int(w.winId())
    def buttons():
        return [b.text() or b.toolTip() for b in w.findChildren(QAbstractButton) if b.isVisible()]
    for i,path in enumerate(projects):
        w.load_copy(path)
        w.go(i)
        flush()
        wait(lambda:all(not c.loaders[k].loading for k in c.keys()),30)
        QTest.qWait(350)
        assert all(c.loaders[k].source and not c.loaders[k].problem for k in c.keys())
        assert int(w.winId())==handle and not c.last_error
        if i!=2 and not w.task and hasattr(w,'indicator'):
            assert not w.indicator.isVisible(),"前一工程配准卡片残留"
        rect=c.geometry().getRect()
        assert rect==(304,82,1894,939)
        shot=w.grab()
        image=shot.toImage()
        check_dividers(image)
        if i==3:assert shot.copy(174,967,1260,176).save(str(folder/'seams-qt.png'))
        assert shot.save(str(folder/f'page-{i}.jpg'),'JPG',95)
        row=dict(page=i,rect=rect,dpr=w.devicePixelRatioF(),buttons=buttons())
        if i==0:
            assert [b for b in row['buttons'] if '导入' in b]==['导入素材']
            assert row['buttons'].count('添加素材')==1  # V2.1 素材箱的 + 快捷入口
        if i in (1,3,4):
            for y in (118,119):
                length=sum(image.pixelColor(x,y).name()=='#ff604e' for x in range(2200,2560))
                assert length==(86 if i==3 else 130),(i,y,length)
        if i in (1,4):
            for combo in w.right.findChildren(QComboBox):
                if combo.isVisible():
                    assert combo.width()==244 and combo.height()==28
        if i==1:
            from source import _PanoPreview
            assert w.left.findChild(_PanoPreview).height()==160
        if i==2:
            for x in (510,511,1483,1484,2097,2098):
                assert all(image.pixelColor(x,y).name()=='#101113' for y in range(1062,1239))
            graph=w.right.findChild(_RealGraph)
            if w.rows:
                assert graph.host.activeNode=='0'
                mode=w.view[2]
                graph.nodes['0'].click()
                flush()
                assert w.view[2]==mode
                graph=w.right.findChild(_RealGraph)
            scroll=w.right.findChild(QScrollArea,'haNodeScroll')
            assert scroll.verticalScrollBar().isVisible()==(graph.minimumHeight()>scroll.height())
            before=graph.nodes['0'].width()
            w.resize_nodes(640)
            flush()
            assert graph.nodes['0'].width()>before and c.width()<rect[2]
        w.toggle_metadata()
        flush()
        assert c.geometry().getRect()==rect
        row['meta']=buttons()
        assert not any('导入' in b.text() for b in w.right.findChildren(QAbstractButton) if b.isVisible())
        records.append(row)
    (folder/'buttons.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),'utf8')
    metrics['captured']=len(records)


def interaction():
    from unittest.mock import patch
    from PyQt6.QtWidgets import QFileDialog,QMessageBox
    project=out/'projects'
    assert w.doc==fresh() and w.page==0
    hwnd=int(w.winId())
    def single():
        assert int(w.winId())==hwnd and [v for v in app.topLevelWidgets() if v.isVisible()]==[w]
    with patch('processing.PROJECTS',project):
        w.edit(w.doc,'bits',8,'export')
        key(K.Key_S,ctrl=True)
        wait(lambda:not w.saving,30)
        saved=w.last_save
        assert saved.is_file() and w.doc==w.saved_doc
        key(K.Key_N,ctrl=True)
        assert w.doc==fresh() and not w.undo_stack and w.last_save is None
        single()
        with patch.object(QFileDialog,'getOpenFileName',return_value=(str(saved),'')):
            key(K.Key_O,ctrl=True)
        assert w.doc['bits']==8 and w.last_save==saved
        single()
        with patch.object(QFileDialog,'getOpenFileName',return_value=('','')):
            key(K.Key_O,ctrl=True)
        assert w.last_save==saved
        before=w.doc
        w.confirm_leave=lambda:False
        key(K.Key_N,ctrl=True)
        assert w.doc is before
        w.confirm_leave=lambda:True
        with patch.object(QFileDialog,'getOpenFileName',return_value=(str(project/'missing.json'),'')),patch.object(QMessageBox,'warning'):
            key(K.Key_O,ctrl=True)
        assert w.doc is before
        key(K.Key_N,ctrl=True)
    for i in range(5):
        click(f'workspace{i}',w.pages)
        assert w.page==i
        single()
        if i==0:
            w.mode(1)
            flush()
            assert w.grid and w.grid.isVisible()
            key(K.Key_Escape)
            assert w.grid is None
        w.toggle_metadata()
        flush()
        assert not any('导入' in b.text() for b in w.right.findChildren(QAbstractButton) if b.isVisible())
        w.toggle_metadata()
        flush()
        key(K.Key_F)
        assert w.focused
        key(K.Key_Escape)
        assert not w.focused and w.page==i
    w.new_processing()
    flush()
    metrics['single_window']=True


def native():
    assert c.native and c.gpu.hwnd and not c.gpu.warp
    # Two real TIFF decodes. No embedded project data or dependency on user files.
    d=fresh()
    for i,role in enumerate(('base','meteor')):
        path=out/f'dual-{i}.tif'
        tifffile.imwrite(path,np.full((512,768,3),18000+12000*i,np.uint16),photometric='rgb')
        item=dict(path=str(path),stamp=stamp(path),role=role,id=str(i),enabled=True,
                  width=768,height=512,bits=16,channels=3,orientation=1,icc='',thumb='',
                  candidates=[],feather=12,expansion=0,separation=50)
        d['photos'].append(item)
        if not i:d['base']=dict(item,origin='external')
    w.doc=d
    w.go(3)
    flush()
    wait(lambda:all(t.source and not t.loading for t in c.loaders.values()))
    flush()
    gpu=c.gpu
    uploads=gpu.uploads
    saved=c.geometry_for('result')
    x,y=c.width()*.25,c.height()*.5
    wheel(x,y,120)
    flush()
    assert c.geometry_for('result')==saved
    previous=c.geometry_for('file')
    drag(c,(x,y),(x+40,y+20))
    assert c.geometry_for('file')!=previous and c.geometry_for('result')==saved
    assert gpu.uploads==uploads
    c.timings.clear()
    for i in range(100):
        count=gpu.frames
        wheel((1 if i%2 else 3)*x,y,120 if i%4<2 else -120)
        wait(lambda:gpu.frames>count)
    assert len(c.timings)==100 and gpu.uploads==uploads
    metrics['dual_wheel_ms']=stats(c.timings)
    expected=gpu.read()
    for software in (True,False):
        w.recover(software)
        flush()
        assert gpu.warp==software and gpu.resident and gpu.handle
    assert gpu.resets>=3 and expected.size()==gpu.read().size() and not c.recovered_error
    original=gpu.present
    def fail_once(overlay):
        gpu.present=original
        raise OSError('simulated device loss')
    gpu.present=fail_once
    c.update()
    flush()
    assert gpu.warp and c.recovered_error=='simulated device loss'
    w.recover()
    flush()
    assert not gpu.warp
    metrics['resets']=gpu.resets
    metrics['resident_MiB']=round(gpu.resident/2**20,2)
    w.new_processing()
    flush()


def precision():
    profile=QColorSpace(QColorSpace.NamedColorSpace.SRgbLinear)
    adobe=QColorSpace(QColorSpace.NamedColorSpace.AdobeRgb)
    srgb=QColorSpace(QColorSpace.NamedColorSpace.SRgb)
    swatch=np.array([[[40000,34000,20000]]],dtype=np.uint16)
    # A midtone has different linear coordinates in Adobe RGB and sRGB.
    def converted(space):
        image=rgba16(swatch,QColorSpace.fromIccProfile(space.iccProfile()))
        return np.frombuffer(image.constBits().asstring(8),np.uint16)[:3]/65535.
    encoded=swatch[0,0]/65535.
    adobe_ref=np.array([[1.3983,-.3983,0],[0,1,0],[0,-.0429,1.0429]])@(encoded**(563/256))
    assert np.max(abs(converted(adobe)-adobe_ref))<.002
    assert np.max(abs(converted(srgb)-((encoded+.055)/1.055)**2.4))<.002
    metrics['icc_reference']='sRGB and Adobe RGB'
    ramp=np.linspace(0,65535,4096,dtype=np.uint16)[None,:].repeat(8,axis=0)
    pix=rgba16(ramp,profile)
    # Reuse a temporary array of the same size before the first GPU upload.
    scratch=np.full((8,4096,4),1234,dtype=np.uint16)
    np.testing.assert_array_equal(np.frombuffer(pix.constBits().asstring(scratch.nbytes),
                                               np.uint16).reshape(scratch.shape)[...,0],ramp)
    gpu=Device(0,budget=1024*1024)
    ink=QImage(4096,8,QImage.Format.Format_ARGB32_Premultiplied)
    ink.fill(0)
    for i in range(10):
        gpu.begin(4096,8)
        gpu.layer(i,pix,(0,0,4096,8),(0,0,4096,8),mip=False)
        gpu.present(ink)
        assert gpu.resident<=gpu.budget
    assert len(gpu.textures)==4 and 0 not in gpu.textures
    line=gpu.read(True)[2,:,0].astype(float)
    unique=len(np.unique(line))
    error=float(np.max(abs(line-ramp[0]/65535.)))
    assert unique>=3000 and error<.0005 and np.min(np.diff(line))>=0,(unique,error)
    metrics['fp16']=[unique,round(error,7)]
    gpu.close()
    path=out/'panorama.tif'
    # 20,480 pixels exceed the single-texture limit, with seams at known values.
    wide=np.broadcast_to(np.arange(20480,dtype=np.uint16)*3,(512,20480))
    tifffile.imwrite(path,wide,metadata=None,iccprofile=bytes(profile.iccProfile()))
    w.inspect_files([path])
    flush()
    wait(lambda:c.loader.source is not None)
    w.set_zoom(100)
    settled()
    check=c.gpu.read(True).astype('f')
    p=check[check.shape[0]//2,:,0]
    left=(20480-len(p))/2
    expected=(np.arange(len(p))+left)*3/65535
    assert np.max(abs(expected-p))<.0006,np.max(abs(expected-p))
    metrics['wide_tiles']=len(c.loader.memory)
    assert metrics['wide_tiles']>=2
    w.return_to_project()
    flush()
    bad=out/'incomplete.tif'
    bad.write_bytes(b'II*\x00')
    w.inspect_files([bad])
    wait(lambda:bool(c.loader.problem))
    flush()
    assert c.file_path==bad and not c.loader.source and w.inspection and not w.focused
    key(K.Key_Escape)
    assert c.file_path==bad
    click('returnProject',w.actions)
    switching(bad)


def switching(bad):
    """Hold two decodes in flight and compare the actual GPU image between requests."""
    from threading import Event
    from unittest.mock import patch
    paths=[out/('switch-'+str(i)+'.tif') for i in range(3)]
    for p,value in zip(paths,[45000,22000,10000]):
        tifffile.imwrite(p,np.full((400,600),value,np.uint16),metadata=None)
    previous=(w.page,w.indices.copy(),w.view.copy(),w.focused,c.geometry())
    w.inspect_files([paths[0]])
    settled()
    assert not w.focused and w.top.isVisible() and w.nav.isVisible() and w.tray.isVisible()
    assert c.geometry()==previous[-1]
    w.set_zoom(150)
    flush()
    old=c.geometry_for('file')
    def middle():
        frame=c.gpu.read(True)
        y,x=frame.shape[0]//2,frame.shape[1]//2
        return frame[y-20:y+20,x-20:x+20,0]
    stable=middle()
    assert stable.mean()>.25
    entered=[Event(),Event()]
    release=[Event(),Event()]
    def delayed(path,cancelled=None):
        i=paths.index(path)-1
        entered[i].set()
        if not release[i].wait(6):raise TimeoutError('blocked test read')
        if not i:raise ValueError('late failure')
        return TiffSource(path,cancelled)
    try:
        with patch('tiles.TiffSource',delayed):
            w.inspect_files(paths[1:])
            wait(entered[0].is_set)
            flush()
            assert np.array_equal(stable,middle())
            w.advance(1)
            wait(entered[1].is_set)
            release[0].set()
            key(K.Key_Escape)
            assert c.file_path==paths[2] and c.loader.loading and not c.loader.problem
            assert c.geometry_for('file')==old and np.array_equal(stable,middle())
            assert w.inspection.name.text()==paths[0].name
            release[1].set()
            settled()
            assert middle().mean()<.1 and w.inspection.name.text()==paths[2].name
    finally:
        for event in release:event.set()
    w.inspect_files([bad,paths[0]])
    wait(lambda:bool(c.loader.problem))
    flush()
    assert c.loader.source.path==paths[2] and w.inspection.name.text()==paths[2].name
    key(K.Key_Right)
    settled()
    assert c.loader.source.path==paths[0]
    key(K.Key_F)
    assert w.focused and c.width()==w.width()
    key(K.Key_Escape)
    assert not w.focused and c.file_path==paths[0]
    key(K.Key_Escape)
    assert c.file_path==paths[0]
    click('returnProject',w.actions)
    assert previous==(w.page,w.indices,w.view,w.focused,c.geometry())
    assert not c.loader.neighbours.jobs and not c.loader.neighbours.frames
    metrics['retained_during_decode']=True


def settled():
    def complete():
        src=c.loader.source
        if not src or c.loader.loading or c.loader.problem or src.path!=c.file_path:return False
        if c.displayed_uid!=src.uid or c.frame_timer.isActive() or w.rebuild.isActive():return False
        x,y,s,*_=c.geometry_for('file')
        rect=tuple(v*c.devicePixelRatioF() for v in (x,y,s*src.width,s*src.height))
        return all(k in c.loader.memory for k in plan(src,rect,c.gpu.dims)[:80])
    try:wait(complete,15)
    except AssertionError:
        print('not settled',c.file_path,c.loader.problem,c.loader.loading,
              getattr(c.loader.source,'uid',None),c.displayed_uid,c.geometry_for('file'),
              list(c.loader.memory)[:10],list(c.loader.pending)[:10],flush=True)
        raise
    flush()


def photos(folder):
    paths=sorted([p for p in folder.rglob('*') if p.suffix.lower() in ('.tif','.tiff') and p.is_file()],key=lambda p:p.stat().st_size)
    assert len(paths)>=3
    files=list(dict.fromkeys(paths[round(i*(len(paths)-1)/11)] for i in range(12)))
    before=[(p.stat().st_mtime_ns,p.stat().st_size) for p in files]
    elapsed=[]
    hits=c.loader.prefetch_hits
    sizes=set()
    for i,path in enumerate(files):
        start=perf_counter()
        if not i:w.inspect_files(files)
        else:w.advance(1)
        settled()
        elapsed.append(1000*(perf_counter()-start))
        src=c.loader.source
        assert src.path==path.resolve() and src.bits==16
        sizes.add((src.width,src.height,src.profile_label))
        if i+1<len(files):wait(lambda:files[i+1] in c.loader.neighbours.frames,10)
    metrics['photo_count']=len(files)
    metrics['first_tiff_ms']=round(elapsed[0],2)
    metrics['prefetch_ms']=stats(elapsed[1:])
    metrics['hits']=c.loader.prefetch_hits-hits
    metrics['formats']=sorted(sizes)
    load=perf_counter()
    for _ in range(len(files)-1):w.advance(-1)
    settled()
    assert c.loader.source.path==files[0].resolve()
    metrics['rapid_return_ms']=round(1000*(perf_counter()-load),2)
    w.set_zoom(100)
    settled()
    c.timings.clear()
    half=c.width()/2
    mouse(c,QEvent.Type.MouseButtonPress,half,400)
    for j in range(60):
        count=c.gpu.frames
        mouse(c,QEvent.Type.MouseMove,half-10*j,400+2*j)
        wait(lambda:c.gpu.frames>count)
    mouse(c,QEvent.Type.MouseButtonRelease,half-590,518)
    settled()
    metrics['tile_drag_ms']=stats(c.timings)
    assert c.gpu.resident<=c.gpu.budget and c.loader.memory
    metrics['resident_after_tiff_MiB']=round(c.gpu.resident/2**20,2)
    assert before==[(p.stat().st_mtime_ns,p.stat().st_size) for p in files]
    key(K.Key_Escape)
    assert c.file_path==files[0] and not w.focused
    playback(files)
    click('returnProject',w.actions)
    assert c.file_path is None and not c.loader.pending and not w.focused
    assert before==[(p.stat().st_mtime_ns,p.stat().st_size) for p in files]


def playback(files):
    shown=[]
    emit=c.gpu.present
    def record(ink):
        emit(ink)
        if c.loader.source:
            index=files.index(c.loader.source.path)
            if not shown or shown[-1][0]!=index:shown.append((index,perf_counter()))
    c.gpu.present=record
    try:
        for arrow,target in [(K.Key_Right,len(files)-1),(K.Key_Left,0)]:
            QTest.keyPress(c,arrow)
            wait(lambda:shown and shown[-1][0]==target,20)
            QTest.keyRelease(c,arrow)
            settled()
            assert w.file_index==target and not w.held and not c.loader.playing
        assert [i for i,t in shown]==list(range(1,len(files)))+list(range(len(files)-2,-1,-1)),shown
        metrics['held_forward_reverse_count']=len(shown)
        intervals=np.diff([t for i,t in shown])*1000
        metrics['held_interval_ms']=stats(np.delete(intervals,[0,len(files)-2,len(files)-1]))
        assert sum(frame.cost for frame in c.loader.neighbours.frames.values())<=128<<20
    finally:
        c.gpu.present=emit
        w.release_arrows()


try:
    wait(lambda:c.first is not None)
    metrics.update(first_ms=round(1000*(c.first-start),2),dpr=c.devicePixelRatioF(),qpa=app.platformName())
    assert not c.last_error
    print(metrics,flush=True)
    if args.capture:capture(args.capture)
    elif args.layout:layouts()
    elif args.interaction:interaction()
    elif args.native:
        interaction()
        native()
        precision()
        if args.photos:photos(args.photos)
    else:interaction()
    print(json.dumps(metrics,ensure_ascii=False),flush=True)
    run='layout' if args.layout else 'interaction' if args.interaction or not args.native else 'photos' if args.photos else 'flow'
    if args.capture:run='capture'
    target=f'{run}-{app.platformName()}-{args.scale}.json'
    (out/target).write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf8')
finally:
    # Destroy the window and all Python-backed icon engines while Qt is alive,
    # matching the interactive launcher's teardown order.
    from PyQt6.QtCore import QTimer
    from theme import themed_icon
    from art import _render_icon
    w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    w.destroyed.connect(app.quit)
    QTimer.singleShot(0,w.close)
    app.exec()
    themed_icon.cache_clear()
    _render_icon.cache_clear()

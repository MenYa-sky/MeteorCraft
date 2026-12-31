"""Stage 8.1 regression with local processing documents. Never alter the supplied files."""
import argparse,os,time,json,hashlib,sys
from copy import deepcopy
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('panorama',type=Path)
parser.add_argument('alpha',type=Path)
parser.add_argument('meteor',type=Path)
parser.add_argument('--native',action='store_true')
parser.add_argument('--cases',default='ui,frame,ha,trajectory,sky,resume')
args=parser.parse_args()
os.environ['QT_QPA_PLATFORM']='windows' if args.native else 'offscreen'
from PyQt6.QtTest import QTest
from PyQt6.QtCore import Qt,QPoint,QTimer
from PyQt6.QtWidgets import QComboBox,QSlider,QDialog
from main import application
import processing as proc
import project_session,task_center,real_alpha,meteor_edit
from workbench import ProcessingWindow

folder=proc.ROOT/'.cache/stage82/verification'
folder.mkdir(parents=True,exist_ok=True)
task_center.RECORDS=folder/'tasks'
project_session.HOME=folder/'recovery'
app=application()
h=ProcessingWindow()
h.confirm_leave=lambda:True
h.setWindowFlag(Qt.WindowType.Tool)
h.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
h.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
h.move(-18000,-18000)
h.resize(1920,1080)
h.show()
QTest.qWait(250)
c=h.canvas
metrics={}
tests=args.cases.split(',')


def wait(condition,timeout=55):
    start=time.monotonic()
    while not condition():
        QTest.qWait(35)
        assert time.monotonic()-start<timeout,(h.status,h.toast,c.last_error)
    return round(time.monotonic()-start,3)


def load(source,page):
    h.load_copy(source)
    h.go(page)
    QTest.qWait(220)
    wait(lambda:all(not c.loaders[k].loading for k in c.keys()))
    assert not c.last_error,c.last_error


def ui():
    load(args.panorama,1)
    if not args.native:
        colors=[]
        for box in h.right.findChildren(QComboBox):
            if not box.isVisible():continue
            box.showPopup()
            QTest.qWait(90)
            view=box.view()
            img=view.viewport().grab().toImage()
            assert not img.isNull()
            for i in range(box.count()):
                y=view.visualRect(box.model().index(i,0)).center().y()
                if 0<=y<img.height():
                    pixel=img.pixelColor(img.width()-20,y)
                    colors.append(pixel.name())
                    assert pixel.lightness()<110,pixel.name()
            img.save(str(folder/(box.accessibleName()+'.png')))
            box.hidePopup()
        assert len(colors)>=4
        metrics['popup']=sorted(set(colors))
        for action in (h.jobs,h.preferences_dialog,h.manage_assets):
            QTimer.singleShot(120,lambda:app.activeModalWidget().reject())
            action()
    assert task_center.percent('重投影 3 / 8')==37 and task_center.percent('读取图片') is None
    h.edit(h.doc,'width',511,'pano_width')
    assert not proc.adopted(h.doc)
    project_session.snapshot(h)
    restored=proc.restore(h.recovery_path,recovery=True)
    assert restored==h.doc
    saved=deepcopy(restored)
    h.undo()
    assert proc.adopted(h.doc)
    photo=restored['photos'][0]
    source=Path(photo['path'])
    photo['path']=str(folder/source.name)
    photo['stamp'][0]=photo['path']
    assert project_session.missing(restored)
    project_session.relocate(restored,source.parent,[photo])
    photo=next(row for row in restored['photos'] if row['id']==photo['id'])
    assert proc.verify(photo)==source and not restored['pano'] and not restored['base']
    project_session.remove(saved,[photo['id']])
    assert len(saved['photos'])==len(restored['photos'])-1 and source.is_file()
    metrics['recovery']=True


def maps():
    import numpy as np
    import processing_worker
    from pano_preview import _preview_maps, _preview_pixels
    processing_worker.backend()
    import panorama_source
    from scipy.spatial.transform import Rotation

    rng=np.random.default_rng(131)
    size=(321,173)
    source=(506,340)
    pixels=panorama_source.framing.premultiplied(rng.integers(0,256,(*source[::-1],4),dtype=np.uint8))
    count=0
    for kind in (0,1,2,4,5,6):
        base=dict(kind=kind,center=[252.5,169.5],scale=80.,size=list(source))
        for yaw,pitch,roll,angle in ((0,0,0,0),(3.5,0,0,0),(180,0,0,0),(-180,0,0,0),
                                     (17,12,-4,0),(18,-6,8,22),(0,0,0,90)):
            pose=Rotation.from_euler('YXZ',[yaw,pitch,roll],degrees=True).as_matrix()
            axes=Rotation.from_euler('Z',angle,degrees=True).as_matrix()[:2,:2]
            spec=dict(base=base,target=dict(base,pose=pose.tolist(),axes=axes.tolist()))
            expected=panorama_source.framing.maps(spec,size,(0,0,*size),source,native_canvas=False)
            actual=_preview_maps(spec,size,source)
            for a,b in zip(actual,expected):
                np.testing.assert_allclose(a,b,atol=0.0001,rtol=0)
            wrap=kind in (1,2,5)
            ref=panorama_source.framing.remap(pixels,*expected,np.uint8,wrap=wrap)
            assert np.array_equal(_preview_pixels(pixels,*actual,wrap),ref),(kind,yaw,pitch,roll,angle)
            count+=1
    metrics['projection_cases']=count


def frame():
    load(args.panorama,1)
    x,y,z,_,_,left,width=c.geometry_for('file')
    l,t,r,b=c.loader.source.content
    margins=(x+l*z-left,left+width-x-r*z)
    assert abs(margins[0]-margins[1])<.01 and min(margins)>=min(24,width*.05)-.01,margins
    metrics['margins']=[round(v,2) for v in margins]
    h.fit_image(True)
    assert c.geometry_for('file')[2]>z
    c.reset('file')
    assert c.geometry_for('file')[2]==z
    h.panel=1
    h.refresh()
    QTest.qWait(220)
    control=next(v for v in h.right.findChildren(QSlider) if v.accessibleName()=='水平角')
    pano=c.panorama
    base=h.doc['base']['stamp']
    start=control.value()
    control.setSliderDown(True)
    control.setValue(start+10)
    cold=wait(lambda:pano.rendered_revision==pano.revision)
    assert pano.gpu_frames and not pano.gpu_failed and pano.proxy_image is None
    previous=pano.rendered_revision
    uploads=c.gpu.uploads
    delivered=set()
    for i in range(1,31):
        control.setValue(start+10+i)
        QTest.qWait(38)
        delivered.add(pano.rendered_revision)
    wait(lambda:pano.rendered_revision==pano.revision)
    assert len(delivered)>1 and not h.task and previous!=pano.rendered_revision
    assert c.gpu.uploads==uploads and not pano.gpu_failed
    metrics['gpu']=dict(warp=c.gpu.warp,uploads_during_drag=c.gpu.uploads-uploads)
    control.setSliderDown(False)
    QTest.qWait(650)
    assert not h.task and pano.changing and pano.commit()
    wait(lambda:h.task is not None)
    assert h.indicator.isVisible() and h.indicator.width()>100
    h.indicator.grab().save(str(folder/'progress.png'))
    wait(lambda:not h.task)
    assert not h.last_error,h.last_error
    assert h.doc['pano']['framing']['yaw']==(start+40)/10
    assert not proc.adopted(h.doc) and base==h.doc['base']['stamp']
    assert proc.validate(deepcopy(h.doc))==h.doc
    assert not h.indicator.isVisible()
    metrics['drag']=dict(first_s=cold,frames=len(delivered),angle=h.doc['pano']['framing']['yaw'])
    # A second edit must use the immutable original, not warp the previous preview.
    wait(lambda:pano.prepared==tuple(h.doc['pano']['stamp']) and not c.loader.loading and not pano.origin.loading)
    assert not pano.origin.problem,pano.origin.problem
    assert pano.origin.source and list(pano.origin.source.uid)==h.doc['pano']['frame_origin']['stamp']
    original=pano.draft.copy()
    pano.edit(dict(original,pitch=2.,rotation=13.,left=10.),active=True)
    wait(lambda:pano.rendered_revision==pano.revision)
    assert not pano.gpu_failed and pano.proxy['spec']['values']['pitch']==2.
    from unittest.mock import patch
    with patch.object(c.gpu,'panorama',side_effect=OSError('test unavailable shader')):
        pano.edit(dict(original,pitch=3.),active=True)
        wait(lambda:pano.cpu_frames>0 and pano.rendered_revision==pano.revision)
        assert pano.gpu_failed and not pano.proxy_image.isNull()
    metrics['cpu_fallback']=True
    pano.edit(original,active=False)
    wait(lambda:not pano.changing)
    assert not h.task
    h.undo()
    assert proc.adopted(h.doc)


def ha():
    load(args.alpha,2)
    previous=deepcopy(h.doc['ha'])
    times=[]
    for value in (51,62,73):
        h.edit(h.doc,'strength',value,'ha_draft')
        from ha_live import has_current_result
        times.append(wait(lambda:has_current_result(h)))
        wait(lambda:not c.loader.loading)
        assert real_alpha.preview_data(h) and h.doc['ha']==previous
        assert c.loader.source.width<=1000 and not c.last_error
    h.ha_layer='0'
    h.mode(2)
    QTest.qWait(150)
    wait(lambda:not c.loader.loading)
    assert str(c.loader.source.path)==real_alpha.layer_info(h,h.current)['signal']
    metrics['ha_preview_s']=times


def trajectory():
    load(args.meteor,3)
    h.candidate=next(i for i,v in enumerate(h.current['candidates']) if v['state']==1)
    before=deepcopy(h.doc)
    QTest.keyClick(c,Qt.Key.Key_E)
    QTest.qWait(160)
    edit=meteor_edit.draft(h)
    assert edit and edit.outlines
    x,y,z,*_=c.geometry_for('file')
    a,b=edit.polygon[0]
    pos=QPoint(round(x+z*(a+.5)),round(y+z*(b+.5)))
    assert c.rect().contains(pos),pos
    QTest.mousePress(c,Qt.MouseButton.LeftButton,pos=pos)
    QTest.mouseMove(c,pos+QPoint(5,3))
    QTest.mouseRelease(c,Qt.MouseButton.LeftButton,pos=pos+QPoint(5,3))
    assert edit.polygon!=h.current['candidates'][h.candidate]['polygon']
    QTest.keyClick(c,Qt.Key.Key_Return)
    wait(lambda:not h.task)
    assert not h.last_error and not h.doc['merge'],h.last_error
    assert h.current['candidates'][h.candidate]['state']==1
    h.undo()
    assert h.doc==before
    metrics['edit_undo']=True


def relative():
    assert not args.native,'Only exercise confirmation dialogs in the offscreen test'
    load(args.meteor,3)
    from processing_view import projected
    h.submit('align')
    wait(lambda:not h.task)
    assert not h.last_error,h.status
    current=h.current
    matrix=current['alignment']['matrix']
    base=h.doc['base']
    pts=[[current['width']*i/5,current['height']*j/5] for i in range(1,5) for j in range(1,5)]
    h.mode(4)
    QTest.qWait(160)
    for a,b in zip(pts,projected(pts,matrix)):
        if 0<=b[0]<base['width'] and 0<=b[1]<base['height']:
            h.pair('file',a)
            h.pair('result',b)
    assert len(current['pairs'])>=8
    for approve in (False,True):
        shown=[]
        def answer():
            dialog=app.activeModalWidget()
            if dialog:
                shown.append(dialog.windowTitle())
                dialog.accept() if approve else dialog.reject()
        timer=QTimer(h)
        timer.timeout.connect(answer)
        timer.start(100)
        h.submit('manual_relative',uid=current['id'])
        wait(lambda:not h.task)
        timer.stop()
        assert not h.last_error and shown,h.status
        assert bool(h.current['alignment'].get('manual'))==approve
    assert proc.validate(deepcopy(h.doc))==h.doc
    metrics['manual_replay_p95']=h.current['alignment']['p95']


def sky():
    load(args.panorama,1)
    h.go(3)
    wait(lambda:h.task is not None)
    assert h.task.automatic and h.indicator.isVisible()
    wait(lambda:not h.task)
    assert not h.last_error,h.last_error
    assert h.doc['sky'] and not h.doc['sky']['confirmed'] and h.view[3]==1
    metrics['sky']=h.doc['sky']['coverage']


def resume():
    # Simulate interruption at the UI publish boundary, after encoding a real layer.
    d=proc.restore(args.meteor)
    d['output'].update(scale=0,include=['base'])
    original=proc.Job('export',d)
    original.process.wait(90)
    original.cancel()
    try:original.finish()
    except InterruptedError:pass
    else:raise AssertionError('cancelled job published')
    assert not (proc.STORE/'exports'/original.id).exists()
    continuation=task_center.resumable(dict(id=original.id,kind='export',state='已取消',
                                       destination=str(original.destination)),d)
    assert continuation,original.progress()
    retry=proc.Job('export',d,**continuation)
    retry.process.wait(90)
    record=proc.validate(retry.finish())['export']
    assert '复用并复核' in (retry.folder/'run.log').read_text('utf8')
    item=record['files'][0]
    path=Path(record['directory'])/item['path']
    with path.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==item['sha256']
    metrics['resumed']=item['path']


try:
    for name in tests:
        print('Testing',name,flush=True)
        dict(ui=ui,frame=frame,maps=maps,ha=ha,trajectory=trajectory,sky=sky,resume=resume,relative=relative)[name]()
        assert not c.last_error,c.last_error
        print(metrics,flush=True)
        proc.write_json(folder/('results-'+app.platformName()+'-'+tests[0]+'.json'),metrics)
finally:
    if h.task:
        h.cancel()
        wait(lambda:not h.task)
    h.close()

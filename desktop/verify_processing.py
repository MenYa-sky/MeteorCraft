"""Non-activating processing smoke test, all inputs read-only and exports isolated."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import uuid

options=argparse.ArgumentParser()
options.add_argument('--native',action='store_true')
options.add_argument('--scale',type=float,default=1)
options.add_argument('--photos',type=Path)
options.add_argument('--layers',action='store_true',help='Use the Cygnus and Gemini fixtures under --photos')
options.add_argument('--extended',action='store_true',help='Exercise sky review, spherical layers and project copies with --photos --layers')
args=options.parse_args()
if args.photos:args.photos=args.photos.resolve(strict=True)
if args.extended and not (args.layers and args.photos):options.error('--extended requires --layers and --photos')
os.environ['QT_QPA_PLATFORM']='windows' if args.native else 'offscreen'
os.environ['QT_SCALE_FACTOR']=str(args.scale)
from main import application,CACHE,Qt,K
from workbench import ProcessingWindow
from processing import WORK,STORE,fresh,restore,stamp,verify
from PyQt6.QtTest import QTest
from PyQt6.QtCore import QPoint
import numpy as np
import tifffile
from tiles import rgba16,LINEAR

app=application()
w=ProcessingWindow()
w.preferences['auto_sky']=False
w.confirm_leave=lambda:True
w.setWindowFlag(Qt.WindowType.Tool)
w.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
w.move(-18000,-18000)
w.resize(1920,1080)
w.show()
metrics={'scale':w.devicePixelRatioF(),'platform':app.platformName(),'jobs':[]}
case=WORK/('check-'+uuid.uuid4().hex)
case.mkdir(parents=True)
import task_center,project_session
task_center.RECORDS=case/'tasks'
project_session.HOME=case/'recovery'
w.recovery_path=project_session.HOME/w.recovery_path.name


def wait(condition,seconds=120):
    start=perf_counter()
    while not condition():
        QTest.qWait(15)
        if perf_counter()-start>seconds:raise AssertionError((w.status,w.canvas.last_error))
    QTest.qWait(35)


def run(kind,**kwargs):
    start=perf_counter()
    w.submit(kind,**kwargs)
    assert w.task
    wait(lambda:not w.task)
    assert not w.last_error,w.last_error
    metrics['jobs'].append([kind,round(perf_counter()-start,3)])


def scan(role,*paths):
    run('scan',role=role,paths=list(map(str,paths)))


def inspect_output():
    info=w.doc['export']
    folder=Path(info['directory'])
    assert folder.parent==STORE/'exports'
    assert json.loads((folder/'manifest.json').read_bytes())['files']==info['files']
    for row in info['files']:
        path=folder/row['path']
        with path.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==row['sha256']
        with tifffile.TiffFile(path) as tif:
            page=tif.pages[0]
            assert page.bitspersample==w.doc['bits'] and (page.imagewidth,page.imagelength)==(row['width'],row['height'])
    return folder


def check_roundtrip():
    loaded=restore(w.last_save)
    before=deepcopy(w.doc)
    for left,right in zip(before['photos'],loaded['photos'],strict=True):
        assert left['sha256']==right['sha256']
        if 'thumb' not in left:
            assert 'thumb' not in right
            continue
        assert Path(left['thumb']).read_bytes()==Path(right['thumb']).read_bytes()
        assert Path(left['thumb'])!=Path(right['thumb'])
        left['thumb']=right['thumb']
    if before['base']:
        before['base']['thumb']=loaded['base']['thumb']
    before['export_check']=None
    assert loaded==before,[(k,str(before[k])[-250:],str(loaded[k])[-250:]) for k in before if loaded.get(k)!=before[k]]


def desktop():
    wait(lambda:w.canvas.first is not None)
    for size in [(1366,768),(1920,1080),(2560,1305)]:
        w.resize(*size)
        rectangles=[]
        for page in range(5):
            w.go(page)
            QTest.qWait(60)
            rectangles.append(w.canvas.geometry().getRect())
            assert not w.canvas.last_error
        assert len(set(rectangles))==1,rectangles
        metrics[str(size)]=rectangles[0]
    w.resize(1920,1080)
    w.go(0)
    if not args.native:
        assert w.processing and w.page==0
        before=set(app.topLevelWidgets())
        w.new_processing()
        QTest.qWait(60)
        assert not w.doc['photos'] and not any(v.isVisible() for v in set(app.topLevelWidgets())-before)
    swatch=np.array([[[65535,0,0,0],[65535,0,0,32768],[65535,0,0,65535]]],dtype=np.uint16)
    image=rgba16(swatch,LINEAR)
    assert [image.pixelColor(x,0).red() for x in range(3)]==[0,128,255]
    a,b=case/'A.tif',case/'B.tif'
    for file,value in ((a,2000),(b,5000)):
        tifffile.imwrite(file,np.full((384,512,3),value,dtype=np.uint16),photometric='rgb')
    scan('base',a)
    scan('base',b)
    scan('base',a)
    assert verify(w.doc['base'])==a and sum(p['enabled'] for p in w.rows)==1
    scan('meteor',b)
    # The uniform negative sample requires an explicit role before detection.
    from unittest.mock import patch
    import real_source
    synthetic=w.doc['photos'][-1]
    if real_source._status(synthetic)==1:
        with patch('real_source.choose_item',return_value=('星空',True)):
            real_source.confirm_classification(w,synthetic)
        assert synthetic['content_role']=='sky'
    run('detect')
    assert w.current['candidates']==[]
    run('align')
    assert w.current['problem'] and not w.current.get('alignment')
    w.go(3)
    w.auto_sky_stamp=w.doc['base']['stamp']  # Explicit mask tests below own the job sequence.
    wait(lambda:w.canvas.source_valid() and not w.canvas.loaders['result'].loading)
    w.manual_mode()
    QTest.qWait(70)
    x,y,z,*_=w.canvas.geometry_for('file')
    for i,j in [(105,80),(170,120),(209,100)]:
        QTest.mouseClick(w.canvas,Qt.MouseButton.LeftButton,pos=QPoint(round(x+z*i),round(y+z*j)))
    QTest.keyClick(w.canvas,K.Key_Return)
    QTest.qWait(70)
    assert w.current['candidates'][0]['manual']
    w.vote(2)
    w.undo()
    assert w.current['candidates'][0]['state']==1
    w.undo()
    assert not w.current['candidates']
    w.undo(True)
    w.vote(2)
    w.current['feather']=34
    w.reset_edges()
    assert w.current['feather']==12 and w.current['expansion']==0
    before=deepcopy(w.doc)
    w.submit('export')
    output=STORE/'exports'/w.task.id
    w.cancel()
    wait(lambda:not w.task)
    assert not output.exists() and w.doc==before and w.retry
    w.retry()
    wait(lambda:not w.task)
    assert not w.last_error,w.last_error
    inspect_output()
    # Keep generated test documents out of the user's project picker.
    from unittest.mock import patch
    with patch('processing.PROJECTS',case/'projects'):
        (case/'projects').mkdir(exist_ok=True)
        w.save_project(path=case/'projects'/'roundtrip.mcproj')
        wait(lambda:not w.saving)
        check_roundtrip()
    assert all(stamp(p['path'])==p['stamp'] for p in w.doc['photos'])
    w.go(3)
    QTest.qWait(50)
    uid=w.canvas.loader.source.uid
    tifffile.imwrite(b,np.full((384,512,3),6200,dtype=np.uint16),photometric='rgb')
    assert not w.canvas.source_valid()
    scan('meteor',b)
    w.go(3)
    wait(lambda:w.canvas.source_valid())
    assert w.canvas.loader.source.uid!=uid
    try:
        with patch('processing.PROJECTS',case/'projects'),patch('project_session.QFileDialog.getExistingDirectory',return_value='') as pick:
            try:w.load_copy(w.last_save)
            finally:pick.assert_called_once()
    except ValueError:pass
    else:raise AssertionError('stale input accepted')
    assert w.canvas.source_valid()
    from processing import ROLES
    handle=int(w.winId())
    previous=w.doc
    w.inspect_files([a,b])
    wait(lambda:bool(w.inspection) and not w.canvas.loader.loading)
    with patch('workbench.choose_item',return_value=('',False)):
        w.from_inspection()
    assert w.doc is previous and w.canvas.file_path==a and not w.task
    with patch('workbench.choose_item',return_value=(ROLES['pano'],True)):
        w.from_inspection()
    assert w.task
    w.new_processing()
    assert w.doc is previous
    wait(lambda:not w.task)
    assert not w.last_error and not w.canvas.file_path and not w.undo_stack
    assert w.page==0 and [p['role'] for p in w.doc['photos']]==['pano','pano']
    assert int(w.winId())==handle and [v for v in app.topLevelWidgets() if v.isVisible()]==[w]
    w.advance(1)
    wait(lambda:w.canvas.source_valid() and w.canvas.loader.source.path==b)
    w.advance(-1)
    wait(lambda:w.canvas.source_valid() and w.canvas.loader.source.path==a)
    QTest.keyClick(w.canvas,K.Key_Escape)
    assert w.current['path']==str(a)
    with patch('workbench.QFileDialog.getSaveFileName',return_value=(str(case/'projects'/'换片验收.mcproj'),'')):
        w.save_as()
        wait(lambda:not w.saving)
        assert w.last_save.name=='换片验收.mcproj'
        check_roundtrip()
    previous=w.doc
    w.submit('scan',role='pano',paths=[str(case/'absent.tif')],new_project=True)
    wait(lambda:not w.task)
    assert w.last_error and w.doc is previous and int(w.winId())==handle
    w.new_processing()
    QTest.qWait(90)
    assert not w.doc['photos'] and not w.canvas.loader.source and int(w.winId())==handle
    metrics['from_inspection']='ok'
    metrics['interaction']='ok'


def photographs(folder):
    w.doc=fresh()
    paths=sorted((folder/'星辰山冬季竖直').glob('*.tif'))[:3]
    assert len(paths)==3
    before=list(map(stamp,paths))
    scan('pano',*paths)
    run('stitch')
    w.coverage()
    wait(lambda:w.canvas.loader.source and not w.canvas.loader.loading)
    assert not w.canvas.last_error
    coverage=w.doc['pano']['footprints']
    w.toggle('bearing')
    QTest.qWait(90)
    assert w.bearing and w.doc['pano']['angle_guides'] and not w.canvas.last_error
    w.toggle('bearing')
    metrics['footprints']=[{k:v for k,v in row.items() if k!='outlines'} for row in coverage]
    assert all(row['valid'] and row['p95']<.1 for row in coverage)
    w.doc['width']=1024
    run('render')
    run('export')
    folder=inspect_output()
    pixels=tifffile.imread(folder/'base.tif')
    assert pixels.dtype==np.uint16 and pixels.shape[1]==1024 and np.any(pixels[...,:3]%257)
    assert list(map(stamp,paths))==before
    metrics['render']=list(pixels.shape)
    metrics['export']=folder.name


def layers(folder):
    import cv2
    def proxy(file,width,name,shift=False):
        dest=case/(name+'.tif')
        before=stamp(file)
        with tifffile.TiffFile(file) as tif:
            page=tif.pages[0]
            rgb=cv2.resize(page.asarray(),(width,round(page.imagelength*width/page.imagewidth)),interpolation=cv2.INTER_AREA)
            if shift:rgb=cv2.warpAffine(rgb,np.float32([[1,0,12],[0,1,15]]),(width,len(rgb)))
            tifffile.imwrite(dest,rgb,photometric='rgb',iccprofile=page.tags.valueof(34675))
        assert stamp(file)==before
        return dest
    w.doc=fresh()
    cygnus=folder/'ha'/'Cygnus -Ha -35mm.tif'
    base=proxy(cygnus,2048,'cygnus')
    scan('base',base)
    scan('ha',proxy(cygnus,2048,'first'))
    # A single Hα node used to toggle the inspector scrollbar recursively.
    w.go(2)
    for width,height in ((1536,864),(1366,768),(1920,1080),(1536,864)):
        w.resize(width,height)
        QTest.qWait(80)
        assert not w.canvas.last_error
    w.resize(1920,1080)
    scan('ha',proxy(cygnus,2048,'shifted',True))
    w.doc['photos'][-1]['separation']=65
    run('ha')
    result=w.doc['ha']
    assert len(result['info'])==2
    a,b=tifffile.imread(base),tifffile.imread(verify(result))
    assert np.array_equal(a[...,1:],b[...,1:]) and np.any(a[...,0]!=b[...,0])
    metrics['ha']=[{k:info[k] for k in ('p95','ratio','holdout_stars')} for info in result['info'].values()]
    w.ha_tool('sample')
    wait(lambda:not w.canvas.loader.loading and w.canvas.loader.source.path==base)
    x,y,z,*_=w.canvas.geometry_for('file')
    QTest.mouseClick(w.canvas,Qt.MouseButton.LeftButton,pos=QPoint(round(x+z*800),round(y+z*550)))
    assert len(w.current['samples'])==1 and w.doc['ha']==result and w.doc['ha_draft_dirty']
    w.undo()
    assert w.doc['ha']==result
    w.doc['output'].update(scale=0,preset=3,include=['rgbHa','merge','separateHa'])
    run('export',destination=str(case/'custom'))
    exported=Path(w.doc['export']['directory'])
    assert exported.parent==case/'custom' and w.doc['export']['custom']
    files={v['path'] for v in w.doc['export']['files']}
    assert files=={'ha.tif','ha-aligned-001.tif','ha-aligned-002.tif','ha-merged.tif'}
    for name in files:
        with tifffile.TiffFile(exported/name) as tif:
            assert tif.pages[0].imagewidth==512 and tif.pages[0].bitspersample==16
    metrics['ha_custom']=sorted(files)
    w.go(2)
    QTest.qWait(100)
    w.enable()
    assert w.doc['ha']==result and w.doc['ha_draft_dirty']
    w.skip()
    assert w.doc['ha'] is None
    assert not any(p['enabled'] for p in w.doc['photos'] if p['role']=='ha')
    w.doc=fresh()
    gem=folder/'流星素材'/'双子座'
    scan('base',proxy(gem/'DSC05610.tif',3200,'gem-base'))
    scan('meteor',proxy(gem/'DSC05612.tif',3200,'gem-source'))
    run('classify',ids=[w.doc['photos'][-1]['id']])
    run('detect')
    # With the pinned sky model the foreground proposal is filtered out.
    candidates=w.current['candidates']
    metrics['automatic_candidates']=len(candidates)
    assert candidates and all(c['state']==0 for c in candidates)
    assert any(abs(c['polygon'][0][0]-883)<5 for c in candidates)
    # Exercise multi-candidate review separately, including manual selections.
    w.manual([[1230,1090],[1250,1080],[1300,1130],[1290,1150]])
    w.vote(0)
    assert len(w.current['candidates'])>=2 and w.current['candidates'][-1]['manual']
    run('align')
    metrics['meteor_p95']=w.current['alignment']['p95']
    w.vote(1)
    w.next_pending()
    assert w.candidate==1
    w.vote(2)
    run('sky')
    w.accept_sky()
    run('merge')
    layer=w.doc['merge']
    assert layer['layer']['profile']==w.doc['base']['profile']
    for bits in (8,16):
        w.depth(bits)
        run('export')
        output=inspect_output()
        assert np.array_equal(tifffile.imread(output/'layer.tif')[...,3],tifffile.imread(output/'mask.tif'))
    w.review(*layer['ranges'][0]['id'].split('/'))
    assert w.page==3 and w.candidate==0 and not w.canvas.last_error
    metrics['layers']='ok'
    if args.extended:extended()


def extended():
    run('sky')
    s=w.doc['sky']
    assert 0<s['coverage']<1 and not s['confirmed'] and not w.doc['merge']
    metrics['sky']=s['coverage']
    wait(lambda:all(v.source and not v.loading for v in w.canvas.loaders.values()))
    w.brush(False)
    QTest.qWait(70)
    x,y,z,*_=w.canvas.geometry_for('result')
    QTest.mouseClick(w.canvas,Qt.MouseButton.LeftButton,pos=QPoint(round(x+z*1600),round(y+z*1600)))
    wait(lambda:not w.task)
    assert not w.last_error and w.doc['sky']['source']=='笔刷修订'
    assert tifffile.imread(verify(w.doc['sky']['tiff']))[1600,1600]==0
    assert w.tool=='matte'
    w.detach_sky()
    assert not w.doc['sky']
    w.undo()
    w.undo()
    assert w.doc['sky']==s
    run('sky',path=s['tiff']['path'])
    assert np.array_equal(tifffile.imread(verify(w.doc['sky']['tiff'])),tifffile.imread(verify(s['tiff'])))
    run('sphere')
    a=w.current['alignment']
    metrics['sphere']=[a['holdout_stars'],a['p95']]
    assert a['method']=='sphere' and a['holdout_stars']>=8
    w.submit('merge')
    wait(lambda:not w.task)
    assert '确认' in w.last_error and not w.doc['merge']
    w.mode(3)
    w.accept_sky()
    run('merge')
    run('export')
    folder=inspect_output()
    mask=tifffile.imread(folder/'mask.tif')
    assert mask.any() and not mask[tifffile.imread(folder/'sky.tif')==0].any()
    assert np.array_equal(mask,tifffile.imread(folder/'layer.tif')[...,3])
    metrics['sphere_alpha']=int(np.count_nonzero(mask))
    assert metrics['sphere_alpha']==w.doc['merge']['visible_pixels']==w.doc['export']['visible_pixels']
    w.go(3)
    w.mode(4)
    for pair in a['model']['holdout']:
        w.pair('file',pair['source'])
        w.pair('result',pair['target'])
    run('manual_sphere',uid=w.current['id'])
    assert w.current['alignment']['manual'] and not w.doc['merge']
    metrics['manual_sphere']=w.current['alignment']['p95']
    run('export_copy')
    package=verify(w.doc['package']['output'])
    snapshot=deepcopy(w.doc)
    run('import_copy',path=str(package))
    assert w.doc==snapshot and w.doc['sky'] and w.current
    portable=case/'portable.mcproj'
    import shutil
    shutil.copyfile(package,portable)
    run('import_copy',path=str(portable))
    assert len(w.doc['photos'])==2 and w.doc['base'] and not w.doc['sky'] and not w.doc['detail']
    metrics['extended']='ok'


try:
    desktop()
    if args.photos:photographs(args.photos)
    if args.layers:layers(args.photos)
    path=case/f"processing-{app.platformName()}-{args.scale}.json"
    print(path,flush=True)
    path.write_text(json.dumps(metrics,indent=2),'utf8')
    print({k:v for k,v in metrics.items() if len(str(v))<1500})
finally:
    w.close()

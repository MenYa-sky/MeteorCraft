"""One pinned v1.3.1 computation per isolated Windows process."""
from pathlib import Path
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
worker_started=time.perf_counter()
import traceback
from types import SimpleNamespace
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
from processing import adopted_doc,BASELINE,ENGINE,ROOT,WORK,STORE,ROLES,changed,selected as enabled,stamp,verify,write_json,classification_block
from processing import file_identity


def selected(doc,role):
    rows=enabled(doc,role)
    return [p for p in rows if not classification_block(p)] if role=='meteor' else rows

job=Path.cwd()
out=STORE/'runs'/job.name
preview_percent=None
verified_files={}


def cancelled():
    return (job/'cancel').exists()


def check():
    if cancelled():raise InterruptedError('已取消')


def progress(text):
    global preview_percent
    check()
    if preview_percent is not None:
        from meteorcraft_ui.stitching import _preview_percent
        preview_percent=_preview_percent(str(text),preview_percent)
        if preview_percent:text=f'约 {preview_percent}%  ·  {text}'
    print(text)
    # A reader can briefly deny FILE_SHARE_DELETE while the UI polls on Windows.
    # Progress is advisory. Never fail the render on a missed status update.
    for delay in (.005, .015, .04, None):
        try:
            write_json(job/'status.json',str(text))
            break
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise
            if delay is None:
                print('进度文件被占用，本次仅记录日志', exc)
                break
            time.sleep(delay)
            check()


def wait(seconds):
    time.sleep(seconds)
    return cancelled()


def backend(verified=None):
    from app_runtime import bind
    bind(ENGINE,BASELINE,verified=verified)
    from meteorcraft_ui.backend.project import ProjectBackend
    return ProjectBackend(ENGINE)


def space(required,*,output_bytes=0):
    def size(folder):
        total=0
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.is_file():total+=entry.stat().st_size
                elif entry.is_dir(follow_symlinks=False) and not entry.is_junction():
                    total+=size(entry.path)
        return total
    used=size(WORK.parent)
    if used+required>5_000_000_000:
        raise ValueError(f'临时处理需要 {required/1e6:.0f} MB，项目缓存剩余 {max(0,5_000_000_000-used)/1e6:.0f} MB，请降低宽度或减少素材')
    if shutil.disk_usage(job).free<required+output_bytes+512_000_000:
        raise ValueError('磁盘空间不足，请降低输出宽度或减少素材数量')


def render_space(estimates):
    temporary,delivery=estimates
    same_volume=out.stat().st_dev==job.stat().st_dev
    space(temporary,output_bytes=delivery if same_volume else 0)
    if not same_volume and shutil.disk_usage(out).free<delivery+512_000_000:
        raise ValueError('交付目录空间不足')


def output_space(rows):
    required=sum(max(r['width']*r['height']*r['channels']*2,r['stamp'][1])+8_000_000 for r in rows)
    if shutil.disk_usage(out).free<required+512_000_000:raise ValueError('交付目录空间不足')


def describe(path):
    from PIL import ImageCms
    import tifffile
    with tifffile.TiffFile(path) as tif:
        page=tif.pages[0]
        tag=page.tags.get(34675)
        icc=tag.value if tag else b''
        name=ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip() if icc else '无 ICC'
        return dict(path=str(path),stamp=stamp(path),width=page.imagewidth,height=page.imagelength,
                    bits=page.bitspersample,channels=page.samplesperpixel,icc=name,
                    profile=hashlib.sha256(icc).hexdigest(),orientation=int(page.tags.valueof(274,1)))


def thumbnail(api,path,allow=False,*,destination=None):
    from PIL import Image
    from tiles import bounded_thumbnail,requires_bounded_thumbnail
    thumb=destination or out/(path.stem+'.png')
    if requires_bounded_thumbnail(path):
        if not bounded_thumbnail(path,(260,160),cancelled=cancelled).save(str(thumb)):
            raise OSError('缩略图无法保存')
        return str(thumb)
    image=Image.fromarray(api.read_material_preview(path,allow_ha=allow))
    image.thumbnail((260,160))
    image.save(thumb)
    return str(thumb)


def footprints(data,paths,preview):
    import panorama_source
    return panorama_source.footprints(data,paths,preview,sys.modules[__name__])


def background_classify(doc):
    from resources import activate
    activate(stars=False)
    from meteor_align.auto_classify import classification_for,apply_suggestion
    from background_classification import FIELDS
    rows=doc['photos']
    for index,row in enumerate(rows):
        check()
        # Let foreground navigation, saving and processing take priority.
        while True:
            try:until=float(json.loads((job/'yield.json').read_bytes()))
            except (OSError,ValueError):break
            if time.time()>=until:break
            time.sleep(.05)
            check()
        progress(f"{index}/{len(rows)} · {Path(row['path']).name}")
        try:
            verify(row)
            suggestion=classification_for(row)
            verify(row)
            apply_suggestion(row,suggestion)
        except Exception as exc:
            row['classification_suggestion']=dict(error=str(exc),suggested_role='unclassified')
        check()
        fields={k:row[k] for k in FIELDS if k in row}
        for delay in (.01,.03,.08,.2,None):
            try:
                write_json(job/f'photo-{index}.json',dict(id=row['id'],stamp=row['stamp'],fields=fields))
                break
            except PermissionError:
                if delay is None:raise
                time.sleep(delay)
                check()


def classify(doc,api,ids=None):
    from meteor_align.auto_classify import classification_for,apply_suggestion
    from material_classification import role_state, invalidate
    rows=[p for p in doc['photos'] if p['role'] in ('meteor','pano') and (ids is None or p['id'] in ids)]
    for i,p in enumerate(rows,1):
        progress(f'内容分类 {i}/{len(rows)} · '+verify(p).name)
        previous = role_state(p)
        try:apply_suggestion(p,classification_for(p))
        except Exception as exc:p['classification_suggestion']=dict(error=str(exc),suggested_role='unclassified')
        verify(p)
        invalidate(doc, p, previous)
    return rows


def scan(doc,api,role,paths,classify_images=True,allow_reset=False):
    # The model serializes inference internally. Give each stage one lane.
    # Never queue an unbounded set of TIFFs.
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    analyze=classify_images and role in ('meteor','pano')
    # SEP output can vary across threads. Run every star extraction in
    # input order on one lane to preserve 1.3.1's exact per-photo evidence.
    slots=int(os.environ.get('OMP_NUM_THREADS','2'))
    pool=ThreadPoolExecutor(max_workers=1) if slots>1 and analyze else None
    sky=ThreadPoolExecutor(max_workers=1) if slots>2 and analyze else None
    if analyze:
        from meteor_align.auto_classify import classification_for,classify_image
        from meteor_align.sky_segment import segment_summary,combine_evidence
    pending=deque()
    initial=[]
    def split(row):
        return sky and row['channels']==3 and row['width']*row['height']<=32_000_000
    def calculate(row):
        check()
        try:
            if split(row):
                return classify_image(row['path'])
            return classification_for(row)
        except Exception as exc:return dict(error=str(exc),suggested_role='unclassified')
    def segment(path):
        check()
        return segment_summary(path)
    def collect():
        from meteor_align.auto_classify import apply_suggestion
        from material_classification import role_state,invalidate
        row,future,segmentation=pending.popleft()
        suggestion=future.result() if future else calculate(row)
        check()
        if segmentation and not (suggestion.get('error') or suggestion.get('requires_review')):
            # Only new RGB rows enter this pipeline. Reclassification and
            # existing astrometry always use the complete upstream operation.
            try:
                summary=segmentation.result()
                if summary is not None:suggestion=combine_evidence(suggestion,summary)
            except InterruptedError:raise
            except Exception as error:
                suggestion['model_error']=str(error)
                suggestion['reason']+='；分割模型不可用，使用星点初筛'
            check()
        verify(row)
        previous=role_state(row)
        apply_suggestion(row,suggestion)
        invalidate(doc,row,previous)
    ready=[]
    last=0
    def publish(final=False):
        nonlocal last
        if not ready or globals().get('task_kind')!='scan':return
        if not final and time.monotonic()-last<.35:return
        try:
            write_json(job/'scan-preview.json',dict(photos=doc['photos'],incoming=ready,analyzing=analyze))
            last=time.monotonic()
        except OSError:pass  # Advisory only. Result publication stays atomic.
    def dispatch():
        while initial:
            check()
            row=initial.pop(0)
            # Large inputs must run alone, including the following thumbnail.
            large=row['width']*row['height']*row['channels']>100_000_000
            if large:
                while pending:collect()
            pending.append((row,pool.submit(calculate,dict(row)) if pool else None,
                            sky.submit(segment,row['path']) if split(row) else None))
            if large or not pool or len(pending)>=64:collect()
            while pending and all(f is None or f.done() for f in pending[0][1:]):collect()
    def enqueue(row,total):
        ready.append(row['id'])
        if analyze:
            initial.append(row)
            if len(ready)==1:
                publish(True)
                from resources import activate
                activate(stars=False)
            # Prioritize the visible strip and nearby screens (up to 48 small
            # records, no retained pixel buffers) over full-frame reads.
            if len(ready)>=min(total,48) or not split(row):dispatch()
        publish(len(ready)==12 or len(ready)==total)
        done=len(ready)-len(pending)-len(initial)
        progress(f'{min(99,(len(ready)+done)*100//(2*total))}%  ·  缩略图 {len(ready)}/{total}'+
                 (f'  ·  内容分类 {done}/{total}' if analyze else ''))
    try:
        rows=_scan(doc,api,role,paths,allow_reset,enqueue)
        dispatch()
        publish(True)
        while pending:
            collect()
            if len(pending)%8==0:publish()
            progress(f'{min(99,100-50*len(pending)//len(ready))}%  ·  内容分类 {len(ready)-len(pending)}/{len(ready)}')
        for row in rows:verify(row)
        return rows
    finally:
        if pool:pool.shutdown(wait=True,cancel_futures=True)
        if sky:sky.shutdown(wait=True,cancel_futures=True)


def _scan(doc,api,role,paths,allow_reset,enqueue):
    if role not in ROLES or (role=='base' and len(paths)!=1):raise ValueError('请指定唯一底图')
    allow=role=='ha'
    def metadata(i,n,s):
        if i in (0,1,n) or i%16==0:progress(f'0%  ·  读取信息 {i}/{n}  {s}')
    result=api.scan_materials([Path(p) for p in paths],metadata,cancelled,allow_ha=allow)
    check()
    doc['issues']=[dict(path=str(i['path']),reason=str(i['reason'])) for i in result['issues']]
    known={Path(p['path']):p for p in doc['photos'] if p['role']==role}
    for n,item in enumerate(result['items'],1):
        check()
        path=Path(item['path']).resolve()
        uid=hashlib.sha256((role+'|'+os.path.normcase(str(path))).encode()).hexdigest()[:24]
        old=known.get(path)
        if old:uid=old['id']
        try:
            row=describe(path)
            if old and old['stamp']==row['stamp']:
                if not old['enabled'] or (role=='base' and old['stamp']!=(doc['base'] or {}).get('stamp')):
                    old['enabled']=True
                    if role!='base':changed(doc,'ha_draft' if role=='ha' else role)
                    if role=='base':
                        from processing import replace_base
                        replace_base(doc,dict(old,origin='external'),ctx=sys.modules[__name__],allow_reset=allow_reset)
                        for other in doc['photos']:
                            if other['role']=='base':other['enabled']=other is old
                continue
            if n==1:progress(f"0%  ·  生成缩略图 0/{len(result['items'])} · "+path.name)
            thumb=out/(uid+'.png')
            thumbnail(api,path,allow,destination=thumb)
            verify(row)
        except InterruptedError:
            raise
        except Exception as exc:
            if '底图几何无法安全迁移' in str(exc):raise
            doc['issues'].append(dict(path=str(path),reason=str(exc)))
            continue
        row.update(id=uid,role=role,enabled=True,thumb=str(thumb),separation=50,feather=12,expansion=0,candidates=[])
        if role=='base':
            from processing import replace_base
            replace_base(doc,dict(row,origin='external'),ctx=sys.modules[__name__],allow_reset=allow_reset)
        from processing import install_photo
        install_photo(doc,old,row)
        known[path]=row
        enqueue(row,len(result['items']))
        if role=='base':
            for other in doc['photos']:
                if other['role']=='base':other['enabled']=other is row
    return [p for p in doc['photos'] if p['role']==role and p['enabled']]


def composition_frame(image):
    check()
    tmp=job/'building.png'
    if image.save(str(tmp),'PNG'):
        try:tmp.replace(job/'composition.png')
        except PermissionError:pass  # The presenter may still have the preceding frame open.


def stitch(doc,api):
    import panorama_frame
    return panorama_frame.stitch(doc,api,sys.modules[__name__])


def native_stitch(doc,api):
    from meteor_align.desktop_framing import allows_wrap_offset
    from meteor_align import native29
    inputs=selected(doc,'pano')
    paths=tuple(map(verify,inputs))
    if len(paths)<2:raise ValueError('请启用至少两张不同的底图原片')
    space(320_000_000)
    request=SimpleNamespace(paths=paths,projection=doc['projection'],rotation=0,alignment=None,
        replay_geometry=None,project_path=job/'workspace.json',progress=SimpleNamespace(emit=progress),
        composition_frame=SimpleNamespace(emit=composition_frame),cancelled=SimpleNamespace(wait=wait))
    solve=native29.run_preview
    from app_runtime import BUNDLE
    if ENGINE!=BUNDLE and not (ENGINE/'resources/models/skyseg.onnx').is_file():
        # run_preview resolves the subprocess entry relative to its module.
        # Redirect only this call, without writing to the reference checkout.
        from types import FunctionType
        solve=FunctionType(solve.__code__,dict(solve.__globals__,__file__=__file__))
    if not solve(request):
        return None
    check()
    from panorama_overview import rebuild
    request.composition,request.preview_tiff=rebuild(
        request.composition,request.preview_tiff,paths,cancelled,progress)
    check()
    image=out/'overview.tif'
    geometry=out/'geometry.mcs'
    image.write_bytes(request.preview_tiff)
    geometry.write_bytes(request.composition)
    progress('核对原片与全景坐标')
    changed(doc,'pano_preview')
    doc['pano']=dict(describe(image),geometry=str(geometry),native=request.native_size,
                     geometry_stamp=stamp(geometry),allows_wrap=bool(allows_wrap_offset(request.composition)),
                     footprints=footprints(request.composition,paths,request.preview_tiff),
                     sources=[p['id'] for p in inputs],projection=request.chosen)
    return inputs


def adopt_preview(doc,api,allow_reset=False):
    import panorama_source
    from processing import replace_base
    ctx=sys.modules[__name__]
    state=panorama_source.open_pano(doc,ctx)
    pano=state.pano
    progress('核对预览与原片几何')
    row=dict(describe(verify(pano)),origin='pano',thumb=thumbnail(api,verify(pano)),
             adopted_pano=pano,adopted_width=doc['width'],adopted_preview=True)
    replace_base(doc,row,ctx=ctx,allow_reset=allow_reset)
    for p in doc['photos']:
        if p['role']=='base':p['enabled']=False
    return [*state.inputs,pano,dict(path=pano['geometry'],stamp=state.geometry_stamp)]


def render(doc,api,allow_reset=False):
    from meteor_align import desktop_stitch
    import panorama_source
    state=panorama_source.open_pano(doc,sys.modules[__name__])
    pano,paths,data=state.pano,state.paths,state.data
    native=tuple(pano['native'])
    options=dict(width=doc['width'] or native[0],bits=16,format='tiff',color='source',acceleration='cpu')
    work=job/'render'
    work.mkdir()
    target=out/'panorama.tif'
    from meteor_align.export_progress import ExportProgress
    meter=ExportProgress(lambda n,total,text:progress(f'约 {n}%  ·  {text}'))
    import native_bands
    native_bands.render_tiff(state,desktop_stitch.export_size(native,options),options,work,target,meter,sys.modules[__name__])
    result=describe(target)
    if result['bits']!=16 or result['profile']!=pano['profile']:raise ValueError('底图位深或 ICC 核对失败')
    from processing import replace_base
    row=dict(result,origin='pano',thumb=thumbnail(api,target),adopted_pano=pano,adopted_width=doc['width'])
    replace_base(doc,row,ctx=sys.modules[__name__],allow_reset=allow_reset)
    for p in doc['photos']:
        if p['role']=='base':p['enabled']=False
    return state.inputs+[pano,dict(path=pano['geometry'],stamp=state.geometry_stamp)]


def stitch_record(doc):
    doc=adopted_doc(doc)
    if doc['base']['origin']!='pano':return None
    pano=doc['pano']
    sources=selected(doc,'pano')
    if pano['sources']!=[p['id'] for p in sources]:raise ValueError('拼接原片顺序已变化')
    if pano.get('geometry_stamp') and stamp(pano['geometry'])!=pano['geometry_stamp']:
        raise ValueError('全景几何文件已变化，请重新拼接')
    return dict(flavor='desktop_stitch',image=str(verify(pano)),image_signature=pano['stamp'],
                size=[pano['width'],pano['height']],native_size=pano['native'],
                stitch_geometry=dict(pto=stamp(pano['geometry']),sources=[stamp(verify(p)) for p in sources]))


def ha(doc,api,**args):
    import ha_registration
    return ha_registration.calculate(doc,api,sys.modules[__name__],**args)


def _reconcile_candidates(row, proposals):
    """Detection IDs are ranks. Keep decisions by geometry and reserve human IDs."""
    from meteor_align.meteor_detect import covered_by_selection
    from meteor_guard import checked_polygon

    def key(poly):
        return tuple(tuple(point) for point in poly)

    protected = [c for c in row['candidates'] if c.get('manual') or c.get('edited')]
    masks = []
    for item in protected:
        for polygon in (item['polygon'], item.get('original_polygon')):
            if not polygon:
                continue
            try:
                masks.append(checked_polygon(row, polygon))
            except ValueError:
                # Invalid legacy drafts remain editable but cannot suppress fresh detections.
                continue
    previous = {key(c['polygon']): c for c in row['candidates']
                if not c.get('manual') and not c.get('edited')}
    seen, pending = set(), []
    reserved = {c['id'] for c in protected}
    for proposal in proposals:
        polygon = proposal['polygon']
        geometry = key(polygon)
        if geometry in seen or any(covered_by_selection(polygon, mask) for mask in masks):
            continue
        seen.add(geometry)
        matched = previous.get(geometry)
        if matched:
            reserved.add(matched['id'])
        pending.append((proposal, matched))
    result = []
    for proposal, matched in pending:
        if matched:
            result.append(matched)
            continue
        uid = proposal['id']
        suffix = 0
        while uid in reserved:
            suffix += 1
            uid = f"{proposal['id']}.{suffix}"
        reserved.add(uid)
        result.append(dict(id=uid,polygon=proposal['polygon'],state=0))
    return result + protected


def detection_key(row,version):
    geometry=[[item.get(k) for k in ('id','polygon','manual','edited','original_polygon')]
              for item in row['candidates']]
    return hashlib.sha256(json.dumps([version,row['stamp'],geometry],sort_keys=True).encode()).hexdigest()


def detect(doc,api,force=False):
    from meteor_align.meteor_detect import VERSION,detect as find
    rows=selected(doc,'meteor')
    if not rows:raise ValueError('请启用流星原片')
    inputs,updated=[],[]
    for i,row in enumerate(rows,1):
        try:
            path=verify(row)
            reuse=bool(not force and row.get('detection_key') and row['detection_key']==detection_key(row,VERSION))
            progress(('复用检测' if reuse else '检测')+f' {i}/{len(rows)} · '+path.name)
            if not reuse:
                found=find(path,progress)
                verify(row)
                row['candidates']=_reconcile_candidates(row,found['candidates'])
                row['detected']=found['label']
                row['detection_key']=detection_key(row,VERSION)
                updated.append(row)
            row.pop('detection_error',None)
            inputs.append(row)
        except InterruptedError:
            raise
        except (OSError,ValueError,RuntimeError) as exc:
            if len(rows)==1:raise
            row['detection_error']=str(exc)
            row.pop('detection_key',None)
    if updated or len(inputs)!=len(rows):
        changed(doc,'meteor')
    if any(r.get('alignment',{}).get('method') in ('sphere','icrs') for r in updated):
        import sphere_alignment
        sphere_alignment.refresh(dict(doc,photos=[r for r in doc['photos'] if r['role']!='meteor' or r in updated]),sys.modules[__name__])
    return inputs


def align(doc,api):
    import relative_alignment
    return relative_alignment.align(doc,sys.modules[__name__])


def merge(doc,api):
    from meteor_guard import validate_selections
    validate_selections(doc,kept_only=True)
    verify(doc['ha'] or doc['base'])
    kept=[p for p in selected(doc,'meteor') if any(c['state']==1 for c in p['candidates'])]
    if any(p.get('alignment',{}).get('method')=='sphere' for p in kept):
        if not all(p.get('alignment',{}).get('method')=='sphere' for p in kept):
            raise ValueError('请先统一定位方式并重新定位全部保留片')
        import sphere_alignment,sky_mask
        ctx=sys.modules[__name__]
        sky=sky_mask.checked(doc,ctx)
        inputs=sphere_alignment.merge(doc,ctx)
        doc['merge'].update(sky_stamp=sky['stamp'],method='sphere')
        return inputs+[sky,sky['tiff']]
    import export_meteors
    return export_meteors.merge(doc,sys.modules[__name__])


def resume_files(previous, current=None):
    if not previous:return {}
    import re
    if not re.fullmatch('[0-9a-f]{32}',previous):raise ValueError('续传记录无效')
    old=WORK/previous
    def request(folder):
        data=json.loads((folder/'request.json').read_bytes())
        data.pop('delivery_root',None)
        data.pop('launched',None)
        data['args'].pop('resume',None)
        return data
    import project_resume as resume
    resume.unpublished(resume.lineage(WORK, previous))
    prior,latest=request(old),request(job)
    before,after=prior.pop('doc'),latest.pop('doc')
    if prior!=latest or not resume.matches(old,before,after,(STORE/'runs').resolve(),current,check):
        raise ValueError(resume.CHANGED)
    records=json.loads((old/'checkpoint.json').read_bytes())
    return {item['path']:item['sha256'] for item in records}


def export(doc,api,confirmation=None,resume=None,ha_models=None):
    import tifffile
    import numpy as np
    from meteor_align.display_color import tiff_is_linear_srgb
    if doc['pano'] and not doc['base']:raise ValueError('请先采用拼接底图')
    if not doc['base']:raise ValueError('请先采用底图')
    import delivery
    ctx=sys.modules[__name__]
    size=delivery.dimensions(doc)
    import project_resume as receipts
    progress('核对原片与工程附件')
    signature=receipts.fingerprint(doc,(STORE/'runs').resolve(),check)
    previous=resume_files(resume,signature)
    write_json(job/receipts.RECEIPT,signature)
    dependencies,ranges=[],[]
    import source_checkpoint
    stage=out/'ready'
    stage.mkdir()
    write_json(job/'checkpoint.json',[])
    with source_checkpoint.capture(ctx,WORK/resume if resume else None,signature):
        layers=delivery.prepare(doc,ctx,confirmation,dependencies,ranges,ha_models=ha_models)
    merged=doc['merge'] if 'layer' in layers else None
    output_space(layers.values())
    manifest=[]
    bits=doc['bits']
    if bits not in (8,16):raise ValueError('位深错误')
    base_linear=tiff_is_linear_srgb(verify(doc['base']))
    for name,row in layers.items():
        progress(f'导出并复核 {len(manifest)+1}/{len(layers)} · '+name)
        dest=stage/(name+'.tif')
        if dest.name in previous:
            progress('复用并复核 · '+name)
            shutil.copyfile(STORE/'runs'/resume/'ready'/dest.name,dest)
        else:delivery.encode(row,dest,bits,size,ctx)
        verified_files[dest.name]=file_identity(dest)
        item=describe(dest)
        delivery.verify_layer(row,dest,item,bits,size,doc['base'],base_linear,ctx)
        with dest.open('rb') as f:item['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
        item.pop('stamp')
        item['path']=dest.name
        if dest.name in previous and item['sha256']!=previous[dest.name]:raise ValueError('未完成的导出文件发生变化，请重新导出')
        manifest.append(item)
        write_json(job/'checkpoint.json',manifest)
    if merged:
        def mapped(path):
            with tifffile.TiffFile(path) as tif:
                page=tif.pages[0]
                if not page.is_memmappable:space(page.nbytes+64_000_000)
                return page.asarray(out='memmap',maxworkers=2)
        mask=mapped(stage/'mask.tif')
        layer=mapped(stage/'layer.tif')
        visible=0
        for top in range(0,len(mask),128):
            check()
            visible+=int(np.count_nonzero(mask[top:top+128]))
            if not np.array_equal(mask[top:top+128],layer[top:top+128,...,3]):
                raise ValueError('蒙版与透明度不符')
        if not visible:raise ValueError('当前位深下流星层完全透明，请检查蒙版或改用 16 位')
    doc['export']=dict(engine=BASELINE,files=manifest,ranges=ranges if merged else [])
    if merged:doc['export']['visible_pixels']=visible
    write_json(stage/'manifest.json',doc['export'])
    return dependencies+list(layers.values())+list(receipts.required_photos(doc))+([doc['sky']] if 'sky' in layers else [])


def extended(kind,doc,api,**args):
    ctx=sys.modules[__name__]
    if kind=='sphere_solve':
        import sky_solution
        return sky_solution.solve_reference(doc,ctx,out,**args)
    if kind=='output_preview':
        import output_preview
        return output_preview.make(doc,ctx)
    if kind=='export_check':
        import delivery
        return delivery.inspect(doc,ctx,ha_models=args.get("ha_models"))
    if kind=='adopt_preview':
        return adopt_preview(doc,api,**args)
    if kind=='manual_relative':
        import relative_alignment
        return relative_alignment.manual(doc,ctx,**args)
    if kind=='pano_export':
        import panorama_frame
        return panorama_frame.export(doc,api,ctx,**args)
    if kind in ('ha_mask','ha_preview'):
        import ha_registration
        if kind=='ha_mask':return ha_registration.import_mask(doc,ctx,**args)
        return ha_registration.preview(doc,api,ctx,**args)
    if kind in ('sphere_reference','meteor_reproject'):
        import sphere_alignment
        if kind=='sphere_reference':return sphere_alignment.import_reference(doc,ctx,**args)
        return sphere_alignment.reproject(doc,ctx,**args)
    if kind=='sky':
        import sky_mask
        return sky_mask.calculate(doc,ctx,**args)
    if kind in ('sphere','manual_sphere'):
        import sphere_alignment
        if kind=='manual_sphere':return sphere_alignment.manual(doc,ctx,**args)
        return sphere_alignment.align(doc,ctx,**args)
    if kind in ('import_copy','export_copy','relink_copy'):
        import project_transfer
        if kind=='import_copy':
            from processing import fresh
            doc.clear()
            doc.update(fresh())
        return getattr(project_transfer,kind)(doc,api,ctx,**args)
    if kind in ('frame','tiles','hugin'):
        import panorama_source
        if kind=='hugin':return panorama_source.hugin_preview(doc,ctx,**args)
        if kind=='frame':
            doc['detail']=None
            return panorama_source.frame(doc,ctx,**args)
        rows,tiles=panorama_source.tiles(doc,ctx,**args)
        from PIL import Image,ImageCms
        import tifffile,numpy as np
        tile,=tiles
        with Image.open(tile['path']) as raw:
            tifffile.imwrite(out/'detail.tif',np.asarray(raw.convert('RGBA')),photometric='rgb',extrasamples='unassalpha',
                iccprofile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes(),metadata=None)
        doc['detail']=dict(describe(out/'detail.tif'),box=tile['box'])
        return rows
    raise ValueError('未知计算任务')


def transfer_layers(root, manifest):
    """Copy from the resumable checkpoint without blocking the Qt thread."""
    source=out/'ready'
    target=root/'ready'
    target.mkdir()
    files={item['path']:item['sha256'] for item in manifest['files']}
    if any(Path(name).name!=name or not name.endswith('.tif') for name in files):
        raise ValueError('图层路径无效')
    identities={name:stamp(source/name) for name in (*files,'manifest.json')}
    required=sum(s[1] for s in identities.values())
    if shutil.disk_usage(root).free<required+256*1024**2:
        raise ValueError('交付目录空间不足')
    def chunks(stream,action):
        nonlocal done,last
        while block:=stream.read(4*1024**2):
            check()
            yield block
            done+=len(block)
            percent=done*50//required
            if percent!=last:
                progress(f'跨盘交付 {percent}% · {action} {name}')
                last=percent

    done,last=0,-1
    for name,expected in files.items():
        with (source/name).open('rb') as stream,(target/name).open('xb') as sink:
            for block in chunks(stream,'复制'):
                sink.write(block)
        digest=hashlib.sha256()
        verified_files[name]=file_identity(target/name)
        with (target/name).open('rb') as stream:
            for block in chunks(stream,'复核'):
                digest.update(block)
        if digest.hexdigest()!=expected:
            raise ValueError('复制到目标位置时校验失败')
    check()
    write_json(target/'manifest.json',manifest)
    write_json(job/'transferred.json',identities)


def run():
    global preview_percent,out
    if job.parent!=WORK or len(job.name)!=32:raise ValueError('无效任务目录')
    request=json.loads((job/'request.json').read_bytes())
    if 'delivery_root' in request:
        if request['kind'] not in ('pano_export','export'):
            raise ValueError('交付类型无效')
        root=Path(request['delivery_root'])
        if (not root.is_absolute() or not root.name.startswith('.'+job.name+'-')
                or not root.name.endswith('.partial') or not root.is_dir() or any(root.iterdir())):
            raise ValueError('交付暂存目录不可用')
        if request['kind']=='pano_export':out=root
    doc=request['doc']
    if doc['engine']!=BASELINE:raise ValueError('引擎版本不符')
    clock=time.perf_counter
    timing=dict(engine=BASELINE,kind=request['kind'],startup_s=max(0,time.time()-request.get('launched',time.time())))
    progress('正在校验处理组件')
    init=clock()
    def verified():
        timing['verify_s']=clock()-init
        progress('正在初始化图像处理')
    api=backend(verified)
    bound=clock()
    timing['init_s']=bound-init-timing['verify_s']
    progress('正在检查可用空间')
    space(32_000_000)
    timing['space_s']=clock()-bound
    compute=clock()
    if request['kind']=='pano_export' and os.environ.get('MC_EXPORT_PROFILE')=='1':
        globals()['export_clock']=dict(entered=worker_started,backend_s=bound-init,
                                       cache_check_s=time.perf_counter()-bound)
    if request['kind']=='native_review':
        import native_review
        result=native_review.calculate(adopted_doc(doc),sys.modules[__name__],**request['args'])
        check()
        write_json(job/'result.json',result)
        return
    if request['kind']=='intake_classify':
        background_classify(doc)
        write_json(job/'result.json',dict(count=len(doc['photos'])))
        return
    if request['kind']=='output_preview':out=job
    if request['kind']!='ha_preview' and out==STORE/'runs'/job.name:out.mkdir(parents=True)
    operations=dict(classify=classify,scan=scan,stitch=stitch,render=render,ha=ha,detect=detect,align=align,merge=merge,export=export)
    kind=request['kind']
    if kind=='sky_auto':
        if request['args'] or doc.get('sky') or doc.get('merge'):
            raise ValueError('自动生成仅适用于缺失的天空遮罩')
        kind='sky'
    if kind in ('sphere','align','manual_sphere','manual_relative','detect','merge','export','export_check','output_preview','meteor_reproject'):
        blocked=[p for p in enabled(doc,'meteor') if classification_block(p)]
        if blocked:
            item=next((p for p in blocked if p['id']==request['args'].get('uid')),None)
            if item or (kind in ('sphere','align','detect') and not selected(doc,'meteor')):
                item=item or blocked[0]
                raise ValueError(Path(item['path']).name+' · '+classification_block(item))
            progress(f'跳过 {len(blocked)} 张地景或待确认素材')
    if kind in ('stitch','hugin'):preview_percent=0
    draft=doc['pano'],doc['projection']
    downstream=kind in ('ha','ha_preview','ha_mask','merge','export','export_check','output_preview','sky','sphere','manual_sphere',
                        'align','manual_relative','sphere_reference','sphere_solve','meteor_reproject','detect','export_copy')
    if downstream:doc=adopted_doc(doc)
    old_ha=kind=='export' and doc['ha'] and any(k in doc['output']['include'] for k in ('merge','separateHa'))
    if kind in ('sphere','ha','ha_preview','sky','detect','classify','meteor_reproject','sphere_reference','sphere_solve') or old_ha:
        from resources import activate
        activate(stars=bool(old_ha) or kind in ('sphere','meteor_reproject','sphere_reference','sphere_solve') or (kind in ('ha','ha_preview') and (doc['base'] or {}).get('origin')=='pano'))
    if kind=='frame':progress('正在读取拼接几何')
    inputs=(operations[kind](doc,api,**request['args']) if kind in operations else
            extended(kind,doc,api,**request['args']))
    check()
    if kind in ('frame','stitch','hugin'):
        from meteor_align import target_sky
        pano=doc['pano']
        import panorama_source
        geometry=Path(pano['geometry']).read_bytes()
        pitch,offset=target_sky.coordinates(geometry,pano['native'])
        pano['angle_guides']=panorama_source.angle_guides(geometry)
        pano['grid']=[float(pitch),*[float(x) for x in offset]]
    if downstream:doc['pano'],doc['projection']=draft
    if kind=='scan':
        errors=doc['issues']
        total=len(request['args']['paths'])
        doc['import_summary']='\n'.join([f"选择 {total} · 失败 {len(errors)}",
            *(Path(issue['path']).name+' · '+issue['reason'] for issue in errors)])
    for row in inputs:verify(row)
    if kind=='export_copy':
        import project_transfer
        write_json(out/'lab-state.json',dict(sha256=project_transfer._digest(verify(doc['package']['output'])),document=doc))
    if request['kind']!='scan':
        failed = (doc.get('_ha_preview') or doc.get('_ha_partial') or {}).get('failures', {}) if kind in ('ha','ha_preview') else {}
        photos=doc['photos']
        if kind in ('export','export_check'):
            from project_resume import required_photos
            photos=required_photos(doc)
        for row in photos:
            if kind=='detect' and row.get('detection_error'):continue
            if row['enabled'] and not row.get('offline') and row['id'] not in failed:verify(row)
    if kind=='export' and 'delivery_root' in request:
        transfer_layers(root,doc['export'])
        check()
    if kind in ('export','pano_export'):
        from processing import delivery_identity
        prepared=(root if 'delivery_root' in request else out)/'ready'
        identities=delivery_identity(prepared,doc[kind]['files'])
        if any(identities.get(name)!=identity for name,identity in verified_files.items()):
            raise ValueError('交付文件在复核期间发生变化')
        write_json(job/'verified.json',identities)
    timing['process_s']=clock()-compute
    print('timing',json.dumps(timing))
    write_json(job/'result.json',doc)


if __name__=='__main__':
    import msvcrt
    try:
        task_kind=json.loads((job/'request.json').read_bytes())['kind']
        if task_kind in ('ha_preview','intake_classify','sky_auto'):
            run()
            sys.exit(0)
        with (WORK/'compute.lock').open('a+b') as lock:
            lock.seek(0)
            try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:raise ValueError('另一个处理工程正在计算，请稍后重试')
            run()
        if task_kind in ('export','pano_export'):
            # One-shot export. All workspaces, output files and the compute
            # lock are closed. Even os._exit enters DLL_PROCESS_DETACH on
            # Windows and can stall with a single thread left. Only this
            # dedicated worker can end itself, never its parent or a peer.
            color=sys.modules.get('meteor_align.gpu_export_color')
            if color is not None:
                color._shutdown()
            sys.stdout.flush()
            sys.stderr.flush()
            if os.name=='nt':
                import ctypes
                kernel=ctypes.WinDLL('kernel32',use_last_error=True)
                kernel.GetCurrentProcess.restype=ctypes.c_void_p
                kernel.TerminateProcess.argtypes=(ctypes.c_void_p,ctypes.c_uint)
                kernel.TerminateProcess(kernel.GetCurrentProcess(),0)
    except Exception as exc:
        traceback.print_exc()
        if 'meteor_align.storage' in sys.modules and 'meteorcraft_ui' in sys.modules and not isinstance(exc,InterruptedError):
            from meteorcraft_ui.diagnostics import record
            record('worker',exc,exc.__traceback__)
        write_json(job/'result.json',dict(error=str(exc) or type(exc).__name__))
        sys.exit(1)

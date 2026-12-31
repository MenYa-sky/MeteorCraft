"""Versioned desktop documents. The desktop never imports the production backend."""
from pathlib import Path
import hashlib
import json
import math
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

ROOT=Path(__file__).resolve().parents[1]
BASELINE='cd774feec67772a9fdfb603f47134fdc796a5800'
from app_runtime import engine_path
ENGINE=engine_path()
from app_runtime import WORK, STORE
PROJECTS=STORE/'projects'
JOBS={'intake_classify':'后台分类','classify':'内容分类','scan':'扫描素材','stitch':'全景拼接','render':'从原片重算底图','ha':'Hα 配准与融合',
      'ha_preview':'Hα 实时预览','ha_mask':'读取 Hα 遮罩','pano_export':'全景原片导出',
      'sphere_solve':'自动解算共同底图','sphere_reference':'导入天球模型','meteor_reproject':'重算流星落点',
      'sky':'天空遮罩','sky_auto':'后台天空遮罩','sphere':'球面星点定位','frame':'调整构图','tiles':'读取高清区域',
      'manual_relative':'手工平面映射','output_preview':'更新输出校样',
      'hugin':'Hugin 备用拼接','manual_sphere':'手工球面定位','native_review':'原像素核验',
      'relink_copy':'重新关联旧工程原片',
      'import_copy':'导入 1.3.1 工程副本','export_copy':'生成 1.3.1 工程副本',
      'export_check':'检查输出范围','adopt_preview':'采用拼接预览',
      'detect':'检测流星','align':'相对星点定位','merge':'合并流星层','export':'检查与导出'}
ROLES={'pano':'底图照片','base':'外部底图','ha':'Hα 照片','meteor':'流星照片'}
PROJECTIONS={'auto':'自动','rectilinear':'直线','cylindrical':'圆柱','equirectangular':'等距柱状',
             'stereographic':'立体','mercator':'墨卡托','vertical_mercator':'纵向墨卡托','surround':'360° 环绕'}


def fresh():
    return dict(schema='mc-lab-processing-1',engine=BASELINE,photos=[],projection='mercator',
                pano=None,base=None,ha=None,merge=None,export=None,issues=[],sky=None,use_sky=False,
                package=None,detail=None,region=None,extract=True,fusion=True,ha_mask=None,ha_draft_dirty=False,
                camera_solution=None,pano_export=None,export_check=None,
                output=dict(scale=2,width=0,preset=0,include=['base','meteors','rgbHa','sky']),
                strength=65,protect=80,overlap='max',width=0,bits=16)


def adopted(doc):
    base=doc.get('base') or {}
    if base.get('origin')!='pano':return False
    source=base.get('adopted_pano')
    pano=doc.get('pano')
    if not pano or (source and source['stamp']!=pano['stamp']):return False
    return (doc['width'] or pano['native'][0])==(base.get('adopted_width',base['width']) or pano['native'][0])


def adopted_doc(doc):
    pano=(doc.get('base') or {}).get('adopted_pano')
    if not pano:return doc
    return dict(doc,pano=pano,projection=pano.get('requested_projection',pano['projection']))


def changed(doc,level):
    """Discard dependent products, never delete previously written files."""
    doc['export_check']=None
    if level=='ha_draft':
        doc['ha_draft_dirty']=True
        return
    if level in ('pano_preview','width','pano_width'):
        base=doc.get('base') or {}
        if base.get('origin')=='pano' and doc.get('pano'):
            base.setdefault('adopted_pano',doc['pano'])
        if level=='pano_preview':doc['pano']=doc['detail']=None
        return
    if level=='pano':
        doc['camera_solution']=None
        doc['pano']=doc['detail']=None
        if not doc['base'] or doc['base'].get('origin')!='pano':return
        level='base'
    if level=='base':
        doc['ha_mask']=None
        doc['ha_draft_dirty']=False
        doc['base']=doc['sky']=None
        doc['use_sky']=False
        doc['region']=None
        for p in doc['photos']:
            p.pop('pairs',None)
            p.pop('samples',None)
            for candidate in p['candidates']:candidate.pop('landing',None)
    if level=='sky' and doc['use_sky']:
        doc['ha_draft_dirty']=True
        doc['use_sky']=False
    if level in ('base','ha'):
        doc['ha']=None
        for photo in doc['photos']:
            photo.pop('alignment',None)
            photo.pop('problem',None)
            for candidate in photo['candidates']:candidate.pop('projection',None)
    doc['merge']=doc['export']=None


def install_photo(doc,old,row):
    role,uid=row['role'],row['id']
    if old:
        if role=='ha' and (doc['ha'] or {}).get('info',{}).get(uid):changed(doc,'ha')
        if role=='meteor':
            for p in doc['photos']:
                if (p.get('group') or {}).get('anchor_id')==uid:
                    p['group']['anchor_id']=None
                    p.pop('alignment',None)
        doc['photos'].remove(old)
    doc['photos'].append(row)
    if role!='base':changed(doc,'ha_draft' if role=='ha' else role)


def classification_block(photo):
    if photo.get('content_role')=='ground':
        return '纯地景不参与星点定位'
    if (photo.get('classification_suggestion') or 'content_role' in photo) and photo.get('content_role','unclassified')=='unclassified':
        return '请在素材页确认分类'
    return ''


def selected(doc,role):
    return [p for p in doc['photos'] if p['role']==role and p['enabled']]


def stamp(path):
    path=Path(path).resolve(strict=True)
    info=path.stat()
    return [str(path),info.st_size,info.st_mtime_ns]


def source_path(row):
    from project_package import _plain
    path=Path(row['path'])
    if not path.is_absolute():
        raise ValueError('原片路径无效')
    _plain(path)
    if stamp(path)!=row['stamp']:
        raise ValueError(path.name+' 已变化，请重新关联原片')
    return path


def verify(row):
    if not row:raise ValueError('尚未选择底图')
    if row.get('offline'):
        raise ValueError(Path(row['path']).name+' · '+row['offline'])
    if stamp(row['path'])!=row['stamp']:raise ValueError(Path(row['path']).name+' 已变化，请重新导入')
    return Path(row['path'])


def mark_offline(doc, *, trust_existing=False):
    """Keep participation and reviews while making an unavailable source explicit."""
    known={}
    issues=[row for row in doc['issues'] if 'offline_id' not in row]
    for photo in doc['photos']:
        identity=tuple(photo['stamp'])
        if identity not in known:
            if trust_existing and photo.get('offline'):
                known[identity]=photo['offline']
            else:
                try:
                    path=source_path(photo)
                    if photo.get('offline') or (photo.get('sha256') and not trust_existing):
                        with path.open('rb') as stream:
                            if hashlib.file_digest(stream,'sha256').hexdigest()!=photo.get('sha256'):
                                raise ValueError('原片摘要无效')
                        source_path(photo)
                    known[identity]=None
                except (OSError,ValueError):
                    known[identity]='原片离线或已改变，请重新关联'
        reason=known[identity]
        if reason:
            photo['offline']=reason
            issues.append(dict(offline_id=photo['id'],path=photo['path'],reason=reason))
        else:
            photo.pop('offline',None)
    base=doc.get('base')
    if base and base.get('origin')=='external':
        key=tuple(base['stamp'])
        if key not in known:
            try:
                source_path(base)
                known[key]=base.get('offline')
            except (OSError,ValueError):
                known[key]='原片离线或已改变，请重新关联'
        if known[key]:
            base['offline']=known[key]
        else:
            base.pop('offline',None)
    doc['issues']=issues


def write_json(path,data,*,durable=False,compact=False):
    tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('x',encoding='utf8') as output:
            json.dump(data,output,ensure_ascii=False,allow_nan=False,
                      indent=None if compact else 2,separators=(',',':') if compact else None)
            if durable:
                output.flush()
                os.fsync(output.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def is_portable_project(path):
    from project_package import is_portable_project as identify
    return identify(path)


def project_path(name=None):
    name=name or '工程'
    if len(name)>72 or any(c in '<>:"/\\|?*' or ord(c)<32 for c in name):
        raise ValueError('工程名称最多 72 个字符，不能包含路径或文件名保留符号')
    return PROJECTS/(name+'-'+uuid.uuid4().hex[:12]+'.mcproj')


def save(doc,name=None,*,path=None,guard=None):
    from copy import deepcopy
    from meteor_guard import validate_selections
    validate_selections(doc)
    from project_package import ProjectLock, write
    target=Path(path).absolute() if path is not None else project_path(name)
    if target.suffix.lower()!='.mcproj':
        raise ValueError('请选择 .mcproj 工程文件')
    target.parent.mkdir(parents=True,exist_ok=True)
    data=deepcopy(doc)
    data['export_check']=None
    data=validate(data, historic_exports=True)
    known={}
    for photo in data['photos']:
        if photo.get('offline'):
            continue
        marker=tuple(photo['stamp'])
        if marker not in known:
            try:source_path(photo)
            except (OSError,ValueError):
                if photo['enabled']:raise
                continue
            with Path(photo['path']).open('rb') as file:
                known[marker]=hashlib.file_digest(file,'sha256').hexdigest()
            source_path(photo)
        if photo.get('sha256') and photo['sha256']!=known[marker]:
            raise ValueError(Path(photo['path']).name+' 内容已变化，请重新导入')
        photo['sha256']=known[marker]
    runs=(STORE/'runs').resolve()
    if path is None:
        with ProjectLock(target):write(target,data,runs)
    else:
        exists=target.exists()
        if exists and not is_portable_project(target):
            raise ValueError('所选路径已存在旧版工程，原工程已保留')
        if guard is None:
            if exists:raise ValueError('覆盖已有工程需要有效的工程锁')
            with ProjectLock(target) as lock:
                write(target,data,runs,guard=lock)
        else:
            write(target,data,runs,replace=exists,guard=guard)
    for photo in doc['photos']:
        marker=tuple(photo['stamp'])
        if marker in known:photo['sha256']=known[marker]
    return target


def restore(path,*,recovery=False,relink=None,selected_record=None):
    path=Path(path)
    def finish(data, *, portable=False):
        mark_offline(data)
        if relink is not None:relink(data)
        return validate(data,historic_exports=portable)
    if not recovery and path.suffix.lower()=='.mcproj':
        from project_package import restore as unpack
        return unpack(path.absolute(),(STORE/'runs').resolve(),lambda data:finish(data,portable=True))
    if recovery:
        from project_session import HOME
        from project_recovery import load_document
        return load_document(path,HOME,(STORE/'runs').resolve(),lambda data:finish(data,portable=True),selected=selected_record)
    if path.resolve().parent!=PROJECTS.resolve():raise ValueError('只打开本机处理工程副本')
    return finish(json.loads(path.read_bytes()))


def replace_base(doc, new_base, *, ctx, allow_reset=False):
    from project_geometry import replace_base as replace
    return replace(doc,new_base,ctx,allow_reset=allow_reset)


def validate_sky(base,sky):
    def require(condition):
        if not condition:raise ValueError('天空遮罩与当前底图不匹配或文件无效')
    def artifact(value):
        file=Path(value).resolve(strict=True)
        require(file.is_file() and file.is_relative_to((STORE/'runs').resolve()))
    require(sky['target']==base['stamp'] and type(sky['confirmed']) is bool)
    extra=[sky[k] for k in ('terrain','cloud','review_flags') if sky.get(k)]
    for part in (sky,sky['tiff'],*extra):
        artifact(part['path'])
        verify(part)
    require(0<=sky['coverage']<=1 and isinstance(sky['source'],str))
    require(sky['uncertain'] is None or 0<=sky['uncertain']<=1)
    require(all(sky['tiff'][k]==base[k] for k in ('width','height')))
    for matte in (sky['tiff'],*extra):
        require(all(matte[k]==base[k] for k in ('width','height')))
        require(matte['bits']==8 and matte['channels']==1)


def validate(data, *, historic_exports=False):
    defaults=fresh()
    for field in ('sky','use_sky','package','detail','region','extract','fusion','output','ha_mask','ha_draft_dirty','camera_solution','pano_export','export_check'):
        data.setdefault(field,defaults[field])
    if (data.keys()-{'import_summary'}!=fresh().keys() or data['engine']!=BASELINE
            or data['schema']!=fresh()['schema'] or not isinstance(data.get('import_summary',''),str)):
        raise ValueError('工程类型或引擎版本不匹配')
    def require(condition):
        if not condition:raise ValueError('工程内容损坏或引用超出本机处理目录')
    def artifact(value):
        file=Path(value).resolve(strict=True)
        require(file.is_file() and file.is_relative_to((STORE/'runs').resolve()))
    def image(row, *, original=False):
        require(isinstance(row['path'],str) and Path(row['path']).is_absolute())
        signed=row['stamp']
        require(isinstance(signed,list) and len(signed)==3 and signed[0]==row['path']
                and all(type(n) is int and n>=0 for n in signed[1:]))
        require(all(isinstance(row[k],int) and row[k]>0 for k in ('width','height','bits','orientation')))
        require(isinstance(row['icc'],str))
        if original and 'offline' in row:
            require(isinstance(row['offline'],str) and bool(row['offline']))
        elif not original or row.get('enabled',True):
            verify(row)
    def point(pt,row):
        require(len(pt)==2 and all(math.isfinite(v) and 0<=v<=row[k]-1
                for v,k in zip(pt,('width','height'))))
    require(data['export_check'] is None or isinstance(data['export_check'],dict))
    require(data['projection'] in PROJECTIONS and data['overlap'] in ('mean','max') and data['bits'] in (8,16))
    require(all(type(data[k]) is bool for k in ('fusion','extract','use_sky','ha_draft_dirty')))
    opts=data['output']
    require(type(opts.get('background',True)) is bool)
    require(opts['scale'] in range(4) and opts['preset'] in range(5) and type(opts['width']) is int and 0<=opts['width']<=500000)
    require(isinstance(opts['include'],list) and set(opts['include'])<=set('base meteors merge separateHa rgbHa layerOnly sky'.split()))
    if data['region'] is not None:
        x0,y0,x1,y1=data['region']
        require(0<=x0<x1<=data['base']['width'] and 0<=y0<y1<=data['base']['height'])
    for mask in [data['ha_mask'],*((data['sky'] or {}).get(k) for k in ('tiff','terrain','cloud','review_flags'))]:
        if not mask or not mask.get('sampling'):continue
        source=mask['sampling']
        raw=source['original']
        artifact(raw['path'])
        verify(raw)
        require(not raw.get('sampling') and source['factor']>0 and math.isfinite(source['factor']))
        require(len(source['offset'])==2 and all(math.isfinite(v) for v in source['offset']))
    require(all(type(data[k]) is int and 0<=data[k]<=limit for k,limit in [('width',500000),('strength',100),('protect',100)]))
    require(isinstance(data['photos'],list) and isinstance(data['issues'],list))
    for issue in data['issues']:require(isinstance(issue['path'],str) and isinstance(issue['reason'],str))
    for p in data['photos']:
        require(p['role'] in ROLES and isinstance(p['id'],str) and type(p['enabled']) is bool)
        require(p.get('content_role','unclassified') in ('unclassified','sky','mixed','ground'))
        if p.get('group'):
            group=p['group']
            require(isinstance(group,dict) and isinstance(group.get('name'),str) and bool(group['name'].strip()))
            if group.get('anchor_id'):
                require(any(m['id']==group['anchor_id'] and m.get('group')==group for m in data['photos']))
        if 'thumb' in p:artifact(p['thumb'])
        image(p,original=True)
        if p.get('sha256'):
            require(len(p['sha256'])==64 and all(c in '0123456789abcdef' for c in p['sha256']))
        for xy in p.get('samples',[]):point(xy,data['base'])
        for pair in p.get('pairs',[]):
            require(p['role'] in ('ha','meteor') and data['base'])
            point(pair['source'],p)
            point(pair['target'],data['base'])
        require(all(type(p[k]) is int and 0<=p[k]<=limit for k,limit in [('feather',500),('expansion',200),('separation',100)]))
        for c in p['candidates']:
            require(type(c['state']) is int and c['state'] in (0,1,2) and isinstance(c['id'],str))
            require(len(c['polygon'])>=3 and all(len(pt)==2 and all(math.isfinite(v) for v in pt) for pt in c['polygon']))
            if 'landing' in c:require(len(c['landing'])==2 and all(math.isfinite(v) for v in c['landing']))
            if c.get('projection'):
                require(p.get('alignment',{}).get('method') in ('sphere','icrs'))
                check=c['projection'].get('check')
                if check is not None:
                    require(isinstance(check,dict) and check.get('status') in ('verified','corrected','uncertain'))
                    require(p['alignment']['method']=='sphere' and not p['alignment'].get('manual'))
                    require(data['base']['origin']=='external')
                    require(type(check.get('matches',0)) is int and check.get('matches',0)>=0)
                    require(isinstance(check.get('reason',''),str))
                    for key in ('p95','delta_px','cross_px'):
                        if check.get(key) is not None:
                            require(type(check[key]) in (float,int) and math.isfinite(check[key]) and check[key]>=0)
                    if check['status']=='corrected':
                        coeff=check['correction']
                        require(len(coeff)==6 and all(len(x)==2 and all(math.isfinite(v) for v in x) for x in coeff))
                        require(check['matches']>=8 and 0<=check['p95']<=3 and 0<=check['cross_px']<=3
                                and check['delta_px']>3 and 0<=check['fit_max']<=.5)
                for line in c['projection']['outlines']:
                    require(all(len(pt)==2 and all(math.isfinite(v) for v in pt) for pt in line))
        if p.get('alignment'):
            a=p['alignment']
            if a.get('method')=='icrs':
                require(a['source']==p['stamp'] and a['reference']==data['base']['astrometry']['stamp'])
                require(isinstance(a['camera'],dict))
                if a['camera'].get('kind')=='legacy_icrs':
                    require(isinstance(a['camera']['payload'],dict) and a['camera']['size']==[p['width'],p['height']])
                    require(0<=a['roundtrip_max_px']<=2 and a['target']==(data['ha'] or data['base'])['stamp'])
                    continue
                require(a['holdout_stars']>0)
            elif a.get('method')=='sphere':
                require(a['source']==p['stamp'] and isinstance(a['model'],dict) and isinstance(a['identity'],dict))
                require(a['model']['chart']==a['identity']['chart'] and a['holdout_stars']>0)
            else:
                require(len(a['matrix'])==3 and all(len(line)==3 and all(math.isfinite(v) for v in line) for line in a['matrix']))
            require(math.isfinite(a['p95']) and a['target']==(data['ha'] or data['base'])['stamp'])
    for key in ('pano','base','ha','merge'):
        row=data[key]
        if row:
            external=key=='base' and row['origin']=='external'
            image(row,original=external)
            if not external:artifact(row['path'])
            if 'thumb' in row:artifact(row['thumb'])
    reference=(data['base'] or {}).get('astrometry')
    if reference:
        verify(reference)
        require(isinstance(reference['payload'],dict) and reference['image_signature']==data['base']['stamp'])
    if data['camera_solution']:
        solution=data['camera_solution']
        artifact(solution['path'])
        verify(solution)
    for pano in (data['pano'],(data['base'] or {}).get('adopted_pano')):
        if not pano:continue
        artifact(pano['path'])
        image(pano)
        artifact(pano['geometry'])
        if 'geometry_stamp' in pano:require(stamp(pano['geometry'])==pano['geometry_stamp'])
        if 'grid' in pano:
            require(len(pano['grid'])==3 and all(math.isfinite(x) for x in pano['grid']) and pano['grid'][0]>0)
        for angle,points in pano.get('angle_guides',[]):
            require(type(angle) is int and -180<=angle<=180 and len(points)>=2)
            require(all(len(pt)==2 and all(math.isfinite(x) for x in pt) for pt in points))
        if pano.get('frame_origin'):
            origin=pano['frame_origin']
            artifact(origin['geometry'])
            artifact(origin['path'])
            verify(origin)
            require(stamp(origin['geometry'])==origin['geometry_stamp'])
        require(len(pano['native'])==2 and all(type(n) is int and n>0 for n in pano['native']))
        for frame in pano.get('footprints',[]):
            for contour in frame['outlines']:
                require(all(len(pt)==2 and all(math.isfinite(x) for x in pt) for pt in contour))
    if data['base'] and 'adopted_preview' in data['base']:
        base=data['base']
        require(type(base['adopted_preview']) is bool and base['origin']=='pano')
        if base['adopted_preview']:require(base['stamp']==base['adopted_pano']['stamp'])
    if data['ha_mask']:
        mask=data['ha_mask']
        image(mask)
        require(mask['target']==data['base']['stamp'] and mask['channels']==1 and mask['bits'] in (8,16))
        require(all(mask[k]==data['base'][k] for k in ('width','height')))
    if data['ha']:
        artifact(data['ha']['emission'])
        for metric in data['ha']['info'].values():
            require(math.isfinite(metric['ratio']) and (metric['p95'] is None or math.isfinite(metric['p95'])))
            if metric.get('signal'):artifact(metric['signal'])
    if data['detail']:
        require(data['pano'] and len(data['detail']['box'])==4)
        artifact(data['detail']['path'])
        image(data['detail'])
    if data['sky']:validate_sky(data['base'],data['sky'])
    require(not data['use_sky'] or (data['sky'] and data['sky']['confirmed']))
    if data['package']:
        offline=data['package'].get('offline',[])
        require(isinstance(offline,list) and (not offline or data['package'].get('source')
                or data['package'].get('source_unavailable') is True))
        for row in offline:
            require(isinstance(row,dict) and isinstance(row.get('path'),str) and row.get('role') in ROLES
                    and type(row.get('enabled')) is bool and 'legacy_id' in row)
        for field in ('source','output'):
            part=data['package'].get(field)
            if part:
                artifact(part['path'])
                verify(part)
    if data['merge']:
        if data['merge'].get('sky_stamp') or data['merge'].get('method')=='sphere':
            require(data['sky'] and data['sky']['confirmed'] and data['merge']['sky_stamp']==data['sky']['stamp'])
        for key in ('layer','mask'):
            row=data['merge'][key]
            artifact(row['path'])
            image(row)
        keys={p['id']+'/'+c['id'] for p in selected(data,'meteor') for c in p['candidates'] if c['state']==1}
        for run in data['merge']['ranges']:
            require(run['id'] in keys)
            require(run['canvas_status'] in ('inside','clipped') or
                    (run['canvas_status'] in ('outside','unknown') and run.get('skipped') in
                     ('outside','blocked','empty','no_signal','invalid')))
    for output in ('export','pano_export'):
        record=data[output]
        if not record:continue
        destination=Path(record['directory']).resolve()
        require(len(destination.name)==32 and all(c in '0123456789abcdef' for c in destination.name))
        require(historic_exports or destination.parent==(STORE/'exports').resolve() or record.get('custom') is True)
        if historic_exports and not (destination/'manifest.json').is_file():
            require(isinstance(record['files'],list))
            manifest=record
        elif not (destination/'manifest.json').is_file():
            data[output]=None
            continue
        else:
            manifest=json.loads((destination/'manifest.json').read_bytes())
            # Older .mcproj packs rewrote only the preview path inside the export stamp.
            # Accept that relocation only for a verified attachment with identical metadata.
            if output=='pano_export' and isinstance(manifest.get('source'),list):
                old=manifest['source']
                current=record.get('source')
                if (isinstance(current,list) and len(old)==len(current)==3 and isinstance(current[0],str)
                        and current[1:]==old[1:]
                        and old!=current and Path(current[0]).is_relative_to((STORE/'runs').resolve())):
                    artifact(current[0])
                    require(stamp(current[0])==current)
                    manifest['source']=current
            require(record==dict(manifest,directory=str(destination)))
        for item in manifest['files']:
            require(isinstance(item['path'],str) and Path(item['path']).name==item['path'] and item['bits'] in (8,16))
    return data


def read_result(folder):
    result=json.loads((folder/'result.json').read_bytes())
    if 'error' in result:raise ValueError(result['error'])
    return result


def file_identity(path):
    info=path.stat()
    return [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns]


def delivery_identity(stage,items):
    """Fast commit guard for files already hashed in the worker."""
    names={'manifest.json',*(item['path'] for item in items)}
    if (not stage.is_dir() or stage.resolve()!=stage or
            {p.name for p in stage.iterdir()}!=names):
        raise ValueError('交付暂存目录内容发生变化，已停止发布')
    identities={}
    for name in names:
        path=stage/name
        if Path(name).name!=name or not path.is_file() or path.resolve()!=path:
            raise ValueError('交付文件不可用')
        identities[name]=file_identity(path)
    return identities


# Strong references also cover cancelled jobs detached by a project switch.
_children=set()


def track(process):
    _children.difference_update({p for p in _children if p.poll() is not None})
    _children.add(process)


def drain(timeout=1.5):
    import time
    deadline=time.monotonic()+timeout
    for child in tuple(_children):
        try:
            child.wait(max(0,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(2)
        finally:
            _children.discard(child)


class Job:
    def __init__(self,kind,doc,**args):
        self.kind=kind
        self.legacy_target=args.pop('legacy_target',None)
        self.automatic=args.pop('automatic',False)
        from preferences import read
        prefs=read()
        if kind=='scan':args.setdefault('classify_images',False)
        self.new_project=args.pop('new_project',False)
        self.destination=Path(args.pop('destination',None) or STORE/'exports').resolve()
        self.custom=self.destination!=(STORE/'exports').resolve()
        if self.new_project:doc=fresh()
        self.editing_sky=kind=='sky' and bool(args.get('strokes'))
        self.id=uuid.uuid4().hex
        self.folder=WORK/self.id
        self.folder.mkdir(parents=True)
        self.delivery_temp=None
        self.retain_temp=False
        request=dict(kind=kind,doc=doc,args=args)
        if kind in ('pano_export','export'):
            # Keep the worker's output on its final volume. Only this job may
            # publish it, after the worker has closed all handles and rechecked inputs.
            if not self.custom or kind=='export':
                self.destination.mkdir(parents=True,exist_ok=True)
            if kind=='export':
                (STORE/'runs').mkdir(parents=True,exist_ok=True)
            if kind=='pano_export' or self.destination.stat().st_dev!=(STORE/'runs').stat().st_dev:
                # Explicit cleanup only. Keep an externally modified stage untouched.
                self.delivery_temp=TemporaryDirectory(dir=self.destination,prefix=f'.{self.id}-',suffix='.partial',delete=False)
                request['delivery_root']=self.delivery_temp.name
        try:
            self._start(request,prefs)
        except Exception:
            self._cleanup_delivery()
            raise

    def _start(self,request,prefs):
        from preferences import configure,worker_limit
        import time
        request['launched']=time.time()
        write_json(self.folder/'request.json',request)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',TEMP=str(self.folder),
                 TMP=str(self.folder),METEOR_CACHE_ROOT=str(WORK/'backend'),
                 METEOR_CONFIG_HOME=configure(self.folder,prefs),METEOR_PROJECT_DATA=str(self.folder/'data'),
                 OMP_NUM_THREADS=str(worker_limit(prefs)),OPENBLAS_NUM_THREADS='1')
        tools=ENGINE.parent/'DevTools' if ENGINE.name=='engine' else Path(env.get('AI_STUDIO_DEVTOOLS',ROOT.parent/'DevTools'))
        env['HUGIN_BIN']=str(tools/'Hugin/2026.0.0/Hugin/bin')
        flags=subprocess.CREATE_NO_WINDOW
        if self.kind in ('intake_classify','sky_auto'):
            flags|=subprocess.BELOW_NORMAL_PRIORITY_CLASS
            env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        self.cancelled=False
        with (self.folder/'run.log').open('wb') as log:
            self.process=subprocess.Popen([str(Path(sys.executable).with_name('python.exe')),
                '-I','-B','-X','utf8','-u',str(ROOT/'desktop'/'processing_worker.py')],
                cwd=self.folder,env=env,creationflags=flags,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        track(self.process)

    def cancel(self):
        (self.folder/'cancel').touch()
        self.cancelled=True

    def progress(self):
        try:return json.loads((self.folder/'status.json').read_bytes())
        except (OSError,ValueError):return JOBS[self.kind]

    def finish(self):
        if self.process.poll() is None:return None
        try:
            return self._publish_result()
        finally:
            self._cleanup_delivery()

    def _cleanup_delivery(self):
        if self.delivery_temp is None:return
        if self.retain_temp:
            self._cleanup_warning(self.delivery_temp.name,'交付内容发生变化，已保留现场')
            return
        try:
            self.delivery_temp.cleanup()
        except OSError as exc:
            self._cleanup_warning(self.delivery_temp.name,exc)

    def _cleanup_warning(self,path,error):
        # A cleanup failure cannot change a committed delivery or mask cancellation.
        try:
            with (self.folder/'run.log').open('a',encoding='utf8') as log:
                print('未能清理交付暂存目录',path,error,file=log)
        except OSError:
            pass

    def _publish_result(self):
        if self.cancelled:raise InterruptedError('已取消，本次结果未采用')
        try:result=read_result(self.folder)
        except FileNotFoundError:
            raise RuntimeError(f'计算进程异常退出 {self.process.returncode}，参见 {self.folder}/run.log')
        if self.process.returncode:raise RuntimeError('计算进程异常退出')
        if self.new_project and not result['photos']:
            raise ValueError(result['issues'][0]['reason'] if result['issues'] else '没有可用的素材，已保留当前工程')
        # Publish exports only after this exact job has completed without cancellation.
        if self.kind in ('export','pano_export'):
            stage=(Path(self.delivery_temp.name) if self.delivery_temp else STORE/'runs'/self.id)/'ready'
            destination=self.destination/self.id
            destination.parent.mkdir(parents=True,exist_ok=True)
            self.retain_temp=True
            expected=json.loads((self.folder/'verified.json').read_bytes())
            if delivery_identity(stage,result[self.kind]['files'])!=expected:
                raise ValueError('交付文件在校验后发生变化，已停止发布')
            self.retain_temp=False
            if self.custom:
                result[self.kind]['custom']=True
                write_json(stage/'manifest.json',result[self.kind])
            if destination.exists():
                raise FileExistsError('交付目录已存在，请重新导出')
            if self.kind=='export':
                import project_resume
                # Writing the custom flag changed only the manifest. Keep the
                # worker's original file identities for the committed layers.
                if self.custom:
                    expected['manifest.json']=file_identity(stage/'manifest.json')
                with project_resume.publication(self.folder,destination,expected):
                    if delivery_identity(stage,result['export']['files'])!=expected:
                        self.retain_temp=True
                        raise ValueError('交付文件在发布前发生变化')
                    stage.rename(destination)
            else:
                stage.rename(destination)
            result[self.kind]['directory']=str(destination)
            if self.kind=='export' and self.delivery_temp:
                self._release_checkpoint(result['export']['files'])
        return result

    def _release_checkpoint(self,published):
        # Preserve resume data until a verified cross-volume copy is committed.
        # Only retire files recorded by this worker, never walk a user directory.
        ready=STORE/'runs'/self.id/'ready'
        try:
            files=json.loads((self.folder/'transferred.json').read_bytes())
            expected={'manifest.json',*(item['path'] for item in published)}
            if (not isinstance(files,dict) or set(files)!=expected or
                    not ready.is_dir() or ready.resolve()!=ready or
                    any(Path(name).name!=name or (ready/name).resolve()!=ready/name or stamp(ready/name)!=identity
                        for name,identity in files.items())):
                self._cleanup_warning(ready,'断点文件发生变化，已保留')
                return
            for name in files:
                (ready/name).unlink()
            ready.rmdir()
        except (OSError,ValueError,RuntimeError) as exc:
            self._cleanup_warning(ready,exc)

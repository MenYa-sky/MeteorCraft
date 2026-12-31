"""Durable, bounded recovery generations with content-addressed attachments."""
from contextlib import contextmanager
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path
import re
import shutil
from threading import Lock
from uuid import uuid4

from project_package import DIGEST, LIMIT, ProjectLock, _copy, _plain, _reference_strings, signature

INDEX='mc-lab-recovery-index-86'
FORMAT='mc-lab-recovery-record-86'
MAX_BYTES=1_000_000_000
GENERATIONS=3
TOKEN=re.compile(r'[a-f0-9]{32}')
RECORD=re.compile(r'(?:[a-f0-9]{32}|[a-f0-9]{64})\.record')
BLOB=re.compile(r'[a-f0-9]{64}\.blob')
PART=re.compile(r'\.[a-f0-9]{32}\.part')
LEGACY='mc-lab-recovery-82'
_STORAGE_LOCK=Lock()


@contextmanager
def _storage(home):
    # Serialize work in this process while preserving the cross-process writer lock.
    with _STORAGE_LOCK,ProjectLock(home/'asset-storage'):
        yield


def read_json(path):
    if _plain(path).st_size>LIMIT:
        raise ValueError('恢复清单超出大小限制')
    from project_package import _unique
    return json.loads(path.read_bytes(),object_pairs_hook=_unique)


def _write(path,data, *, budget=LIMIT):
    from processing import write_json
    buffer=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
    if len(buffer)>min(LIMIT,budget,shutil.disk_usage(path.parent).free):
        raise ValueError('恢复清单超出大小限制')
    write_json(path,data,durable=True,compact=True)


def _directory(path):
    path.mkdir(parents=True,exist_ok=True)
    if not path.is_dir() or path.resolve()!=path or getattr(path.lstat(),'st_file_attributes',0)&0x400:
        raise ValueError('恢复目录不能通过链接或目录联接')
    return path


def _generations(record):
    values=record.get('generations')
    if record.get('format')!=INDEX or not isinstance(values,list) or not 1<=len(values)<=GENERATIONS:
        raise ValueError('恢复索引无效')
    if not all(isinstance(name,str) and RECORD.fullmatch(name) for name in values):
        raise ValueError('恢复清单名称无效')
    return values


def _indexes(home):
    return (path for path in home.glob('*.json') if TOKEN.fullmatch(path.stem))


def _collect(home,objects):
    """Drop only unreferenced files allocated by this store under its writer lock."""
    referenced=set()
    for path in _indexes(home):
        try:
            index=read_json(path)
            if index.get('format')==INDEX:
                referenced.update(_generations(index))
        except (OSError,ValueError,AttributeError):
            continue
    blobs=set()
    for name in referenced:
        try:
            assets=read_json(objects/name)['assets']
            blobs.update(asset['sha256']+'.blob' for asset in assets.values())
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            continue
    deprecated=lambda name: ((RECORD.fullmatch(name) and name not in referenced) or
        (BLOB.fullmatch(name) and name not in blobs) or PART.fullmatch(name)
        or (name.endswith('.tmp') and TOKEN.fullmatch(name.split('.')[0])))
    size=0
    for path in objects.iterdir():
        if deprecated(path.name):
            try:
                _plain(path)
                path.unlink()
                continue
            except (OSError,ValueError):
                pass
        try:
            size+=_plain(path).st_size
        except (OSError,ValueError):
            pass
    return size


def collect_retired(home):
    try:
        objects=home/'objects'
        if objects.is_dir() and objects.resolve()==objects:
            with _storage(home):
                _collect(home,objects)
    except (OSError,ValueError):
        # An active writer also sweeps after publishing; a later session can retry.
        pass


def _file_key(info):
    # Windows reports different creation/metadata timestamps for path stat and fstat.
    # Use the extra field only between path observations and for the per-run digest cache.
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)


def _material_hashes(doc,known):
    from processing import source_path
    observed={}
    for photo in doc['photos']:
        if photo.get('sha256') or photo.get('offline'):
            continue
        try:
            path=source_path(photo)
            key=_file_key(_plain(path))
            fingerprint=known.get(key)
            if not fingerprint:
                with path.open('rb') as source:
                    if _file_key(os.fstat(source.fileno()))[:4]!=key[:4]:
                        continue
                    fingerprint=file_digest(source,'sha256').hexdigest()
                if _file_key(_plain(path))!=key:
                    continue
                source_path(photo)
            photo['sha256']=fingerprint
            observed[key]=fingerprint
        except (OSError,ValueError):
            continue
    known.clear()
    known.update(observed)


def _attachment_paths(doc,runs):
    explicit={row['path'] for row in (doc.get('ha_mask'),(doc.get('base') or {}).get('astrometry'),
        ((doc.get('ha') or {}).get('settings') or {}).get('mask')) if row}
    originals={row['path'] for row in doc['photos']}
    base=doc.get('base')
    if base and base.get('origin')=='external':
        originals.add(base['path'])
    for value in dict.fromkeys(_reference_strings(doc)):
        candidate=Path(value)
        if (candidate.is_absolute() and value not in originals
                and (value in explicit or candidate.is_relative_to(runs))):
            yield value


def _signed_references(value):
    if isinstance(value,dict):
        for part in value.values():
            yield from _signed_references(part)
    elif isinstance(value,list):
        if len(value)==3 and isinstance(value[0],str) and all(type(n) is int for n in value[1:]):
            yield tuple(value)
        else:
            for part in value:
                yield from _signed_references(part)


def _attachment(path,objects,known,budget,expected):
    path=Path(path)
    info=_plain(path)
    if expected and (info.st_size,info.st_mtime_ns) not in expected:
        return None,0
    key=_file_key(info)
    digest=known.get(key)
    if digest:
        blob=objects/(digest+'.blob')
        try:
            if _plain(blob).st_size==info.st_size:
                return dict(size=info.st_size,mtime_ns=info.st_mtime_ns,sha256=digest),0
        except FileNotFoundError:
            pass
    if info.st_size>budget:
        return None,0
    partial=objects/('.'+uuid4().hex+'.part')
    try:
        with path.open('rb') as source,partial.open('xb') as dest:
            if _file_key(os.fstat(source.fileno()))[:4]!=key[:4]:
                raise ValueError('恢复附件在读取期间已变化')
            digest=_copy(source,dest)
            dest.flush()
            os.fsync(dest.fileno())
        if _file_key(_plain(path))!=key or partial.stat().st_size!=info.st_size:
            raise ValueError('恢复附件在读取期间已变化')
        blob=objects/(digest+'.blob')
        published=0
        if not blob.exists():
            partial.replace(blob)
            published=info.st_size
        else:
            if _plain(blob).st_size!=info.st_size:
                raise ValueError('恢复附件校验失败')
            with blob.open('rb') as source:
                old_digest=file_digest(source,'sha256').hexdigest()
            if old_digest!=digest:
                partial.replace(blob)
        known[key]=digest
        return dict(size=info.st_size,mtime_ns=info.st_mtime_ns,sha256=digest),published
    finally:
        partial.unlink(missing_ok=True)


def _record_name(record):
    payload=json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
    return sha256(payload).hexdigest()+'.record'


def capture(path, payload, source, scope, runs, material_hashes, asset_hashes, publish):
    """Stage all bytes off the UI thread. The caller fences the final index replacement."""
    home=_directory(path.parent)
    document=json.loads(payload)
    document['detail']=None
    document['export_check']=None
    _material_hashes(document,material_hashes)
    with _storage(home):
        objects=_directory(home/'objects')
        used=_collect(home,objects)
        budget=MAX_BYTES-used-3*len(payload)-32_768
        if budget<0 or min(shutil.disk_usage(objects).free,MAX_BYTES-used)<len(payload)+32_768:
            raise ValueError('恢复空间不足，已保留上一份完整副本')
        assets={}
        current={}
        signed={}
        for value,size,mtime in _signed_references(document):
            signed.setdefault(value,set()).add((size,mtime))
        for raw in _attachment_paths(document,runs):
            path_object=Path(raw)
            if path_object.is_dir():
                continue
            try:
                info,size=_attachment(raw,objects,asset_hashes,min(budget,shutil.disk_usage(objects).free),
                                      signed.get(raw))
                if info:
                    assets[raw]=info
                    current[_file_key(_plain(path_object))]=info['sha256']
                    budget-=size
            except (OSError,ValueError):
                continue
        asset_hashes.clear()
        asset_hashes.update(current)
        record=dict(format=FORMAT,document=document,assets=assets,source=source,task_scope=scope,nonce=uuid4().hex,snapshot=sha256(payload).hexdigest())
        name=_record_name(record)
        _write(objects/name,record,budget=budget+3*len(payload))
        try:
            previous=_generations(read_json(path))
        except (OSError,ValueError,AttributeError):
            previous=[]
        index=dict(format=INDEX,source=source,task_scope=scope,generations=[name,*previous][:GENERATIONS])
        published=publish(lambda:_write(path,index))
        _collect(home,objects)
        return published


def source_record(path, baseline=None):
    path=Path(path)
    identity,digest=baseline if baseline is not None else signature(path)
    return dict(path=str(path),identity=list(identity),sha256=digest.hex())


def source_state(source):
    if isinstance(source,list) and source and isinstance(source[0],str):
        from processing import stamp
        path=Path(source[0])
        try:
            return 'unchanged' if stamp(path)==source else 'modified'
        except (OSError,ValueError):
            return 'missing'
    if not isinstance(source,dict) or not isinstance(source.get('path'),str):
        return 'unsaved'
    path=Path(source['path'])
    expected=source.get('identity')
    digest=source.get('sha256')
    try:
        observed=source_record(path)
        return 'unchanged' if observed==source else 'modified'
    except FileNotFoundError:
        pass
    except (OSError,ValueError):
        return 'modified'
    if isinstance(expected,list) and len(expected)==4 and path.parent.is_dir():
        try:
            for candidate in path.parent.iterdir():
                if candidate.suffix.lower()!=path.suffix.lower():
                    continue
                try:
                    info=_plain(candidate)
                    if [info.st_dev,info.st_ino]==expected[:2] and source_record(candidate)['sha256']==digest:
                        return 'moved'
                except (OSError,ValueError):
                    continue
        except OSError:
            pass
    return 'missing'


def saving(path,target,baseline,payload):
    """A crash after rename must not advertise a fully saved generation as unsaved."""
    if not path.exists():return
    with _storage(path.parent):
        index=read_json(path)
        latest=_generations(index)[0]
        record=read_json(path.parent/'objects'/latest)
        if record.get('snapshot')!=sha256(payload).hexdigest():return
        index['publishing']=dict(record=latest,target=source_record(target,baseline))
        _write(path,index)


def metadata(path):
    record=read_json(path)
    if record.get('format')==INDEX:
        latest=_generations(record)[0]
        intent=record.get('publishing') or {}
        if (intent.get('record')==latest and source_state(intent.get('target'))=='unchanged'):
            raise ValueError('此副本已完整保存')
    return record.get('source',record.get('project')),record.get('task_scope')


def _degrade(doc,unavailable):
    from processing import changed

    def affected(value):
        return any(item in unavailable for item in _reference_strings(value))

    def drop(key):
        if doc.get(key) and affected(doc[key]):
            doc[key]=None
            return True
        return False

    if not unavailable:
        return doc
    for row in [*doc['photos'],*(doc.get(key) for key in ('pano','base','ha','merge','sky'))]:
        if row and row.get('thumb') in unavailable:
            row.pop('thumb')
    pano=doc.get('pano')
    base=doc.get('base')
    if pano:
        origin=pano.get('frame_origin')
        if origin and origin.get('thumb') in unavailable:
            origin.pop('thumb')
    if base:
        adopted=base.get('adopted_pano')
        if adopted and adopted.get('thumb') in unavailable:
            adopted.pop('thumb')
    drop('camera_solution')
    if doc.get('pano') and affected(doc['pano']):
        doc['pano']=doc['detail']=None
    if base and base.get('origin')!='external' and affected(base):
        changed(doc,'base')
    elif base and affected(base.get('astrometry')):
        base.pop('astrometry',None)
        for photo in doc['photos']:
            if (photo.get('alignment') or {}).get('method') in ('sphere','icrs'):
                photo.pop('alignment',None)
                for item in photo['candidates']:
                    item.pop('projection',None)
        doc['merge']=None
    if drop('sky'):
        doc['use_sky']=False
        doc['merge']=None
        doc['ha_draft_dirty']=True
    if drop('ha_mask'):
        doc['ha_draft_dirty']=True
    if doc.get('ha') and affected(doc['ha']):
        changed(doc,'ha')
    drop('merge')
    drop('detail')
    package=doc.get('package')
    if package:
        for field in ('source','output'):
            if package.get(field) and affected(package[field]):
                package[field]=None
                if field=='source':
                    package['source_unavailable']=True
    doc['issues'].append(dict(path='恢复副本',reason=f'{len(unavailable)} 个恢复附件缺失或损坏，相关预览或结果需要重建'))
    return doc


def _destination_name(index,raw):
    suffix=Path(raw).suffix.lower()
    if not re.fullmatch(r'\.[a-z0-9]{1,9}',suffix):
        suffix=''
    return str(index)+suffix


def _unpack(record,objects,runs,folder):
    if record.get('format')!=FORMAT:
        raise ValueError('恢复清单版本无效')
    observed=record['document']
    paths,stamps={},{}
    expected=set(_attachment_paths(observed,runs))
    assets=record['assets']
    if not isinstance(assets,dict) or not assets.keys()<=expected:
        raise ValueError('恢复附件引用无效')
    unavailable=set(expected)
    for raw in expected-assets.keys():
        if Path(raw).is_dir():
            unavailable.discard(raw)
    for index,(raw,info) in enumerate(assets.items()):
        digest=info['sha256']
        size,mtime=info['size'],info['mtime_ns']
        if (not isinstance(digest,str) or not DIGEST.fullmatch(digest) or type(size) is not int
                or not 0<=size<=MAX_BYTES or type(mtime) is not int or not 0<=mtime<10**19):
            raise ValueError('恢复附件记录无效')
        blob=objects/(digest+'.blob')
        target=folder/_destination_name(index,raw)
        try:
            if _plain(blob).st_size!=size:
                continue
        except (FileNotFoundError,ValueError):
            continue
        try:
            folder.mkdir(parents=True,exist_ok=True)
            with blob.open('rb') as source,target.open('xb') as dest:
                check=_copy(source,dest)
            if check!=digest or target.stat().st_size!=size:
                target.unlink()
                continue
            os.utime(target,ns=(mtime,mtime))
            actual=target.stat()
        except OSError as exc:
            raise OSError('无法写入恢复附件，已保留原恢复副本') from exc
        unavailable.discard(raw)
        paths[raw]=str(target)
        stamps[(raw,size,mtime)]=[str(target),actual.st_size,actual.st_mtime_ns]
    from project_geometry import rebind_state
    return rebind_state(_degrade(observed,unavailable),paths,stamps)


def load_document(path,home,runs,finish,*,selected=None):
    if path.absolute().parent!=home.absolute() or path.suffix!='.json':
        raise ValueError('只打开本机恢复副本')
    index=read_json(path)
    if index.get('format')!=INDEX:
        doc=index['document'] if index.get('format')==LEGACY else index
        unavailable={raw for raw in _attachment_paths(doc,runs) if not Path(raw).exists()}
        if selected is not None:selected.update(source=index.get('source',index.get('project')),scope=index.get('task_scope'))
        return finish(_degrade(doc,unavailable))
    objects=home/'objects'
    error=None
    with _storage(home):
        for generation,name in enumerate(_generations(index)):
            folder=runs/uuid4().hex
            try:
                record=read_json(objects/name)
                if len(name)==71 and name!=_record_name(record):
                    raise ValueError('恢复清单内容损坏')
                document=finish(_unpack(record,objects,runs,folder))
                if selected is not None:selected.update(source=record.get('source'),scope=record.get('task_scope'))
                if generation:
                    document['issues'].append(dict(path='恢复副本',reason='最新恢复清单不可用，已打开较早的完整副本'))
                return document
            except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError,OverflowError) as exc:
                error=exc
                if folder.is_dir():
                    # Only clean the unpublished, per-generation extraction.
                    for child in folder.iterdir():
                        child.unlink()
                    folder.rmdir()
                if isinstance(exc,OSError) and not isinstance(exc,FileNotFoundError):raise
    raise ValueError('没有完整的恢复清单') from error

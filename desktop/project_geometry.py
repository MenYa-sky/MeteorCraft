"""Transfer state only when image identity or a shared panorama grid is established."""

from base64 import b64decode
from copy import deepcopy
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
from uuid import uuid4

from project_package import map_references


def digest(path):
    with Path(path).open('rb') as source:
        return file_digest(source,'sha256').hexdigest()


def _remap_ha_keys(old, new):
    import ha_registration
    before, after = old.get('ha'), new.get('ha')
    if not before or not after:
        return
    old_rows={row['id']: row for row in old['photos']}
    new_rows={row['id']: row for row in new['photos']}
    if before.get('draft_key') and before['draft_key']==ha_registration.draft_key(old):
        after['draft_key']=ha_registration.draft_key(new)
    for key, info in before['info'].items():
        if (key in old_rows and key in new_rows and info.get('model_key')
                and info['model_key']==ha_registration.model_key(old,old_rows[key])):
            after['info'][key]['model_key']=ha_registration.model_key(new,new_rows[key])


def rebind_state(doc, paths, stamps):
    rebound=map_references(doc,paths,stamps)
    _remap_ha_keys(doc,rebound)
    return rebound


def _rebind_geometry(data, source_stamps, moves, preview=None):
    magic=b'MeteorCraft-sky-v1 '
    if data.startswith(magic):
        header, payload, remainder=data.split(b'\n',2)
        current=json.loads(header[len(magic):])
        actual=current['sources']
        if source_stamps is not None and actual!=source_stamps:
            raise ValueError('原生拼接的原片顺序与工程不符')
        rebound=[list(moves.get(tuple(stamp),stamp)) for stamp in actual]
        if rebound==actual:
            return data
        if len({Path(row[0]) for row in rebound})!=len(rebound):
            raise ValueError('原生全景不允许两个独立原片指向同一文件')
        if sha256(b64decode(payload,validate=True)).hexdigest()!=current['model']:
            raise ValueError('已保存的原生拼接模型摘要不符')
        if not preview or sha256(Path(preview).read_bytes()).hexdigest()!=current['preview']:
            raise ValueError('已保存的拼接原始预览摘要不符')
        current['sources']=rebound
        header=json.dumps(current,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
        return magic+header+b'\n'+payload+b'\n'+remainder

    pattern=re.compile(rb'(?m)^(i [^\r\n]*? n")([^"\r\n]+)(")')
    replacements={Path(old[0]): Path(new[0]) for old,new in moves.items()}
    if source_stamps is not None and len(pattern.findall(data))!=len(source_stamps):
        raise ValueError('拼接文件与保存的原片数量不符')
    order=iter(source_stamps or ())
    seen=set()
    def replace(match):
        expected=next(order,None)
        for codec in ('utf-8','mbcs'):
            try:
                path=Path(match[2].decode(codec))
            except (UnicodeError,LookupError):
                continue
            if (expected is not None and path==Path(expected[0])) or path in replacements:
                break
        else:
            return match[0]
        if expected is not None and path!=Path(expected[0]):
            raise ValueError('拼接文件的原片顺序与工程不符')
        if path not in replacements:
            return match[0]
        seen.add(path)
        return match[1]+replacements[path].as_posix().encode('utf-8')+match[3]
    result=pattern.sub(replace,data)
    if source_stamps is not None:
        required={Path(row[0]) for row in source_stamps}&replacements.keys()
        if not required<=seen:
            raise ValueError('无法验证 Hugin 工程中的原片路径')
    return result


def rebind_materials(doc, moves):
    """Rebind all verified source signatures and their path-bound geometry as one change."""
    from processing import STORE,stamp,verify

    moves={tuple(old): list(new) for old,new in moves.items()}
    paths={old[0]: new[0] for old,new in moves.items()}
    known={row['id']:row for row in doc['photos']}
    jobs={}
    def add(row):
        if not row:return
        origin=row.get('frame_origin')
        if origin:add(origin)
        sources=[known[key]['stamp'] for key in row['sources']]
        if any(tuple(source) in moves for source in sources):
            jobs[row['geometry']]=dict(signed=row.get('geometry_stamp'), sources=sources,
                                       preview=verify(origin or row))
    add(doc.get('pano'))
    base=doc.get('base') or {}
    add(base.get('adopted_pano'))
    solution=doc.get('camera_solution')
    if solution and any(tuple(source) in moves for source in solution['sources']):
        jobs[solution['path']]=dict(signed=solution['stamp'], sources=solution['sources'], preview=None)
    new_dir=STORE/'runs'/uuid4().hex
    prepared=[]
    for value, job in jobs.items():
        file=Path(value)
        observed=stamp(file)
        if job['signed'] and observed!=job['signed']:
            raise ValueError('工程拼接几何已变化')
        if not file.resolve().is_relative_to((STORE/'runs').resolve()):
            raise ValueError('工程拼接几何不在处理目录')
        old=file.read_bytes()
        new=_rebind_geometry(old,job['sources'],moves,job['preview'])
        if observed!=stamp(file):
            raise ValueError('读取期间拼接几何已变化')
        if new!=old:
            prepared.append((file,observed,new))
    for index, (file, observed, new) in enumerate(prepared):
        new_dir.mkdir(parents=True,exist_ok=True)
        destination=new_dir/(str(index)+file.suffix)
        with destination.open('xb') as output:output.write(new)
        new_stamp=stamp(destination)
        paths[str(file)]=str(destination)
        moves[tuple(observed)]=new_stamp
    return rebind_state(doc,paths,moves)


def _affected(doc):
    rows=[Path(row['path']).name for row in doc['photos']
          if row.get('alignment') or row.get('pairs') or row.get('samples')
          or any(c.get('projection') or c.get('landing') for c in row['candidates'])]
    rows.extend(label for key,label in [('sky','天空遮罩'),('ha_mask','Hα 遮罩'),
                ('ha','Hα 融合'),('merge','流星合成'),('region','Hα 范围')]
                if doc.get(key))
    return list(dict.fromkeys(rows))


def _geometry(old, new, ctx):
    if old.get('origin')!='pano' or new.get('origin')!='pano':
        return None
    a,b=old.get('adopted_pano'),new.get('adopted_pano')
    if not a or not b or a['sources']!=b['sources']:
        return None
    signatures=[ctx.stamp(row['geometry']) for row in (a,b)]
    if any(row.get('geometry_stamp', observed)!=observed for row,observed in zip((a,b),signatures)):
        raise ValueError('已采用底图的拼接几何发生变化')
    content=Path(b['geometry']).read_bytes()
    if signatures[0]!=signatures[1]:
        before=Path(a['geometry']).read_bytes()
        if before!=content:
            from meteor_align import desktop_framing
            raw,source=desktop_framing.unpack(before)
            after,target=desktop_framing.unpack(content)
            if raw!=after or any(spec and not spec.get('continuous') for spec in (source,target)):
                return None
            # A heading shift on a cylindrical projection, zoom, offsets and
            # crop form a similarity. Do not approximate a new viewing axis.
            if any(spec and any(spec['values'][key] for key in ('pitch','roll','rotation'))
                   for spec in (source,target)):
                return None
            content=(before,content)
    if any(ctx.stamp(row['geometry'])!=observed for row,observed in zip((a,b),signatures)):
        raise ValueError('读取期间拼接几何已变化')
    return content


def _grid(old, new, composition):
    from meteor_align import target_sky
    old_size=(old['width'],old['height'])
    new_size=(new['width'],new['height'])
    if isinstance(composition,tuple):
        from meteor_align import desktop_framing
        def angular(data,size):
            raw,spec=desktop_framing.unpack(data)
            chart=spec['target'] if spec else desktop_framing.raw_chart(raw)
            pitch,offset=target_sky.coordinates(data,size)
            origin=(offset-chart['center'])/chart['scale']
            origin[0]-=math.radians(spec['values']['yaw']) if spec else 0
            return pitch/chart['scale'],origin
        old_pitch,old_offset=angular(composition[0],old_size)
        new_pitch,new_offset=angular(composition[1],new_size)
    else:
        old_pitch,old_offset=target_sky.coordinates(composition,old_size)
        new_pitch,new_offset=target_sky.coordinates(composition,new_size)
    factor=float(old_pitch/new_pitch)
    offset=(old_offset-new_offset)/new_pitch
    if not math.isfinite(factor) or factor<=0 or not all(map(math.isfinite,offset)):
        raise ValueError('新底图像素网格无效')
    return factor, tuple(map(float,offset))


def _filter_mask(part, new, ctx, factor, offset, label):
    import numpy as np
    import tifffile
    prior=part.get('sampling')
    if prior:
        # Repeated framing must not repeatedly blur or erode a reviewed mask.
        offset=[v*factor+o for v,o in zip(prior['offset'],offset)]
        factor*=prior['factor']
        part=prior['original']
    source=ctx.verify(part)
    size=(new['width'],new['height'])
    required=(part['width']*part['height'] + size[0]*size[1]) * 2 + 1_000_000
    ctx.space(required)
    ctx.check()
    pixels=tifffile.imread(source)
    if pixels.ndim!=2 or str(pixels.dtype) not in ('uint8','uint16'):
        raise ValueError('遮罩像素格式无法迁移')
    x,y=(np.floor((np.arange(n)-origin)/factor+.5).astype(np.int64) for n,origin in zip(size,offset))
    rows=np.flatnonzero((y>=0)&(y<pixels.shape[0]))
    cols=np.flatnonzero((x>=0)&(x<pixels.shape[1]))
    mask=np.zeros(size[::-1],dtype=pixels.dtype)
    for group in np.array_split(rows,max(1,len(rows)//256)):
        ctx.check()
        mask[np.ix_(group,cols)]=pixels[np.ix_(y[group],x[cols])]
    path=ctx.out/(label+'.tif')
    tifffile.imwrite(path,mask,photometric='minisblack',metadata=None)
    ctx.verify(part)
    description=ctx.describe(path)
    description['sampling']=dict(original=deepcopy(part),factor=factor,offset=offset)
    return description,mask


def _move_masks(before, work, new, ctx, factor, offset):
    from PIL import Image
    import numpy as np
    original=before.get('sky')
    if original:
        tiff,pixels=_filter_mask(original['tiff'],new,ctx,factor,offset,'migrated-sky')
        path=ctx.out/'migrated-sky.png'
        Image.fromarray(pixels).save(path)
        moved=work['sky']
        moved.update(path=str(path),stamp=ctx.stamp(path),target=new['stamp'],tiff=tiff,
                     coverage=float(pixels.mean()/255))
        for key in ('terrain','cloud','review_flags'):
            if original.get(key):
                moved[key],filtered= _filter_mask(original[key],new,ctx,factor,offset,'migrated-'+key)
                if key=='review_flags':moved['uncertain']=float(np.count_nonzero(filtered)/filtered.size)
    if before.get('ha_mask'):
        row,_=_filter_mask(before['ha_mask'],new,ctx,factor,offset,'migrated-ha-mask')
        work['ha_mask']=dict(row,target=new['stamp'])


def replace_base(doc, new, ctx, *, allow_reset=False):
    """Adopt a base atomically, with explicit reset required for unknown geometry."""
    from processing import changed

    old=doc.get('base')
    affected=_affected(doc)
    if not old or not affected or allow_reset:
        changed(doc,'base')
        doc['base']=new
        return
    old_size=(old['width'],old['height'])
    new_size=(new['width'],new['height'])
    left,right=ctx.verify(old),ctx.verify(new)
    same_data=(old['origin']==new['origin'] and old_size==new_size and
               (old['stamp']==new['stamp'] or (old['stamp'][1]==new['stamp'][1] and digest(left)==digest(right))))
    composition=_geometry(old,new,ctx)
    if old['origin']=='pano':
        same_data=same_data and composition is not None and not isinstance(composition,tuple)
    if not same_data and composition is None:
        raise ValueError('底图几何无法安全迁移，已保留原底图 · '+'、'.join(affected))

    old_pano=old.get('adopted_pano') or {}
    new_pano=new.get('adopted_pano') or {}
    paths={old['path']:new['path']}
    stamps={tuple(old['stamp']):new['stamp']}
    for key in ('stamp','geometry_stamp'):
        if old_pano.get(key) and new_pano.get(key):
            stamps[tuple(old_pano[key])]=new_pano[key]
            paths[old_pano[key][0]]=new_pano[key][0]
    work=rebind_state(doc,paths,stamps)
    # Draft and frame_origin are immutable rendering inputs. The original
    # preview can also be the old adopted base, but must never point to itself.
    work['pano']=deepcopy(doc['pano'])
    work['base']=deepcopy(new)
    work['export_check']=None
    if same_data and old.get('astrometry') and not new.get('astrometry'):
        work['base']['astrometry']=map_references(old['astrometry'],paths,stamps)
    if not same_data:
        import numpy as np
        import relative_alignment
        target_before=doc['ha'] or old
        work['ha']=work['merge']=work['export']=None
        work['ha_draft_dirty']=any(row['role']=='ha' for row in work['photos'])
        factor,offset=_grid(old,new,composition)

        def point(xy):
            return [v*factor+o for v,o in zip(xy,offset)]

        def inside(xy):
            return all(0<=v<=n-1 for v,n in zip(xy,new_size))

        if old_size!=new_size or isinstance(composition,tuple):
            _move_masks(doc,work,new,ctx,factor,offset)
        if work['region']:
            # Region bounds are pixel edges. Only round when exposing them
            # to the integer editor, keeping fractional edges for a round trip.
            grid=old.get('region_grid',{})
            edges=grid['edges'] if grid.get('box')==work['region'] else work['region']
            edges=[(v-.5)*factor+offset[i%2]+.5 for i,v in enumerate(edges)]
            bounds=[max(0,math.floor(edges[0]+1e-8)),max(0,math.floor(edges[1]+1e-8)),
                    min(new_size[0],math.ceil(edges[2]-1e-8)),min(new_size[1],math.ceil(edges[3]-1e-8))]
            if not(bounds[0]<bounds[2] and bounds[1]<bounds[3]):
                raise ValueError('原 Hα 范围无法安全迁移，已保留原底图')
            work['region']=bounds
            work['base']['region_grid']=dict(box=bounds[:],edges=edges)
        for row in work['photos']:
            for pair in row.get('pairs',[]):
                pair['target']=point(pair['target'])
            if 'samples' in row:
                row['samples']=[point(xy) for xy in row['samples']]
            if not all(inside(xy) for xy in [*(p['target'] for p in row.get('pairs',[])),*row.get('samples',[])]):
                raise ValueError('新底图无法保留配对或取样点 · '+Path(row['path']).name)
            alignment=row.get('alignment')
            if alignment:
                if alignment['target'] not in (target_before['stamp'],new['stamp']):
                    raise ValueError('旧定位的底图签名不一致 · '+Path(row['path']).name)
                alignment['target']=new['stamp']
                if 'p95' in alignment:alignment['p95']*=factor
                if alignment.get('method','relative')=='relative':
                    mapping=np.asarray([[factor,0,offset[0]],[0,factor,offset[1]],[0,0,1]])
                    alignment['matrix']=relative_alignment._checked(mapping @ alignment['matrix'],
                                                            (row['width'],row['height'])).tolist()
                    if alignment.get('manual'):
                        alignment['pairs']=deepcopy(row['pairs'])
            for candidate in row['candidates']:
                candidate.pop('validity',None)
                if 'landing' in candidate:
                    candidate['landing']=[x*factor for x in candidate['landing']]
                projection=candidate.get('projection')
                if projection:
                    projection['outlines']=[[point(xy) for xy in line] for line in projection['outlines']]
        rows={row['id']:row for row in work['photos']}
        if isinstance(composition,tuple) and any((r.get('alignment') or {}).get('method')=='sphere' for r in rows.values()):
            try:
                _migrate_spheres(doc,work,ctx)
            except (ValueError,KeyError,TypeError,IndexError) as exc:
                raise ValueError('底图几何无法安全迁移，已保留原底图 · '+str(exc)) from exc
        for row in rows.values():
            alignment=row.get('alignment') or {}
            if alignment.get('anchor_id'):
                anchor=rows[alignment['anchor_id']]
                alignment['anchor_manual_revision']=relative_alignment._manual_revision(anchor,anchor['alignment'],new)
    ctx.verify(old)
    ctx.verify(new)
    doc.clear()
    doc.update(work)


def _migrate_spheres(before,work,ctx):
    """Require the original 1.3.1 evidence checks before moving a reviewed sphere."""
    import sphere_alignment
    from meteor_align import geometry_migration as migration,stitch_meteor,target_sky
    old,new=ctx.stitch_record(before),ctx.stitch_record(work)
    batch=[]
    rows={p['id']:p for p in work['photos']}
    for row in before['photos']:
        a=row.get('alignment') or {}
        if a.get('method')!='sphere':continue
        ctx.verify(row)
        if a['source']!=row['stamp'] or a['target']!=(before['ha'] or before['base'])['stamp']:
            raise ValueError(Path(row['path']).name+' 原定位版本已变化')
        model=deepcopy(a['model'])
        model['base_identity']=a['identity']
        model['candidates']=[dict(id=c['id'],source=c['polygon'],
                             decision=('pending','accepted','rejected')[c['state']]) for c in row['candidates']]
        batch.append(dict(id=row['id'],path=row['path'],stitch_alignment=model,
                          binding=migration.binding(row['path'],old['image']),
                          calibration=dict(mode='stitch_manual' if a.get('manual') else 'stitch_spherical')))
    project=dict(sources=batch,meteorcraft_ui=dict(selected_reference=old),reference=old['image'])
    ctx.progress('复核原片同名星和新构图留出星')
    moved=migration.migrate(project,new,ctx.cancelled)
    chart,geometry,deps=stitch_meteor.geometry(new)
    identity=stitch_meteor.base_identity(new,chart,deps)
    pitch,_=target_sky.coordinates(geometry.read_bytes(),sphere_alignment._size(work['base']))
    for item in moved:
        row=rows[item['id']]
        model=item['stitch_alignment']
        manual=item['calibration']['mode']=='stitch_manual'
        if (item.get('stitch_migration_error') or model.get('base_identity')!=identity or
                (row['alignment'].get('manual') and not manual)):
            raise ValueError(Path(row['path']).name+' · '+item.get('stitch_migration_error','原手工定位需复核'))
        model.pop('candidates',None)
        metrics=item['metrics']
        row['alignment'].update(model=model,identity=identity,manual=manual,
                                p95=metrics['holdout_p95_px']/pitch,holdout_stars=metrics['holdout_stars'])
        scaled,_=sphere_alignment._display_model(model,sphere_alignment._size(work['base']),geometry.read_bytes())
        sphere_alignment._checked_projection(work,ctx,row,scaled,not manual)

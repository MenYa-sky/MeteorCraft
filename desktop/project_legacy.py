"""Reconstruct locally usable 1.3.1 results from signed legacy package inputs."""

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import math
import re

import numpy as np

from project_package import map_references
from project_geometry import digest, _rebind_geometry


_ERRORS=(OSError,KeyError,IndexError,TypeError,ValueError,OverflowError)
_GEOMETRY={'.mcs','.pto'}
_IMAGES={'.tif','.tiff'}
_HASH=re.compile('[a-f0-9]{64}')


def _record(value):
    return value if isinstance(value,dict) else {}


def attachments(metadata):
    """Find only referenced compatible attachments. Unknown files stay in the source copy."""
    selected=_record(metadata.get('selected_reference'))
    effect=_record(metadata.get('ha_adoption'))
    for record in (selected,selected.get('local_origin'),effect.get('panorama')):
        if not isinstance(record,dict):
            continue
        geometry=_record(record.get('stitch_geometry'))
        for signed,extensions in ((record.get('image_signature'),_IMAGES),
                                  (geometry.get('pto'),_GEOMETRY),
                                  (record.get('preview_ownership'),{'.npz'})):
            if _named(signed,extensions):
                yield signed[0]
    for field in ('plane','mask_signature'):
        signed=effect.get(field)
        if _named(signed,_IMAGES):
            yield signed[0]


def _named(signed,extensions):
    return (isinstance(signed,list) and len(signed)==3 and isinstance(signed[0],str)
            and Path(signed[0]).suffix.lower() in extensions)


class Assets:
    def __init__(self,directory,ctx):
        self.aliases={}
        self.directory=directory
        self.ctx=ctx
        self.paths={}
        self.stamps={}
        self.inputs={}

    def bind(self,signed,extensions,*,external=True):
        from project_transfer import _archive_name,_binding,_media_path,_plain_file
        if not _named(signed,extensions) or not all(type(n) is int and n>=0 for n in signed[1:]):
            raise ValueError('旧附件缺少可核对的签名')
        key=tuple(signed)
        if key in self.stamps:
            return self.stamps[key]
        name=_binding(signed[0],self.directory)
        archived=bool(_archive_name(name))
        if not archived and not external:
            raise ValueError('旧附件不在工程包内')
        file=_plain_file(self.aliases.get(name,_media_path(name,self.ctx.out)))
        current=self.ctx.stamp(file)
        if signed[1]!=current[1] or (not archived and signed[1:]!=current[1:]):
            raise ValueError('旧附件大小或修改时间变化 · '+file.name)
        if archived and _HASH.fullmatch(Path(name).stem) and digest(file)!=Path(name).stem:
            raise ValueError('旧附件内容摘要不符 · '+Path(name).name)
        self.paths[signed[0]]=current[0]
        self.stamps[key]=current
        self.inputs[current[0]]=dict(path=current[0],stamp=current)
        return current

    def map(self,value):
        return map_references(value,self.paths,self.stamps)


def _projection(record,raw,fallback):
    from meteor_align import desktop_framing
    from processing import PROJECTIONS
    declared=record.get('projection')
    if declared in PROJECTIONS:
        return declared
    return {0:'rectilinear',1:'cylindrical',2:'equirectangular',4:'stereographic',
            5:'mercator',6:'vertical_mercator'}.get(desktop_framing.raw_chart(raw)['kind'],fallback)


def _pano(record, original_rows, assets, fallback, *, base_photo=None):
    from meteor_align import desktop_framing, desktop_stitch, native29
    import panorama_source
    ctx=assets.ctx
    if record['image']!=record['image_signature'][0]:
        raise ValueError('旧全景记录的预览路径与签名不符')
    image=assets.bind(record['image_signature'],_IMAGES)
    image_path=Path(image[0])
    photo=base_photo or ctx.describe(image_path)
    if photo['stamp']!=image or list(record['size'])!=[photo['width'],photo['height']]:
        raise ValueError('旧全景的预览尺寸或签名变化')
    signed=record['stitch_geometry']
    geometry=Path(assets.bind(signed['pto'],_GEOMETRY)[0])
    paths=[]
    for entry,row in zip(signed['sources'],original_rows,strict=True):
        current=assets.bind(entry,_IMAGES)
        if current!=row['stamp']:
            raise ValueError('旧全景原片签名或顺序变化 · '+Path(row['path']).name)
        paths.append(Path(current[0]))
    content=geometry.read_bytes()
    raw,frame=desktop_framing.unpack(content)
    moves={tuple(entry):row['stamp'] for entry,row in zip(signed['sources'],original_rows,strict=True)
           if entry!=row['stamp']}
    original=content
    _,crop,_,layers,_=desktop_stitch._composition_parts(raw)
    if len(layers)!=len(paths):
        raise ValueError('旧拼接声明的原片数不一致')
    raw_size=[crop[1]-crop[0],crop[3]-crop[2]]
    if (frame['target']['size'] if frame else raw_size)!=record['size']:
        raise ValueError('旧构图的画布与预览尺寸不一致')
    projection=_projection(record,raw,fallback)
    extra={}
    if frame:
        origin=record.get('local_origin')
        if (not isinstance(origin,dict) or origin.get('local_origin') or
                origin['stitch_geometry']['sources']!=signed['sources']):
            raise ValueError('找不到带相同原片签名的原始构图')
        native=list(frame['native'])
        prior=_pano(origin,original_rows,assets,projection)
        if moves:
            # The signed preview in the embedded solve is the unframed one.
            content=_rebind_geometry(content,signed['sources'],moves,prior['path'])
            raw,frame=desktop_framing.unpack(content)
        if Path(prior['geometry']).read_bytes()!=raw or prior['projection']!=projection:
            raise ValueError('局部构图的原始几何或投影不符')
        values=panorama_source._frame_values(frame['values'])
        if 'local_framing' in record and panorama_source._frame_values(record['local_framing'])!=values:
            raise ValueError('局部构图参数与配套几何不符')
        if prior.get('profile')!=photo.get('profile'):
            raise ValueError('原始与局部构图采用不同色彩配置')
        extra=dict(frame_origin=prior,framing=values)
    else:
        if moves:
            raw=content=_rebind_geometry(content,signed['sources'],moves,image_path)
        if native29.native(raw):
            native29.load(raw,paths,image_path.read_bytes())
            native=list(native29.head(raw)['native'])
        else:
            native=list(record.get('native_size',record['size']))
    if 'native_size' in record and list(record['native_size'])!=native:
        raise ValueError('旧构图推荐的原片尺寸与几何不符')
    if len(native)!=2 or not all(type(n) is int and 2<=n<=500000 for n in native):
        raise ValueError('旧构图原片尺寸无效')
    if content!=original:
        ctx.space(len(content))
        geometry=ctx.out/('legacy-framed' if frame else 'legacy-origin')
        geometry=geometry.with_suffix(Path(signed['pto'][0]).suffix)
        with geometry.open('xb') as stream:stream.write(content)
        assets.paths[signed['pto'][0]]=str(geometry)
        assets.stamps[tuple(signed['pto'])]=ctx.stamp(geometry)
    if not native29.native(raw):
        desktop_stitch._validate_alignment(geometry,paths)
    pano=dict(photo,geometry=str(geometry),geometry_stamp=ctx.stamp(geometry),native=native,
              projection=projection,requested_projection=projection,
              allows_wrap=bool(desktop_framing.allows_wrap_offset(raw)),
              sources=[row['id'] for row in original_rows],footprints=[],**extra)
    pano.pop('origin',None)
    return pano


def restore_panorama(doc,record,assets):
    old_base=doc.get('base')
    if not old_base:
        raise ValueError('工程没有可核对的旧全景底图')
    original_rows=[]
    enabled={row['path']:row for row in doc['photos'] if row['role']=='pano' and row['enabled']}
    for signed in record['stitch_geometry']['sources']:
        current=assets.bind(signed,_IMAGES)
        row=enabled.get(current[0])
        if not row:
            raise ValueError('启用原片列表缺少拼接照片 · '+Path(current[0]).name)
        original_rows.append(row)
    if (len(original_rows)<2 or len(original_rows)!=len(enabled) or
            {p['path'] for p in original_rows}!=set(enabled)):
        raise ValueError('旧全景原片启用列表与拼接顺序不匹配')
    pano=_pano(record,original_rows,assets,doc['projection'],base_photo=old_base)
    ordered=iter(original_rows)
    doc['photos']=[next(ordered) if p['role']=='pano' and p['enabled'] else p for p in doc['photos']]
    for photo in doc['photos']:
        if photo['role']=='base':
            photo['enabled']=False
    doc['projection']=pano['projection']
    doc['pano']=pano
    doc['base']=dict(old_base,origin='pano',adopted_pano=pano,adopted_preview=True,adopted_width=0)


def _bound_record(doc,record,assets):
    from meteor_align import ha_adoption
    base=doc.get('base')
    if not base or record.get('image')!=record.get('image_signature',[None])[0]:
        raise ValueError('没有可核对的已采用底图')
    image=assets.bind(record['image_signature'],_IMAGES)
    if image!=base['stamp'] or record['size']!=[base['width'],base['height']]:
        raise ValueError('旧依赖未绑定到当前采用底图')
    if record['flavor']=='desktop_stitch':
        if base['origin']!='pano':
            raise ValueError('旧全景几何未能恢复')
        pano=base['adopted_pano']
        signed=record['stitch_geometry']
        if (assets.bind(signed['pto'],_GEOMETRY)!=pano['geometry_stamp'] or
                [assets.bind(source,_IMAGES) for source in signed['sources']]!=
                [row['stamp'] for row in doc['photos'] if row['id'] in pano['sources']]):
            raise ValueError('旧依赖的全景几何或原片顺序不匹配')
    elif record['flavor']!='external' or base['origin']!='external':
        raise ValueError('旧依赖的底图类型不匹配')
    return ha_adoption.reference_binding(assets.map(record))


def _gain_texture(base,effect,ctx):
    from meteor_align import ha_image,ha_adoption,ha_recipe
    from meteor_align.display_color import tiff_color_options
    import tifffile

    path=ctx.verify(base)
    width,height=base['width'],base['height']
    band,emission=ctx.out/'legacy-ha-rgb.tif',ctx.out/'legacy-ha-signal.tif'
    if ha_adoption.is_recipe(effect):
        context=ha_recipe.sampling(effect,ctx.cancelled)
    else:
        context=nullcontext()
    with context as sampler, ha_image._open(path,'base') as (pixels,page):
        extras=('unassalpha',) if ha_image._alpha(pixels) is not None else ()
        with (ha_image._output(band,pixels.shape,pixels.dtype,'rgb',extras,tiff_color_options(page),
                               cancelled=ctx.cancelled) as rgb,
              ha_image._output(emission,(height,width,3),np.uint8,'rgb',(),{},
                               cancelled=ctx.cancelled) as signal):
            for top in range(0,height,128):
                ctx.check()
                bottom=min(top+128,height)
                bounds=(0,top,width,bottom)
                cut=pixels[top:bottom]
                if sampler:
                    pixels_out=sampler.paint(pixels,(0,0),bounds,effect['preview_grid'])
                else:
                    pixels_out=ha_adoption.enhanced(cut,effect,bounds)
                rgb[top:bottom]=pixels_out
                delta=(pixels_out[...,0].astype(np.float32)-cut[...,0])/np.iinfo(pixels.dtype).max
                signal[top:bottom,:,0]=np.rint(np.arcsinh(32*np.clip(delta,0,1))/np.arcsinh(32)*255).astype(np.uint8)
    with tifffile.TiffFile(band) as image:
        page=image.pages[0]
        if page.shape[:2]!=(height,width) or page.bitspersample!=base['bits']:
            raise ValueError('迁移后的采用 Hα 位深或尺寸不符')
    return ctx.describe(band),emission


def _grid(value):
    pitch,offset=value
    if not isinstance(pitch,(float,int)) or not math.isfinite(pitch) or pitch<=0:
        raise ValueError('旧 Hα 采样间距无效')
    if len(offset)!=2 or not all(isinstance(x,(float,int)) and math.isfinite(x) for x in offset):
        raise ValueError('旧 Hα 像素中心偏移无效')
    return pitch,np.asarray(offset)


def restore_ha(doc,api,metadata,assets):
    from meteor_align import ha_adoption,ha_image,ha_recipe,target_sky
    import ha_registration

    old=metadata['ha_adoption']
    record=metadata['selected_reference']
    base=doc['base']
    ctx=assets.ctx
    if old.get('reference')!=ha_adoption.reference_binding(record):
        raise ValueError('旧采用 Hα 的底图签名已经失效')
    new_binding=_bound_record(doc,record,assets)
    recipe=ha_adoption.is_recipe(old)
    inputs,info=[],{}
    saved={}
    active=[row for row in doc['photos'] if row['role']=='ha' and row['enabled']]
    if recipe:
        panorama=old['panorama']
        if ha_adoption.reference_binding(panorama)!=old['reference']:
            raise ValueError('旧 Hα 配方与采用的底图不符')
        owner=record.get('preview_ownership')
        if owner and owner!=panorama.get('preview_ownership'):
            raise ValueError('旧 Hα 配方的全景接缝与采用底图不符')
        if panorama.get('preview_ownership'):
            assets.bind(panorama['preview_ownership'],{'.npz'},external=False)
        if old.get('mask_signature'):
            assets.bind(old['mask_signature'],_IMAGES)
        if old.get('sky_mask') and old['sky_mask'].get('digest')!=(metadata.get('target_sky_mask') or {}).get('digest'):
            raise ValueError('旧 Hα 配方的天空遮罩与当前旧工程不符')
        pano=base['adopted_pano']
        if list(old['size'])!=pano['native']:
            raise ValueError('旧 Hα 配方的原尺寸不一致')
        raw=Path(pano['geometry']).read_bytes()
        native,old_native=_grid(old['grid'])
        preview,old_preview=_grid(old['preview_grid'])
        for size,pitch,origin in ((pano['native'],native,old_native),(record['size'],preview,old_preview)):
            expected,expected_origin=target_sky.coordinates(raw,size)
            if not np.isclose(expected,pitch,atol=1e-9,rtol=0) or not np.allclose(expected_origin,origin,atol=1e-9,rtol=0):
                raise ValueError('旧 Hα 配方的原片与预览像素中心不一致')
        if not isinstance(old.get('layers'),list) or not old['layers']:
            raise ValueError('旧 Hα 配方缺少采用的原片')
        ratio=preview/native
        bias=((old_preview-old_native)/native).tolist()
        dimensions=(base['width'],base['height'])
        rows={row['path']:row for row in doc['photos'] if row['role']=='ha'}
        for layer in old['layers']:
            signed=assets.bind(layer['source'],_IMAGES)
            row=rows.get(signed[0])
            if not row or row['stamp']!=signed or row['id'] in info:
                raise ValueError('旧 Hα 配方的采用原片无法唯一匹配')
            model=dict(kind='output_grid',native=deepcopy(layer['model']),grid=[ratio,bias])
            coverage=ha_image.coverage_info(ctx.verify(base),ctx.verify(row),model,
                                            cancelled=ctx.cancelled,canvas_size=dimensions)
            if not 0<coverage['ratio']<=1:
                raise ValueError('旧 Hα 配方原片不覆盖当前构图')
            saved[row['id']]=layer
            info[row['id']]=dict(p95=None,ratio=float(coverage['ratio']),outlines=coverage['outlines'],model=model)
            samples=layer.get('background_samples',[])
            inputs.append(dict(row,separation=layer.get('separation',50),
                               samples=((np.asarray(samples).reshape(-1,2)-bias)/ratio).tolist()))
        from resources import activate
        activate(stars=False)
    else:
        if old.get('kind') is not None or not old.get('plane'):
            raise ValueError('未识别的旧 Hα 采用类型')
        assets.bind(old['plane'],_IMAGES,external=False)
        pitch,offset=_grid(old['grid'])
        if old['size']!=record['size'] or pitch!=1. or np.any(offset):
            raise ValueError('旧增益平面不是采用底图的原始像素网格')

    effect=assets.map(old)
    effect['reference']=new_binding
    effect.pop('preview',None)
    if recipe:
        dependencies=ha_recipe.dependencies(effect)
        if any(ctx.stamp(signed[0])!=signed for signed in dependencies):
            raise ValueError('旧 Hα 配方存在未通过验证的依赖')
    ctx.verify(base)
    ctx.space(base['width']*base['height']*20+8_000_000)
    scratch=ha_image.scratch_directory.set(getattr(ctx,'job',ctx.out))
    try:
        result,emission=_gain_texture(base,effect,ctx)
    finally:
        ha_image.scratch_directory.reset(scratch)
    ctx.verify(base)
    settings=old.get('settings') or {}
    from meteor_align.reuse_cache import fingerprint
    draft_state=_record(metadata.get('ha'))
    draft=dict(_record(draft_state.get('settings')))
    entries=[]
    for layer in draft_state.get('layers',[]):
        if not (isinstance(layer,dict) and layer.get('status')=='ready' and layer.get('include',True)
                and layer.get('model') and isinstance(layer.get('signature'),list)):
            continue
        try:
            assets.bind([layer['path'],*layer['signature']],_IMAGES)
        except _ERRORS:
            continue
        entry=[layer.get(key) for key in ('signature','mode','model','background_samples')]
        if layer.get('separation',50)!=50:
            entry.append(layer['separation'])
        entries.append(entry)
    if draft.get('project_mask'):
        draft['mask_digest']=_record(metadata.get('target_sky_mask')).get('digest')
    current=(bool(entries and active and old.get('draft')) and not
             (recipe and set(saved)!={row['id'] for row in active})
             and old['draft']==fingerprint([entries,draft]))
    for row in active:
        if row['id'] in info and current:
            info[row['id']]['model_key']=ha_registration.model_key(doc,row)
    lab_settings=dict(strength=settings.get('strength',doc['strength']),protect=settings.get('protection',doc['protect']),
                      overlap=settings.get('overlap',doc['overlap']),extract=settings.get('suppress_background',doc['extract']),
                      region=doc['region'],use_sky=bool(settings.get('project_mask')),mask=ha_registration.mask_row(doc))
    doc['ha']=dict(result,emission=str(emission),thumb=ctx.thumbnail(api,Path(result['path'])),
                   info=info,inputs=inputs,settings=lab_settings,overlap=lab_settings['overlap'],
                   legacy_adoption=dict(kind='panorama_recipe' if recipe else 'gain_plane',effect=effect),
                   draft_key=ha_registration.draft_key(doc) if current else None)
    doc['ha_draft_dirty']=not current


def restore_sphere(doc,row,old,record,assets):
    from meteor_align import stitch_meteor,external_tiff,target_sky
    import sphere_alignment

    ctx=assets.ctx
    base=doc['base']
    _bound_record(doc,record,assets)
    legacy_binding=old['binding']
    model=old['stitch_alignment']
    if (not isinstance(model,dict) or not isinstance(legacy_binding,list) or len(legacy_binding)!=3 or
            assets.bind(legacy_binding[1],_IMAGES)!=row['stamp'] or legacy_binding[2]!=record['image_signature']):
        raise ValueError('旧球面模型没有绑定当前原片与底图')
    historical={'image':record['image_signature'],'chart':model['chart'],
                'geometry':[record['stitch_geometry']['pto'],*record['stitch_geometry']['sources']]
                if record['flavor']=='desktop_stitch' else [record['image_signature']]}
    if not stitch_meteor.current_alignment(old,legacy_binding,historical):
        raise ValueError('旧球面模型的参考身份已失效')

    reference=assets.map(record)
    chart,geometry,deps=stitch_meteor.geometry(reference)
    model=assets.map(model)
    if model['chart']!=chart:
        raise ValueError('旧球面模型在当前导入构图中的投影参数不匹配')
    camera=model['camera']
    orientation=np.asarray(camera['orientation'],dtype=float)
    if (camera['size']!=[row['width'],row['height']] or orientation.shape!=(3,3) or
            not np.allclose(orientation@orientation.T,np.eye(3),atol=1e-7,rtol=0) or
            not np.isclose(np.linalg.det(orientation),1.,atol=1e-7,rtol=0) or
            not math.isfinite(camera['focal']) or camera['focal']<=0 or
            np.shape(camera['params'])!=(8,) or not np.isfinite(camera['params']).all()):
        raise ValueError('旧球面相机的尺寸或方向不匹配')
    manual=(old.get('calibration') or {}).get('mode')=='stitch_manual'
    holdout=model.get('holdout') or []
    metrics=old.get('metrics') or {}
    measured=np.asarray([item['target'] for item in holdout],dtype=float)
    sources=np.asarray([item['source'] for item in holdout],dtype=float)
    expected=np.asarray([item['predicted'] for item in holdout],dtype=float)
    if len(holdout)<(2 if manual else 5) or metrics.get('holdout_stars')!=len(holdout):
        raise ValueError('旧球面相机缺少独立核对星记录')
    observed=stitch_meteor.forward(sources,model)
    errors=np.linalg.norm(observed-measured,axis=1)
    p95=float(np.percentile(errors,95))
    if (not np.isfinite(observed).all() or not np.isfinite(expected).all() or
            not np.allclose(observed,expected,atol=.15,rtol=0) or
            not math.isfinite(p95) or p95>max(3.,3.*chart['size'][0]/1600)):
        raise ValueError('旧球面留出星无法复核原定位精度')

    for candidate in model.pop('candidates',[]):
        source=candidate.get('outline',candidate.get('source'))
        target=candidate.get('target')
        if (source and target and len(source)==len(target) and candidate.get('decision')=='accepted'
                and not np.allclose(stitch_meteor.forward(source,model),target,atol=.35,rtol=0)):
            raise ValueError('旧已采用轨迹的投影无法复核 · '+str(candidate.get('id','')))
    composition=geometry.read_bytes() if geometry else None
    size=(base['width'],base['height'])
    scaled,pitch=sphere_alignment._display_model(model,size,composition)
    staged=deepcopy(row)
    if manual and old.get('manual_points'):
        points=old['manual_points']
        if points.get('binding')!=legacy_binding:
            raise ValueError('旧人工星点与采用的定位签名不符')
        left,right=np.asarray(points['pairs'],dtype=float)
        step,offset=(target_sky.coordinates(composition,size) if composition is not None
                     else external_tiff.coordinates(chart['size'],size))
        right=(right-offset)/step
        if (len(left)<8 or not np.isfinite(left).all() or not np.isfinite(right).all() or
                not ((left>=0)&(left<=np.asarray(camera['size'])-1)).all() or
                not ((right>=0)&(right<=np.asarray(size)-1)).all()):
            raise ValueError('旧人工星点超出当前底图或原片')
        staged['pairs']=[dict(source=a.tolist(),target=b.tolist()) for a,b in zip(left,right)]
    identity=stitch_meteor.base_identity(reference,chart,deps)
    model.update(base_identity=identity,geometry_signature=deps[0])
    staged['alignment']=dict(method='sphere',manual=manual,model=model,identity=identity,source=row['stamp'],
                             target=(doc['ha'] or base)['stamp'],p95=p95/pitch,holdout_stars=len(holdout))
    sphere_alignment._checked_projection(doc,ctx,staged,scaled,automatic=False)
    row.update(staged)


def restore_results(doc,api,portable,metadata,formal_rows,assets,issues):
    record=_record(metadata.get('selected_reference'))
    if metadata.get('ha_adoption'):
        from meteor_align import ha_image
        slot=ha_image.scratch_directory.set(getattr(assets.ctx,'job',assets.ctx.out))
        try:
            restore_ha(doc,api,metadata,assets)
        except _ERRORS as error:
            issues.append(dict(path=record.get('image','Hα'),reason='旧 Hα 采用成品保存在来源副本 · '+str(error)))
        finally:
            ha_image.scratch_directory.reset(slot)
    elif _record(metadata.get('ha')).get('composite'):
        issues.append(dict(path=record.get('image','Hα'),reason='旧 Hα 草稿预览缺少采用配方，已保留在来源副本'))
    for original in portable['sources']:
        photo=formal_rows.get(original['id'])
        if not photo or not original.get('stitch_alignment'):
            continue
        try:
            restore_sphere(doc,photo,original,record,assets)
        except _ERRORS as error:
            issues.append(dict(path=photo['path'],reason='旧球面落点未迁移，候选决定和源轮廓已尽量保留 · '+str(error)))

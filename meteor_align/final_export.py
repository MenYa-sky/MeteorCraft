from .i18n import tr
from .image_input import validate_page
from .image_input import read_image
"""300 DPI delivery using the adopted sky geometry and private staging."""
import io,json
from pathlib import Path
import numpy as np
import cv2,tifffile
from PIL import ImageCms
from .project import signature,save_project
from .astrometry import mapping_factory
from .export_progress import stage
from .core import selection_alpha
from .meteor_background import srgb_to_linear,linear_to_srgb,fit_background_offset,offsets_at,apply_protected_offset


def image_info(path,allow_alpha=True,*,panorama=False):
    with tifffile.TiffFile(path) as image:
        page=image.pages[0]
        validate_page(page, allow_alpha, allow_associated=True)
        tag=page.tags.get(34675)
        if tag:
            description=ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(tag.value))).strip()
            if panorama and description == 'Adobe RGB (1998)':
                return [page.shape[1],page.shape[0]], 'adobe_rgb'
            if description!='sRGB IEC61966-2.1' and description!='sRGB built-in':
                raise ValueError(tr('当前正式导出只支持明确的标准 sRGB；请先转换：')+str(path))
            encoding='srgb'
        else:
            try:metadata=json.loads(page.description or '{}')
            except ValueError:metadata={}
            if (metadata.get('processing')!='camera white balance; linear sRGB primaries; no auto brightness; no rotation'
                    and not (metadata.get('producer')=='meteor_align_local_v1' and metadata.get('color_encoding')=='linear_srgb')):
                raise ValueError(tr('缺少可确认的颜色空间记录，不能猜测：')+str(path))
            encoding='linear'
        return [page.shape[1],page.shape[0]],encoding


def original_size(item):
    path=item.get('original_path') or item['path']
    if Path(path).suffix.lower() in ('.tif','.tiff'):
        with tifffile.TiffFile(path) as t:return sorted([t.pages[0].imagewidth,t.pages[0].imagelength],reverse=True)
    import rawpy
    try:
        with rawpy.imread(str(path)) as raw:return sorted([raw.sizes.width,raw.sizes.height],reverse=True)
    except Exception as error:raise ValueError(tr('无法读取原相机尺寸：')+str(path)) from error


def preflight_final(project,allow_empty=False,*,external_reference=False):
    items=[i for i in project['sources'] if i.get('enabled',True)]
    if project.get('reference_astrometry',{}).get('kind') in ('relative_panorama_target_v1','native_panorama_v1'):
        raise ValueError(tr('请选择外部共同底图和匹配的天球模型。'))
    if not items:raise ValueError(tr('请勾选流星素材'))
    size,encoding=image_info(project['reference'])
    with tifffile.TiffFile(project['reference']) as t:channels=t.pages[0].shape[2]
    factory=mapping_factory(project)
    sizes=[];sources=[]
    for item in items:
        if not item.get('polygons'):raise ValueError(item['id']+tr(' 未设置流星选区；请取消勾选非流星素材'))
        mapping=factory(item)
        if mapping.source.camera_calibration_profile.base_projection_type!='rectilinear':
            raise ValueError(tr('当前正式导出仅支持已验证的普通镜头模型'))
        source_size,color=image_info(item['path']);sizes.append(original_size(item))
        if source_size!=[mapping.source.image_width_px,mapping.source.image_height_px]:raise ValueError(tr('源图与模型尺寸不符'))
        sources.append(dict(id=item['id'],encoding=color))
    if items:target=factory(items[0]).target
    else:
        from .astrometry import bound_model
        target=bound_model(project['reference_astrometry'],project['reference'])
    if size!=[target.image_width_px,target.image_height_px]:raise ValueError(tr('底图与模型尺寸不符'))
    minimum=np.max(sizes,axis=0).tolist();actual=sorted(size,reverse=True)
    if any(a<b for a,b in zip(actual,minimum)):
        factor=max(b/a for a,b in zip(actual,minimum));required=[int(np.ceil(v*factor)) for v in size]
        raise ValueError(tr("底图 {v0}×{v1} 小于原图要求；保持当前比例至少需 {v2}×{v3}。请从原素材重新生成底图，不能放大预览。", v0=size[0], v1=size[1], v2=required[0], v3=required[1]))
    if size[0]*size[1]*8>=4_000_000_000:raise ValueError(tr('超出当前普通 TIFF 文件大小限制，需后续大图支持'))
    return dict(size=size,minimum_long_short=minimum,base_encoding=encoding,base_channels=channels,sources=sources)


def export_final(project,output,background=True,progress=lambda text:None,cancelled=lambda:False,allow_empty=False,*,checkpoint=None,force_alpha=False,external_reference=False,
                 meteor_layer_only=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    staging=out/'未完成';published=out/'成品';manifest=out/'result.json'
    if staging.exists() or published.exists() or manifest.exists():raise FileExistsError(tr('输出目录已有任务结果，请新建目录'))
    def check():
        if cancelled():raise InterruptedError(tr('正式输出已停止，未发布成品'))
    save_project(manifest,dict(status='running'))
    handles=[]
    background=background and not meteor_layer_only
    try:
        check();info=preflight_final(project,allow_empty,external_reference=external_reference);w,h=info['size'];factory=mapping_factory(project);channels=4 if force_alpha else info['base_channels']
        items=[i for i in project['sources'] if i.get('enabled',True)]
        paths={project['reference']}|{i['path'] for i in items}|{i.get('original_path',i['path']) for i in items}
        signatures={p:signature(p) for p in paths}
        from .meteor_coverage import inspect_canvas,summary
        from .astrometry import bound_model
        target=bound_model(project['reference_astrometry'],project['reference'])
        coverage=inspect_canvas(project,target);save_project(out/'流星范围检查.json',coverage);progress(summary(coverage))
        if coverage['blocked']:raise ValueError('流星选区完全超出画布或映射不可靠，请检查流星范围检查.json')
        staging.mkdir();save_project(out/'project.json',project)
        icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        common=dict(dtype=np.uint16,photometric='rgb',metadata=None,resolution=(300,300),resolutionunit='INCH',extratags=[(34675,'B',len(icc),icc,False)])
        if meteor_layer_only:
            # The reference supplies the target geometry. Its pixels are not composited here.
            names=['流星合并层_天球校准.tif','流星合并层_天球校准_mask.tif']
            layer=tifffile.memmap(staging/names[0],shape=(h,w,4),extrasamples='unassalpha',**common)
            handles.append(layer)
        else:
            names=['01_全景底图.tif','02_流星合并透明层.tif','03_完整合成图.tif']
            alpha_args=dict(extrasamples='unassalpha') if channels==4 else {}
            base=tifffile.memmap(staging/names[0],shape=(h,w,channels),**alpha_args,**common);handles.append(base)
            layer=tifffile.memmap(staging/names[1],shape=(h,w,4),extrasamples='unassalpha',**common);handles.append(layer)
            finished=tifffile.memmap(staging/names[2],shape=(h,w,channels),**alpha_args,**common);handles.append(finished)
            original=read_image(project['reference'])
            from .ha_adoption import active_effect, effect_inputs, enhanced
            effect = active_effect(project)
            if effect:
                signatures.update((stamp[0], stamp) for stamp in effect_inputs(effect))
            stage(progress, 5, tr('准备 300 DPI 底图…'))
            for top in range(0,h,128):
                check();tile=original[top:top+128]
                if effect:
                    tile = enhanced(tile, effect, (0, top, w, top + len(tile)))
                base[top:top+128,: ,:3]=tile[:,:,:3] if info['base_encoding']=='srgb' else np.rint(linear_to_srgb(tile[:,:,:3]/65535)*65535).clip(0,65535).astype('uint16')
                if channels==4:base[top:top+128,:,3]=tile[:,:,3] if tile.shape[2]==4 else 65535
            del original
        restored=checkpoint.read() if checkpoint else None
        if restored:
            record,arrays=restored
            saved=arrays.get('layer')
            if set(arrays)!={'layer'} or saved.shape!=layer.shape or saved.dtype!=layer.dtype:
                raise ValueError(tr('流星透明层检查点规格无效'))
            layer[:]=saved
            del saved,arrays,restored
            reports=record['checks'];start=record['index']
            progress(tr("已恢复流星透明层 {start}/{v1}", start=start, v1=len(items)))
        else:
            layer[:]=0;reports=[];start=0
        for index in range(start,len(items)):
            item=items[index]
            check();stage(progress, 18+52*index/len(items), tr("正式导出 {v0}/{v1}：", v0=index + 1, v1=len(items))+item['id'])
            mapping=factory(item);data=read_image(item['path']);sh,sw=data.shape[:2]
            _,alpha=selection_alpha((sw,sh),item['polygons'],item['feather_px'],item.get('expansion_px',0))
            contours,_=cv2.findContours((alpha>0).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            boundary=mapping.forward(np.concatenate(contours).reshape(-1,2))
            if not np.isfinite(boundary).all():raise ValueError(item['id']+tr(' 选区跨越投影奇点，需调整构图'))
            # 构图和大图缩放包装不能掩盖底层投影奇点；轮廓有限并不能保证内部有限。
            target=mapping.target
            while hasattr(target,'base'):target=target.base
            poles=[]
            from .local_projection import MercatorCanvas
            if isinstance(target,MercatorCanvas):
                poles=[[float(np.degrees(np.arctan2(v[1],v[0]))%360),float(np.degrees(np.arcsin(np.clip(v[2],-1,1))))] for v in (target.n,-target.n)]
            elif hasattr(target,'center'):
                ra,dec=target.center;poles=[[(ra+180)%360,-dec]]
            for sky_pole in poles:
                pole=mapping.source.sky_to_pixel_points(np.array([sky_pole]))[0]
                if np.isfinite(pole).all() and 0<=pole[0]<sw and 0<=pole[1]<sh and alpha[int(pole[1]),int(pole[0])]>0:
                    raise ValueError(tr('选区包含投影奇点，请调整构图'))
            low=np.maximum(0,np.floor(boundary.min(axis=0)-75)).astype(int);high=np.minimum([w,h],np.ceil(boundary.max(axis=0)+76)).astype(int)
            x0,y0=low;x1,y1=high
            if x1<=x0 or y1<=y0:raise ValueError(item['id']+tr(' 完全在底图范围外'))
            rh,rw=y1-y0,x1-x0
            aligned=np.zeros((rh,rw,3),np.float32);wa=np.zeros((rh,rw),np.float32);valid=np.zeros((rh,rw),bool);premult=np.zeros_like(aligned)
            color=info['sources'][index]['encoding']
            source_coverage = data[..., 3].astype(np.float32) / 65535 if data.shape[2] == 4 else None
            if source_coverage is not None:
                alpha *= source_coverage
            rgb = data[..., :3]
            linear=srgb_to_linear(rgb/65535) if color=='srgb' else rgb.astype('float32')/65535
            source_pm=linear*alpha[:,:,None]
            if source_coverage is not None:
                linear *= source_coverage[..., None]
            for top in range(y0,y1,32):
                check();bottom=min(y1,top+32);yy,xx=np.mgrid[top:bottom,x0:x1]
                coords=mapping.inverse(np.column_stack((xx.ravel(),yy.ravel())))
                good=np.isfinite(coords).all(axis=1)&(coords[:,0]>=0)&(coords[:,0]<=sw-1)&(coords[:,1]>=0)&(coords[:,1]<=sh-1)
                coords[~np.isfinite(coords).all(axis=1)]=-1e6;maps=coords.astype('float32').reshape(bottom-top,rw,2)
                sample=lambda value:cv2.remap(value,maps[:,:,0],maps[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                sl=slice(top-y0,bottom-y0);aligned[sl]=sample(linear);wa[sl]=sample(alpha);premult[sl]=sample(source_pm);valid[sl]=good.reshape(bottom-top,rw)
                if source_coverage is not None:
                    weight = sample(source_coverage)
                    valid[sl] &= weight > 0
                    np.divide(aligned[sl], weight[..., None], out=aligned[sl], where=weight[..., None] > 0)
            del data,rgb,linear,source_pm,alpha,source_coverage
            straight=np.divide(premult,wa[:,:,None],out=np.zeros_like(premult),where=wa[:,:,None]>1e-6)
            fit=None;protected=0
            if background:
                if channels==4:valid &= base[y0:y1,x0:x1,3]>0
                check();fit=fit_background_offset(aligned,srgb_to_linear(base[y0:y1,x0:x1,:3]/65535),valid,wa>0)
                yy,xx=np.nonzero(wa>0);values,weight=apply_protected_offset(straight[yy,xx],offsets_at(fit,xx,yy));straight[yy,xx]=values;protected=int((weight<1).sum())
            encoded=linear_to_srgb(straight).clip(0,1)
            previous=layer[y0:y1,x0:x1].astype('float32')/65535
            oa=wa+previous[:,:,3]*(1-wa)
            numerator=encoded*wa[:,:,None]+previous[:,:,:3]*previous[:,:,3,None]*(1-wa[:,:,None])
            rgb=np.divide(numerator,oa[:,:,None],out=np.zeros_like(numerator),where=oa[:,:,None]>1e-6)
            encoded_alpha=np.rint(oa*65535).astype('uint16');rgb[encoded_alpha==0]=0
            layer[y0:y1,x0:x1,:3]=np.rint(rgb*65535).clip(0,65535).astype('uint16');layer[y0:y1,x0:x1,3]=encoded_alpha
            clipped=bool(((boundary[:,0]<0)|(boundary[:,0]>w-1)|(boundary[:,1]<0)|(boundary[:,1]>h-1)).any())
            reports.append(dict(id=item['id'],background=fit,protected_pixels=protected,canvas_status='clipped' if clipped else 'inside',alpha_pixels=int((wa>0).sum())))
            if checkpoint and checkpoint.due(index+1,len(items)):
                checkpoint.write(index+1,reports,None,dict(layer=layer))
        if meteor_layer_only:
            stage(progress, 70, tr('从天球流星层写入独立灰度蒙版…'))
            mask_options={**common,'photometric':'minisblack','extratags':()}
            mask=tifffile.memmap(staging/names[1],shape=(h,w),**mask_options)
            handles.append(mask)
            for top in range(0,h,128):
                check()
                mask[top:top+128]=layer[top:top+128,:,3]
                stage(progress, 70+24*min(h,top+128)/h, tr("正在写入灰度蒙版"))
        else:
            stage(progress, 70, tr('写入完整合成图并检查三项输出…'))
            for top in range(0,h,128):
                check();part=layer[top:top+128];a=part[:,:,3].astype('float64')/65535
                b=base[top:top+128];ba=b[:,:,3].astype('float64')/65535 if channels==4 else np.ones_like(a)
                oa=a+ba*(1-a)
                numerator=b[:,:,:3]*ba[:,:,None]*(1-a[:,:,None])+part[:,:,:3]*a[:,:,None]
                rgb=np.divide(numerator,oa[:,:,None],out=np.zeros_like(numerator),where=oa[:,:,None]>0)
                finished[top:top+128,:,:3]=np.rint(rgb).clip(0,65535).astype('uint16')
                if channels==4:finished[top:top+128,:,3]=np.rint(oa*65535).astype('uint16')
                stage(progress, 70+24*min(h,top+128)/h, tr('正在写入完整合成图'))
        for handle in handles:handle.flush();handle._mmap.close()
        handles=[]
        for index,name in enumerate(names):
            stage(progress, 95+3*index/len(names), tr("核验 {name}", name=name))
            with tifffile.TiffFile(staging/name) as t:
                page=t.pages[0]
                is_mask=meteor_layer_only and index==1
                expected=(h,w) if is_mask else (h,w,4 if meteor_layer_only or index==1 else channels)
                if page.shape!=expected or page.dtype!=np.uint16:
                    raise ValueError(tr('正式 TIFF 像素规格不匹配'))
                assert page.tags['XResolution'].value==(300,1) and page.tags['YResolution'].value==(300,1) and int(page.tags['ResolutionUnit'].value)==2
                if not is_mask:assert page.tags[34675].value==icc
        check()
        if any(signature(p)!=sig for p,sig in signatures.items()):raise ValueError(tr('处理期间输入发生变化，拒绝发布'))
        staging.rename(published)
        result=dict(status='completed',directory=str(published),files=[str(published/n) for n in names],size=[w,h],dpi=300,background_enabled=background,sources=reports,source_signatures=signatures,minimum_long_short=info['minimum_long_short'],blend='normal sRGB source-over; later entries on top',transparent_base=channels==4,empty_meteor_layer=not bool(items),meteor_position_validation='not performed by export',selection_coverage=coverage)
        save_project(manifest,result);return result
    except Exception as error:
        for handle in handles:
            try:handle.flush();handle._mmap.close()
            except Exception:pass
        save_project(manifest,dict(status='cancelled' if isinstance(error,InterruptedError) else 'failed',error=str(error)))
        raise

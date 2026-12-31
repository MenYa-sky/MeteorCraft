"""Bind a reviewable sky matte to the exact adopted TIFF pixel grid."""
from pathlib import Path
import numpy as np
import tifffile
import cv2


def checked(doc,ctx,confirmed=True):
    row=doc.get('sky')
    if not row or not doc['base'] or row['target']!=doc['base']['stamp']:
        raise ValueError('请先为当前底图生成或导入天空遮罩')
    if confirmed and not row['confirmed']:raise ValueError('请在天空遮罩页检查并确认当前遮罩')
    for item in [doc['base'],row,row['tiff']]:ctx.verify(item)
    return row


def terrain_row(row, *, required=True):
    if 'terrain' in row:
        return row['terrain']
    if row.get('source') == '导入遮罩':
        return row['tiff']
    if required:
        raise ValueError('旧版天空遮罩包含云层，请重新生成工程天空遮罩，或导入独立 Hα 遮罩')
    return None


def _paint(mask, strokes, size, ctx, *, clouds=False):
    w,h=size
    for stroke in strokes:
        ctx.check()
        pts=np.asarray(stroke['points'],dtype=float)
        if pts.ndim!=2 or not len(pts) or pts.shape[1]!=2 or not np.isfinite(pts).all():
            raise ValueError('笔刷坐标无效')
        if np.any(pts<0) or np.any(pts>=[w,h]):
            raise ValueError('笔刷坐标超出底图')
        width=int(stroke['width'])
        if not 1<=width<=1024:
            raise ValueError('笔刷直径无效')
        color=255 if clouds or stroke['sky'] else 0
        xy=np.rint(pts).astype('int32')
        if len(xy)==1:
            cv2.circle(mask,tuple(xy[0]),width//2,color,-1)
        else:
            cv2.polylines(mask,[xy],False,color,width)


def _scale(array, transform, size, ctx):
    from meteor_align.target_sky import sample_mask
    w,h=size
    output=np.empty((h,w),np.uint8)
    for y in range(0,h,128):
        ctx.check()
        area=np.s_[y:min(y+128,h),0:w]
        output[area]=sample_mask(array,transform,area)
    return output


def calculate(doc,ctx,path=None,strokes=None):
    from meteor_align import auto_target_sky,target_sky
    base=doc['base']
    image=ctx.verify(base)
    w,h=base['width'],base['height']
    ctx.output_space([base])
    inputs=[base]
    flags=cloud=None
    if strokes:
        row=checked(doc,ctx,False)
        terrain_ref=terrain_row(row,required=False)
        terrain=tifffile.imread(ctx.verify(terrain_ref)) if terrain_ref else None
        if row.get('review_flags'):
            inputs.append(row['review_flags'])
            flags=tifffile.imread(ctx.verify(row['review_flags']))
            _paint(flags,[dict(s,sky=False) for s in strokes],(w,h),ctx)
        cloud_ref=row.get('cloud')
        if cloud_ref:
            cloud=tifffile.imread(ctx.verify(cloud_ref))
        inputs.extend(item for item in [row,row['tiff'],terrain_ref,cloud_ref] if item is not None)
        if terrain is None:
            mask=tifffile.imread(row['tiff']['path'])
            _paint(mask,strokes,(w,h),ctx)
        else:
            _paint(terrain,strokes,(w,h),ctx)
            if cloud is not None:
                _paint(cloud,strokes,(w,h),ctx,clouds=True)
        source='笔刷修订'
    elif path:
        external=Path(path).resolve(strict=True)
        inputs.append(dict(path=str(external),stamp=ctx.stamp(external)))
        if external.suffix.lower()=='.png':
            mask=target_sky._decode(external.read_bytes(),(w,h))
        else:
            with tifffile.TiffFile(external) as tif:
                page=tif.pages[0]
                if (page.shape!=(h,w) or page.photometric not in (0,1) or page.dtype.kind!='u'
                    or page.bitspersample not in (8,16) or int(page.tags.valueof(274,1))!=1):
                    raise ValueError('需要同尺寸正向 8/16 位灰度 TIFF 或灰度 PNG')
                mask=page.asarray(maxworkers=2)
                if page.photometric==0:mask=np.bitwise_not(mask)
                if page.bitspersample==16:mask=((mask.astype(np.uint32)+128)//257).astype(np.uint8)
        terrain=mask
        source='导入遮罩'
    else:
        from meteor_align import external_tiff
        ctx.progress('运行天空分割模型，分析地景与云层')
        record=ctx.stitch_record(doc) or dict(flavor='external',image=str(image),image_signature=base['stamp'],size=[w,h])
        result=auto_target_sky.meteor_mask(record,ctx.cancelled)
        meta=dict(selected_reference=record,target_sky_mask=result)
        terrain=target_sky.load_mask(dict(meteorcraft_ui=meta))
        flags=target_sky.review_flags(record,result)
        if result.get('clouds') is not None:
            cloud=target_sky._cloud_pixels(record,result)
        if record['flavor']!='external':
            transform=target_sky.coordinates(Path(record['stitch_geometry']['pto'][0]).read_bytes(),(w,h))
            terrain=_scale(terrain,transform,(w,h),ctx)
            if cloud is not None:
                cloud=_scale(cloud,transform,(w,h),ctx)
            if flags is not None:
                flags=_scale(flags,transform,(w,h),ctx)
        elif cloud is not None and cloud.shape!=(h,w):
            pitch,offset=external_tiff.coordinates((w,h),cloud.shape[::-1])
            cloud=_scale(cloud,(1./pitch,-offset/pitch),(w,h),ctx)
        source='SkySeg · 地景与云层'
    if terrain is not None:
        mask=terrain
    ctx.progress('核对遮罩与底图有效范围')
    with tifffile.TiffFile(image) as tif:
        page=tif.pages[0]
        if page.samplesperpixel==4:
            if not page.is_memmappable:ctx.space(page.nbytes+64_000_000)
            pixels=page.asarray(out='memmap',maxworkers=2)
            for top in range(0,h,128):
                ctx.check()
                mask[top:top+128][pixels[top:top+128,:,3]==0]=0
            del pixels
    def write(name, pixels):
        path=ctx.out/name
        ctx.check()
        tifffile.imwrite(path,pixels,photometric='minisblack',metadata=None,bigtiff=pixels.nbytes>3_500_000_000)
        return ctx.describe(path)

    ctx.space(w*h*(5 if cloud is not None else 3)+1_000_000)
    layers={}
    if flags is not None:
        ctx.space(w*h*6+1_000_000)
        if flags.shape!=(h,w):
            flags=cv2.resize(flags,(w,h),interpolation=cv2.INTER_NEAREST)
        layers['review_flags']=write('review-flags.tif',np.where(flags,255,0).astype(np.uint8))
    if cloud is not None:
        layers.update(terrain=write('terrain.tif',terrain),cloud=write('cloud.tif',cloud))
        mask=np.minimum(terrain,cloud)
    png=ctx.out/'sky.png'
    png.write_bytes(target_sky.png_bytes(mask))
    combined=write('sky.tif',mask)
    if terrain is not None and cloud is None:
        layers['terrain']=combined
    ctx.changed(doc,'sky')
    doc['sky']=dict(path=str(png),stamp=ctx.stamp(png),target=base['stamp'],tiff=combined,
                    confirmed=False,source=source,coverage=float(mask.mean()/255),
                    uncertain=float(np.count_nonzero(flags)/(w*h)) if flags is not None else None,
                    **layers)
    import meteor_validity
    meteor_validity.review(doc,ctx,mask)
    return inputs

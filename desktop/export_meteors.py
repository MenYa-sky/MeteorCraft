"""Render signed relative/ICRS meteor selections on the requested pixel grid."""
from contextlib import contextmanager, nullcontext
from pathlib import Path

import cv2
import numpy as np
import tifffile

import meteor_validity as validity
import source_sky as sky_regions

from meteor_align.core import selection_alpha
from meteor_align.detail_cache import read_window
from meteor_align.meteor_background import apply_protected_offset, fit_background_offset, offsets_at
from meteor_align.stitch_meteor_layer import _convert_samples, _encoded, _linear, meteor_profile
from meteor_align.display_color import tiff_color_options


class RelativeMapping:
    def __init__(self,matrix,landing,pitch,offset):
        self.matrix = np.asarray(matrix,dtype=float)
        self.matrix = np.array([[1.,0,landing[0]],[0,1.,landing[1]],[0,0,1]]) @ self.matrix
        self.matrix = np.array([[1.,0,-offset[0]],[0,1.,-offset[1]],[0,0,pitch]]) @ self.matrix
        self.inverse_matrix = np.linalg.inv(self.matrix)

    @staticmethod
    def _map(points,matrix):
        points = np.asarray(points,dtype=float)
        xy = points @ matrix[:,:2].T + matrix[:,2]
        with np.errstate(divide="ignore",invalid="ignore"):
            return xy[:,:2]/xy[:,2:]

    def forward(self,points):
        return self._map(points,self.matrix)

    def inverse(self,points):
        return self._map(points,self.inverse_matrix)


def _box(points,extent,padding=0):
    lo = np.clip(np.floor(points.min(axis=0))-padding,0,extent)
    hi = np.clip(np.ceil(points.max(axis=0))+1+padding,0,extent)
    return tuple(map(int,(*lo,*hi)))


def _overlaps(points,extent):
    return (points.max(axis=0) >= -.5).all() and (points.min(axis=0) <= np.asarray(extent)-.5).all()


def _clip_points(points,extent):
    return ((points < -.5) | (points > np.asarray(extent)-.5)).any(axis=1)


@contextmanager
def _new_tiff(path,size,channels,icc,metadata=None):
    w,h = size
    shape = (h,w,channels) if channels > 1 else (h,w)
    mapped = tifffile.memmap(path,shape=shape,dtype=np.uint16,metadata=metadata,
                           photometric="rgb" if channels > 1 else "minisblack",
                           extrasamples="unassalpha" if channels == 4 else None,
                           iccprofile=icc,bigtiff=w*h*channels*2 > 3_500_000_000)
    try:
        yield mapped
        mapped.flush()
    finally:
        mapped._mmap.close()


def _candidate_mask(polygon,row,mapping,source_sky=None):
    extent = (row["width"],row["height"])
    l,t,r,b = _box(polygon,extent,row["expansion"]+2)
    mask,alpha = selection_alpha((r-l,b-t),[polygon-[l,t]],row["feather"],row["expansion"])
    sky_regions.check_selection(source_sky,extent,(l,t,r,b),mask)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("选区没有可采样的源像素")
    boundary = mapping.forward(np.concatenate(contours).reshape(-1,2)+[l,t])
    if not np.isfinite(boundary).all():
        raise ValueError("选区经过投影奇点，请调整选区")
    return (l,t,r,b),alpha,boundary


def _aligned(path,row,mapping,target_box,alpha_box,alpha,target_profile,transfer,ctx,source_sky=None):
    """Build just the target region and the source window it samples."""
    l,t,r,b = target_box
    x,y = np.meshgrid(np.arange(l,r,dtype=float),np.arange(t,b,dtype=float))
    coords = np.empty((b-t,r-l,2),dtype=float)
    for start in range(0,b-t,64):
        ctx.check()
        band = slice(start,start+64)
        points = np.column_stack((x[band].ravel(),y[band].ravel()))
        coords[band] = mapping.inverse(points).reshape(x[band].shape+(2,))
    extent = np.asarray([row["width"],row["height"]])
    valid = np.isfinite(coords).all(axis=2)&((0 <= coords)&(coords <= extent-1)).all(axis=2)
    if not valid.any():
        return None
    sl,st,sr,sb = _box(coords[valid],extent,1)
    if max(sr-sl,sb-st,r-l,b-t) >= 32767:
        raise ValueError("流星选区跨越过大的采样区域，请拆分长轨迹")
    cache=getattr(ctx,'source_checkpoint',None)
    if cache:
        key=cache.key('icrs-global-f32' if hasattr(mapping,'legacy') else 'aligned',
                      str(path),target_box,coords,alpha_box,alpha,transfer,target_profile)
        saved=cache.load(key,(r,b))
        if saved and len(saved)==1 and saved[0][0]==np.s_[t:b,l:r]:
            ctx.progress("复用流星采样 · "+Path(path).name)
            cache.save(key,saved)
            return tuple(saved[0][1:])
    pixels = read_window(path,(sl,st,sr,sb))
    with tifffile.TiffFile(path) as tif:
        source,_ = meteor_profile(tif.pages[0],True)
    linear = _linear(_convert_samples(pixels[...,:3],source,target_profile),transfer)
    coverage = pixels[...,3].astype(np.float32)/65535 if pixels.shape[2] == 4 else np.ones(linear.shape[:2],np.float32)
    if source_sky is not None:
        coverage *= sky_regions.window(source_sky,extent,(sl,st,sr,sb))
    selection = np.zeros(linear.shape[:2],np.float32)
    al,at,ar,ab = alpha_box
    left,top,right,bottom = max(al,sl),max(at,st),min(ar,sr),min(ab,sb)
    if left < right and top < bottom:
        selection[top-st:bottom-st,left-sl:right-sl] = alpha[top-at:bottom-at,left-al:right-al]
    selection *= coverage
    coords[~valid] = -1e6
    if hasattr(mapping,'legacy'):
        # 1.3.1 rounds absolute coordinates before OpenCV samples the full
        # original. Preserve that rounding when sampling a compact window.
        coords = coords.astype(np.float32) - np.asarray([sl,st],dtype=np.float32)
    else:
        coords = (coords-[sl,st]).astype(np.float32)
    def sample(values):
        return cv2.remap(values,coords[...,0],coords[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    ctx.check()
    a = sample(selection)
    rgb = sample(linear*selection[...,None])
    np.divide(rgb,a[...,None],out=rgb,where=a[...,None]>1e-7)
    weight = sample(coverage)
    background = sample(linear*coverage[...,None])
    np.divide(background,weight[...,None],out=background,where=weight[...,None]>1e-7)
    result=rgb,a,background,valid&(weight > .999)
    if cache:cache.save(key,[(np.s_[t:b,l:r],*result)])
    return result


def _rows(doc, ctx):
    from meteor_guard import validate_selections
    validate_selections(doc, kept_only=True)
    rows = [(row,[c for c in row["candidates"] if c["state"] == 1])
            for row in ctx.selected(doc,"meteor")]
    return [(row,candidates) for row,candidates in rows if candidates]


def _planes(doc,ctx,size,rows,method,inputs):
    from export_grid import transform
    base = doc["base"]
    adopted = doc["ha"] or base
    pitch,offset = transform(doc,ctx,size)
    if method == "icrs":
        import meteor_icrs
        model,record = meteor_icrs.bound(base,ctx)
        inputs.append(record)
    for row,candidates in rows:
        path = ctx.verify(row)
        inputs.append(row)
        align = row.get("alignment",{})
        if align.get("target") != adopted["stamp"]:
            raise ValueError("请先定位 "+path.name)
        if method == "relative":
            if row["profile"] != base["profile"]:
                raise ValueError("相对合并要求流星与底图 ICC 一致")
            import relative_alignment
            inputs.extend(relative_alignment.validate(doc,ctx,row))
        if method == "icrs" and (align.get("reference") != record["stamp"] or align.get("source") != row["stamp"]):
            raise ValueError("底图模型已变化，请重新定位 "+path.name)
        ctx.progress("核对保留流星 · "+path.name)
        try:
            source_sky = sky_regions.delivery_region(row,path,method)
        except sky_regions.SourceSkyError as exc:
            for candidate in candidates:
                result = validity.skip(dict(validity.report(row,candidate,[]),canvas_status="unknown"),
                                       "source_sky",str(exc))
                yield path,row,result,None
            continue
        for candidate in candidates:
            ctx.check()
            landing = candidate.get("landing",(0,0))
            if method == "icrs":
                mapping = meteor_icrs.Mapping(align["camera"],model,
                                              (base["width"],base["height"]),size,landing)
            else:
                mapping = RelativeMapping(align["matrix"],landing,pitch,offset)
            try:
                alpha_box,alpha,boundary = _candidate_mask(np.asarray(candidate["polygon"]),row,mapping,source_sky)
            except (ValueError,cv2.error) as exc:
                reason = "source_sky" if isinstance(exc,sky_regions.SourceSkyError) else "invalid"
                result = validity.skip(validity.report(row,candidate,[]),reason,str(exc))
                result["canvas_status"] = "unknown"
                yield path,row,result,None
                continue
            bounds = _box(boundary,size)
            l,t,r,b = bounds
            result = validity.report(row,candidate,[bounds] if l < r and t < b and _overlaps(boundary,size) else [],
                                     _clip_points(boundary,size).any())
            geometry = None if result.get("skipped") else (mapping,alpha_box,alpha,boundary,pitch,offset,source_sky)
            yield path,row,result,geometry


def _sample(path,row,report,geometry,matte,size,target_profile,transfer,ctx,bits,background=False):
    from export_grid import mask_samples
    if geometry is None:
        return
    mapping,alpha_box,alpha,boundary,pitch,offset,source_sky = geometry
    bounds = _box(boundary,size,padding=70 if background else 1)
    l,t,r,b = bounds
    if max(r-l,b-t) >= 32767:
        validity.skip(report,"invalid","流星选区跨越过大的采样区域，请拆分长轨迹")
        return
    coverage = mask_samples(matte,pitch,offset,bounds).astype(np.float32)/255
    if not coverage.any():
        validity.skip(report,"blocked")
        return
    try:
        values = _aligned(path,row,mapping,bounds,alpha_box,alpha,target_profile,transfer,ctx,source_sky)
    except (ValueError,cv2.error) as exc:
        validity.skip(report,"invalid",str(exc))
        return
    if values is None or not validity.quantized(values[1],bits).any():
        validity.skip(report,"empty")
        return
    rgb,a,surround,valid = values
    selection = a > 1e-7
    a *= coverage
    visible = validity.quantized(a,bits)
    if not visible.any():
        validity.skip(report,"blocked")
        return
    if not np.any(rgb[visible] > 0):
        validity.skip(report,"no_signal")
        return
    return bounds,rgb,a,surround,valid&(coverage > .99),selection


@contextmanager
def _inputs(doc,ctx,size):
    import sky_mask
    base = doc["base"]
    adopted = doc["ha"] or base
    sky = sky_mask.checked(doc,ctx)
    rows = _rows(doc,ctx)
    if not rows:
        validity.require_sources([])
    methods = {row.get("alignment",{}).get("method","relative") for row,_ in rows}
    if len(methods) != 1 or "sphere" in methods:
        raise ValueError("请统一保留原片的定位方式")
    method = next(iter(methods))
    inputs = [base,adopted,sky,sky["tiff"]]
    with validity.matte(sky,ctx) as matte:
        yield sky,method,inputs,matte,_planes(doc,ctx,size,rows,method,inputs)


def inspect(doc,ctx,size):
    target = doc["ha"] or doc["base"]
    with tifffile.TiffFile(ctx.verify(target)) as tif:
        target_profile,transfer = meteor_profile(tif.pages[0],True)
    ranges = []
    with _inputs(doc,ctx,size) as (_,_,inputs,matte,planes):
        for path,row,report,geometry in planes:
            _sample(path,row,report,geometry,matte,size,target_profile,transfer,ctx,doc["bits"])
            ranges.append(report)
    return ranges,inputs


def merge(doc,ctx,target=None,size=None,folder=None,background=False,layer_only=False,allow_clip=True,bits=16):
    base = doc["base"]
    target = target or doc["ha"] or base
    target_path = ctx.verify(target)
    size = size or (base["width"],base["height"])
    w,h = size
    folder = folder or ctx.out
    ctx.output_space([target]*(2 if layer_only else 3))
    ctx.space(w*h*(10 if layer_only else 18)+1_000_000)
    with tifffile.TiffFile(target_path) as tif:
        page = tif.pages[0]
        target_profile,transfer = meteor_profile(page,True)
        icc = page.tags.valueof(34675)
        metadata = tiff_color_options(page)["metadata"]
        channels = page.samplesperpixel
    ranges = []
    layer_path,mask_path = folder/"layer.tif",folder/"mask.tif"
    with (_inputs(doc,ctx,size) as (sky,method,inputs,matte,planes),
          _new_tiff(layer_path,size,4,icc,metadata) as layer, _new_tiff(mask_path,size,1,None) as mask):
        for path,row,report,geometry in planes:
            ranges.append(report)
            sample = _sample(path,row,report,geometry,matte,size,target_profile,transfer,ctx,bits,background)
            if sample is None:
                ctx.progress(report["warning"]+" · "+path.name)
                continue
            if report["canvas_status"] == "clipped" and not allow_clip:
                raise ValueError("目标尺寸下选区边界裁切，需明确确认")
            bounds,rgb,a,surround,valid,selection = sample
            l,t,r,b = bounds
            if background and np.any(a > 0):
                base_pixels = read_window(target_path,bounds)
                if channels == 4:
                    valid &= base_pixels[...,3] > 0
                base_rgb = _linear(base_pixels[...,:3],transfer)
                try:
                    fit = fit_background_offset(surround,base_rgb,valid,selection)
                except ValueError as error:
                    report["background"] = dict(applied=False,reason=str(error))
                    ctx.progress(str(error))
                else:
                    y,x = np.nonzero(a > 0)
                    rgb[y,x],_ = apply_protected_offset(rgb[y,x],offsets_at(fit,x,y))
                    report["background"] = dict(applied=True,**fit)
            previous = layer[t:b,l:r]
            weight = (previous[...,3].astype(np.float32)/65535)*(1-a)
            total = a+weight
            mix = (rgb*a[...,None]+_linear(previous[...,:3],transfer)*weight[...,None])
            np.divide(mix,total[...,None],out=mix,where=total[...,None] > 1e-7)
            previous[...,:3] = _encoded(mix,transfer)
            previous[...,3] = np.rint(np.clip(total,0,1)*65535).astype(np.uint16)
            previous[previous[...,3] == 0] = 0
        if not any(not item.get("skipped") for item in ranges):
            validity.require_sources(ranges)
        visible = 0
        composite_path = folder/"composite.tif"
        with (nullcontext(None) if layer_only else _new_tiff(composite_path,size,channels,icc,metadata)) as combined:
            for top in range(0,h,max(1,min(128,500000//w))):
                ctx.check()
                bottom = min(h,top+max(1,min(128,500000//w)))
                fg = layer[top:bottom]
                mask[top:bottom] = fg[...,3]
                visible += int(np.count_nonzero(fg[...,3]))
                if combined is None:
                    continue
                bg = read_window(target_path,(0,top,w,bottom))
                a = fg[...,3:]/np.float32(65535)
                weight = (1-a)*(bg[...,3:]/np.float32(65535) if channels == 4 else 1)
                total = a+weight
                mix = _linear(fg[...,:3],transfer)*a+_linear(bg[...,:3],transfer)*weight
                np.divide(mix,total,out=mix,where=total > 1e-7)
                combined[top:bottom,...,:3] = np.where(a > 0,_encoded(mix,transfer),bg[...,:3])
                if channels == 4:
                    combined[top:bottom,...,3:4] = np.rint(total*65535).astype(np.uint16)
            if combined is not None:
                combined.flush()
        layer.flush()
        mask.flush()
    if not visible:
        raise ValueError("没有可见保留流星，请复核遮罩和落点")
    result = dict(ctx.describe(target_path if layer_only else composite_path),
                  layer=ctx.describe(layer_path),mask=ctx.describe(mask_path),
                  ranges=ranges,method=method,visible_pixels=visible)
    result["sky_stamp"] = sky["stamp"]
    doc["merge"] = result
    doc["export"] = None
    return inputs

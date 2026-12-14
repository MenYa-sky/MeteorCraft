"""An unconfirmed target-sky matte from the adopted image itself."""
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import tifffile

from meteor_align import sky_segment
from meteor_align.display_color import display_pixels, is_linear_srgb
from meteor_align.imagecodecs_runtime import tiff_codec_errors
from meteor_align.project import signature
from meteor_align.stitch_meteor import check, geometry


_GRID = 320
_ANGLES = np.arange(0,360,22.5)
_MEAN = np.array([.485,.456,.406],dtype=np.float32)
_STD = np.array([.229,.224,.225],dtype=np.float32)
_SIZE = np.array([_GRID,_GRID])
_BIN = np.array([8,4,4],dtype=np.uint8)
_BINS = (32,64,64)


def _predict(rgb):
    blob = ((rgb.astype(np.float32)/65535-_MEAN)/_STD).transpose(2,0,1)[None]
    with sky_segment._lock:
        value = sky_segment._infer(np.ascontiguousarray(blob),False).copy()
    if not sky_segment._valid_mask(value):
        raise ValueError("天空模型输出无效。")
    return value


def _radial(rgb, valid, chart, cancelled):
    shape = valid.shape
    center = np.asarray(chart["center"])
    k = min(shape)/1600
    width, top, depth = 520*k, -20*k, 490*k
    total = np.zeros(shape,np.float32)
    weight = np.zeros(shape,np.float32)
    peak = np.zeros(shape,np.float32)
    low = np.full(shape,1,np.float32)
    views = np.zeros(shape,np.uint8)
    edge = np.clip(np.minimum(np.arange(_GRID)+.5,_GRID-np.arange(_GRID)-.5)/35,0,1)
    aperture = (edge[:,None]*edge[None,:]).astype(np.float32)
    corners = np.array([[-.5,-.5],[_GRID-.5,-.5],[-.5,_GRID-.5],[_GRID-.5,_GRID-.5]])
    valid8 = valid.astype(np.uint8)
    for heading in _ANGLES:
        check(cancelled)
        angle = np.deg2rad(heading)
        outward = np.array([np.cos(angle),np.sin(angle)])
        across = np.array([outward[1],-outward[0]])
        matrix = np.column_stack((across*width/_GRID,outward*depth/_GRID))
        offset = center + across*(.5/_GRID-.5)*width + outward*(top+.5*depth/_GRID)
        warp = np.column_stack((matrix,offset))
        mask = cv2.warpAffine(valid8,warp,tuple(_SIZE),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        if mask.mean()<.985:
            continue
        pixels = cv2.warpAffine(rgb,warp,tuple(_SIZE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        p = _predict(pixels)
        frame = corners@matrix.T+offset
        origin = np.maximum(0,np.floor(frame.min(axis=0)).astype(int))
        end = np.minimum(shape[::-1],np.ceil(frame.max(axis=0)+1).astype(int))
        tile = np.s_[origin[1]:end[1],origin[0]:end[0]]
        warp[:,2] -= origin
        dims = tuple(end-origin)
        local_weight = cv2.warpAffine(aperture*mask,warp,dims,flags=cv2.INTER_LINEAR)
        proposed = cv2.warpAffine(p,warp,dims,flags=cv2.INTER_LINEAR)
        total[tile] += proposed*local_weight
        weight[tile] += local_weight
        reliable = (local_weight>.55)&valid[tile]
        views[tile] += reliable
        q = peak[tile]
        q[reliable] = np.maximum(q[reliable],proposed[reliable])
        q = low[tile]
        q[reliable] = np.minimum(q[reliable],proposed[reliable])
    evidence = np.divide(total,weight,out=np.full(shape,.5,np.float32),where=weight>=.5)
    return evidence,peak,low,views


def _whole(rgb, valid, cancelled):
    check(cancelled)
    xx = np.flatnonzero(valid.any(axis=0))
    yy = np.flatnonzero(valid.any(axis=1))
    if len(xx)<8 or len(yy)<8:
        raise ValueError("底图有效覆盖太小，无法自动确认天空。")
    crop = np.s_[yy[0]:yy[-1]+1,xx[0]:xx[-1]+1]
    selected = valid[crop]
    if selected.all():
        sample = cv2.resize(rgb[crop],tuple(_SIZE),interpolation=cv2.INTER_AREA)
    else:
        # Decouple coverage from color downsampling. Omitted pixels get a
        # neighboring valid color for model context, and no output evidence.
        valid32 = selected.astype(np.float32)
        coverage = cv2.resize(valid32,tuple(_SIZE),interpolation=cv2.INTER_AREA)
        support = coverage>=.25
        if support.mean()<.15:
            raise ValueError("底图透明区域过多，无法自动确认天空。")
        mixed = cv2.resize(rgb[crop]*valid32[...,None],tuple(_SIZE),interpolation=cv2.INTER_AREA)
        sample = np.zeros_like(mixed)
        np.divide(mixed,coverage[...,None],out=sample,where=support[...,None])
        indexes = distance_transform_edt(~support,return_distances=False,return_indices=True)
        sample[~support] = sample[tuple(indexes[:,~support])]
    model = _predict(sample)
    p = np.full(valid.shape,.5,np.float32)
    p[crop] = cv2.resize(model,selected.shape[::-1],interpolation=cv2.INTER_LINEAR)
    return p,p,p,np.asarray(valid,dtype=np.uint8)


def _color_density(lab, sky, ground):
    bins = lab//_BIN
    flat = np.ravel_multi_index(bins.transpose(2,0,1),_BINS)
    likelihood = []
    for seeds in (sky,ground):
        hist = np.bincount(flat[seeds],minlength=np.prod(_BINS)).reshape(_BINS).astype(np.float32)
        hist = gaussian_filter(hist, (1.15,.9,.9), mode="constant")
        hist /= hist.sum()
        likelihood.append(hist.ravel()[flat])
    sky_l,land_l = likelihood
    p = (sky_l+1e-6)/(sky_l+land_l+2e-6)
    return p, sky_l+land_l


def _log_odds(p, limit):
    p = np.clip(p,limit,1-limit)
    return np.log(p/(1-p))


def _separate(rgb, valid, probability, peak, low, views, cancelled, *, radial=False):
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    sky = valid&(views>0)&(probability>.90)&(peak>.97)
    if sky.sum() < max(32,.005*valid.sum()):
        raise ValueError("没有足够一致的天空证据。请导入人工确认的天空遮罩。")
    sky_b = lab[...,2][sky]
    warm = lab[...,2] > np.percentile(sky_b,75)+3
    model_ground = valid & (views > 0) & (probability < .025) & (peak < .06)
    ground = model_ground & warm
    minimum = max(32, .005 * valid.sum())
    cool_foreground = ground.sum() < minimum
    if cool_foreground:
        ground = model_ground & (views >= 2) if radial else model_ground
    if ground.sum() < minimum:
        raise ValueError("没有足够独立的前景证据。请导入人工确认的天空遮罩。")
    p_color,density = _color_density(lab,sky,ground)
    check(cancelled)
    model = _log_odds(probability,.12)*.70
    color = _log_odds(p_color,.035)*1.2
    estimate = model+color
    confident_sky = sky&(p_color>.65)
    confident_ground = ground&(p_color<.30)
    if confident_sky.sum()<32 or confident_ground.sum()<32:
        raise ValueError("颜色和天空模型的证据不一致。请导入人工确认的天空遮罩。")
    labels = np.full(valid.shape,cv2.GC_BGD,np.uint8)
    labels[valid] = cv2.GC_PR_BGD
    labels[valid&(estimate>0)] = cv2.GC_PR_FGD
    labels[confident_sky] = cv2.GC_FGD
    labels[confident_ground] = cv2.GC_BGD
    cv2.grabCut(rgb,labels,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),2,cv2.GC_INIT_WITH_MASK)
    check(cancelled)
    cut = valid&((labels==cv2.GC_FGD)|(labels==cv2.GC_PR_FGD))
    # Keep independent cool holes even if the region prior is weak, while the
    # uncertain flag records that this recovery lacked enough semantic votes.
    recovery = valid&(views>0)&(p_color>.90)&(density>1e-5)&(estimate>.8)
    cut |= recovery
    edge = cv2.morphologyEx(cut.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0
    coverage_edge = cv2.morphologyEx(valid.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0
    disagreement = (peak-low>.55)&(views>1)
    color_conflict = (p_color-.5)*(probability-.5)<-.12
    uncertain = valid&(edge|coverage_edge|disagreement|color_conflict|(np.abs(estimate)<1.35)|
                       (density<3e-6)|((views==0)&(p_color>.04))|
                       (cut&~confident_sky&((peak<.85)|(p_color<.6))))
    if cool_foreground:
        uncertain |= valid & ((views == 0) | (sky & ~cut) | (model_ground & cut))
    if not np.any(valid&~uncertain):
        raise ValueError("底图没有可确认的自动分割区域。请导入人工确认的天空遮罩。")
    return cut.astype(np.uint8)*255,uncertain.astype(np.uint8)*255


def generate(record, cancelled):
    """Return a draft matte and review flags, both uint8 in the adopted pixel grid."""
    return _generate(record, cancelled, meteors=False)


def meteor_mask(record, cancelled, saved=None):
    """Calculate both layers in the same background task, reading the TIFF once."""
    from . import target_sky
    if saved is not None and "origin" not in saved:
        target_sky.load_mask({"meteorcraft_ui": {
            "selected_reference": record, "target_sky_mask": saved}})
        return saved
    if target_sky.cloud_key(record) is None:
        return target_sky.automatic_mask(record, *generate(record, cancelled))
    return _generate(record, cancelled, meteors=True, saved=saved)


def _generate(record, cancelled, *, meteors, saved=None):
    from . import target_sky
    check(cancelled)
    path = Path(record["image"])
    stamp = signature(path)
    if record.get("image_signature")!=stamp:
        raise ValueError("采用底图已变化，请重新采用。")
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if list(page.shape[:2][::-1])!=list(record["size"]) or len(page.shape)!=3 or page.shape[-1] not in (3,4):
            raise ValueError("采用底图尺寸或颜色通道不支持。")
        if page.dtype not in (np.dtype("uint8"),np.dtype("uint16")):
            raise ValueError("采用底图位深不支持。")
        external = record.get("flavor") == "external"
        with tiff_codec_errors():
            if external:
                from .external_tiff import preview_rgba
                pixels = preview_rgba(path, page, cancelled)
            else:
                pixels = page.asarray()
        tag = page.tags.get(34675)
        icc = tag.value if tag else None
        linear = is_linear_srgb(page)
    if pixels.dtype==np.uint8:
        pixels = pixels.astype(np.uint16)*257
    valid = pixels[...,3]>0 if pixels.shape[-1]==4 else np.ones(pixels.shape[:2],bool)
    raw = np.ascontiguousarray(pixels[...,:3])
    try:
        if external:
            from .target_sky import radial_chart
            chart = radial_chart(record)
            rotate = False
            if chart is not None:
                from .external_tiff import coordinates
                pitch, offset = coordinates(record["size"], valid.shape[::-1])
                chart = {**chart, "center": (np.asarray(chart["center"]) - offset) / pitch}
                # Check actual alpha coverage around the proposed radial views.
                # A rectangular crop can still have a stereographic projection.
                angles = np.deg2rad(_ANGLES)
                directions = np.column_stack((np.cos(angles), np.sin(angles)))
                ring = chart["center"] + directions * min(valid.shape) * .30
                ring = np.rint(ring).astype(int)
                rotate = bool(valid[ring[:, 1], ring[:, 0]].all())
        else:
            chart,_,_ = geometry(record)
            rotate = (chart["kind"]==4 and record.get("mode")!="local" and
                      np.all(np.abs(np.asarray(chart["center"])-np.array(valid.shape[::-1])/2)<np.array(valid.shape[::-1])*.12))
        reduced = external and tuple(record["size"]) != valid.shape[::-1]
        if saved is None:
            probability = _radial(raw,valid,chart,cancelled) if rotate else _whole(raw,valid,cancelled)
            rgb = display_pixels(raw,linear,icc)
            result = _separate(rgb,valid,*probability,cancelled,radial=rotate)
            terrain = result[0]
            if reduced:
                result = _native_masks(path, record["size"], result, cancelled)
        else:
            # Upgrade the old automatic matte without re-running sky segmentation.
            terrain = target_sky.load_mask({"meteorcraft_ui": {
                "selected_reference": record, "target_sky_mask": saved}})
            if reduced:
                from .external_tiff import coordinates
                grid = coordinates(record["size"], valid.shape[::-1])
                terrain = target_sky.sample_mask(terrain, grid, np.s_[0:len(valid), 0:valid.shape[1]])
        if meteors:
            from .cloud_occlusion import transmission
            if external:
                from .external_panorama import verified_chart
                from .external_tiff import coordinates
                chart = verified_chart(record)
                if chart is not None:
                    pitch, offset = coordinates(record["size"], valid.shape[::-1])
                    chart = dict(chart, size=valid.shape[::-1], scale=chart["scale"]/pitch,
                                 center=(np.asarray(chart["center"])-offset)/pitch)
            sky = np.float32(terrain > 127)*valid
            coverage = transmission(pixels, sky, chart, cancelled)
            if reduced:
                # Native terrain and alpha are applied after resampling. Do not
                # expand a foreground edge into adjacent sky at reduced resolution.
                coverage = np.where(sky > 0, coverage, 1.)
            if saved is None:
                saved = target_sky.automatic_mask(record, *result)
            result = target_sky.with_clouds(record, saved, np.rint(coverage*255).astype(np.uint8))
    except InterruptedError:
        raise
    except (cv2.error,OSError,RuntimeError,MemoryError) as error:
        raise ValueError("无法生成天空遮罩。请导入人工确认的遮罩。") from error
    check(cancelled)
    if signature(path)!=stamp:
        raise ValueError("采用底图在计算遮罩期间发生变化。")
    return result


def _native_masks(path, size, masks, cancelled):
    """Return native canvas mattes with the source TIFF's exact clear pixels."""
    from .external_tiff import coordinates
    from .detail_cache import window_reader
    small = masks[0].shape[::-1]
    pitch, offset = coordinates(size, small)
    # Nearest-neighbor sampling preserves the binary flags and the same pixel
    # centers used when rendering the reduced image, including rounded heights.
    x = np.rint((np.arange(size[0]) - offset[0]) / pitch).astype(int).clip(0, small[0] - 1)
    y = np.rint((np.arange(size[1]) - offset[1]) / pitch).astype(int).clip(0, small[1] - 1)
    native = tuple(np.empty(size[::-1], np.uint8) for _ in masks)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        alpha = window_reader(path, page, channel=3) if page.samplesperpixel == 4 else None
        for start in range(0, size[1], 128):
            check(cancelled)
            rows = slice(start, min(size[1], start + 128))
            box = (0, start, size[0], rows.stop)
            valid = alpha(box) != 0 if alpha else True
            for mask, output in zip(masks, native):
                output[rows] = mask[y[rows, None], x] * valid
    return native

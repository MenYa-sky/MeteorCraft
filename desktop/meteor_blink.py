"""Render matching RGB patches for checking meteor alignment by blinking."""
import cv2
import numpy as np
import tifffile

from meteor_align.detail_cache import read_window
from meteor_align.stitch_meteor_layer import _encoded, _linear, meteor_profile


def _sphere_mapping(doc,ctx,row,candidate,polygon,size):
    import sphere_alignment
    import sphere_local
    from meteor_align import stitch_meteor_layer
    model, reference = sphere_alignment._current_model(doc,ctx,row,None)
    model = sphere_alignment._shift_model(sphere_local.corrected(model,candidate),candidate.get("landing",(0,0)))
    boxes,_ = stitch_meteor_layer.projected_regions(polygon,model,size)
    anchor = polygon.mean(axis=0)
    center, dx, dy = stitch_meteor_layer.forward(anchor+np.array([[0,0],[1,0],[0,1]]),model)
    period = stitch_meteor_layer._wrap_period(model)
    try:
        local = np.linalg.inv(stitch_meteor_layer._wrap_delta(np.array([dx,dy])-center,period).T)
    except np.linalg.LinAlgError as exc:
        raise ValueError("当前位置的球面映射不可逆") from exc

    def inverse(dest):
        values = stitch_meteor_layer._inverse(dest,model,anchor,local,period)
        residual = stitch_meteor_layer._wrap_delta(stitch_meteor_layer.forward(values,model)-dest,period)
        values[np.linalg.norm(residual,axis=1) > .1] = np.nan
        return values

    return inverse,boxes,sphere_alignment._reference_inputs(doc,reference[0])


def _mapping(doc,ctx,row,candidate,polygon,size):
    from export_meteors import RelativeMapping, _box, _overlaps
    from sphere_alignment import _clip_outline
    alignment = row["alignment"]
    method = alignment.get("method","relative")
    landing = candidate.get("landing",(0,0))
    if method == "sphere":
        return _sphere_mapping(doc,ctx,row,candidate,polygon,size)
    if method == "icrs":
        import meteor_icrs
        model, record = meteor_icrs.bound(doc["base"],ctx)
        if alignment.get("reference") != record["stamp"] or alignment.get("source") != row["stamp"]:
            raise ValueError("原片或底图模型已变化，请重新定位")
        mapping = meteor_icrs.Mapping(alignment["camera"],model,size,size,landing)
        inputs = [record]
    elif method == "relative":
        import relative_alignment
        inputs = relative_alignment.validate(doc,ctx,row)
        mapping = RelativeMapping(alignment["matrix"],landing,1,np.zeros(2))
    else:
        raise ValueError("当前定位方式不支持同区域闪烁")
    edges = np.concatenate([np.linspace(a,b,max(2,int(np.linalg.norm(a-b)/8)+1),endpoint=False)
                            for a,b in zip(polygon,np.roll(polygon,-1,axis=0))])
    outline = mapping.forward(edges)
    boxes = []
    if np.isfinite(outline).all() and _overlaps(outline,size):
        clipped = _clip_outline(outline,size)
        if clipped:
            left,top,right,bottom = _box(np.asarray(clipped),size)
            boxes.append(((left,top),(right,bottom)))
    return mapping.inverse,boxes,inputs


def _patch_box(regions,size):
    if not regions:
        raise ValueError("当前流星选区在底图内没有可比较的区域")
    low, high = max(regions,key=lambda pair: np.prod(np.subtract(pair[1],pair[0])))
    width,height = np.minimum(size,768)
    center = (np.asarray(low)+high-1)*.5
    left,top = np.rint(center-(np.array([width,height])-1)*.5).clip(0,np.asarray(size)-[width,height])
    return tuple(map(int,(left,top,left+width,top+height)))


def _linear_patch(path,box):
    pixels = read_window(path,box)
    with tifffile.TiffFile(path) as image:
        _,transfer = meteor_profile(image.pages[0],True)
    rgb = _linear(pixels[...,:3],transfer)
    if pixels.shape[2] == 4:
        rgb *= pixels[...,3:4].astype(np.float32)/65535
    return rgb


def _display(linear):
    return ((_encoded(linear,False).astype(np.uint32)+128)//257).astype(np.uint8)


def render(doc,ctx,uid,cid):
    """Return aligned display RGB patches and their half-open adopted base coordinates."""
    from export_meteors import _box
    from meteor_guard import checked_polygon
    from processing import adopted_doc

    doc = adopted_doc(doc)
    row = next((item for item in ctx.selected(doc,"meteor") if item["id"] == uid),None)
    candidate = next((item for item in row["candidates"] if item["id"] == cid),None) if row else None
    base = doc.get("base")
    target = doc.get("ha") or base
    if not candidate or not target or (row.get("alignment") or {}).get("target") != target["stamp"]:
        raise ValueError("请先定位并选中当前流星原片的候选")
    ctx.check()
    source = ctx.verify(row)
    background = ctx.verify(base)
    ctx.verify(target)
    extent = row["width"],row["height"]
    size = base["width"],base["height"]
    polygon = np.asarray(checked_polygon(row,candidate["polygon"]))
    inverse, regions, dependencies = _mapping(doc,ctx,row,candidate,polygon,size)
    bbox = _patch_box(regions,size)
    left,top,right,bottom = bbox
    width,height = right-left,bottom-top
    coords = np.empty((height,width,2),np.float64)
    ctx.progress("对齐流星原片同区域")
    for start in range(0,height,32):
        ctx.check()
        end = min(start+32,height)
        x,y = np.meshgrid(np.arange(left,right),np.arange(top+start,top+end))
        coords[start:end] = inverse(np.column_stack((x.ravel(),y.ravel()))).reshape(end-start,width,2)
    valid = np.isfinite(coords).all(axis=2) & ((coords >= 0)&(coords <= np.asarray(extent)-1)).all(axis=2)
    if not valid.any():
        raise ValueError("当前片区无法反投影到原片")
    sl,st,sr,sb = _box(coords[valid],extent,1)
    if max(sr-sl,sb-st) >= 32767 or (sr-sl)*(sb-st) > 8_000_000:
        raise ValueError("同区域闪烁需要采样的原片范围过大")
    raw = _linear_patch(source,(sl,st,sr,sb))
    coords[~valid] = -1e6
    grid = (coords-[sl,st]).astype(np.float32)
    aligned = cv2.remap(raw,grid[...,0],grid[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    paired = _display(_linear_patch(background,bbox)),_display(aligned),bbox
    ctx.check()
    for record in (row,base,target,*dependencies):
        ctx.verify(record)
    return paired

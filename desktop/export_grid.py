"""Use one target grid for adopted panorama, Hα, sky and meteor export."""
import numpy as np
import tifffile


def transform(doc,ctx,size):
    """Return pitch and offset mapping target pixel centres into the adopted TIFF."""
    from meteor_align import external_tiff,target_sky
    base = doc["base"]
    adopted = (base["width"],base["height"])
    if size == adopted:
        return 1.,np.zeros(2)
    if base["origin"] == "external":
        return external_tiff.coordinates(adopted,size)
    ref = ctx.stitch_record(doc)
    geometry = ref["stitch_geometry"]["pto"]
    data = ctx.verify(dict(path=geometry[0],stamp=geometry)).read_bytes()
    display_pitch,display_offset = target_sky.coordinates(data,adopted)
    pitch,offset = target_sky.coordinates(data,size)
    return pitch/display_pitch,(offset-display_offset)/display_pitch


def mask_samples(mask,pitch,offset,box):
    from meteor_align.target_sky import sample_mask
    l,t,r,b = box
    grid = None if pitch == 1 and not np.any(offset) else (pitch,offset)
    return sample_mask(mask,grid,(slice(t,b),slice(l,r)))


def matte_for(mask,size,pitch,offset,ctx):
    w,h = size
    ctx.space(w*h)
    result = np.empty((h,w),np.uint8)
    for t in range(0,h,64):
        ctx.check()
        b = min(h,t+64)
        result[t:b] = mask_samples(mask,pitch,offset,(0,t,w,b))
    return result


def render_base(doc,ctx,size,depends):
    from meteor_align import desktop_stitch,external_tiff
    base = doc["base"]
    original = ctx.verify(base)
    depends.append(base)
    if size == (base["width"],base["height"]) and not base.get("adopted_preview"):
        return base
    result = ctx.out/"target-base.tif"
    if base["origin"] == "pano":
        import panorama_source
        state = panorama_source.open_pano(doc,ctx)
        opts = dict(width=size[0],bits=16,format="tiff",color="source",acceleration="cpu")
        work = ctx.job/"target-panorama"
        work.mkdir()
        ctx.progress("按输出尺寸从拼接原片重算底图")
        from meteor_align.export_progress import ExportProgress
        meter=ExportProgress(lambda n,total,text:ctx.progress(f"重算底图约 {n}%  ·  {text}"))
        import native_bands
        native_bands.render_tiff(state,size,opts,work,result,meter,ctx)
        depends.extend([*state.inputs,state.pano,
                        dict(path=state.geometry_stamp[0],stamp=state.geometry_stamp)])
    else:
        with tifffile.TiffFile(original) as tif:
            page = tif.pages[0]
            scratch = 0 if page.is_memmappable else page.nbytes
        ctx.space(scratch+8*size[0]*size[1]+1_000_000)
        ctx.progress("按输出网格重采样外部底图")
        external_tiff.prepare_base(original,result,size,ctx.job,ctx.cancelled)
    actual = ctx.describe(result)
    if (actual["width"],actual["height"]) != size or actual["profile"] != base["profile"]:
        raise ValueError("目标底图尺寸或 ICC 核验失败")
    return actual


def render_sky(doc,ctx,size,pitch,offset,depends):
    import sky_mask
    sky = sky_mask.checked(doc,ctx)
    depends.append(sky)
    return render_mask(sky["tiff"],ctx,size,pitch,offset,depends,"target-sky.tif")


def render_mask(source,ctx,size,pitch,offset,depends,name):
    original = ctx.verify(source)
    depends.append(source)
    if size == (source["width"],source["height"]):
        return source
    dest = ctx.out/name
    ctx.space(size[0]*size[1]+1_000_000)
    mask = tifffile.memmap(original,mode="r")
    w,h = size
    target = tifffile.memmap(dest,shape=(h,w),dtype=np.uint8,photometric="minisblack",metadata=None,
                            bigtiff=w*h > 3_500_000_000)
    try:
        for t in range(0,h,64):
            ctx.check()
            b = min(h,t+64)
            target[t:b] = mask_samples(mask,pitch,offset,(0,t,w,b))
        target.flush()
    finally:
        target._mmap.close()
        mask._mmap.close()
    return ctx.describe(dest)


def _ha_output_model(model,pitch,offset):
    if pitch == 1 and not np.any(offset):
        return model
    scale, shift = pitch, offset
    if model.get("kind") == "output_grid":
        inner, bias = model["grid"]
        scale, shift = inner*pitch, offset*inner + bias
        model = model["native"]
    if abs(scale - 1.) > 1e-13 or np.max(np.abs(shift)) > 1e-10:
        return dict(kind="output_grid",native=model,grid=[float(scale),shift.tolist()])
    return model


def draft_ha(doc,ctx,pitch,offset,depends,models=None):
    """Use the current session's verified external Hα registrations."""
    from ha_registration import model_key
    if doc["base"].get("origin") != "external":
        raise ValueError("拼接底图请先完成 Hα 配准并融合")
    rows = ctx.selected(doc,"ha")
    if not rows:
        raise ValueError("请启用并配准至少一张 Hα 原片")
    layers = []
    for row in rows:
        ctx.check()
        path = ctx.verify(row)
        key = model_key(doc,row)
        entry = (models or {}).get(key,{})
        model = entry.get("model")
        if entry.get("model_key") != key or not model or not (0 < entry.get("ratio",0) <= 1):
            raise ValueError(path.name + " · 请先完成当前底图的 Hα 配准")
        layers.append((path,_ha_output_model(model,pitch,offset),row))
        depends.append(row)
    return layers


def aligned_ha(doc,ctx,pitch,offset,depends,*,rebuild=True):
    from meteor_align import ha_registration
    ha = doc["ha"]
    saved = ha["info"]
    model_rows = ha.get("inputs")
    if model_rows is None:
        model_rows = [row for row in doc["photos"] if row["role"] == "ha" and row["id"] in saved]
    if {row["id"] for row in model_rows} != set(saved):
        raise ValueError("已采用 Hα 的原片记录不完整，请重新融合")
    depends.extend([ha,*model_rows])
    target = None
    layers = []
    source_base = ctx.verify(doc["base"])
    for row in model_rows:
        ctx.check()
        path = ctx.verify(row)
        model = saved[row["id"]].get("model")
        if model is None:
            if not rebuild:
                continue
            ctx.progress("为旧工程重建 Hα 配准 · "+path.name)
            if target is None:
                target = ha_registration.prepare_target(source_base,ctx.stitch_record(doc),cancelled=ctx.cancelled)
            model,_ = ha_registration.register(path,target,cancelled=ctx.cancelled,pairs=row.get("pairs") or None)
        layers.append((path,_ha_output_model(model,pitch,offset),row))
    return layers


def render_ha(doc,ctx,base,sky,layers,grid):
    from meteor_align import ha_image
    ha = doc["ha"]
    size = (base["width"],base["height"])
    if size == (ha["width"],ha["height"]):
        return ha
    pitch,offset = grid
    config = ha.get("settings",{})
    region = config.get("region",doc["region"])
    if region:
        # Convert the half-open edges of the original pixel region.
        l,t,r,b = region
        w,h = size
        at = (np.asarray([l,t,r,b])-.5-np.tile(offset,2))/pitch+.5
        region = np.clip(np.ceil(at),[0,0,0,0],[w,h,w,h]).astype(int).tolist()
        if region[0] >= region[2] or region[1] >= region[3]:
            return base
    samples = [((np.asarray(row.get("samples",[])).reshape(-1,2)-offset)/pitch).tolist()
               for _,_,row in layers]
    opts = dict(strength=config.get("strength",doc["strength"])/100,
                star_protection=config.get("protect",doc["protect"])/100,
                overlap=ha.get("overlap",doc["overlap"]),region=region,
                separations=[row.get("separation",50) for _,_,row in layers],
                background_samples=samples,suppress_background=config.get("extract",doc["extract"]),
                cancelled=ctx.cancelled)
    if sky:
        opts["mask_path"] = ctx.verify(sky)
    dest = ctx.out/"target-ha.tif"
    ctx.progress("按输出尺寸从 Hα 原片重新融合")
    ctx.space(size[0]*size[1]*16+1_000_000)
    ha_image.export_composite(ctx.verify(base),[(path,model) for path,model,_ in layers],dest,**opts)
    return ctx.describe(dest)

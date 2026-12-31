"""Coordinate delivery from the original material into the requested TIFF grid."""

def dimensions(doc):
    import export_plan
    pano=export_plan.delivery_source(doc)
    if pano:return export_plan.size(pano['native'],export_plan.options(doc))
    base = doc["base"]
    if not base:
        return 0,0
    width,height = base["width"],base["height"]
    if base.get("adopted_preview"):
        native = base["adopted_pano"]["native"]
        width = base.get("adopted_width") or native[0]
        height = max(2, round(native[1] * width / native[0]))
    options = doc["output"]
    scale = options["scale"]
    if scale == 2 or scale == 3 and (options["width"] or width) == width:
        return width,height
    panorama = (base.get("adopted_pano") or doc.get("pano")) if base["origin"] == "pano" else None
    limit = 2
    target_width = (max(limit,round(width*.25)),max(limit,round(width*.5)),width,
                    max(limit,options["width"] or width))[scale]
    original = panorama["native"] if panorama else (width,height)
    return target_width,max(limit,round(target_width*original[1]/original[0]))


def _ha_mask_source(doc, ha):
    import sky_mask
    if ha.get("legacy_adoption"):
        return None  # Frozen 1.3.1 effect retains its own mask and signature.
    settings = ha.get("settings",{})
    path = settings.get("mask")
    if path and (settings.get("mask_kind") in ("custom","terrain") or "target" in path):
        return path
    if not settings.get("use_sky",doc["use_sky"]):
        return path
    sky = doc.get("sky")
    if not sky or not sky.get("confirmed"):
        raise ValueError("请确认工程天空遮罩并重新采用 Hα 融合")
    terrain = sky_mask.terrain_row(sky)
    if not path or terrain["stamp"] != path["stamp"]:
        raise ValueError("旧版 Hα 使用了含云层的天空遮罩，请重新采用 Hα 融合")
    return terrain


def _legacy(doc,ctx,size,channels,dependencies):
    adoption = doc["ha"].get("legacy_adoption")
    if not adoption:
        return None
    base = doc["base"]
    if adoption["kind"]=="gain_plane":
        if channels or size!=(base["width"],base["height"]):
            raise ValueError("旧工程仅保存 Hα 增益平面，仅可交付已采用尺寸的增强图。更改尺寸或单色通道需重新配准融合")
    elif adoption["kind"]=="panorama_recipe":
        from meteor_align import ha_recipe
        for signed in ha_recipe.dependencies(adoption["effect"]):
            row = dict(path=signed[0],stamp=signed)
            ctx.verify(row)
            dependencies.append(row)
    else:
        raise ValueError("未知的旧工程 Hα 配方，请重新配准融合")
    return adoption


def check_signature(doc,ha_models=None):
    """Bind the disposable range report to the document inputs and output settings."""
    from hashlib import sha256
    import json
    fields = ("base","pano","sky","ha","merge","photos","bits","output","use_sky")
    from processing import adopted_doc
    adopted=adopted_doc(doc)
    data = [3, [adopted.get(field) for field in fields], ha_models or {}]
    return sha256(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False).encode("utf-8")).hexdigest()


def clipped_selections(ranges):
    return sorted((item["id"], item["bounds"]) for item in ranges
                  if item["canvas_status"] == "clipped" and not item.get("skipped"))


def _confirmation(signature,size,bits,ranges):
    from hashlib import sha256
    import json
    clipped = clipped_selections(ranges)
    if not clipped:
        return None
    return sha256(json.dumps([signature,size,bits,clipped],sort_keys=True).encode("utf-8")).hexdigest()


def _delivery_ranges(ranges):
    return {item["id"]: (item["canvas_status"],item.get("skipped"),item["bounds"]) for item in ranges}


def inspect(doc,ctx,ha_models=None):
    """Check the chosen layers and sample only candidate regions in the current output grid."""
    import export_grid
    import meteor_validity
    import sky_mask
    from processing import classification_block, selected
    base = doc["base"]
    if not base:
        raise ValueError("请先采用底图")
    ctx.verify(base)
    size = dimensions(doc)
    export_grid.transform(doc,ctx,size)
    wanted = doc["output"]["include"]
    if not wanted:
        raise ValueError("请勾选至少一种输出内容")
    automatic = doc["output"]["preset"] == 0
    rows = selected(doc,"meteor")
    kept = [row for row in rows if any(c["state"] == 1 for c in row["candidates"])]
    eligible = [row for row in kept if not classification_block(row)]
    needs_tracks = bool({"meteors","layerOnly"}.intersection(wanted))
    ha = doc["ha"]
    needs_rgb = "rgbHa" in wanted or (bool(ha and eligible) and
                ("meteors" in wanted or needs_tracks and (doc["merge"] or {}).get("method") == "sphere"))
    channel_keys = {"merge","separateHa"}.intersection(wanted)
    needs_ha = needs_rgb or bool(channel_keys)
    diagnostics = []
    dependencies,ranges = [base],[]
    layers = ["base"] if "base" in wanted else []
    if needs_tracks and kept:
        missing = []
        for row in kept:
            if reason := classification_block(row):
                for candidate in row["candidates"]:
                    if candidate["state"] == 1:
                        report = dict(meteor_validity.report(row,candidate,[]),canvas_status="unknown")
                        missing.append(meteor_validity.skip(report,"source_sky",reason))
        methods = {(row.get("alignment") or {}).get("method","relative") for row in eligible}
        if len(methods) > 1:
            diagnostics.append("请统一保留原片的星点定位方式")
        elif methods:
            if methods == {"sphere"}:
                import sphere_alignment as meteors
            else:
                import export_meteors as meteors
            try:
                ranges,observed = meteors.inspect(doc,ctx,size)
            except ValueError as exc:
                diagnostics.append(str(exc))
            else:
                dependencies.extend(observed)
                if any(not item.get("skipped") for item in ranges):
                    layers.extend(["layer","mask"])
                    if "meteors" in wanted:
                        layers.append("composite")
                else:
                    diagnostics.append("当前输出尺寸没有可合成的保留选区")
        ranges.extend(missing)
        if ranges and (skipped:=sum(bool(item.get("skipped")) for item in ranges)):
            diagnostics.append(f"{skipped} 条保留选区无法交付，请在范围检查逐项修正或排除后重试")
        if not doc["merge"]:
            diagnostics.append("请先合并保留的流星选区")
    elif needs_tracks and not automatic:
        diagnostics.append("请先保留并合并流星选区")
    if needs_ha:
        if ha:
            dependencies.append(ha)
            try:
                _legacy(doc,ctx,size,bool(channel_keys),dependencies)
                if needs_rgb and (mask := _ha_mask_source(doc,ha)):
                    ctx.verify(mask)
                    dependencies.append(mask)
                if channel_keys or needs_rgb and size != (base["width"],base["height"]):
                    pitch,offset = export_grid.transform(doc,ctx,size)
                    export_grid.aligned_ha(doc,ctx,pitch,offset,dependencies,rebuild=False)
            except ValueError as exc:
                diagnostics.append(str(exc))
            else:
                layers.extend(key for key in ("rgbHa","merge","separateHa") if key in wanted)
        else:
            if channel_keys == {"separateHa"}:
                try:
                    pitch,offset = export_grid.transform(doc,ctx,size)
                    export_grid.draft_ha(doc,ctx,pitch,offset,dependencies,ha_models)
                except ValueError as exc:
                    diagnostics.append(str(exc))
                else:
                    layers.append("separateHa")
            elif channel_keys:
                diagnostics.append("请先完成 Hα 配准并融合")
            if needs_rgb and (not automatic or doc["fusion"] and ctx.selected(doc,"ha")):
                diagnostics.append("请先完成 Hα 融合，或调整输出内容")
    if "sky" in wanted:
        if doc.get("sky") and doc["sky"]["confirmed"]:
            sky = sky_mask.checked(doc,ctx)
            dependencies.extend([sky,sky["tiff"]])
            layers.append("sky")
        elif not automatic:
            diagnostics.append("请先确认当前底图的天空遮罩")
    if not layers and not diagnostics:
        diagnostics.append("请勾选至少一种可用的输出内容")
    ctx.check()
    signature = check_signature(doc,ha_models)
    doc["export_check"] = dict(signature=signature,size=list(size),bits=doc["bits"],
                               ranges=ranges,layers=layers,diagnostics=diagnostics,
                               confirmation=_confirmation(signature,size,doc["bits"],ranges))
    return dependencies


def prepare(doc,ctx,confirmed=None,dependencies=None,ranges=None,*,proof=False,ha_models=None):
    from copy import deepcopy
    import export_grid
    import sky_mask
    from meteor_align import ha_image

    dependencies = [] if dependencies is None else dependencies
    ranges = [] if ranges is None else ranges
    if not proof:
        dependencies.extend(inspect(doc,ctx,ha_models))
        report = doc["export_check"]
        if report["diagnostics"]:
            raise ValueError(" · ".join(report["diagnostics"]))
        required = report["confirmation"]
        if (required and confirmed != required) or (isinstance(confirmed,str) and confirmed != required):
            raise ValueError("当前输出的裁切选区需要重新检查并逐项确认")
    base = doc["base"]
    ctx.verify(base)
    wanted = doc["output"]["include"]
    automatic = doc["output"]["preset"] == 0
    stars = ctx.selected(doc,"ha") if doc["fusion"] else []
    tracks = any(c["state"] == 1 for p in ctx.selected(doc,"meteor") for c in p["candidates"])
    merged,ha = doc["merge"],doc["ha"]
    include_tracks = "meteors" in wanted or "layerOnly" in wanted
    include_channels = "merge" in wanted or "separateHa" in wanted
    if include_tracks and not merged and (tracks or not automatic):
        raise ValueError("请先合并保留的流星选区")
    if "rgbHa" in wanted and not ha and (stars or not automatic):
        raise ValueError("请先完成 Hα 融合，或调整输出内容")
    layer_only = "meteors" not in wanted
    sphere = bool(include_tracks and merged and merged.get("method") == "sphere")
    needs_reference_pixels = bool(include_tracks and merged and (sphere or not layer_only))
    if include_tracks and merged:
        if sky_mask.checked(doc,ctx)["stamp"] != merged.get("sky_stamp"):
            raise ValueError("天空遮罩已改变，请重新合并")
    size = dimensions(doc)
    pitch,offset = export_grid.transform(doc,ctx,size)
    needs_ha = bool(ha and ("rgbHa" in wanted or needs_reference_pixels))
    legacy = (_legacy(doc,ctx,size,include_channels,dependencies)
              if ha and (include_channels or needs_ha) else None)
    target_base = None
    if "base" in wanted or needs_ha or needs_reference_pixels:
        target_base = export_grid.render_base(doc,ctx,size,dependencies)
    target_sky = None
    layer_names = {}
    if "sky" in wanted and doc["sky"] and doc["sky"]["confirmed"]:
        target_sky = export_grid.render_sky(doc,ctx,size,pitch,offset,dependencies)
    if "base" in wanted:
        layer_names["base"] = target_base
    target_ha = None
    ha_layers = []
    new_grid = size != (base["width"],base["height"])
    effect = legacy.get("effect") if legacy else None
    mask_source = _ha_mask_source(doc,ha) if needs_ha else None
    if needs_ha and new_grid:
        # The source checkout stores skyseg outside the engine tree. Bind
        # the verified model for both proof and delivery, including RGB only.
        from resources import activate
        activate(stars=False)
    if needs_ha and new_grid and not legacy:
        import ha_native
        effect = ha_native.adopted_recipe(doc,ctx,mask_source,dependencies)
    if include_channels or needs_ha and new_grid and not effect:
        ha_image.scratch_directory.set(ctx.job)
        if ha:
            ha_layers = export_grid.aligned_ha(doc,ctx,pitch,offset,dependencies)
        else:
            ha_layers = export_grid.draft_ha(doc,ctx,pitch,offset,dependencies,ha_models)
    if needs_ha:
        if legacy and not new_grid:
            ctx.verify(ha)
            target_ha = ha
        elif effect:
            from meteor_align import ha_recipe,target_sky
            ref = ctx.stitch_record(doc)
            geom = ref["stitch_geometry"]["pto"]
            grid = target_sky.coordinates(ctx.verify(dict(path=geom[0],stamp=geom)).read_bytes(),size)
            result = ctx.out/"legacy-rgb-ha.tif"
            ha_image.scratch_directory.set(ctx.job)
            ctx.space(size[0]*size[1]*16+1_000_000)
            ha_recipe.write_rgb(ctx.verify(target_base),result,effect,size,grid,ctx.job,16,ctx.cancelled)
            target_ha = ctx.describe(result)
        else:
            ha_sky = (export_grid.render_mask(mask_source,ctx,size,pitch,offset,dependencies,"target-ha-mask.tif")
                      if mask_source else None)
            target_ha = export_grid.render_ha(doc,ctx,target_base,ha_sky,ha_layers,(pitch,offset))
        dependencies.append(ha)
        if "rgbHa" in wanted:
            layer_names["ha"] = target_ha
    if include_tracks and merged:
        working = deepcopy(doc)
        folder = ctx.out/"target-meteors"
        folder.mkdir()
        allowed = proof or bool(report["confirmation"])
        if sphere:
            import sphere_alignment
            dependencies.extend(sphere_alignment.merge(working,ctx,target_ha or target_base,size,folder,
                                                allow_clip=allowed,bits=doc["bits"],layer_only=layer_only))
        else:
            import export_meteors
            background = not layer_only and doc["output"].get("background",True)
            dependencies.extend(export_meteors.merge(working,ctx,target_ha or target_base or ha or base,size,folder,
                                                     background=background,layer_only=layer_only,
                                                     allow_clip=allowed,bits=doc["bits"]))
        result = working["merge"]
        if not proof and _delivery_ranges(result["ranges"]) != _delivery_ranges(report["ranges"]):
            raise ValueError("实际交付范围与检查结果不同，请重新检查选区与遮罩")
        ranges.extend(result["ranges"])
        layer_names.update(layer=result["layer"],mask=result["mask"])
        if "meteors" in wanted:
            layer_names["composite"] = result
    if target_sky and "sky" in wanted:
        layer_names["sky"] = target_sky
    if include_channels:
        reference = target_base or base
        render_path = ctx.verify(reference)
        count = len(ha_layers) if "separateHa" in wanted else 0
        ctx.output_space([reference]*(count+int("merge" in wanted)))
        if "separateHa" in wanted:
            for i,(path,model,_) in enumerate(ha_layers,1):
                ctx.check()
                name = f"ha-aligned-{i:03}"
                dest = ctx.out/(name+".tif")
                ctx.progress("输出对齐 Hα · "+path.name)
                ha_image.export_aligned(render_path,path,model,dest,monochrome=True,
                                        canvas_size=size,cancelled=ctx.cancelled)
                layer_names[name] = ctx.describe(dest)
        if "merge" in wanted:
            dest = ctx.out/"ha-merged.tif"
            ctx.progress("合并 Hα 单通道")
            ha_image.export_merged(render_path,[(path,model) for path,model,_ in ha_layers],dest,
                                   canvas_size=size,overlap=ha.get("overlap",doc["overlap"]),
                                   cancelled=ctx.cancelled)
            layer_names["ha-merged"] = ctx.describe(dest)
    if not layer_names:
        raise ValueError("请勾选至少一种可用的输出内容")
    return layer_names


def verify_layer(row,dest,item,bits,size,base,base_linear,ctx):
    """Verify the staged file, including files copied from a previous checkpoint."""
    import tifffile as tf
    from meteor_align.display_color import is_linear_srgb

    with tf.TiffFile(ctx.verify(row)) as source, tf.TiffFile(dest) as output:
        p,q=source.pages[0],output.pages[0]
        if (item['bits']!=bits or (item['width'],item['height'])!=size
                or p.photometric!=q.photometric or p.samplesperpixel!=q.samplesperpixel
                or p.extrasamples!=q.extrasamples):
            raise ValueError('交付尺寸、位深、通道或 Alpha 核验失败')
        linear=is_linear_srgb(q)
        if (p.tags.valueof(34675)!=q.tags.valueof(34675) or is_linear_srgb(p)!=linear
                or (q.photometric==tf.PHOTOMETRIC.RGB and
                    (item['profile']!=base['profile'] or linear!=base_linear))):
            raise ValueError('交付 ICC 或线性 sRGB 标记与源图层或底图不一致')


def encode(row,dest,bits,size,ctx):
    """Resample at pixel centres. Interpolate straight RGBA as premultiplied values."""
    import numpy as np
    import tifffile as tf
    from meteor_align.display_color import tiff_color_options
    from meteor_align.panorama_encoding import needs_bigtiff
    w,h=size
    with tf.TiffFile(ctx.verify(row)) as tif:
        p=tif.pages[0]
        if not p.is_memmappable:ctx.space(p.nbytes+32_000_000)
        pixels=p.asarray(out='memmap',maxworkers=2)
        straight_alpha=p.extrasamples==(tf.EXTRASAMPLE.UNASSALPHA,)
        sw,sh=p.imagewidth,p.imagelength
        dtype=np.uint16 if bits==16 else np.uint8
        if (w,h)==(sw,sh) and bits==p.bitspersample:
            output=pixels
        else:
            # The uncompressed staging map is kept in the isolated job directory.
            from tempfile import TemporaryFile
            scratch=TemporaryFile(dir=ctx.job)
            ctx.space(w*h*p.samplesperpixel*(bits//8)+32_000_000)
            output=np.memmap(scratch,mode='w+',dtype=dtype,shape=(h,w)+pixels.shape[2:])
            def axis(old,new):
                v=np.clip((np.arange(new)+.5)*old/new-.5,0,old-1)
                start=v.astype(np.int64)
                return start,np.minimum(start+1,old-1),(v-start).astype(np.float32)
            x,x1,fx=axis(sw,w)
            y,y1,fy=axis(sh,h)
            if pixels.ndim==3:fx=fx[:,None]
            step=max(1,min(128,700000//w))
            for top in range(0,h,step):
                ctx.check()
                sl=slice(top,top+step)
                if (sw,sh)==(w,h):
                    band=pixels[sl].astype(np.float32)
                else:
                    dy=fy[sl].reshape((-1,)+(1,)*(pixels.ndim-1))
                    def sample(yy,xx):
                        values=pixels[yy[sl,None],xx].astype(np.float32)
                        if straight_alpha:values[...,:-1]*=values[...,-1:]
                        return values
                    band=((1-dy)*((1-fx)*sample(y,x)+fx*sample(y,x1))+
                          dy*((1-fx)*sample(y1,x)+fx*sample(y1,x1)))
                    if straight_alpha:band[...,:-1]/=np.maximum(band[...,-1:],1e-12)
                if p.bitspersample!=bits:band*=257 if bits==16 else 1/257
                output[sl]=np.clip(np.rint(band),0,np.iinfo(dtype).max)
        ctx.check()
        tf.imwrite(dest,output,photometric=p.photometric,extrasamples=p.extrasamples or None,
                   compression='lzw',maxworkers=2,resolution=(300,300),
                   bigtiff=needs_bigtiff(size,bits),**tiff_color_options(p))
        if output is not pixels:
            del output
            scratch.close()

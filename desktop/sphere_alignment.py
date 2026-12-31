"""Run the pinned MeteorCraft spherical solver and compositor inside the Lab worker."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree

from meteor_align import external_panorama, external_tiff, formal_meteor_export as formal
from meteor_align import stitch_meteor, stitch_meteor_layer, target_sky
from meteor_align.panorama_encoding import lzw_tiff_bytes
import sphere_local
import meteor_validity as validity
import source_sky
from meteor_guard import checked_polygon, validate_selections


def _reference(doc, ctx, alignment=None):
    base = doc["base"]
    image = ctx.verify(base)
    record = ctx.stitch_record(doc)
    if record is not None:
        return record
    record = dict(flavor="external", image=str(image), image_signature=base["stamp"],
                  size=[base["width"], base["height"]])
    identity = (alignment or {}).get("identity", {})
    if identity.get("image") == base["stamp"]:
        record["external_chart"] = identity["chart"]
    return record


def _reference_inputs(doc, record):
    if record["flavor"] == "external":
        return [doc["base"]]
    geometry = record["stitch_geometry"]
    deps = [geometry["pto"], *geometry["sources"]]
    return [doc["base"], doc["pano"], *[dict(path=s[0], stamp=s) for s in deps]]


def _size(base):
    return base["width"], base["height"]


def _display_model(model, size, composition):
    if composition is None:
        scaled = stitch_meteor_layer.resized_model(model, size)
        pitch, offset = external_tiff.coordinates(model["chart"]["size"], size)
    else:
        plan = formal.PairPlan(composition, size, model["chart"], [], [], [(None, model, [])])
        _, scaled, _ = next(formal.scaled_sources(plan, size))
        pitch, offset = target_sky.coordinates(composition, size)
    if scaled.get("holdout"):
        for star in scaled["holdout"]:
            for key in ("target", "predicted"):
                star[key] = ((np.asarray(star[key]) - offset) / pitch).tolist()
    return scaled, pitch


def _clip_outline(points, size):
    # Pixel centres are integers; the physical edge is half a pixel away.
    for axis, border, sign in ((0, -.5, 1), (0, size[0]-.5, -1),
                               (1, -.5, 1), (1, size[1]-.5, -1)):
        inside = (points[:, axis] - border) * sign >= 0
        if inside.all():
            continue
        if not inside.any():
            return []
        clipped = []
        for a, b, ia, ib in zip(np.roll(points, 1, axis=0), points, np.roll(inside, 1), inside):
            if ia != ib:
                clipped.append(a + (b-a) * ((border-a[axis]) / (b[axis]-a[axis])))
            if ib:
                clipped.append(b)
        points = np.asarray(clipped)
    return points.tolist() if len(points) >= 3 else []


def _outlines(polygon, model, size):
    # Subdivide source edges before projection to retain curved tracks and seam crossings.
    edges = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(a-b)/4)+1), endpoint=False)
                            for a, b in zip(polygon, np.roll(polygon, -1, axis=0))])
    points = stitch_meteor.forward(edges, model)
    period = stitch_meteor_layer._wrap_period(model)
    if period is None:
        shifts = (0,)
    else:
        points[:, 0] = np.unwrap(points[:, 0], period=period)
        first = int(np.ceil((-.5 - points[:, 0].max()) / period))
        last = int(np.floor((size[0]-.5 - points[:, 0].min()) / period))
        shifts = (k * period for k in range(first, last + 1))
    return [line for shift in shifts if (line := _clip_outline(points + [shift, 0], size))]


def _shift_model(model, delta):
    if not any(delta):
        return model
    shifted = deepcopy(model)
    corr = np.array(model.get("correction", np.zeros((6,2))), dtype=float)
    corr[0] += delta
    shifted["correction"] = corr.tolist()
    return shifted


def _project(row, model, size, ctx, *, preserve=True):
    measured = np.asarray([star["target"] for star in model.get("holdout", [])])
    period = stitch_meteor_layer._wrap_period(model)
    if period is not None and len(measured):
        measured = np.concatenate((measured - [period, 0], measured, measured + [period, 0]))
    tree = cKDTree(measured) if len(measured) else None
    camera = model["camera"]
    for candidate in row["candidates"]:
        ctx.check()
        polygon = np.asarray(candidate["polygon"], dtype=float)
        check = candidate.get("projection", {}).get("check") if preserve else None
        adjusted = sphere_local.corrected(model, candidate) if check else model
        local_model = _shift_model(adjusted, candidate.get("landing",(0,0)))
        try:
            boxes, clipped = stitch_meteor_layer.projected_regions(polygon, local_model, size)
        except ValueError as error:
            result = dict(outlines=[], canvas_status="outside", local_status=str(error))
        else:
            outlines = _outlines(polygon, local_model, size) if boxes else []
            status = "clipped" if clipped else "inside"
            supported = (bool(outlines) and not clipped and tree is not None
                         and all(tree.query(line)[0].max() <= size[0]*.04 for line in outlines)
                         and stitch_meteor.monotone(polygon, np.asarray(camera["size"]), camera["kind"],
                                                    camera["focal"], np.asarray(camera["params"])))
            result = dict(outlines=outlines, canvas_status=status if boxes else "outside",
                          local_status=("附近有核对星" if supported else "轨迹位置待核对") if boxes
                          else "超出画布")
        if check:
            result["check"] = check
        candidate["projection"] = result


def _checked_projection(doc, ctx, row, model, automatic=True):
    base = doc["base"]
    size = _size(base)
    _project(row, model, size, ctx, preserve=automatic)
    sky = doc.get("sky")
    if automatic and base["origin"] == "external":
        pending = [c for c in row["candidates"] if "check" not in c["projection"]
                   and not any(c.get("landing", ()))]
        if pending:
            try:
                # Editable mattes affect visibility only, never the saved astrometry.
                sphere_local.verify_regions(dict(row, candidates=pending), base, model, ctx)
            except InterruptedError:
                raise
            except (OSError, ValueError, np.linalg.LinAlgError) as exc:
                ctx.progress("局部星点无法完成校验 · " + str(exc))
                for c in pending:
                    c["projection"]["check"] = dict(status="uncertain", reason="局部星点校验失败，请手工核对落点")
            _project(row, model, size, ctx)
    with validity.matte(sky,ctx) as mask:
        sphere_local.review(row,mask)
        validity.review_row(doc,row,mask,ctx)


def _matches(alignment, row, target):
    return (alignment.get("method") == "sphere" and alignment["source"] == row["stamp"]
            and alignment["target"] == target["stamp"])


def import_reference(doc,ctx,path):
    import meteor_icrs
    base = doc["base"]
    if not base or base["origin"] != "external":
        raise ValueError("请先采用外部全景 TIFF")
    return use_reference(doc, meteor_icrs.inspect(base,path,ctx))


def use_reference(doc, ref):
    """Bind a checked model and drop products derived from an earlier mapping."""
    base = doc["base"]
    if ref != base.get("astrometry"):
        base["astrometry"] = ref
        for row in doc["photos"]:
            if row["role"] == "meteor":
                row.pop("alignment",None)
                row.pop("problem",None)
                for candidate in row["candidates"]:
                    candidate.pop("projection",None)
                    candidate.pop("landing",None)
                    candidate.pop("validity",None)
        doc["merge"] = doc["export"] = doc["export_check"] = None
    return [base,ref]


def _icrs_project(row,base,target,ctx):
    import meteor_icrs
    size = _size(base)
    alignment = row["alignment"]
    solved = bool((base.get("astrometry") or {}).get("solver_settings"))
    for candidate in row["candidates"]:
        ctx.check()
        vertices = np.asarray(candidate["polygon"])
        edges = np.concatenate([np.linspace(a,b,max(2,int(np.linalg.norm(b-a)/4)+1),endpoint=False)
                                for a,b in zip(vertices,np.roll(vertices,-1,axis=0))])
        mapping = meteor_icrs.Mapping(alignment["camera"],target,size,size,candidate.get("landing",(0,0)))
        points = mapping.forward(edges)
        outline = _clip_outline(points,size) if np.isfinite(points).all() else []
        inside = bool(outline) and np.all((points >= -.5) & (points <= np.asarray(size)-.5))
        description = "已使用自动解算模型落点" if solved else "已使用导入模型落点"
        candidate["projection"] = dict(outlines=[outline] if outline else [],
                                       canvas_status="inside" if inside else "clipped" if outline else "outside",
                                       local_status=description if outline else "超出画布或模型有效范围")


def _keep_manual(doc,ctx,row,target,ref=None):
    """A matching image stamp alone does not establish the adopted geometry."""
    prior = row.get("alignment") or {}
    if not (prior.get("manual") and prior.get("source") == row["stamp"]
            and prior.get("target") == target["stamp"]):
        return False
    if ref is not None:
        return (prior.get("method") == "icrs" and prior.get("reference") == ref["stamp"]
                and bool(prior.get("camera")))
    if prior.get("method") != "sphere":
        return False
    _current_model(doc,ctx,row,None)
    return True


def _icrs_register(doc,ctx,rows,manual=False,*,replace_manual=False):
    import meteor_icrs
    base,target = doc["base"],doc["ha"] or doc["base"]
    ctx.verify(target)
    model,ref = meteor_icrs.bound(base,ctx)
    changed = False
    for original in rows:
        path = ctx.verify(original)
        protected = _keep_manual(doc,ctx,original,target,ref)
        if protected and not manual and not replace_manual:
            ctx.progress("保留人工天球定位 · " + path.name)
            if any("projection" not in c for c in original["candidates"]):
                _icrs_project(original,base,model,ctx)
                with validity.matte(doc.get("sky"),ctx) as mask:
                    sphere_local.review(original,mask)
                    validity.review_row(doc,original,mask,ctx)
                changed = True
            continue
        row = deepcopy(original) if protected else original
        changed = True
        ctx.progress(("手工拟合 · " if manual else "用共同底图天球模型定位 · ") + path.name)
        try:
            camera,p95,measured = (meteor_icrs.manual(row,base,model) if manual
                                   else meteor_icrs.auto(path,base,model,ctx,row=row))
        except (ValueError,OSError) as error:
            if protected:
                raise ValueError(f"{path.name} 重算失败，保留原手工定位 · {error}") from error
            if manual:
                raise
            row.pop("alignment",None)
            for candidate in row["candidates"]:
                candidate.pop("projection",None)
            row["problem"] = str(error)
            continue
        row["alignment"] = dict(method="icrs",source=row["stamp"],target=target["stamp"],
                                reference=ref["stamp"],camera=camera,p95=p95,holdout_stars=len(measured),
                                manual=manual)
        _icrs_project(row,base,model,ctx)
        with validity.matte(doc.get("sky"),ctx) as mask:
            sphere_local.review(row,mask)
            validity.review_row(doc,row,mask,ctx)
        row.pop("problem",None)
        if protected:
            original.clear()
            original.update(row)
    if changed:
        doc["merge"] = doc["export"] = doc["export_check"] = None
    return rows+[base,ref]+([target] if target is not base else [])


def align(doc, ctx, *, replace_manual=False):
    """Solve each enabled exposure, keeping the solver's unscaled chart and signatures."""
    base = doc["base"]
    target = doc["ha"] or base
    ctx.verify(target)
    inputs = ctx.selected(doc, "meteor")
    if not inputs:
        raise ValueError("请启用流星原片")
    if base.get("astrometry"):
        return _icrs_register(doc,ctx,inputs,replace_manual=replace_manual)
    record = _reference(doc, ctx)
    external = record["flavor"] == "external"
    composition, prepared = None, None
    geometry = [base["stamp"]]
    changed = False
    for original in inputs:
        path = ctx.verify(original)
        protected = _keep_manual(doc,ctx,original,target)
        if protected and not replace_manual:
            ctx.progress("保留手工球面定位 · " + path.name)
            if external:
                record["external_chart"] = original["alignment"]["identity"]["chart"]
            if any("projection" not in c for c in original["candidates"]):
                model, _ = _current_model(doc,ctx,original,None)
                _checked_projection(doc,ctx,original,model,automatic=False)
                changed = True
            continue
        if not external and prepared is None:
            prepared = stitch_meteor.prepare(record, ctx.cancelled, ctx.progress)
            chart, *_, geometry = prepared
            composition = Path(geometry[0][0]).read_bytes()
        row = deepcopy(original) if protected else original
        changed = True
        ctx.progress("球面定位 · " + path.name)
        row.pop("alignment", None)
        for candidate in row["candidates"]:
            candidate.pop("projection", None)
        try:
            if external:
                model, metrics, chart = external_panorama.solve(path, record, ctx.cancelled, ctx.progress)
                record["external_chart"] = chart
            else:
                model, metrics = stitch_meteor.solve(path, prepared, ctx.cancelled)
            identity = stitch_meteor.base_identity(record, chart, geometry)
            scaled, pitch = _display_model(model, _size(base), composition)
            _checked_projection(doc, ctx, row, scaled)
            row["alignment"] = dict(method="sphere", model=model, identity=identity,
                                    source=row["stamp"], target=target["stamp"],
                                    p95=float(metrics["holdout_p95_px"] / pitch),
                                    holdout_stars=int(metrics["holdout_stars"]))
            row.pop("problem", None)
        except InterruptedError:
            raise
        except (OSError, ValueError) as error:
            if protected:
                raise ValueError(f"{path.name} 重算失败，保留原手工定位 · {error}") from error
            for candidate in row["candidates"]:
                candidate.pop("projection", None)
            row["problem"] = str(error) or type(error).__name__
        if protected:
            original.clear()
            original.update(row)
    if changed:
        doc["merge"] = doc["export"] = doc["export_check"] = None
    return inputs + _reference_inputs(doc, record) + ([target] if doc["ha"] else [])


def manual(doc, ctx, uid):
    """Fit the selected photo against the adopted base using measured pixel centres."""
    rows = ctx.selected(doc, "meteor")
    row = next((p for p in rows if p["id"] == uid), None)
    if not row or len(row.get("pairs", [])) < 8:
        raise ValueError("请启用当前原片并选取至少八对分散同名星")
    base = doc["base"]
    target = doc["ha"] or base
    if base.get("astrometry"):
        return _icrs_register(doc,ctx,[row],manual=True)
    prior = next((p["alignment"] for p in rows
                  if _matches(p.get("alignment", {}), p, target)), None)
    record = _reference(doc, ctx, prior)
    chart, geometry, deps = stitch_meteor.geometry(record)
    composition = geometry.read_bytes() if geometry else None
    size = _size(base)
    pitch, offset = (target_sky.coordinates(composition, size) if composition is not None
                     else external_tiff.coordinates(chart["size"], size))
    pairs = row["pairs"]
    source = np.asarray([p["source"] for p in pairs], float)
    destination = np.asarray([p["target"] for p in pairs], float) * pitch + offset
    ctx.progress("拟合并核对同名星 · " + ctx.verify(row).name)
    model, metrics = stitch_meteor.manual_fit(source, destination, _size(row), chart,
                                              estimate_focal=True)
    scaled, pitch = _display_model(model, size, composition)
    _checked_projection(doc, ctx, row, scaled, automatic=False)
    row["alignment"] = dict(method="sphere", manual=True, model=model,
                            identity=stitch_meteor.base_identity(record, chart, deps),
                            source=row["stamp"], target=target["stamp"],
                            p95=float(metrics["holdout_p95_px"] / pitch),
                            holdout_stars=int(metrics["holdout_stars"]))
    row.pop("problem", None)
    doc["merge"] = doc["export"] = None
    return [row] + _reference_inputs(doc, record) + ([target] if doc["ha"] else [])


def _current_model(doc, ctx, row, reference):
    base, target = doc["base"], doc["ha"] or doc["base"]
    alignment = row.get("alignment", {})
    name = Path(row["path"]).name
    if not _matches(alignment, row, target):
        raise ValueError("请先完成球面定位 · " + name)
    if reference is None:
        record = _reference(doc, ctx, alignment)
        chart, geometry, deps = stitch_meteor.geometry(record)
        reference = (record, stitch_meteor.base_identity(record, chart, deps),
                     geometry.read_bytes() if geometry else None)
    _, identity, composition = reference
    if alignment["identity"] != identity or alignment["model"]["chart"] != identity["chart"]:
        raise ValueError("球面定位所用底图几何已变化 · " + name)
    model, _ = _display_model(alignment["model"], _size(base), composition)
    return model, reference


def refresh(doc, ctx):
    """Reproject candidates added by detection since the last spherical alignment."""
    reference = None
    icrs_inputs = []
    for row in ctx.selected(doc, "meteor"):
        method = row.get("alignment", {}).get("method")
        if method == "sphere":
            model, reference = _current_model(doc, ctx, row, reference)
            _checked_projection(doc, ctx, row, model, not row["alignment"].get("manual"))
        elif method == "icrs":
            import meteor_icrs
            model,record = meteor_icrs.bound(doc["base"],ctx)
            _icrs_project(row,doc["base"],model,ctx)
            with validity.matte(doc.get("sky"),ctx) as mask:
                sphere_local.review(row,mask)
                validity.review_row(doc,row,mask,ctx)
            icrs_inputs = [doc["base"],record]
    return (_reference_inputs(doc, reference[0]) if reference else [])+icrs_inputs


def reproject(doc,ctx,uid,cid,polygon,landing):
    row = next((p for p in ctx.selected(doc,"meteor") if p["id"] == uid),None)
    if row is None:
        raise ValueError("原片已停用或移除")
    candidate = next((c for c in row["candidates"] if c["id"] == cid),None)
    points,offset = np.asarray(checked_polygon(row,polygon)),np.asarray(landing,dtype=float)
    if candidate is None or offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError("选区或落点无效")
    ctx.verify(row)
    changed_shape = candidate["polygon"] != points.tolist()
    recalculate = changed_shape and candidate.get("projection", {}).get("check", {}).get("status") == "corrected"
    if changed_shape:
        if not candidate.get("manual"):
            candidate.setdefault("original_polygon",candidate["polygon"])
        candidate.pop("projection", None)
    candidate.update(polygon=points.tolist(),landing=[0.,0.] if recalculate else offset.tolist(),edited=True)
    inputs = refresh(doc,ctx)
    if recalculate:
        if candidate["projection"].get("check", {}).get("status") not in ("corrected","verified"):
            raise ValueError("修改后的选区缺少局部星点支持，已保留原轨迹。请重新核对选区或手工配对。")
        if offset.any():
            candidate["landing"] = offset.tolist()
            model, _ = _current_model(doc, ctx, row, None)
            _project(row, model, _size(doc["base"]), ctx)
            with validity.matte(doc.get("sky"),ctx) as mask:
                sphere_local.review(row,mask)
                validity.review_row(doc,row,mask,ctx)
    doc["merge"] = doc["export"] = None
    return [row,*inputs]


def _ready_base(page, byteorder, size):
    return (page.shape == (size[1], size[0], 4) and page.dtype == np.uint16
            and page.compression.name == "LZW" and int(page.predictor) == 1 and byteorder == "<"
            and int(page.planarconfig) == 1 and tuple(map(int, page.extrasamples)) == (2,)
            and "XResolution" in page.tags and "YResolution" in page.tags)


def _alpha_mask(layer, mask, ctx):
    """Read official TIFF segments into a matching 16-bit grayscale mask."""
    with tifffile.TiffFile(layer) as tif:
        page = tif.pages[0]
        height, width = page.shape[:2]
        pixels = tifffile.memmap(mask, shape=(height, width), dtype=np.uint16, metadata=None,
                                photometric="minisblack", bigtiff=height*width*2 >= 2**32-2**25)
        signal = 0
        try:
            for block, position, _ in page.segments(maxworkers=1, buffersize=8*1024*1024):
                ctx.check()
                if block is None:
                    raise ValueError("球面流星透明层数据不完整")
                top, left = position[2:4]
                h = min(block.shape[1], height-top)
                w = min(block.shape[2], width-left)
                alpha = block[0, :h, :w, 3]
                pixels[top:top+h, left:left+w] = alpha
                signal += int(np.count_nonzero(alpha))
            pixels.flush()
        finally:
            pixels._mmap.close()
    if not signal:
        raise ValueError("保留选区没有产生可见流星信号，请核对天空遮罩和轨迹")
    return signal


def _sky_support(matte,grid,bounds,ctx):
    for l,t,r,b in bounds:
        for y in range(t,b,64):
            ctx.check()
            if target_sky.sample_mask(matte,grid,np.s_[y:min(b,y+64),l:r]).any():
                return True
    return False


def _sphere_signal(path,polygon,model,boxes,size,matte,grid,profile,transfer,base_alpha,ctx,bits):
    """Check candidate-sized tiles with the same sampling as the paired writer."""
    with tifffile.TiffFile(path) as tif:
        source_icc,_ = stitch_meteor_layer.meteor_profile(tif.pages[0],True)
    has_source = has_sky = False
    for area,alpha,flux in stitch_meteor_layer._resample(
            polygon,path,model,source_icc,profile,transfer,size,ctx.cancelled,boxes=boxes):
        if not validity.quantized(alpha,bits).any():
            continue
        has_source = True
        alpha,flux = target_sky.clip_signal(matte,grid,area,alpha,flux)
        support = validity.quantized(alpha,bits)
        if base_alpha:
            support &= base_alpha(area) == 65535
        if support.any():
            has_sky = True
            if (flux[support] > 0).any():
                return None
    return "no_signal" if has_sky else "blocked" if has_source else "empty"


def _evaluate(doc,ctx,size,sky,*,target=None,bits=16):
    validate_selections(doc,kept_only=True)
    from export_grid import transform
    base = doc["base"]
    reference = None
    sources,inputs,ranges = [],[sky,sky["tiff"]],[]
    pitch,offset = transform(doc,ctx,size)
    ratio = 1/pitch
    grid = None if pitch == 1 and not np.any(offset) else (pitch,offset)
    scoring = target or doc["ha"] or base
    target_path = ctx.verify(scoring)
    with tifffile.TiffFile(target_path) as tif:
        page = tif.pages[0]
        profile,transfer = stitch_meteor_layer.meteor_profile(page,True)
        exact_alpha = page.samplesperpixel == 4 and _size(scoring) == size
    def read_alpha(area):
        from meteor_align.detail_cache import read_window
        ys,xs=area
        return read_window(target_path,(xs.start,ys.start,xs.stop,ys.stop),channel=3)

    with validity.matte(sky,ctx) as matte:
        for row in ctx.selected(doc,"meteor"):
            candidates = [c for c in row["candidates"] if c["state"] == 1]
            if not candidates:
                continue
            path = ctx.verify(row)
            model,reference = _current_model(doc,ctx,row,reference)
            _project(row,model,_size(base),ctx)
            sphere_local.review(row,matte)
            validity.review_row(doc,row,matte,ctx)
            if size != _size(base):
                model,_ = _display_model(row["alignment"]["model"],size,reference[2])
            ctx.progress("核对球面保留流星 · "+path.name)
            try:
                source_sky = source_sky.delivery_region(row,path,"sphere")
            except source_sky.SourceSkyError as exc:
                for candidate in candidates:
                    report = dict(validity.report(row,candidate,[]),canvas_status="unknown")
                    ranges.append(validity.skip(report,"source_sky",str(exc)))
                continue
            for candidate in candidates:
                polygon = candidate["polygon"]
                corrected = sphere_local.corrected(model,candidate,ratio)
                local = _shift_model(corrected,np.asarray(candidate.get("landing",(0,0)))*ratio)
                try:
                    if source_sky is not None:
                        from meteor_align.core import selection_alpha
                        from export_meteors import _box
                        points = np.asarray(polygon)
                        extent = row["width"],row["height"]
                        l,t,r,b = _box(points,extent)
                        footprint,_ = selection_alpha((r-l,b-t),[points-[l,t]],0)
                        source_sky.check_selection(source_sky,extent,(l,t,r,b),footprint)
                    boxes,clipped = stitch_meteor_layer.projected_regions(polygon,local,size)
                except ValueError as exc:
                    reason = "source_sky" if isinstance(exc,source_sky.SourceSkyError) else "invalid"
                    result = validity.skip(validity.report(row,candidate,[]),reason,str(exc))
                    result["canvas_status"] = "unknown"
                    ranges.append(result)
                    continue
                bounds = [(int(low[0]),int(low[1]),int(high[0]),int(high[1])) for low,high in boxes]
                result = validity.report(row,candidate,bounds,clipped)
                ranges.append(result)
                if not boxes:
                    continue
                # A wholly blocked bounding region needs neither source decoding nor inversion.
                if not _sky_support(matte,grid,bounds,ctx):
                    validity.skip(result,"blocked")
                    continue
                try:
                    reason = _sphere_signal(path,polygon,local,boxes,size,matte,grid,profile,transfer,
                                            read_alpha if exact_alpha else None,ctx,bits)
                except (ValueError,np.linalg.LinAlgError,cv2.error) as exc:
                    validity.skip(result,"invalid",str(exc))
                    continue
                if reason:
                    validity.skip(result,reason)
                else:
                    projection = candidate["projection"]
                    if warning := projection.get("sky_warning") or projection.get("warning"):
                        result["warning"] = warning
                    sources.append((path,local,[polygon]))
            inputs.append(row)
    if reference:
        inputs.extend(_reference_inputs(doc,reference[0]))
    if doc["ha"]:
        inputs.append(doc["ha"])
    return sources,ranges,inputs


def inspect(doc,ctx,size):
    import sky_mask
    from copy import deepcopy
    _,ranges,inputs = _evaluate(deepcopy(doc),ctx,size,sky_mask.checked(doc,ctx),bits=doc["bits"])
    return ranges,inputs


def merge(doc, ctx, target=None, size=None, folder=None, allow_clip=True,bits=16,layer_only=False):
    """Render spherical tracks against the requested grid of the adopted geometry."""
    import sky_mask
    base = doc["base"]
    target = target or doc["ha"] or base
    size = size or _size(base)
    folder = folder or ctx.out
    target_path = ctx.verify(target)
    sky = sky_mask.checked(doc,ctx)
    if _size(target) != size or target["profile"] != base["profile"]:
        raise ValueError("Hα 底图尺寸或 ICC 与采用底图不符")
    sources,ranges,inputs = _evaluate(doc,ctx,size,sky,target=target,bits=bits)
    if not sources:
        validity.require_sources(ranges)
    valid = [item for item in ranges if not item.get("skipped")]
    if not allow_clip and any(item["canvas_status"] == "clipped" for item in valid):
        raise ValueError("目标尺寸下选区边界裁切，需明确确认")
    work_bytes = 32_000_000+sum(16*(r-l)*(b-t) for item in valid for l,t,r,b in item["bounds"])
    with tifffile.TiffFile(target_path) as tif:
        page = tif.pages[0]
        prepared = _ready_base(page,tif.byteorder,size)
        if not prepared:
            work_bytes += (0 if page.is_memmappable else page.nbytes)+lzw_tiff_bytes(size,16)
    ctx.output_space([target]*(3 if layer_only else 4))
    ctx.space(work_bytes)
    with validity.matte(sky,ctx) as adopted_matte:
        if size == _size(base):
            return _write_merge(doc,ctx,target,target_path,size,folder,sky,adopted_matte,
                                sources,ranges,inputs,prepared,layer_only)
        from export_grid import transform,matte_for
        pitch,offset = transform(doc,ctx,size)
        matte = matte_for(adopted_matte,size,pitch,offset,ctx)
    return _write_merge(doc,ctx,target,target_path,size,folder,sky,matte,sources,ranges,inputs,prepared,layer_only)


def _write_layer(base, plan, work, folder, ctx):
    from meteor_align.display_color import tiff_color_options
    from tempfile import TemporaryFile
    with tifffile.TiffFile(base) as tif, TemporaryFile(dir=work) as storage:
        page = tif.pages[0]
        profile, transfer = stitch_meteor_layer.meteor_profile(page, True)
        tile = (page.tilelength,page.tilewidth) if page.is_tiled else None
        block = tile or (page.rowsperstrip,plan.native_size[0])
        signals = formal._signals(plan,plan.native_size,storage,profile,transfer,block,
                                  formal.portion(ctx.progress,0,50),ctx.cancelled)
        segments = formal._segments(tif,signals,storage,True,block,transfer,
                                    formal.portion(ctx.progress,50,98),ctx.cancelled)
        tifffile.imwrite(folder/"流星透明层.tif",segments,shape=page.shape,dtype=np.uint16,
                         tile=tile,rowsperstrip=block[0],photometric="rgb",extrasamples="unassalpha",
                         compression="lzw",bigtiff=True,
                         resolution=(page.tags["XResolution"].value,page.tags["YResolution"].value),
                         resolutionunit=page.resolutionunit,**tiff_color_options(page))
        next(segments,None)


def _write_merge(doc,ctx,target,target_path,size,folder,sky,matte,sources,ranges,inputs,prepared,layer_only):
    # Track models are already scaled via the original geometry. The paired writer
    # receives the adopted TIFF as a fixed grid, so it samples the matte 1:1.
    plan = formal.PairPlan(None, size, sources[0][1]["chart"], [], [], sources,
                           sky=matte, external_image=target_path)
    options = dict(width=size[0], bits=16, format="tiff", color="source")
    with TemporaryDirectory(dir=ctx.job, prefix="sphere-pair-") as scratch:
        work = Path(scratch)
        if not prepared:
            ctx.progress("按原尺寸准备球面双图底图")
            normalized = work / "base.tif"
            external_tiff.prepare_base(target_path, normalized, size, work, ctx.cancelled)
            target_path = normalized
        if layer_only:
            _write_layer(target_path,plan,work,folder,ctx)
        else:
            formal.write_pair(target_path, plan, options, work, folder, ctx.progress, ctx.cancelled)
    layer, combined = (folder / name for name in ("流星透明层.tif", "流星合成图.tif"))
    mask = folder / "mask.tif"
    ctx.progress("核验球面透明度与遮罩")
    visible = _alpha_mask(layer, mask, ctx)
    layer_info, mask_info = map(ctx.describe, (layer, mask))
    composite = layer_info if layer_only else ctx.describe(combined)
    if any(_size(item) != size or item["bits"] != 16 for item in (composite, layer_info, mask_info)):
        raise ValueError("球面合成图、透明层或遮罩尺寸与位深不符")
    if composite["profile"] != target["profile"] or layer_info["profile"] != target["profile"]:
        raise ValueError("球面合成图或透明层的 ICC 与采用底图不符")
    doc["merge"] = dict(composite, method="sphere", layer=layer_info, mask=mask_info,
                        ranges=ranges, sky_stamp=sky["stamp"], visible_pixels=visible)
    doc["export"] = None
    return inputs

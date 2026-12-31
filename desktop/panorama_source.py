"""Panorama framing, source coverage and real-resolution Lab preview tiles."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import io

import cv2
import numpy as np
import tifffile
from PIL import Image
from meteor_align import desktop_framing as framing
from meteor_align import desktop_stitch as stitch
from meteor_align import native29
import local_chart
from meteor_align.stitch_meteor import chart_pixels, chart_rays
from meteor_align.viewport_renderer import ViewportRenderer, for_presentation


DEFAULT = dict(framing.DEFAULT, wrap_offset=0.)
RANGES = {
    "yaw": (-90, 90), "pitch": (-60, 60), "roll": (-45, 45),
    "rotation": (-180, 180), "zoom": (0.5, 3), "vertical": (-50, 50),
    "wrap_offset": (-180, 180), "left": (0, 45), "right": (0, 45), "top": (0, 45), "bottom": (0, 45),
}
MAX_TILE_SIDE = 513
MAX_TILES = 16
HUGIN_PREVIEW_BYTES = 300_000_000


def _frame_values(values):
    if not isinstance(values, dict) or values.keys() - DEFAULT.keys():
        raise ValueError("构图参数无效")
    values = {**DEFAULT, **values}
    for key, value in values.items():
        low, high = RANGES[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"构图参数超出范围：{key}")
    return {key: float(value) for key, value in values.items()}


def _geometry(path, signed, ctx):
    observed = ctx.stamp(path)
    if signed is not None and signed != observed:
        raise ValueError("拼接几何已变化，请重新生成全景")
    data = Path(path).read_bytes()
    if ctx.stamp(path) != observed:
        raise ValueError("读取期间拼接几何已变化")
    return data, observed


def _confirm(state, ctx):
    ctx.check()
    if ctx.stamp(state.pano["geometry"]) != state.geometry_stamp:
        raise ValueError("计算期间拼接几何已变化")
    for row in [*state.inputs, state.pano]:
        ctx.verify(row)


def open_pano(doc, ctx):
    """Bind the current overview, geometry and original TIFFs before use."""
    pano = doc["pano"]
    if not pano:
        raise ValueError("请先生成全景预览")
    inputs = ctx.selected(doc, "pano")
    if [row["id"] for row in inputs] != pano["sources"] or pano.get("requested_projection", pano["projection"]) != doc["projection"]:
        raise ValueError("拼接输入已变化，请重新生成全景")
    paths = tuple(ctx.verify(row) for row in inputs)
    preview = ctx.verify(pano)
    data, signed = _geometry(pano["geometry"], pano.get("geometry_stamp"), ctx)
    raw, spec = framing.unpack(data)
    if spec:
        origin = pano.get("frame_origin")
        if not origin or origin["sources"] != pano["sources"] or origin["projection"] != pano["projection"]:
            raise ValueError("当前构图缺少匹配的原始预览")
        original, origin_stamp = _geometry(origin["geometry"], origin.get("geometry_stamp"), ctx)
        if original != raw or _frame_values(pano.get("framing")) != _frame_values(spec["values"]):
            raise ValueError("当前构图与原始拼接几何不符")
        preview = ctx.verify(origin)
    chart = spec["target"] if spec else framing.raw_chart(raw)
    if chart["size"] != [pano["width"], pano["height"]]:
        raise ValueError("全景尺寸与拼接几何不符")
    if native29.native(raw):
        model = native29.load(raw, paths, preview.read_bytes())
        recommendation = spec["native"] if spec else native29.head(raw)["native"]
    else:
        if not pano.get("geometry_stamp"):
            raise ValueError("需要重新生成有签名的 Hugin 预览")
        stitch._validate_alignment(Path(pano["geometry"]), paths)
        model = None
        recommendation = spec["native"] if spec else pano["native"]
    if list(pano["native"]) != list(recommendation):
        raise ValueError("推荐成片尺寸与拼接几何不符")
    state = SimpleNamespace(pano=pano, inputs=inputs, paths=paths, data=data, raw=raw,
                            spec=spec, model=model, geometry_stamp=signed)
    if model is None:
        from meteor_align.preview_seams import PreviewSeams
        import base64
        encoded=(origin if spec else pano).get("seam_archive")
        if encoded and len(encoded)>24_000_000:raise ValueError("接缝归属记录过大")
        archive=base64.b64decode(encoded,validate=True) if encoded else None
        state.seams=PreviewSeams.restore(paths,raw,preview.read_bytes(),archive)
    _confirm(state, ctx)
    if spec:
        ctx.verify(origin)
        if ctx.stamp(origin["geometry"]) != origin_stamp:
            raise ValueError("读取期间原始拼接几何已变化")
    return state


def _coverage_outline(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(contour, 0.5, True).reshape(-1, 2).tolist()
            for contour in contours]


def ownership(model, alpha, spec, ctx, maps=None, target_alpha=None):
    """Primary seam ID + 1. Zero is outside the image, never photo zero."""
    owners = (model["mc"] + 1).astype(np.uint16)
    owners[alpha == 0] = 0
    if spec is None:
        return owners
    w,h = spec["target"]["size"]
    result = np.zeros((h,w),np.uint16)
    sh,sw = alpha.shape
    for top in range(0,h,128):
        ctx.check()
        end=min(top+128,h)
        mx,my = (maps[top] if maps is not None and top in maps else
                 framing.maps(spec,(w,h),(0,top,w,end),(sw,sh),native_canvas=False))
        block=cv2.remap(owners,mx,my,cv2.INTER_NEAREST)
        visible=(target_alpha[top:end] if target_alpha is not None else
                 cv2.remap(alpha,mx,my,cv2.INTER_LINEAR))>0
        block[~visible]=0
        # The RGB renderer uses bilinear premultiplied alpha. Its outermost
        # visible sample can have a transparent nearest neighbour.
        holes=visible & (block==0)
        if holes.any():
            x,y=mx[holes],my[holes]
            lx,ly=np.floor(x).astype(np.int32),np.floor(y).astype(np.int32)
            best=np.zeros_like(x)
            choice=np.zeros_like(x,dtype=np.uint16)
            for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
                xx,yy=lx+dx,ly+dy
                inside=(0<=xx)&(xx<sw)&(0<=yy)&(yy<sh)
                ix,iy=xx.clip(0,sw-1),yy.clip(0,sh-1)
                weight=(1-abs(xx-x))*(1-abs(yy-y))*alpha[iy,ix]
                candidate=owners[iy,ix]
                take=inside & (candidate>0) & (weight>best)
                choice[take]=candidate[take]
                best[take]=weight[take]
            block[holes]=choice
        result[top:end]=block
    return result


def seam_rows(model, alpha, spec, ctx, maps=None, target_alpha=None):
    labels=ownership(model,alpha,spec,ctx,maps,target_alpha)
    for i in range(len(model["masks"])):
        ctx.check()
        mask=np.equal(labels,i+1).astype(np.uint8)
        yield dict(coverage="seam-v1",pixels=int(cv2.countNonZero(mask)),
                   outlines=_coverage_outline(mask))


def _present(points, spec):
    if spec is None:
        return points
    return local_chart.present(points, spec)


def _errors(points, back, spec, size):
    points = _present(points, spec)
    finite_points = np.isfinite(points).all(axis=1)
    visible = finite_points & (points >= -.5).all(axis=1) & (points < np.asarray(size) - .5).all(axis=1)
    errors = np.linalg.norm(_present(back[visible], spec) - points[visible], axis=1)
    valid = errors[np.isfinite(errors)]
    attempted = int(np.count_nonzero(visible))
    return dict(attempted=attempted, valid=len(valid),
                p95=float(np.percentile(valid, 95)) if len(valid) else None,
                maximum=float(valid.max()) if len(valid) else None,
                outside=int(np.count_nonzero(finite_points & ~visible)),
                unprojectable=int(np.count_nonzero(~finite_points)))


def _local_inverse(mask, grid, target, seed):
    """Invert a valid triangle of the native reduced-sensor mapping near an analytic seed."""
    w, h = mask.shape[::-1]
    if not np.isfinite(seed).all():
        return None
    sx, sy = np.rint(seed).astype(int)
    l, t, r, b = max(0, sx - 8), max(0, sy - 8), min(w, sx + 9), min(h, sy + 9)
    if l >= r or t >= b:
        return None
    iy, ix = np.nonzero(mask[t:b, l:r])
    if not len(ix):
        return None
    near = np.c_[ix + l, iy + t]
    differences = np.linalg.norm(grid[near[:, 1], near[:, 0]] - target, axis=1)
    first = np.argsort(differences)[:3]
    candidates = []
    for x, y in near[first]:
        for xx, yy in ((x - 1, y - 1), (x - 1, y), (x, y - 1), (x, y)):
            if not (0 <= xx < w - 1 and 0 <= yy < h - 1):
                continue
            quad = np.array([[xx, yy], [xx + 1, yy], [xx, yy + 1], [xx + 1, yy + 1]])
            for ids in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]):
                pixels = quad[ids]
                px, py = pixels.T
                if not mask[py, px].all():
                    continue
                xy = grid[py, px].astype(float)
                jacobian = (xy[1:] - xy[0]).T
                if abs(np.linalg.det(jacobian)) < 1e-5:
                    continue
                uv = np.linalg.solve(jacobian, target - xy[0])
                weights = np.r_[1 - uv.sum(), uv]
                if weights.min() >= -.025:
                    clipped = weights.clip(0)
                    clipped /= clipped.sum()
                    residual = np.linalg.norm(clipped @ xy - target)
                    if residual <= .025:
                        candidates.append((residual, clipped @ pixels))
    if not candidates:
        return None
    return min(candidates, key=lambda hit: hit[0])[1]


def _sample_native(mapping, index, grid, mask, points, size, spec):
    from meteor_align.sky_engine.job13 import raw_grid
    from meteor_align.sky_engine.local19 import basis, inverse

    if not len(points):
        return dict(_errors(points, points, spec, size), recovered=0)
    width, height = mapping.raw_shapes[index]
    raw = grid[points[:, 1], points[:, 0]].copy()
    fields = mapping.model.get("field19")
    if fields is not None:
        inverse(raw, fields[index], width // 5, height // 5)
    raw_grid(raw, SimpleNamespace(shape=(height, width)))
    # Mapping.transform selects its calibrated grid refinement with a batch.
    query = np.c_[np.full(len(raw), index), raw]
    back = mapping.transform(None, query if len(raw) > 1 else np.repeat(query, 2, axis=0))[:len(raw)]
    fallback = np.flatnonzero(~np.isfinite(back).all(axis=1))
    pre = _errors(points, back, spec, size)
    reduced_size = np.array([width // 5, height // 5])
    if len(fallback):
        reduced = (raw[fallback] + .5) * reduced_size / [width, height] - .5
        if fields is not None:
            reduced += basis(reduced, reduced_size, 6, 7) @ fields[index].reshape(-1, 2)
        for i, target in zip(fallback, reduced):
            # With one point the engine gives its unclamped analytic initial projection.
            # Search only around that independent seed, using no known canvas coordinate.
            seed = mapping.transform(None, query[i:i + 1])[0]
            projected = _local_inverse(mask, grid, target, seed)
            if projected is not None:
                back[i] = projected
    result = _errors(points, back, spec, size)
    result["recovered"] = result["valid"] - pre["valid"]
    return result


def _native_footprints(model, spec, ctx, seams):
    mapping = native29.Mapping(model)
    w, h = mapping.chart["size"]
    size = spec["target"]["size"] if spec else [w, h]
    rows = []
    for index in range(len(mapping.raw_shapes)):
        ctx.check()
        mask, grid = mapping.mapper.project(index, 0, 0, w, h)
        y, x = np.nonzero(mask[::32, ::32])
        regular = np.c_[x * 32, y * 32]
        # Keep actual valid border samples, including transparent falloff and frame edges.
        binary = (mask > 0).astype(np.uint8)
        interior = cv2.erode(binary, np.ones((3, 3), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
        y, x = np.nonzero(binary & ~interior)
        edges = np.c_[x, y]
        if len(edges) > 720:
            edges = edges[np.linspace(0, len(edges) - 1, 720, dtype=int)]
        metrics = _sample_native(mapping, index, grid, mask, regular, size, spec)
        metrics["edge"] = _sample_native(mapping, index, grid, mask, edges, size, spec)
        metrics.update(next(seams),located=bool(binary.any()))
        rows.append(metrics)
    return rows


def _hugin_footprints(raw, paths, spec, ctx):
    _, crop, _, _, wrap = stitch._composition_parts(raw)
    left, right, top, bottom = crop
    size = spec["target"]["size"] if spec else [right - left, bottom - top]
    origin = np.array([left, top])
    native = stitch._Native(ctx.job, ctx.cancelled)
    pto = ctx.job / "coverage.pto"
    pto.write_bytes(raw)
    sizes, _ = stitch._input_details(paths)
    rows = []
    for index, (width, height) in enumerate(sizes):
        ctx.check()
        x = np.linspace(0, width - 1, 141)
        y = np.linspace(0, height - 1, 141)
        edge = np.vstack((np.c_[x, np.zeros_like(x)], np.c_[np.full_like(y, width - 1), y],
                          np.c_[x[::-1], np.full_like(x, height - 1)], np.c_[np.zeros_like(y), y[::-1]]))
        mesh = np.meshgrid(x[::10], y[::10])
        points = np.vstack((edge, np.column_stack([a.ravel() for a in mesh])))
        projected = native.transform(pto, np.c_[np.full(len(points), index), points])
        valid = np.isfinite(projected).all(axis=1) & ~(projected == -1).all(axis=1)
        back = np.full_like(projected, np.nan)
        if valid.any():
            image = native.transform(pto, np.c_[np.full(np.count_nonzero(valid), index), projected[valid]],
                                     inverse=True)
            good = np.isfinite(image).all(axis=1) & ~(image == -1).all(axis=1)
            if good.any():
                matched = np.flatnonzero(valid)[good]
                back[matched] = native.transform(pto, np.c_[np.full(len(matched), index), image[good]])
        projected[~valid] = np.nan
        metrics = _errors(projected[len(edge):] - origin, back[len(edge):] - origin, spec, size)
        metrics["edge"] = _errors(projected[:len(edge)] - origin, back[:len(edge)] - origin, spec, size)
        metrics.update(coverage="unavailable",located=bool(valid.any()),outlines=[])
        rows.append(metrics)
    return rows


def bind_seams(pano,seams,raw,preview):
    import base64
    seams.bind(raw)
    pano["seam_archive"]=base64.b64encode(seams.serialize(raw,preview)).decode("ascii")


def footprints(data, paths, preview, ctx, *, maps=None, target_alpha=None, seams=None):
    """Report interior/edge round trips in overview pixels, and current photo coverage."""
    raw, spec = framing.unpack(data)
    if native29.native(raw):
        model=native29.load(raw,paths,preview)
        with tifffile.TiffFile(io.BytesIO(preview)) as tif:
            alpha=tif.pages[0].asarray(maxworkers=2)[...,3].copy()
        return _native_footprints(model,spec,ctx,seam_rows(model,alpha,spec,ctx,maps,target_alpha))
    rows=_hugin_footprints(raw, paths, spec, ctx)
    if seams is not None and seams.owners is not None:
        labels=seams.owners.astype(np.float32)
        if spec:
            size=spec["target"]["size"]
            mx,my=framing.maps(spec,tuple(size),(0,0,*size),labels.shape[1::-1],native_canvas=False)
            labels=cv2.remap(labels,mx,my,cv2.INTER_NEAREST,borderValue=-1)
        for i,row in enumerate(rows):
            mask=(labels==i).astype(np.uint8)
            if target_alpha is not None:mask[target_alpha==0]=0
            row.update(coverage="seam-v1",pixels=int(cv2.countNonZero(mask)),outlines=_coverage_outline(mask))
    return rows


def angle_guides(data):
    """Project relative longitude and latitude into the actual stitched overview."""
    raw, spec = framing.unpack(data)
    chart = spec["target"] if spec else framing.raw_chart(raw)
    width, height = chart["size"]
    lines = []
    for vertical in (True, False):
        extent = 180 if vertical else 90
        samples = np.arange(extent-269, 270-extent, 1.)
        for value in range(15-extent, extent, 15):
            angles = np.full_like(samples, value)
            lon, lat = np.radians((angles, samples) if vertical else (samples, angles))
            rays = np.column_stack([np.sin(lon)*np.cos(lat), -np.sin(lat), np.cos(lon)*np.cos(lat)])
            xy = chart_pixels(rays, chart)
            valid = np.flatnonzero(((xy >= 0) & (xy < [width, height])).all(axis=1))
            if not len(valid):
                continue
            breaks = (np.diff(valid)>1) | (np.abs(np.diff(xy[valid], axis=0)) > [width*.5, height*.5]).any(axis=1)
            for part in np.split(valid, np.flatnonzero(breaks)+1):
                if len(part)>1:
                    lines.append([value, xy[part].round(2).tolist()])
    return lines


class ProjectionPoleError(ValueError):
    """An open projection would need infinitely many rows."""


def make_spec(raw, origin, points, values, *, alpha=None):
    spec = local_chart.make_spec(raw, origin["native"], points, values)
    if (alpha is not None and spec.get("continuous") and spec["base"]["kind"] in (1,5)
            and (values["pitch"] or values["roll"])):
        # The projected contour alone cannot detect an unbounded interior.
        # A pole covered on *any* longitude sheet has no finite output row.
        pole = np.asarray(spec["target"]["pose"])[1]
        period = local_chart.TAU * spec["base"]["scale"]
        height, width = alpha.shape
        for x, y in local_chart.chart_pixels(np.array([pole, -pole]), spec["base"]):
            if not np.isfinite((x,y)).all() or not -1 < y < height:
                continue
            for turn in range(math.ceil((-1-x)/period), math.floor((width-x)/period)+1):
                px = x + turn*period
                if not -1 < px < width:
                    continue
                area = alpha[max(0,math.floor(y)):math.ceil(y)+1,
                             max(0,math.floor(px)):math.ceil(px)+1]
                if area.any():
                    raise ProjectionPoleError("投影极点进入有效画面，无法完整展开。请减小球面俯仰或倾斜。")
    # The sky-centred ring retains its square field when only its heading moves.
    if origin["projection"] == "surround" and not any(
        value != DEFAULT[key] for key, value in values.items() if key != "rotation"
    ):
        spec["target"].update(center=spec["base"]["center"], scale=spec["base"]["scale"],
                              size=spec["base"]["size"])
        spec["native"] = list(origin["native"])
    return spec


def frame(doc, ctx, values):
    """Commit a new composition against the immutable, original stitched overview."""
    values = _frame_values(values)
    state = open_pano(doc, ctx)
    origin = state.pano.get("frame_origin") if state.spec else state.pano
    if values == _frame_values(state.pano.get("framing", {})):
        return [*state.inputs, state.pano]
    source = ctx.verify(origin)
    if values == DEFAULT:
        result = dict(origin, geometry_stamp=ctx.stamp(origin["geometry"]))
        preview = source.read_bytes()
        result["footprints"] = footprints(state.raw, state.paths, preview, ctx,seams=getattr(state,"seams",None))
    else:
        ctx.progress("按拼接几何调整构图")
        import panorama_detail
        with tifffile.TiffFile(source) as tif:
            page = tif.pages[0]
            pixels = page.asarray(maxworkers=2)
            profile = page.tags[34675].value
            layer = panorama_detail.detail(page) if state.model is not None else None
        if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("构图需要带透明度与 ICC 的 16 位全景预览")
        spec = make_spec(state.raw, origin, framing.outline(pixels[..., 3]), values,
                         alpha=pixels[..., 3])
        w, h = spec["target"]["size"]
        if any(not 2 <= n <= 500_000 for n in spec["native"]):
            raise ValueError("构图后的建议成片尺寸超出支持范围")
        ctx.space(w * h * 9 + 8_000_000)
        framed = np.zeros((h, w, 4), np.uint16)
        premultiplied = framing.premultiplied(pixels)
        wrap = stitch._composition_parts(state.raw)[-1]
        dense = panorama_detail.resolve(pixels,layer,spec,wrap)
        # One immutable inverse grid for all masks in this frame. Never
        # retain it across jobs, charts or source resolutions.
        maps={} if state.model is not None and w*h<=4_194_304 else None
        for top in range(0, h, 128):
            ctx.check()
            bottom = min(h, top + 128)
            halo = int(dense is None and layer is not None)
            first, last = max(0, top-halo), min(h, bottom+halo)
            hx, hy = framing.maps(spec, (w, h), (0, first, w, last), pixels.shape[1::-1],
                                  native_canvas=False)
            span = slice(top-first, bottom-first)
            mx, my = hx[span], hy[span]
            if maps is not None:
                maps[top]=(mx,my)
            framed[top:bottom] = framing.remap(premultiplied, mx, my, pixels.dtype, wrap=wrap)
            if dense is not None:
                block=framed[top:bottom]
                selected=(block[...,3]>62000)&(dense[top:bottom,:,3]>62000)
                block[selected,:3]=dense[top:bottom][selected,:3]
            elif layer is not None:
                panorama_detail.integrate_cpu(framed[first:last],layer,hx,hy,wrap,
                                       start=span.start,stop=span.stop)
        del layer,dense
        if not np.any(framed[..., 3]):
            raise ValueError("当前构图没有照片覆盖，请调整裁剪或角度")
        data = framing.pack(state.raw, spec)
        # Check the exact persisted format consumed by rendering, Hα and meteor alignment.
        framing.unpack(data)
        image = ctx.out / "overview.tif"
        geometry = ctx.out / Path(origin["geometry"]).name
        tifffile.imwrite(image, framed, photometric="rgb", extrasamples="unassalpha", iccprofile=profile,
                         compression="lzw", metadata=None, resolution=(300, 300))
        geometry.write_bytes(data)
        result = dict(ctx.describe(image), geometry=str(geometry), geometry_stamp=ctx.stamp(geometry),
                      native=spec["native"], sources=origin["sources"], projection=origin["projection"],
                      framing=values, frame_origin={key: value for key, value in origin.items()
                                                    if key != "footprints"})
        result["frame_origin"]["geometry_stamp"] = ctx.stamp(origin["geometry"])
        for key in ("stitch_engine", "requested_projection", "allows_wrap"):
            if key in origin:
                result[key] = origin[key]
        preview = source.read_bytes()
        result["footprints"] = footprints(data, state.paths, preview, ctx, maps=maps, target_alpha=framed[...,3],seams=getattr(state,"seams",None))
    _confirm(state, ctx)
    ctx.verify(origin)
    expected_origin = origin.get("geometry_stamp") or state.geometry_stamp
    if ctx.stamp(origin["geometry"]) != expected_origin:
        raise ValueError("构图期间原始拼接几何已变化")
    ctx.changed(doc, "pano_preview")
    doc["pano"] = result
    return [*state.inputs, state.pano, origin]


def _tile_boxes(boxes, size, *, edge=MAX_TILE_SIDE):
    if not isinstance(boxes, (list, tuple)) or not 1 <= len(boxes) <= MAX_TILES:
        raise ValueError(f"每次请求 1 至 {MAX_TILES} 个全景块")
    w, h = size
    result = []
    for box in boxes:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(n) is not int for n in box)):
            raise ValueError("全景块坐标必须为整数")
        l, t, r, b = box
        if not (0 <= l < r <= w and 0 <= t < b <= h
                and r - l <= edge and b - t <= edge):
            raise ValueError("全景块坐标超出原生画布或单块尺寸")
        result.append(tuple(box))
    return list(dict.fromkeys(result))


def preview_renderer(state,size=None):
    seams=getattr(state,"seams",None)
    if seams is not None:
        return seams.renderer(state.data,tuple(size or state.pano["native"]),state.paths)
    raise ValueError("缺少匹配的 Hugin 接缝，请在备用拼接中重建预览接缝")


def _native_renderer(state, size=None):
    if state.model is None:return preview_renderer(state,size)
    def factory(data, size, paths):
        if native29.native(data):
            return native29.Renderer(data, size, paths)
        return ViewportRenderer(data, size, paths)
    return for_presentation(state.data, tuple(size or state.pano["native"]), state.paths, factory)


def tiles(doc, ctx, boxes):
    """Render requested native-resolution boxes from the source TIFFs, as display PNGs."""
    state = open_pano(doc, ctx)
    boxes = _tile_boxes(boxes, state.pano["native"])
    budget = HUGIN_PREVIEW_BYTES if state.model is None else None
    ctx.space(budget or 32_000_000)
    renderer = _native_renderer(state)
    rendered = []
    for index, box in enumerate(boxes):
        ctx.progress(f"从原片计算高清块 · {index + 1}/{len(boxes)}")
        with TemporaryDirectory(dir=ctx.job, prefix="tile-") as temp:
            pixels = renderer.render(Path(temp), box, ctx.cancelled, budget)
        l, t, r, b = box
        if pixels.dtype != np.uint8 or pixels.shape != (b - t, r - l, 4):
            raise ValueError("高清块的像素格式或尺寸与请求不符")
        path = ctx.out / f"tile-{index:02}.png"
        Image.fromarray(pixels).save(path)
        rendered.append(dict(box=list(box), path=str(path), geometry_stamp=state.geometry_stamp))
    _confirm(state, ctx)
    return [*state.inputs, state.pano], rendered


def hugin_initialize(doc, ctx, lens_projection):
    """Create and validate a standalone Hugin input PTO for a declared rectilinear lens."""
    if lens_projection != "rectilinear":
        raise ValueError("Hugin 备用链需要已确认的直线镜头")
    inputs = ctx.selected(doc, "pano")
    paths = tuple(ctx.verify(row) for row in inputs)
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("请启用至少两张不同的底图原片")
    target = ctx.out / "hugin-input.pto"
    native = stitch._Native(ctx.job, ctx.cancelled)
    native.run("hugin-initialize", "pto_gen", "-p", "0", "-o", target, *paths)
    images = list(stitch._PTO_IMAGE.finditer(target.read_bytes()))
    initialized = tuple(stitch._pto_image_path(target, image) for image in images)
    if initialized != paths or any(b" f0 " not in image[1] for image in images):
        raise ValueError("Hugin 初始化的原片顺序或镜头类型不符")
    for row in inputs:
        ctx.verify(row)
    return inputs, target


def hugin_preview(doc, ctx, lens_projection=None, rebuild=False):
    if rebuild:
        from meteor_align.preview_seams import PreviewSeams
        state=open_pano(doc,ctx)
        if state.model is not None:raise ValueError("仅 Hugin 预览需要重建接缝")
        seams=PreviewSeams(state.paths)
        ctx.space(HUGIN_PREVIEW_BYTES)
        with TemporaryDirectory(dir=ctx.job,prefix="seams-") as folder:
            image,_=stitch.rebuild_preview_seams(state.paths,state.raw,Path(folder),ctx.progress,ctx.cancelled,seams)
            preview=image.read_bytes()
        origin=state.pano.get("frame_origin") or state.pano
        path=ctx.out/"seam-preview.tif"
        path.write_bytes(preview)
        result=dict(origin,**ctx.describe(path))
        bind_seams(result,seams,state.raw,preview)
        result["footprints"]=footprints(state.raw,state.paths,preview,ctx,seams=seams)
        _confirm(state,ctx)
        ctx.changed(doc,"pano_preview")
        doc["pano"]=result
        if state.spec:frame(doc,ctx,state.pano["framing"])
        return state.inputs
    """Run the explicit rectilinear-lens Hugin fallback."""
    from panorama_frame import hugin
    return hugin(doc, ctx, lens_projection=lens_projection)

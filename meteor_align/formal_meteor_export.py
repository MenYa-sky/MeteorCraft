"""Formal, bounded-memory meteor pair export from the adopted panorama composition."""
from .i18n import tr
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from uuid import uuid4

import numpy as np
import tifffile

from . import desktop_stitch as stitch
from . import target_sky
from .display_color import tiff_color_options
from .export_progress import portion, stage as report_stage
from .formal_workspace import workspace
from .imagecodecs_runtime import require_codec, tiff_codec_errors
from .panorama_encoding import _profile, lzw_tiff_bytes
from .project import binding, signature
from .stitch_meteor import base_identity, check, current_alignment, geometry
from .stitch_meteor_layer import (
    _resample, blend_signal, meteor_profile, projected_regions, resized_model, straight_layer,
)


@dataclass
class PairPlan:
    composition: bytes | None
    native_size: tuple
    chart: dict
    paths: list
    signatures: list
    sources: list
    sky: object = None
    external_image: Path | None = None
    ha_effect: dict | None = None


def reviewed_plan(project, *, preview=False, base_only=False):
    from .stitch_meteor import check_migrated_sources
    if not (preview and base_only):
        check_migrated_sources(project)
    record = project.get("meteorcraft_ui", {}).get("selected_reference", {})
    if record.get("flavor") not in ("desktop_stitch", "external") or record["image"] != project.get("reference"):
        raise ValueError(tr("请先选择流星底图。"))
    chart, pto, dependencies = geometry(record)
    identity = base_identity(record, chart, dependencies)
    external = Path(record["image"]) if record["flavor"] == "external" else None
    observed = [record["image_signature"]] if external else [record["image_signature"], *dependencies]
    plan = PairPlan(pto.read_bytes() if pto else None, tuple(record["size"]) if external else (),
                    chart, [Path(s[0]) for s in dependencies[1:]], observed, [], external_image=external)
    from .ha_adoption import effect_inputs, active_effect
    plan.ha_effect = active_effect(project)
    if plan.ha_effect:
        observed.extend(effect_inputs(plan.ha_effect))
    if preview and base_only:
        if signature(record["image"]) != observed[0]:
            raise ValueError(tr("已采用底图发生变化。"))
        return plan
    for row in project.get("sources", []):
        if row.get("usage") not in ("meteor", "both") or not row.get("meteor_enabled", row.get("enabled", True)):
            continue
        model = row.get("stitch_alignment", {})
        polygons = [item.get("outline", item["source"]) for item in model.get("candidates", [])
                    if item.get("decision") == "accepted"]
        if polygons:
            pair = binding(row["path"], record["image"])
            if not current_alignment(row, pair, identity):
                raise ValueError(tr("{v0} 的定位已变化，请重新对齐。", v0=row['id']))
            observed.append(pair[1])
            plan.sources.append((row["path"], model, polygons))
    if not plan.sources:
        raise ValueError(tr("请先在流星原片上确认至少一个保留选区。"))
    if any(signature(s[0]) != s for s in observed):
        raise ValueError(tr("底图或素材已变化，请重新核对。"))
    plan.sky = target_sky.load_meteor_mask(project, formal=not preview)
    return plan


def plan_export(project, directory):
    plan = reviewed_plan(project)
    if plan.external_image:
        return plan
    from .desktop_framing import unpack
    _, local = unpack(plan.composition)
    if local:
        plan.native_size = tuple(local["native"])
        return plan
    with TemporaryDirectory(dir=directory, prefix=".meteorcraft-size-") as tmp:
        folder = Path(tmp)
        layout = stitch._export_layout(plan.composition, folder / "preview.pto", plan.chart["size"])
        plan.native_size = stitch._native_size(stitch._Native(folder, lambda: False), layout)
    return plan


def scaled_sources(plan, size):
    if plan.external_image or "raw_chart" in plan.chart:
        for path, original, polygons in plan.sources:
            yield path, resized_model(original, size), polygons
        return
    line, crop, *_ = stitch._composition_parts(plan.composition)
    _, width, height, _ = stitch._panorama_fields(line)
    # Reproduce the exact integer canvas and crop used by render_export.
    canvas, origin = stitch._export_canvas(line, crop, size)
    factor = canvas[0] / width
    center = ((np.asarray(plan.chart["center"]) + [crop[0], crop[2]] + .5 -
               np.array([width, height]) / 2) * factor + np.array(canvas) / 2 - .5 - origin)
    basis_ratio = factor * plan.chart["size"][0] / size[0]
    for path, original, polygons in plan.sources:
        model = deepcopy(original)
        model["chart"].update(size=list(size), center=center.tolist(), scale=plan.chart["scale"] * factor)
        if "correction" in model:
            factors = factor / basis_ratio ** np.array([0, 1, 1, 2, 2, 2])
            model["correction"] = (np.asarray(model["correction"]) * factors[:, None]).tolist()
        yield path, model, polygons


def requirements(plan, options, include_base=False):
    size = stitch.export_size(plan.native_size, options)
    if plan.external_image:
        work = int(8 * plan.native_size[0] * plan.native_size[1])
        base = lzw_tiff_bytes(size, 16)
    else:
        work, base = stitch.export_requirements(plan.composition, plan.native_size, {**options, "bits": 16})
    signals = 0
    for _, model, polygons in scaled_sources(plan, size):
        for polygon in polygons:
            for low, high in projected_regions(polygon, model, size)[0]:
                signals += 16 * int(high[0]-low[0]) * int(high[1]-low[1])
    return base + max(work, signals), (2 + int(include_base)) * lzw_tiff_bytes(size, options["bits"])


def _signals(plan, size, storage, icc, adobe, block, progress, cancelled):
    """Spool nonempty source contributions in review order, indexed by TIFF block."""
    bh, bw = block
    items = defaultdict(list)
    if plan.external_image:
        from .external_tiff import coordinates
        transform = None if tuple(plan.native_size) == tuple(size) else coordinates(plan.native_size, size)
    else:
        transform = target_sky.coordinates(plan.composition, size)
    has_signal = False
    has_unclipped_sky = False
    for index, (path, model, polygons) in enumerate(scaled_sources(plan, size)):
        check(cancelled)
        report_stage(progress, 100*index/len(plan.sources), tr("投影流星选区 · {v0}", v0=Path(path).name))
        regions = []
        for polygon in polygons:
            boxes, clipped = projected_regions(polygon, model, size)
            if boxes:
                regions.append((polygon, boxes, clipped))
        if not regions:
            continue
        with tifffile.TiffFile(path) as tif:
            source_icc, _ = meteor_profile(tif.pages[0], bool(plan.external_image))
        for polygon, boxes, clipped in regions:
            visible = False
            for area, alpha, flux in _resample(polygon, path, model, source_icc, icc, adobe, size, cancelled,
                                              boxes=boxes):
                if not alpha.any():
                    continue
                visible = True
                has_signal |= bool(np.any(flux > 0))
                alpha, flux = target_sky.clip_signal(plan.sky, transform, area, alpha, flux)
                if not alpha.any():
                    continue
                y, x = area
                has_unclipped_sky |= not clipped
                packed = np.dstack((alpha, flux)).astype(np.float32, copy=False)
                entry = (y.start, x.start, packed.shape, storage.tell())
                storage.write(packed.tobytes())
                for by in range(y.start//bh, (y.stop-1)//bh+1):
                    for bx in range(x.start//bw, (x.stop-1)//bw+1):
                        items[by,bx].append(entry)
            if not visible and not clipped:
                raise ValueError(tr("保留选区没有覆盖正式画布，请核对流星位置。"))
    if has_unclipped_sky and not has_signal:
        raise ValueError(tr("选区内没有高于背景的轨迹信号，请检查选区。"))
    return items


def _segments(tif, signals, storage, layer_only, block, adobe, progress, cancelled, bits=16, base_only=False, effect=None, transform=None, recipe_pixels=None):
    lzw_encode = require_codec("LZW").lzw_encode
    page = tif.pages[0]
    height, width, _ = page.shape
    bh, bw = block
    columns = (width+bw-1)//bw
    blanks = {}
    last = -1
    title = tr("写出流星透明层") if layer_only else tr("写出流星合成图")
    if base_only:
        title = tr("写出全景底图")
    for index, (offset, count) in enumerate(zip(page.dataoffsets, page.databytecounts)):
        check(cancelled)
        percent = index * 100 // len(page.dataoffsets)
        if percent != last:
            report_stage(progress, percent, f"{title} · {percent}%")
            last = percent
        by, bx = divmod(index, columns)
        y, x = by*bh, bx*bw
        shape = (bh if page.is_tiled else min(bh,height-y), bw, 4)
        entries = signals.get((by,bx))
        if layer_only and not entries:
            if shape not in blanks:
                blanks[shape] = lzw_encode(np.zeros(shape,np.uint16 if bits == 16 else np.uint8))
            yield blanks[shape]
            continue
        tif.filehandle.seek(offset)
        encoded = tif.filehandle.read(count)
        if bits == 16 and (not entries or base_only) and not effect:
            yield encoded
            continue
        segment, _, _ = page.decode(encoded, index)
        base = segment[0]
        enhanced_base = base
        if effect and not layer_only:
            from .ha_adoption import enhanced
            bounds = (x, y, min(width,x+bw), min(height,y+bh))
            if recipe_pixels is not None:
                sampler, raw = recipe_pixels
                enhanced_base = base.copy()
                enhanced_base[:bounds[3]-y,:bounds[2]-x] = sampler.paint(raw, (0,0), bounds, transform)
            else:
                enhanced_base = enhanced(base, effect, bounds, transform)
        if base_only or not entries:
            yield lzw_encode(enhanced_base if bits == 16 else ((enhanced_base.astype(np.uint32)+128)//257).astype(np.uint8))
            continue
        composite, layer = base.copy(), np.zeros_like(base)
        for top, left, signal_shape, position in entries:
            h, w, _ = signal_shape
            storage.seek(position)
            data = np.frombuffer(storage.read(h*w*16),np.float32).reshape(signal_shape)
            t, b = max(top,y), min(top+h,y+base.shape[0])
            l, r = max(left,x), min(left+w,x+base.shape[1])
            area = np.s_[t-y:b-y,l-x:r-x]
            signal = data[t-top:b-top,l-left:r-left]
            blend_signal(base[area],composite[area],layer[area],signal[...,0],signal[...,1:],adobe)
        if bits == 8:
            base, composite = [((a.astype(np.uint32) + 128) // 257).astype(np.uint8) for a in (base, composite)]
            layer = np.zeros_like(base)
        if layer_only or effect:
            straight_layer(base,composite,layer)
        if effect and not layer_only:
            from .ha_adoption import overlay
            if bits == 8:
                enhanced_base = ((enhanced_base.astype(np.uint32)+128)//257).astype(np.uint8)
            composite = overlay(enhanced_base, layer)
        yield lzw_encode(layer if layer_only else composite)


def write_pair(base_path, plan, options, work, stage, progress, cancelled, include_base=False):
    size = stitch.export_size(plan.native_size, options)
    from contextlib import ExitStack
    from .ha_adoption import is_recipe
    with ExitStack() as stack, tiff_codec_errors(), tifffile.TiffFile(base_path) as tif, TemporaryFile(dir=work) as storage:
        recipe_pixels = None
        if is_recipe(plan.ha_effect):
            from .ha_recipe import sampling
            from .ha_image import _open
            sampler = stack.enter_context(sampling(plan.ha_effect, cancelled))
            raw, _ = stack.enter_context(_open(base_path, "base"))
            recipe_pixels = sampler, raw
        page = tif.pages[0]
        if (page.shape != (size[1],size[0],4) or page.dtype != np.uint16 or page.compression.name != "LZW"
                or int(page.predictor) != 1 or tif.byteorder != "<" or int(page.planarconfig) != 1):
            raise ValueError(tr("正式底图的编码与流星双图不一致。"))
        profile, transfer = meteor_profile(page, bool(plan.external_image))
        tile = (page.tilelength,page.tilewidth) if page.is_tiled else None
        block = tile or (page.rowsperstrip,size[0])
        signals = _signals(plan, size, storage, profile, transfer, block, portion(progress, 0, 20), cancelled)
        files = ["流星透明层.tif", "流星合成图.tif"]
        if include_base:
            files.append("全景底图.tif")
        transform = None
        if plan.ha_effect:
            from .external_tiff import coordinates
            transform = (coordinates(plan.native_size, size) if plan.external_image
                         else target_sky.coordinates(plan.composition, size))
        bits = options.get("bits", 16)
        for index, filename in enumerate(files):
            start = 20 + 78 * index / len(files)
            span = 78 / len(files)
            writing = portion(progress, start, start + span*.75)
            layer = filename == "流星透明层.tif"
            iterator = _segments(tif, signals, storage, layer, block, transfer, writing, cancelled, bits, filename == "全景底图.tif", plan.ha_effect, transform, recipe_pixels)
            tifffile.imwrite(stage/filename,iterator,shape=page.shape,dtype=np.uint16 if bits == 16 else np.uint8,tile=tile,
                             rowsperstrip=block[0],photometric="rgb",extrasamples="unassalpha",compression="lzw",
                             bigtiff=True,resolution=(page.tags["XResolution"].value,
                             page.tags["YResolution"].value),resolutionunit=page.resolutionunit,**tiff_color_options(page))
            # Some writers consume exactly the expected segment count without
            # advancing once more to run the generator's final validation.
            next(iterator, None)
            progress(tr("读回核验 {filename}", filename=filename))
            with tifffile.TiffFile(stage / filename) as result:
                output = result.pages[0]
                if (output.shape != page.shape or output.bitspersample != bits
                        or tuple(map(int, output.extrasamples)) != (2,)
                        or meteor_profile(output, bool(plan.external_image))[0] != profile):
                    raise ValueError(tr("{filename} 导出规格核验失败。", filename=filename))
                last = -1
                for n, (decoded, _, _) in enumerate(output.segments(maxworkers=1, buffersize=8 * 1024 * 1024)):
                    percent = int(start + span*(.75 + .25*n/len(output.dataoffsets)))
                    if percent != last:
                        report_stage(progress, percent, tr("读回核验 {filename}", filename=filename))
                        last = percent
                    check(cancelled)
                    if decoded is None:
                        raise ValueError(tr("{filename} 图像数据不完整。", filename=filename))


def export_pair(plan, options, directory, work_parent, progress, cancelled, *, include_base=False, stage_only=False, rendered_base=None):
    if options["format"] != "tiff" or options["bits"] not in (8, 16) or options["color"] != "source":
        raise ValueError(tr("正式流星双图需要原片色彩空间和 8/16 位 TIFF。"))
    directory = Path(directory)
    destination = directory / ((".meteorcraft-ready-" if stage_only else "流星双图-") + uuid4().hex[:12])
    work_bytes, output_bytes = requirements(plan, options, include_base)
    def verify_inputs():
        check(cancelled)
        if any(signature(s[0]) != s for s in plan.signatures):
            raise ValueError(tr("底图或素材已变化，请重新核对。"))
    verify_inputs()
    with workspace(destination, work_parent, work_bytes, output_bytes, directory_output=True) as (work, stage):
        base = work / "base.tif"
        from .ha_adoption import is_recipe
        if rendered_base is not None:
            base = rendered_base
        elif is_recipe(plan.ha_effect):
            from .ha_panorama import Panorama, render_base
            ref = Panorama(plan.ha_effect["panorama"], cancelled, work)
            render_base(ref, stitch.export_size(plan.native_size, options), work, base, portion(progress,1,68))
        elif plan.external_image:
            from .external_tiff import prepare_base
            report_stage(progress, 1, tr("正在读取外部全景 TIFF。"))
            prepare_base(plan.external_image, base, stitch.export_size(plan.native_size, options), work, cancelled)
        else:
            rendering = work / "panorama"
            rendering.mkdir()
            stitch.render_export(plan.paths,plan.composition,plan.native_size,{**options, "bits": 16},rendering,base,portion(progress, 1, 68),cancelled)
        verify_inputs()
        write_pair(base, plan, options, work, stage, portion(progress, 68, 99), cancelled, include_base)
        verify_inputs()
        stage.rename(destination)
    return destination

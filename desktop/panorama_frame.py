"""Stage 8.1 panorama solve and independent full-resolution export."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

HUGIN_SPACE = 300_000_000


def camera_solution(doc, ctx, paths, inputs):
    from meteor_align import desktop_stitch

    solved = doc.get("camera_solution")
    if not solved or solved.get("sources") != [row["stamp"] for row in inputs]:
        return None
    try:
        path = ctx.verify(solved)
        desktop_stitch._validate_alignment(path, paths)
        return path
    except (OSError, ValueError, KeyError, IndexError):
        ctx.progress("已保存的相机解无法使用，重新匹配原片")
        return None


def stitch(doc, api, ctx):
    """Prefer a reusable camera solve, then native support, then the 1.3.1 PTO chain."""
    inputs = ctx.selected(doc, "pano")
    paths = tuple(ctx.verify(row) for row in inputs)
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("请启用至少两张不同的底图原片")
    solution = camera_solution(doc, ctx, paths, inputs)
    if solution is None and doc["projection"] in ("mercator", "equirectangular", "surround"):
        result = ctx.native_stitch(doc, api)
        if result is not None:
            return result
    return hugin(doc, ctx, solution=solution)


def hugin(doc, ctx, *, lens_projection=None, solution=None):
    import panorama_source
    from meteor_align import desktop_stitch, desktop_framing

    if lens_projection not in (None, "rectilinear"):
        raise ValueError("Hugin 备用链需要已确认的直线镜头")
    inputs = ctx.selected(doc, "pano")
    paths = tuple(ctx.verify(row) for row in inputs)
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("请启用至少两张不同的底图原片")
    if solution is None:
        solution = camera_solution(doc, ctx, paths, inputs)
    original = desktop_stitch._Native
    rectilinear_input = lens_projection == "rectilinear"
    if solution is None and not rectilinear_input:
        from meteor_align.sky_engine.job13 import read_inputs

        try:
            read_inputs(paths, "mercator")
            rectilinear_input = True
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            pass

    class BoundedNative(original):
        def run(self, stage, executable, *args, **kwargs):
            if self.budget is None:
                self.budget = HUGIN_SPACE
            if lens_projection == "rectilinear" and executable == "pto_gen" and "-p" not in args:
                args = ("-p", "0", *args)
            try:
                return super().run(stage, executable, *args, **kwargs)
            except ValueError as error:
                if (executable != "pto_gen" or "-p" in args or not rectilinear_input
                        or not str(error).startswith("pto_gen 运行失败")):
                    raise
                ctx.progress("按原片焦距使用直线镜头重新初始化")
                return super().run(stage, executable, "-p", "0", *args, **kwargs)

    ctx.space(HUGIN_SPACE)
    requested = doc["projection"]
    mode = "surround" if requested == "surround" else "local"
    publish = getattr(ctx, "composition_frame", None)

    def callback(pixels):
        if pixels is None:
            return
        from PyQt6.QtGui import QImage

        height, width = pixels.shape[:2]
        image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGBA8888)
        publish(image)

    from meteor_align.preview_seams import PreviewSeams
    seams=PreviewSeams(paths)
    with TemporaryDirectory(dir=ctx.job, prefix="hugin-") as temp:
        desktop_stitch._Native = BoundedNative
        try:
            result = desktop_stitch.render_preview(paths, mode, requested, Path(temp),
                ctx.progress, ctx.cancelled, alignment=solution, preview_seams=seams, on_composition_frame=callback if publish else None)
        finally:
            desktop_stitch._Native = original
        preview = result["tiff"].read_bytes()
        alignment = result["alignment"].read_bytes()
    if requested != "auto" and result["projection"] != requested:
        raise ValueError("Hugin 生成的全景投影与请求不符")
    image = ctx.out / "overview.tif"
    geometry = ctx.out / "geometry.pto"
    solved = ctx.out / "camera.pto"
    image.write_bytes(preview)
    geometry.write_bytes(result["composition"])
    solved.write_bytes(alignment)
    desktop_stitch._validate_alignment(solved, paths)
    pano = dict(ctx.describe(image), geometry=str(geometry), geometry_stamp=ctx.stamp(geometry),
                native=list(result["native_size"]), sources=[row["id"] for row in inputs],
                projection=result["projection"], requested_projection=requested, stitch_engine="hugin",
                allows_wrap=bool(desktop_framing.allows_wrap_offset(result["composition"])))
    if seams.owners is not None:
        panorama_source.bind_seams(pano,seams,result["composition"],preview)
    pano["footprints"] = panorama_source.footprints(result["composition"], paths, preview, ctx, seams=seams)
    ctx.check()
    for row in inputs:
        ctx.verify(row)
    ctx.changed(doc, "pano_preview")
    doc["pano"] = pano
    doc["camera_solution"] = dict(path=str(solved), stamp=ctx.stamp(solved),
                                  sources=[row["stamp"] for row in inputs])
    return inputs


def export(doc, _api, ctx, *, options, delivery=False, work_parent=None, output_parent=None):
    """Build an independent panorama in the job's publish directory."""
    from contextlib import contextmanager, nullcontext
    from time import perf_counter
    import panorama_source
    import export_plan
    from meteor_align import desktop_stitch, panorama_output
    from meteor_align.export_progress import ExportProgress
    from processing import adopted_doc, file_identity

    if delivery:
        if not export_plan.delivery_source(doc):
            raise ValueError("当前仅全景工程没有可从原片重算的拼接底图")
        source = adopted_doc(doc)
    else:
        source = doc
    state = panorama_source.open_pano(source, ctx)
    options = panorama_output.normalize(options)
    estimates = desktop_stitch.export_requirements(state.data, state.pano["native"], options)
    dimensions = desktop_stitch.export_size(state.pano["native"], options)
    ready = ctx.out / "ready"

    @contextmanager
    def prepared():
        from meteor_align.formal_workspace import workspace
        from processing import ROOT, STORE

        if delivery or work_parent is not None or output_parent is not None:
            if not work_parent or not output_parent:
                raise ValueError("请选择全景工作目录和输出位置")
            work_parent_path, output = Path(work_parent), Path(output_parent)
        else:
            # Keep the work reservation on the project volume, independent
            # of the destination and outside the preview cache.
            work_parent_path, output = STORE / "runs", ctx.out
            work_parent_path.mkdir(parents=True, exist_ok=True)
        if output == STORE / "exports":
            output.mkdir(parents=True, exist_ok=True)
        if not work_parent_path.is_dir() or not output.is_dir():
            raise ValueError("所选工作目录或输出位置已不可用")
        estimate_work, estimate_output = estimates
        cache = (STORE / "cache").resolve()
        in_cache = (estimate_work if work_parent_path.resolve().is_relative_to(cache) else 0)
        if output.resolve().is_relative_to(cache):
            in_cache += estimate_output
        if in_cache:
            ctx.space(in_cache)
        if output.stat().st_dev != ctx.out.stat().st_dev:
            raise ValueError("交付暂存目录与目标盘不一致，请重新选择输出位置")
        _, _, shortage = export_plan.disk_budget(work_parent_path, output, estimates)
        if shortage:
            raise ValueError(f"全景导出空间不足 · {shortage}")
        with workspace(ready, work_parent_path, *estimates, directory_output=True) as (work, stage):
            yield work, stage
            ctx.check()
            stage.rename(ready)

    with prepared() as (work, stage):
        target = stage / panorama_output.filename(options)
        meter = ExportProgress(lambda n, total, text: ctx.progress(f"约 {n}%  ·  {text}"))
        timings = getattr(ctx, "export_clock", {})
        tracing = nullcontext()
        if hasattr(ctx, "export_clock"):
            from export_metrics import phases
            tracing = phases(timings)
        from export_fast import accelerate
        tiff_bits = options["bits"] if options["format"] == "tiff" else None
        with accelerate(state.data, dimensions, tiff_bits, timings), tracing:
            start = perf_counter()
            desktop_stitch.render_export(state.paths, state.data, state.pano["native"], options,
                                         work, target, meter, ctx.cancelled, timings=timings)
            end = perf_counter()
        panorama_source._confirm(state, ctx)
        ctx.progress("约 99%  ·  复核成片与色彩配置")
        if hasattr(ctx, "verified_files"):
            ctx.verified_files[target.name] = file_identity(target)
        details = export_plan.verify_output(target, options, dimensions, state.paths[0])
        verified = perf_counter()
        checksum = sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                ctx.check()
                checksum.update(chunk)
        digest = checksum.hexdigest()
        if hasattr(ctx, "export_clock"):
            timings.update(start=start, render_s=end-start, verify_s=verified-end,
                           sha_s=perf_counter()-verified)
        ctx.write_json(ctx.job / "encoding.json", timings)
        item = dict(path=target.name, bytes=target.stat().st_size, sha256=digest, bits=options["bits"], **details)
        record = dict(files=[item], options=options, size=list(dimensions), source=export_plan.source_signature(state.pano))
        if delivery:
            record["delivery"] = True
        ctx.write_json(stage / "manifest.json", record)
    doc["pano_export"] = record
    return [*state.inputs, state.pano, dict(path=state.pano["geometry"], stamp=state.geometry_stamp)]

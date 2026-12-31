"""Independently calibrate the adopted external TIFF with the pinned catalog solver."""
import json
from pathlib import Path

import tifffile
from meteor_align import astrometry, catalog_solver
from meteor_align.image_input import validate_page
from meteorcraft_ui.reference_calibration import _verify_quality
from meteorcraft_ui.sky_hints import merge_hint_settings

import meteor_icrs


def _image_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _destination(doc, ctx):
    base = doc.get("base")
    if not base or base["origin"] != "external":
        raise ValueError("请先采用外部全景 TIFF")
    image = ctx.verify(base)
    if image.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("请选择有效的外部 TIFF")
    identity = _image_identity(image)
    with tifffile.TiffFile(image) as tiff:
        if len(tiff.pages) != 1 or len(tiff.series) != 1:
            raise ValueError("共同底图必须是单页 RGB TIFF")
        page = tiff.pages[0]
        if page.samplesperpixel == 4:
            raise ValueError("自动解算需要三通道 RGB TIFF。带透明通道的底图可导入对应的天球模型")
        validate_page(page, False)
        if min(page.shape[:2]) < 2:
            raise ValueError("共同底图尺寸无效")
        if page.shape[:2] != (base["height"], base["width"]):
            raise ValueError("共同底图尺寸已变化，请重新选择")
        try:
            description = json.loads(page.description or "{}")
        except ValueError:
            description = {}
        if isinstance(description, dict) and description.get("producer") == "meteor_align_local_v1":
            raise ValueError("此 TIFF 来自全景拼接，请采用工程拼接结果或导入对应的天球模型")
    if _image_identity(image) != identity:
        raise ValueError("共同底图在检查期间发生变化")
    return base, image, identity


def solve_reference(doc, ctx, out, settings):
    """Publish the verified model only after all checks and dependency reads succeed."""
    ctx.check()
    base, image, identity = _destination(doc, ctx)
    settings = catalog_solver.validate_settings({
        "centroid_method": "processed_tiff", "max_centroid_stars": 1200,
        **settings, **merge_hint_settings({}, settings),
        "independent": False, "batch_neighbors": False, "reuse_existing": False,
        "include_mixed": True, "blind_enabled": True,
    })
    directory = Path(out).resolve()
    result = []

    def receive(index, candidate, row):
        result.append((index, candidate, row))

    report = catalog_solver.run_catalog_job(
        {"reference": str(image), "sources": []}, settings, directory, receive,
        ctx.progress, ctx.cancelled,
    )
    ctx.check()
    if report["status"] == "cancelled":
        raise InterruptedError("共同底图解算已停止")
    if report["status"] != "completed" or len(result) != 1:
        raise ValueError(f"{report.get('reason') or '共同底图解算未通过'}\n诊断目录 {directory}")
    index, candidate, row = result[0]
    if (index != -1 or row.get("id") != "reference" or row.get("status") != "solved"
            or not isinstance(candidate, dict) or candidate.get("image_signature") != base["stamp"]):
        raise ValueError("共同底图解算未生成匹配的模型")
    origin = Path(candidate["origin"]).resolve(strict=True)
    if origin.parent != directory:
        raise ValueError("共同底图模型文件位置无效")
    ctx.progress("检查双向映射与独立保留星")
    verified = meteor_icrs.inspect(base, origin, ctx)
    source = verified["payload"].get("source_image") or {}
    if (verified["payload"] != candidate["payload"] or verified["report"]["projection"] != "rectilinear"
            or verified["report"]["size"] != [base["width"], base["height"]]
            or source.get("path") != str(image)):
        raise ValueError("模型、尺寸或投影与共同底图不匹配")
    model = astrometry.bound_model(verified, image)
    metrics = _verify_quality(catalog_solver, model, verified["payload"], settings)
    manifest = directory / "solve-result.json"
    if manifest.resolve(strict=True).parent != directory or json.loads(manifest.read_bytes()) != report:
        raise ValueError("共同底图解算的任务记录已变化")
    ctx.check()
    ctx.verify(verified)
    ctx.verify(base)
    if _image_identity(image) != identity:
        raise ValueError("共同底图在验证期间发生变化")
    from sphere_alignment import use_reference
    return use_reference(doc, dict(verified, validation=metrics, solver_settings=settings))

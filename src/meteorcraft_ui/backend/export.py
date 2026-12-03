"""Preflight, preview, and stage image deliveries for GUI publication."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import cv2
import numpy as np
import tifffile

from ..application.export import HA_OUTPUTS, group_delivery, output_items
from ..application.manual import check_selection_signature
from ..application.meteors import _valid_polygon, selection_parameters
from ..application.panorama import signatures_current
from .meteors import _fit
from .preparation import _contained_path, _json, _plain_path, _result, mapping

FILENAMES = {"base": "01_全景底图.tif", "meteors": "02_流星合并透明层.tif", "composite": "03_完整合成图.tif"}


def mask_spec(path, size):
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        resolutions = [page.tags.get(name) for name in ("XResolution", "YResolution")]
        unit = page.tags.get("ResolutionUnit")
        file_size = path.stat().st_size
        spans = list(zip(page.dataoffsets, page.databytecounts))
        if (len(image.pages) != 1 or page.shape != tuple(reversed(size)) or page.dtype != np.uint16
                or page.bitspersample != 16 or int(page.photometric) != 1 or page.extrasamples
                or any(tag is None or tag.value != (300, 1) for tag in resolutions)
                or unit is None or int(unit.value) != 2
                or not spans or len(page.dataoffsets) != len(page.databytecounts)
                or any(start <= 0 or count <= 0 or start + count > file_size for start, count in spans)):
            raise ValueError("蒙版须为与天球流星合并层等尺寸的 16 位灰度 TIFF。")


def tiff_spec(path, final, size):
    observed, encoding = final.image_info(path, allow_alpha=True)
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        resolutions = [page.tags.get(name) for name in ("XResolution", "YResolution")]
        unit = page.tags.get("ResolutionUnit")
        file_size = path.stat().st_size
        spans = list(zip(page.dataoffsets, page.databytecounts))
        if (observed != list(size) or page.shape != (size[1], size[0], 4)
                or page.dtype != np.uint16 or page.bitspersample != 16 or len(image.pages) != 1
                or tuple(int(entry) for entry in page.extrasamples) != (2,)
                or any(tag is None or tag.value != (300, 1) for tag in resolutions)
                or unit is None or int(unit.value) != 2 or encoding != "srgb"
                or not spans or len(page.dataoffsets) != len(page.databytecounts)
                or any(start <= 0 or count <= 0 or start + count > file_size for start, count in spans)):
            raise ValueError(f"TIFF 规格与正式 16 位、300 DPI、直通 Alpha 和色彩要求不符：{path.name}")
    return encoding


def _issue(code, message, target=None, **details):
    return dict(severity="error", code=code, message=message, target=target, **details)


def _cancel(cancelled):
    if cancelled():
        raise InterruptedError("导出任务已停止，未发布成品。")


def _identity(path):
    info = path.stat()
    return [info.st_dev, info.st_ino]


def _delivery_parent(request, persistent_path):
    value = request["export_settings"]["output_directory"]
    if not value:
        raise ValueError("请选择输出目录。")
    path = _plain_path(Path(value).resolve(strict=True))
    persistent_path(path)
    data = request["files_dir"]
    if not path.is_dir() or path.is_relative_to(data):
        raise ValueError("请选择工程配套目录之外的输出文件夹。")
    return path


class ExportBackend:
    def __init__(self, backend):
        self.backend = backend
        self.panorama = backend.panorama
        self.final = self.panorama.final_export
        self.meteors = backend.meteors
        self.project = self.panorama.project
        self.signature = self.project.signature
        self.storage = backend.preparation.storage
        self.checkpoints = backend._verified_imports(("export_checkpoint",))["export_checkpoint"]

    def run(self, request, progress, cancelled):
        kind = request["kind"]
        try:
            _cancel(cancelled)
            done, total = (1, 100) if kind == "export_run" else (0, 0)
            progress(done, total, "正在核对正式导出输入与画布。")
            if request.get("ha") and (request.get("ha_only") or any(
                    request["export_settings"].get(k) for k in HA_OUTPUTS)):
                from . import ha_delivery
                return ha_delivery.run(self, request, progress, cancelled)
            if request.get("stitch_group"):
                return self._stitch_group(request, progress, cancelled)
            report, project, dependencies = self._inspect(request, cancelled)
            if dependencies and not signatures_current(dependencies, self.signature):
                raise ValueError("检查期间输入已变化，请重新检查。")
            _cancel(cancelled)
            values = {"inspection": report, "_verified_dependencies": dependencies}
            if kind == "export_inspect":
                return _result(kind, "completed", report["message"], **values)
            if kind == "export_preview" and report["can_preview"]:
                pixels, size = self._preview(request, report, project, cancelled)
                record = dict(route=report["route"], view=request["view"], source_size=size)
                if not signatures_current(dependencies, self.signature):
                    raise ValueError("预览期间输入已变化，请重新检查。")
                _cancel(cancelled)
                return _result(kind, "completed", "已生成导出预览。", **record, record=record, pixels=pixels, **values)
            if kind == "export_run" and report["can_export"]:
                return self._launch(request, report, project, dependencies, cancelled)
            return _result(kind, "failed", report["message"], **values)
        except InterruptedError as error:
            return _result(kind, "cancelled", str(error))
        except Exception as error:
            return _result(kind, "failed", str(error))

    def _stitch_group(self, request, progress, cancelled):
        from meteor_align import formal_meteor_export as formal
        from meteor_align.panorama_output import normalize
        from meteor_align.stitch_meteor_layer import preview_composite

        project = request["snapshot"]
        kind = request["kind"]
        settings = request["export_settings"]
        record = project["meteorcraft_ui"]["selected_reference"]
        geometry = record.get("stitch_geometry") or {}
        deps = [record["image_signature"]]
        if geometry:
            deps.extend([geometry.get("pto"), *geometry.get("sources", [])])
        if kind == "export_preview":
            mode = request["view"]
            if mode == "base":
                from meteor_align.ha_adoption import effect_inputs, active_effect, base_preview
                effect = active_effect(project)
                if effect:
                    deps.extend(effect_inputs(effect))
                pixels = base_preview(record, effect, cancelled)
            elif mode in ("composite", "meteors"):
                pixels = preview_composite(project, cancelled, layer_only=mode=="meteors")
                deps.extend(row["binding"][1] for row in project["sources"] if row.get("binding") and
                            any(c.get("decision")=="accepted" for c in (row.get("stitch_alignment") or {}).get("candidates",())))
            else:
                raise ValueError("工程底图暂不支持范围检查视图。")
            view = dict(route="B", view=mode, source_size=list(record["size"]))
            return _result(kind, "completed", "整组合成预览已生成。", **view, record=view,
                           pixels=pixels, _verified_dependencies=deps)
        options = normalize({key: settings[key] for key in ("percent", "width", "bits")})
        size_dir = self.storage.cache_dir("export-size")
        report = dict(can_preview=True, can_export=False, enabled_count=0, issues=[], items=[])
        try:
            plan = formal.plan_export(project, size_dir)
            deps = plan.signatures
            size = formal.stitch.export_size(plan.native_size, options)
            items = [item for item in output_items("B", size)
                     if item["key"] != "base" or settings["include_base"]]
            for item in items:
                item["bits"] = options["bits"]
            report.update(size=size, items=items, enabled_count=sum(len(row[2]) for row in plan.sources))
            parent = _delivery_parent(request, self.storage.persistent_path)
            report.update(can_export=True, message="已就绪。")
        except (OSError, ValueError) as error:
            report["message"] = str(error)
        values = dict(inspection=report, _verified_dependencies=deps)
        if kind == "export_inspect" or not report["can_export"]:
            return _result(kind, "completed" if kind == "export_inspect" else "failed", report["message"], **values)
        from meteor_align.export_progress import ExportProgress
        folder = formal.export_pair(plan, options, parent, None, ExportProgress(progress),
                                    cancelled, include_base=settings["include_base"], stage_only=True,
                                    **({"rendered_base": request["_rendered_base"]} if "_rendered_base" in request else {}))
        progress(99, 100, "正在核验并发布导出文件。")
        names = {"meteors": "流星透明层.tif", "composite": "流星合成图.tif", "base": "全景底图.tif"}
        files = [{**item, "filename": names[item["key"]], "signature": self.signature(folder / names[item["key"]])}
                 for item in items]
        return _result(kind, "completed", "已读回核验 TIFF。", staging_directory=str(folder),
                       _files=files, **values)

    def _inspect(self, request, cancelled):
        settings = request["export_settings"]
        if settings.get("route") != "B":
            raise ValueError("无法识别导出方式。")
        report = dict(route="B", enabled_count=0, boundary_count=0, issues=[], ranges=[],
                      can_preview=False, can_export=False, navigation=None)
        project, dependencies, size, minimum = None, [], None, None
        try:
            project, dependencies, size, minimum = self._meteor_inputs(request, report, cancelled)
            if size and size[0] * size[1] * 8 >= 4_000_000_000:
                report["issues"].append(_issue("tiff_limit", "当前画布超出普通 TIFF 文件大小限制，请降低尺寸。"))
        except (ValueError, OSError, TypeError, KeyError, IndexError) as error:
            report["issues"].append(_issue("input", str(error), "panorama"))
        _cancel(cancelled)
        report["can_preview"] = size is not None
        try:
            _delivery_parent(request, self.storage.persistent_path)
        except (ValueError, OSError) as error:
            report["issues"].append(_issue("directory", str(error)))
        error = next((issue for issue in report["issues"] if issue["severity"] != "warning"), None)
        layer_only = settings.get("meteor_layer_only", False)
        report.update(items=output_items("B", size, meteor_layer_only=layer_only),
                      size=size, minimum_long_short=minimum,
                      can_export=error is None, navigation=error["target"] if error else None,
                      message=error["message"] if error else "导出条件已满足。")
        return report, project, dependencies

    def _source_signatures(self, source):
        return [self.signature(path) for path in {source["path"], source.get("original_path") or source["path"]}]

    def _meteor_inputs(self, request, report, cancelled):
        adopted = request["adoption"]
        if not request["valid_base"] or not adopted.get("selected"):
            raise ValueError("请先选择外部 TIFF 和匹配的天球模型作为共同底图。")
        snapshot = request["snapshot"]
        reference = Path(snapshot["reference"])
        size, _ = self.final.image_info(reference, allow_alpha=True)
        deps = [adopted["image_signature"], *adopted["dependencies"]]
        if (str(reference) != adopted["image"] or self.signature(reference) != adopted["image_signature"]
                or size != adopted["size"] or not signatures_current(deps, self.signature)):
            raise ValueError("共同底图或模型已变化，请重新选择。")
        minimum = [2, 2]
        project = {**snapshot, "sources": []}
        from meteor_align.ha_adoption import effect_inputs, active_effect
        if effect := active_effect(project):
            deps.extend(effect_inputs(effect))
        mapper = self.meteors.astrometry.mapping_factory(project)
        review = request["review"]
        frames = mapping(review.get("frames")) if review.get("status") == "applied" else {}
        if review.get("status") != "applied" and any(
            candidate.get("status") == "accepted" for frame in mapping(review.get("frames")).values()
            for candidate in frame.get("candidates", [])
        ):
            report["issues"].append(_issue("unapplied", "保留的自动流星选区尚未有效采用，请返回流星处理。", "meteors"))
        for source in snapshot["sources"]:
            _cancel(cancelled)
            frame = mapping(frames.get(source["id"]))
            manual = [(f"人工 {index}", polygon) for index, polygon in enumerate(source.get("polygons", []), 1)]
            retained = [(candidate["id"], candidate["polygon"]) for candidate in frame.get("candidates", [])
                        if candidate["status"] == "accepted" and candidate["applied"]]
            sections = ((source, manual), (frame, retained))
            for record, selected in sections:
                if not selected:
                    continue
                report["enabled_count"] += len(selected)
                try:
                    deps.extend(self._source_signatures(source))
                    if record is source:
                        check_selection_signature(source, self.signature)
                    minimum = [max(a, b) for a, b in zip(minimum, self.final.original_size(source))]
                    model = record.get("astrometry")
                    if record is source and not model:
                        model = frame.get("astrometry")
                    identifier = f"meteor-{len(project['sources']) + 1:04d}"
                    item = self._validate_selection(source, record, selected, model, mapper, size, report, cancelled,
                                                    identifier)
                    project["sources"].append({**item, "id": identifier})
                except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
                    report["issues"].append(_issue("selection", f"{source['id']}：{error}", "meteors"))
        if not report["enabled_count"]:
            report["issues"].append(_issue("no_meteors", "请在流星处理中保留并采用选区，或启用有效的人工选区。", "meteors"))
        if any(actual < required for actual, required in zip(sorted(size, reverse=True), minimum)):
            width, height = size
            report["issues"].append(_issue("size_floor", f"底图 {width}×{height} 小于原片长边 {minimum[0]}、短边 {minimum[1]} 的像素下限，请从原片重新生成底图。", "panorama"))
        clipped = [issue for issue in report["issues"] if issue["code"] == "clipped"]
        if clipped:
            indices = [[issue["export_id"], issue["index"]] for issue in clipped]
            binding = dict(project=project, dependencies=sorted(deps), size=size, indices=indices,
                           settings={key: value for key, value in request["export_settings"].items()
                                     if key != "clipped_confirmation"})
            token = hashlib.sha256(json.dumps(binding, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()
            if token == request["export_settings"].get("clipped_confirmation"):
                for issue in clipped:
                    issue.update(severity="warning", message=issue["message"] + " 已确认保留画布内部分。")
                report["clipped_selections"] = indices
            else:
                report["clipped_confirmation"] = token
        if all(issue["severity"] == "warning" for issue in report["issues"]):
            try:
                self.final.preflight_final(project, external_reference=True)
            except (ValueError, OSError, TypeError, KeyError, IndexError) as error:
                report["issues"].append(_issue("formal_preflight", str(error), "panorama"))
        return project, deps, size, minimum

    def _validate_selection(self, source, record, selected, model, mapper, size, report, cancelled, identifier):
        parameters = selection_parameters(record)
        self.meteors._check_model(source, model)
        source_size, _ = self.final.image_info(source["path"])
        if record is not source and record.get("source_size") != source_size:
            raise ValueError("自动选区的原图尺寸已变化。")
        max_xy = np.asarray(source_size) - 1
        polygons = [polygon for _, polygon in selected]
        if not all(_valid_polygon(polygon) and np.all((np.asarray(polygon) >= 0)
                                                     & (np.asarray(polygon) <= max_xy)) for polygon in polygons):
            raise ValueError("流星选区坐标无效或超出原片。")
        item = dict(path=source["path"], original_path=source.get("original_path") or source["path"],
                    astrometry=model, polygons=polygons, enabled=True, **parameters)
        transform = mapper(item)
        if transform.source.camera_calibration_profile.base_projection_type != "rectilinear":
            raise ValueError("正式导出仅支持已验证的普通镜头模型。")
        self.meteors._check_sky_region(self.meteors._sky_mask(source, model), source_size, polygons, parameters)
        denominator = np.maximum(1, np.asarray(size * 2) - 1)
        for index, (label, polygon) in enumerate(selected, 1):
            _cancel(cancelled)
            self.meteors._mapped(transform, polygon)
            row, = self.meteors.coverage.inspect_selection(transform, size, [polygon],
                                                           parameters["feather_px"], parameters["expansion_px"])
            status = row["status"]
            box = (np.asarray(row["bounds"]) / denominator).clip(0, 1).tolist() if "bounds" in row else None
            report["ranges"].append(dict(source=source["id"], selection=label, status=status, bbox=box))
            if status in ("inside", "clipped") and not self._selection_visible(transform, size, source_size, polygon,
                                                                  parameters, row["bounds"], cancelled):
                status = "empty"
                report["ranges"][-1]["status"] = status
                row["reason"] = "选区未覆盖任何可写入的画布像素"
            if status != "inside":
                report["boundary_count"] += 1
                note = row.get("reason") or row["label"]
                target = "panorama" if status in ("clipped", "outside") else "meteors"
                report["issues"].append(_issue(status, f"{source['id']} · {label}：{note}。", target,
                                               bbox=box, source=source["id"], selection=label,
                                               export_id=identifier, index=index))
        return item

    def _selection_visible(self, transform, size, source_size, polygon, parameters, bounds, cancelled):
        _, alpha = self.meteors.core.selection_alpha(source_size, [polygon], parameters["feather_px"],
                                                     parameters["expansion_px"])
        low = np.maximum(0, np.floor(bounds[:2]).astype(int) - 1)
        high = np.minimum(size, np.ceil(bounds[2:]).astype(int) + 2)
        x0, y0 = low
        x1, y1 = high
        for top in range(y0, y1, 32):
            _cancel(cancelled)
            yy, xx = np.mgrid[top:min(top + 32, y1), x0:x1]
            coords = transform.inverse(np.column_stack((xx.ravel(), yy.ravel())))
            coords[~np.isfinite(coords).all(axis=1)] = -1.e6
            coords = coords.astype(np.float32).reshape(*xx.shape, 2)
            if np.any(cv2.remap(alpha, coords[:, :, 0], coords[:, :, 1], cv2.INTER_LINEAR) > .5 / 65535):
                return True
        return False

    def _preview(self, request, report, project, cancelled):
        view = request["view"]
        reference = project["reference"]
        size = report["size"]
        width, height = _fit(size)
        if view == "meteors":
            color = np.zeros((height, width, 3), np.float32)
            opacity = np.zeros((height, width), np.float32)
        else:
            _, encoding = self.final.image_info(reference, allow_alpha=True)
            from meteor_align.ha_adoption import enhance_reference_preview
            base = enhance_reference_preview(self.meteors.pixels.read_pixels(reference), project, cancelled)
            alpha = (base[:, :, 3].astype(np.float32) / 65535 if base.shape[2] == 4
                     else np.ones(base.shape[:2], np.float32))
            opacity = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_AREA)
            color = np.empty((height, width, 3), np.float32)
            for index in range(3):
                _cancel(cancelled)
                channel = base[:, :, index].astype(np.float32) / 65535
                if encoding == "linear":
                    channel = self.meteors.color.linear_to_srgb(channel)
                color[:, :, index] = cv2.resize(channel * alpha, (width, height), interpolation=cv2.INTER_AREA)
            del base, alpha
        if view in ("meteors", "composite") and report["enabled_count"] and not any(
            issue["code"] not in ("directory", "clipped") and issue["severity"] != "warning" for issue in report["issues"]
        ):
            mapper = self.meteors.astrometry.mapping_factory(project)
            for source in project["sources"]:
                _cancel(cancelled)
                _, encoding = self.final.image_info(source["path"])
                trail, alpha = self.meteors._aligned(source, mapper(source), size, source, source["polygons"],
                                                      cancelled, encodings=(encoding, "srgb"))
                remaining = 1 - alpha
                color = color * remaining[:, :, None] + trail / 65535
                opacity = opacity * remaining + alpha
        elif view in ("meteors", "composite") and any(issue["code"] not in ("directory", "clipped") and issue["severity"] != "warning" for issue in report["issues"]):
            raise ValueError(report["message"])
        visible = opacity > 1e-6
        rgb = np.divide(color, opacity[:, :, None], out=np.zeros_like(color), where=visible[:, :, None])
        rgba = np.rint(np.dstack((rgb, opacity)).clip(0, 1) * 255).astype(np.uint8)
        if view == "range":
            factors = np.asarray([width - 1, height - 1] * 2)
            for row in report["ranges"]:
                if row["bbox"] is not None:
                    x0, y0, x1, y1 = np.rint(np.asarray(row["bbox"]) * factors).astype(int)
                    tint = (124, 196, 232, 255) if row["status"] == "inside" else (255, 143, 143, 255)
                    cv2.rectangle(rgba, (x0, y0), (x1, y1), tint, 2)
        return rgba, list(size)

    def _job(self, request, report, project, dependencies, parent):
        inputs = {key: request.get(key) for key in ("snapshot", "review", "adoption", "parameters", "digest")}
        layer_only = request["export_settings"].get("meteor_layer_only", False)
        return dict(request_inputs=inputs, meteor_layer_only=layer_only, route="B",
                    project=project, size=report["size"],
                    background=request["export_settings"]["background"] and not layer_only,
                    dependencies=sorted(dependencies), parent=str(parent), parent_identity=_identity(parent),
                    clipped_selections=report.get("clipped_selections", []),
                    external_reference=True)

    def _recovery_sources(self, job):
        self.checkpoints.validate_export_job(job)
        return [s["id"] for s in job["project"]["sources"]]

    def _checkpoint(self, request, job, source_ids=None):
        root = request["files_dir"] / "outputs"
        owner = self.checkpoints.export_task_directory(root, request["recovery_output"])
        self.panorama._check_root(request, owner, "export_run")
        if source_ids is None:
            source_ids = self._recovery_sources(job)
        return owner, self.checkpoints.inspect_checkpoint(owner, job, source_ids)

    def recovery_inputs(self, request, cancelled):
        report, project, deps = self._inspect(request, cancelled)
        if not report["can_export"]:
            raise ValueError(report["message"])
        parent = _delivery_parent(request, self.storage.persistent_path)
        job = self._job(request, report, project, deps, parent)
        return job, self._recovery_sources(job)

    def inspect_recovery(self, request, cancelled, inputs=None):
        job, source_ids = inputs if inputs is not None else self.recovery_inputs(request, cancelled)
        return self._checkpoint(request, job, source_ids)[1]

    def _launch(self, request, report, project, dependencies, cancelled):
        parent = _delivery_parent(request, self.storage.persistent_path)
        data = self._job(request, report, project, dependencies, parent)
        if request.get("recovery_output"):
            output, slot = self._checkpoint(request, data)
            data["recovery"] = slot
            attempt = output / ("resume-" + uuid4().hex)
            attempt.mkdir()
        else:
            output = self.panorama.preparation._output(request)
            attempt = output
        _cancel(cancelled)
        staging = Path(mkdtemp(prefix=".meteorcraft-incomplete-", dir=parent))
        target = parent / ("MeteorCraft_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + staging.name[-8:])
        data.update(staging_identity=_identity(staging), staging=str(staging))
        entry = attempt / "export-request.json"
        try:
            self.project.save_project(entry, data)
            digest = hashlib.sha256(entry.read_bytes()).hexdigest()
            program, args = self.panorama.runtime.worker_command(
                ["meteorcraft_export_job.py", str(entry), str(output), digest])
        except (ValueError, OSError) as error:
            return _result(request["kind"], "failed", str(error), staging_directory=str(staging), inspection=report)
        return _result(request["kind"], "launch", "正式导出任务已准备。", output=str(output), inspection=report,
                       staging_directory=str(staging),
                       process=dict(program=program, arguments=args, working_directory=str(self.backend._root),
                                    environment={"METEOR_PROJECT_DATA": str(output.parent.parent), "PYTHONUTF8": "1"}),
                       _job=data, _target=str(target), _attempt=attempt.name, _verified_dependencies=dependencies)

    def collect(self, request, launch, exit_code, cancelled):
        kind = request["kind"]
        if request["export_settings"].get("route") != "B":
            return _result(kind, "failed", "无法识别导出方式。")
        stage = {"staging_directory": launch["staging_directory"]}
        if cancelled:
            return _result(kind, "cancelled", "正式导出已停止。", **stage)
        try:
            job = launch["_job"]
            self.checkpoints.validate_export_job(job)
            output = Path(launch["output"])
            self.panorama._check_root(request, output, kind)
            attempt = (output if launch["_attempt"] == output.name
                       else _contained_path(output, launch["_attempt"], directory=True))
            result = _json(_contained_path(attempt, "job.json"))
            if exit_code != 0 or result.get("status") != "staged":
                raise ValueError(result.get("error") or f"导出任务异常退出（{exit_code}）。")
            slot = job.get("recovery")
            if slot and result.get("restored_index") != slot["index"]:
                raise ValueError("工作进程未从已核实的检查点继续。")
            deps = launch["_verified_dependencies"]
            if not signatures_current(deps, self.signature):
                raise ValueError("导出过程中的素材、底图或天球模型已变化。")
            ready = self._ready(request, job)
            keys = [item["key"] for item in launch["inspection"]["items"]]
            size = job["size"]
            expected_keys = ["meteors", "mask"] if job["meteor_layer_only"] else list(FILENAMES)
            if keys != expected_keys:
                raise ValueError("正式目录的文件清单与请求不一致。")
            if job["meteor_layer_only"]:
                names = ["流星合并层_天球校准.tif", "流星合并层_天球校准_mask.tif"]
            else:
                names = [FILENAMES[key] for key in keys]
            if {p.name for p in ready.iterdir()} != set(names):
                raise ValueError("正式目录的文件清单与请求不一致。")
            files = []
            for item, name in zip(launch["inspection"]["items"], names):
                path = _contained_path(ready, name)
                if item["key"] == "mask":
                    mask_spec(path, size)
                else:
                    tiff_spec(path, self.final, size)
                files.append({**item, "filename": name, "signature": self.signature(path)})
            if result["files"] != [entry["signature"] for entry in files]:
                raise ValueError("成品文件在完成验证前已变化。")
            return _result(kind, "completed", "成品已写入，待发布。", inspection=launch["inspection"],
                           restored_index=result.get("restored_index"), _files=files, _job=job, _target=launch["_target"],
                           _verified_dependencies=deps, _ready_identity=_identity(ready), output=str(output), **stage)
        except Exception as error:
            return _result(kind, "failed", str(error), inspection=launch["inspection"], **stage)

    def _ready(self, request, job):
        parent = _delivery_parent(request, self.storage.persistent_path)
        stage = Path(job["staging"])
        if (stage.parent != parent or not stage.name.startswith(".meteorcraft-incomplete-")
                or _identity(parent) != job["parent_identity"]
                or _identity(_contained_path(parent, stage, directory=True)) != job["staging_identity"]):
            raise ValueError("输出目录已变化，未发布成品。")
        return _contained_path(stage, "ready", directory=True)

    def discard_group_stage(self, request, result):
        """Remove only this unpublished delivery while all verified files are intact."""
        if not group_delivery(request) or not result.get("_files"):
            return False
        try:
            parent = _delivery_parent(request, self.storage.persistent_path)
            ready = _contained_path(parent, result["staging_directory"], directory=True)
            files = result["_files"]
            if (ready.parent != parent or not ready.name.startswith(".meteorcraft-ready-")
                    or set(p.name for p in ready.iterdir()) != {item["filename"] for item in files}
                    or any(self.signature(_contained_path(ready, item["filename"])) != item["signature"]
                           for item in files)):
                return False
            for item in files:
                (ready / item["filename"]).unlink()
            ready.rmdir()
            return True
        except (ValueError, OSError):
            return False

    def publish(self, request, result):
        if request["export_settings"].get("route") != "B":
            raise ValueError("无法识别导出方式。")
        if group_delivery(request):
            parent = _delivery_parent(request, self.storage.persistent_path)
            ready = _contained_path(parent, result["staging_directory"], directory=True)
            if ready.parent != parent or not ready.name.startswith(".meteorcraft-ready-"):
                raise ValueError("暂存目录无效。")
            files = result["_files"]
            if (set(p.name for p in ready.iterdir()) != {row["filename"] for row in files}
                    or not signatures_current([row["signature"] for row in files], self.signature)):
                raise ValueError("核验后的 TIFF 已变化。")
            # Group deliveries can inherit an external TIFF's physical resolution.
            published = []
            for row in files:
                with tifffile.TiffFile(ready / row["filename"]) as image:
                    page = image.pages[0]
                    unit = page.resolutionunit
                    dpi = None
                    if unit in (2, 3) and "XResolution" in page.tags and "YResolution" in page.tags:
                        x, y = (page.tags[key].value for key in ("XResolution", "YResolution"))
                        if x[1] and y[1] and x[0] * y[1] == y[0] * x[1]:
                            dpi = x[0] / x[1] * (2.54 if unit == 3 else 1)
                    published.append({**row, "dpi": dpi, "message": "已导出"})
            target = parent / ("MeteorCraft_" + uuid4().hex[:12])
            ready.rename(target)
            return dict(route="B", delivery_directory=str(target), files=[
                {**row, "state": "completed", "path": str(target / row["filename"]),
                 "signature": [str(target / row["filename"]), *row["signature"][1:]]} for row in published])
        job = result["_job"]
        self.checkpoints.validate_export_job(job)
        ready = self._ready(request, job)
        target = Path(result["_target"])
        if target.parent != ready.parent.parent or not target.name.startswith("MeteorCraft_"):
            raise ValueError("正式发布路径无效。")
        files = result["_files"]
        if (_identity(ready) != result["_ready_identity"]
                or {p.name for p in ready.iterdir()} != {entry["filename"] for entry in files}):
            raise ValueError("正式目录的文件清单在发布前已变化。")
        current = [self.signature(_contained_path(ready, item["filename"])) for item in files]
        if current != [entry["signature"] for entry in files]:
            raise ValueError("成品文件在发布前已变化。")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"已有同名导出目录，未覆盖：{target}")
        # Windows directory rename fails if a competing destination was created after the check.
        owner = Path(result["output"])
        self.panorama._check_root(request, owner, "export_run")
        marker = self.checkpoints.checkpoint(owner, job, existing=True)
        try:
            self.checkpoints.record_publication(owner, job, ready, target, files)
            ready.rename(target)
        finally:
            marker.close()
        try:
            ready.parent.rmdir()
        except OSError:
            pass
        published = []
        for item in files:
            path = str(target / item["filename"])
            published.append({**item, "path": path, "state": "completed", "message": "已导出",
                              "signature": [path, *item["signature"][1:]]})
        return dict(route="B", delivery_directory=str(target), files=published)

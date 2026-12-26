"""Bridge the existing bright-trail and astrometry backends to the new workflow."""

from meteor_align.i18n import tr
import copy
import re
from pathlib import Path

import cv2
import numpy as np
import tifffile

from ..application.meteors import selection_parameters
from ..application.manual import check_selection_signature, manual_index
from .preparation import (
    _contained_path, _json, _plain_path, _result, _row,
    _safe_windows_filename, input_identities, inputs_current, mapping,
)

_CANDIDATE_ID = re.compile(r"candidate-[1-9][0-9]?")
_EDGE = 1600


def _points(value):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError(tr("流星选区坐标无效。"))
    return points


def _size(value):
    if not isinstance(value, list) or len(value) != 2 or any(type(n) is not int or n <= 0 for n in value):
        raise ValueError(tr("流星图像尺寸无效。"))
    return value


def _fit(size):
    ratio = min(1., _EDGE / max(size))
    return tuple(max(1, round(value * ratio)) for value in size)


class MeteorBackend:
    def __init__(self, root, modules, preparation):
        self.root = root
        self.project = modules["project"]
        self.runtime = modules["runtime"]
        self.astrometry = modules["astrometry"]
        self.coverage = modules["meteor_coverage"]
        self.core = modules["core"]
        self.pixels = modules["detail_cache"]
        self.detect = modules["meteor_detect"]
        self.color = modules["meteor_background"]
        self.image_info = modules["final_export"].image_info
        self.input = modules["image_input"]
        self.region = preparation.region
        self.preparation = preparation

    def run(self, request, progress, cancelled):
        kind = request["kind"]
        snapshot = request["snapshot"]
        selected = snapshot["sources"]
        options = request.get("options", {})
        if kind == "meteor_preview" and options["view"] != "composite":
            selected = [s for s in selected if s["id"] == options["source_id"]]
        identities = input_identities({"sources": selected})
        try:
            if cancelled():
                raise InterruptedError(tr("流星任务已取消。"))
            if kind == "meteor_detect":
                return self._launch(request, identities)
            if kind == "meteor_adopt":
                record, items = self._adopt(request, progress, cancelled)
                values = {"_review": record, "items": items}
                message = tr("已采用当前流星选区。")
            else:
                pixels, record = self._preview(request, progress, cancelled)
                values = {**record, "record": record, "pixels": pixels}
                message = tr("天空遮罩尚未就绪，当前仅显示底图。") if record.get("base_only") else tr("流星预览已更新。")
            if cancelled():
                raise InterruptedError(tr("流星任务已取消。"))
            if not inputs_current(identities):
                raise ValueError(tr("任务期间流星素材已变化，请重试。"))
            return _result(kind, "completed", message, _inputs=identities, **values)
        except InterruptedError as error:
            return _result(kind, "cancelled", str(error), _inputs=identities)
        except Exception as error:
            return _result(kind, "failed", str(error), _inputs=identities)

    def _launch(self, request, identities):
        kind = request["kind"]
        snapshot = request["snapshot"]
        sources = snapshot["sources"]
        ids = [item["id"] for item in sources]
        if len(set(name.casefold() for name in ids)) != len(ids) or not all(_safe_windows_filename(name) for name in ids):
            raise ValueError(tr("流星素材编号重复或包含 Windows 不支持的文件名字符。"))
        output = self.preparation._output(request)
        # The isolated detector may change polygons and astrometry. Only the
        # validated review fields will be used to update the live project.
        project = {key: copy.deepcopy(snapshot[key]) for key in
                   ("reference", "reference_astrometry", "catalog_solver_settings") if key in snapshot}
        project["schema_version"] = 1
        source_keys = (
            "id", "path", "usage", "enabled", "meteor_enabled", "content_role",
            "sky_edge_exclusion_required", "calibration_sky_region", "astrometry",
        )
        project["sources"] = [{key: copy.deepcopy(source[key]) for key in source_keys if key in source}
                              for source in sources]
        for source in project["sources"]:
            if source.get("astrometry"):
                try:
                    self._check_model(source, source["astrometry"])
                except (AttributeError, KeyError, OSError, TypeError, ValueError):
                    source.pop("astrometry")
        data = output / "meteor-request.json"
        self.project.save_project(data, project)
        program, arguments = self.runtime.worker_command(["meteorcraft_meteor_job.py", str(data), str(output)])
        return _result(
            kind, "launch", tr("流星候选检测已准备。"), output=str(output),
            process={"program": program, "arguments": arguments, "working_directory": str(self.root),
                     "environment": {"METEOR_PROJECT_DATA": str(output.parent.parent), "PYTHONUTF8": "1"}},
            _inputs=identities,
        )

    def collect(self, request, launch, exit_code, cancelled):
        kind = request["kind"]
        identities = launch.get("_inputs", {})
        if cancelled:
            return _result(kind, "cancelled", tr("流星检测已取消。"), _inputs=identities)
        try:
            expected = request["files_dir"] / "outputs"
            output = Path(launch["output"])
            if output.parent != expected or not output.name.startswith(kind + "-"):
                raise ValueError(tr("流星任务目录与当前工程不一致。"))
            for directory in (expected.parent, expected, output):
                _plain_path(directory)
            job_path = output / "job.json"
            job = _json(_contained_path(output, job_path)) if job_path.is_file() else {}
            if exit_code != 0 or job.get("status") != "completed":
                raise ValueError(job.get("error") or tr("流星检测未完成（退出码 {exit_code}）。", exit_code=exit_code))
            if not inputs_current(identities):
                raise ValueError(tr("检测期间流星素材已变化，请重试。"))
            published = _json(_contained_path(output, "project.json"))
            frames, items = self._review_frames(request, published)
            if not inputs_current(identities):
                raise ValueError(tr("核验期间流星素材已变化，请重试。"))
            record = dict(version=1, status="ready", frames=frames, binding=request["binding"])
            return _result(kind, "completed", tr("流星候选检测已结束，请逐项检查。"), items=items,
                           _review=record, _inputs=identities)
        except Exception as error:
            return _result(kind, "failed", str(error), _inputs=identities)

    def _review_frames(self, request, published):
        snapshot = request["snapshot"]
        sources = snapshot["sources"]
        output_items = published["sources"]
        if published.get("reference") != snapshot["reference"] or [
            (s["id"], s["path"]) for s in output_items
        ] != [(s["id"], s["path"]) for s in sources]:
            raise ValueError(tr("检测结果与参与素材名单不一致。"))
        mapper = self.astrometry.mapping_factory(snapshot)
        frames = {}
        items = []
        for source, item in zip(sources, output_items):
            raw = mapping(item.get("meteor_detection"))
            if raw.get("status") not in ("failed", "no_candidates", "candidates"):
                raise ValueError(tr("有参与素材缺少检测结果，请重试。"))
            prior = mapping(mapping(request["review"].get("frames")).get(source["id"]))
            frame = self._frame(source, raw, item, mapper, prior)
            frames[source["id"]] = frame
            state = "locate_failed" if frame.get("alignment_error") else frame["status"]
            message = frame.get("error") or frame.get("alignment_error") or frame["label"]
            items.append(_row(source, state, message))
        return frames, items

    def _frame(self, source, raw, item, mapper, prior):
        frame = {**selection_parameters(source), "candidates": []}
        frame.update({key: prior[key] for key in ("expansion_px", "feather_px") if key in prior})
        if raw["status"] == "failed":
            error = raw.get("error") or tr("检测失败。")
            failure_stage = "detect"
            try:
                with tifffile.TiffFile(source["path"]) as file:
                    self.input.validate_page(file.pages[0])
                    # Inspect actual pixels when the worker failed after header validation.
                    self.pixels.read_pixels(source["path"])
            except Exception as failure:
                failure_stage, error = "read", str(failure)
            return {**frame, "status": "failed", "label": tr("读取失败") if failure_stage == "read" else tr("检测失败"),
                    "failure_stage": failure_stage, "error": error}
        size = _size(raw["size"])
        if raw.get("input_signature") != self.project.signature(source["path"]) or raw.get("version") != self.detect.VERSION:
            raise ValueError(tr("检测结果与当前原片或检测版本不一致。"))
        candidates = raw["candidates"]
        if not isinstance(candidates, list) or len(candidates) > 80 or bool(candidates) != (raw["status"] == "candidates"):
            raise ValueError(tr("流星候选记录无效。"))
        frame.update(status="candidates" if candidates else "none", source_size=size,
                     crowded=raw.get("crowded") is True, label=raw["label"],
                     input_signature=raw["input_signature"])
        old = ({c["id"]: c for c in prior.get("candidates", [])}
               if prior.get("input_signature") == frame["input_signature"] else {})
        scale = min(1., 2800 / max(size))
        for c in candidates:
            key = c["id"]
            points = _points(c["polygon"])
            if (
                not _CANDIDATE_ID.fullmatch(key) or any(other["id"] == key for other in frame["candidates"])
                or (points < 0).any() or (points > np.asarray(size) - 1).any()
            ):
                raise ValueError(tr("流星候选编号或范围无效。"))
            previous = old.get(key, {})
            status = previous["status"] if previous.get("polygon") == c["polygon"] else "pending"
            frame["candidates"].append({
                "id": key, "polygon": points.tolist(), "status": status, "applied": False,
                "reason": c["reason"], "length_px": c["length"] / scale, "support": c["support"],
            })
        if candidates:
            try:
                model = item.get("astrometry")
                self._check_model(source, model)
                transform = mapper(item)
                sky = self._sky_mask(source, model)
                frame["astrometry"] = copy.deepcopy(model)
                for candidate in frame["candidates"]:
                    try:
                        self._check_sky_region(sky, size, [candidate["polygon"]], {"expansion_px": 0})
                        candidate["mapped_polygon"] = self._mapped(transform, candidate["polygon"])
                    except ValueError as error:
                        candidate["alignment_error"] = str(error)
            except Exception as error:
                solve_reason = mapping(item.get("last_catalog_solve")).get("reason")
                frame["alignment_error"] = solve_reason or raw.get("alignment_error") or str(error)
                frame["failure_stage"] = "locate"
            else:
                if all(c.get("alignment_error") for c in frame["candidates"]):
                    frame["alignment_error"] = frame["candidates"][0]["alignment_error"]
                    frame["failure_stage"] = "locate"
        return frame

    def _check_model(self, source, model):
        if source["content_role"] == "ground":
            raise ValueError(tr("素材已确认为纯地景，候选不能用作天空流星。"))
        self.preparation._check_model(source, model)

    def _sky_mask(self, source, model):
        if source["content_role"] == "mixed" or source.get("sky_edge_exclusion_required"):
            return self.region.rendering_region({**source, "astrometry": model})
        return None

    def _check_sky_region(self, sky, size, polygons, parameters):
        if sky is None:
            return
        mask, _ = self.core.selection_alpha(size, polygons, 0, parameters["expansion_px"])
        width, height = size
        columns = np.arange(width) * sky.shape[1] // width
        for top in range(0, height, 128):
            bottom = min(top + 128, height)
            rows = np.arange(top, bottom) * sky.shape[0] // height
            if np.any(mask[top:bottom] & (sky[rows[:, None], columns] == 0)):
                raise ValueError(tr("流星选区或外扩覆盖了已排除的天空边缘／地景区域。"))

    @staticmethod
    def _mapped(transform, polygon):
        points = _points(polygon)
        mapped = _points(transform.forward(points))
        recovered = _points(transform.inverse(mapped))
        if np.linalg.norm(recovered - points, axis=1).max() > 2:
            raise ValueError(tr("流星选区天球映射往返误差超过 2 像素。"))
        return mapped.tolist()

    def _adopt(self, request, progress, cancelled):
        snapshot = request["snapshot"]
        review = copy.deepcopy(request["review"])
        mapper = self.astrometry.mapping_factory(snapshot)
        sources = snapshot["sources"]
        items = []
        for index, source in enumerate(sources, 1):
            if cancelled():
                raise InterruptedError(tr("流星选区采用已取消。"))
            frame = review["frames"][source["id"]]
            selected = [c for c in frame["candidates"] if c["status"] == "accepted"]
            if selected:
                model = frame["astrometry"]
                self._check_model(source, model)
                transform = mapper({**source, "astrometry": model})
                size = (transform.target.image_width_px, transform.target.image_height_px)
                parameters = selection_parameters(frame)
                self._check_sky_region(self._sky_mask(source, model), frame["source_size"],
                                       [c["polygon"] for c in selected], parameters)
                coverage = self.coverage.inspect_selection(
                    transform, size, [c["polygon"] for c in selected],
                    parameters["feather_px"], parameters["expansion_px"],
                )
                for candidate, area in zip(selected, coverage):
                    if area["status"] not in ("inside", "clipped"):
                        raise ValueError(tr("{v0} {v1}：{v2}。", v0=source['id'], v1=candidate['id'], v2=area.get('reason') or area['label']))
                    candidate["mapped_polygon"] = self._mapped(transform, candidate["polygon"])
                    candidate["coverage"] = area
                    candidate["applied"] = True
            message = tr("采用 {v0} 个流星选区。", v0=len(selected))
            items.append(_row(source, "applied" if selected else frame["status"], message))
            progress(index, len(sources), tr("{v0}：{message}", v0=source['id'], message=message))
        review["status"] = "applied"
        return review, items

    def _preview(self, request, progress, cancelled):
        snapshot, options = request["snapshot"], request["options"]
        if request.get("stitch_group"):
            from meteor_align.stitch_meteor_layer import preview_composite
            from meteor_align import target_sky
            if not target_sky.matches(snapshot):
                raise ValueError(tr("当前底图尚无有效天空遮罩。请生成或导入天空遮罩后重试。"))
            progress(0, 1, tr("正在合成整组已保留的流星。"))
            occluded, outside = [], []
            pixels = preview_composite(snapshot, cancelled, occluded=occluded, outside=outside)
            progress(1, 1, tr("整组合成预览已生成。"))
            return pixels, {**options, "source_size": list(snapshot["meteorcraft_ui"]["selected_reference"]["size"]),
                            "occluded": occluded, "outside": outside}
        source = next((s for s in snapshot["sources"] if s["id"] == options["source_id"]), None)
        if source is None:
            raise ValueError(tr("该素材未参与当前流星处理。"))
        frame = mapping(mapping(request["review"].get("frames")).get(source["id"]))
        current = request["review"].get("status") != "stale"
        candidates = frame.get("candidates", []) if current or options["view"] == "source" else []
        selected = next((c for c in candidates if c["id"] == options["candidate_id"]), None)
        manual = source.get("polygons", [])
        index = manual_index(options["candidate_id"])
        if index is not None and index >= len(manual):
            raise ValueError(tr("人工选区已变化，请重新选择。"))
        if index is None and options["candidate_id"] and selected is None:
            raise ValueError(tr("流星候选已变化，请重新选择。"))
        view = options["view"]
        record = dict(options)
        progress(0, 1, tr("正在读取真实影像预览。"))
        if view == "source":
            record["signature"] = self.project.signature(source["path"])
            pixels = self.pixels.read_pixels(source["path"])
            size = list(pixels.shape[1::-1])
            rgb = self.project.display_rgb(cv2.resize(pixels[:, :, :3], _fit(size), interpolation=cv2.INTER_AREA))
        elif view == "aligned":
            automatic = [selected["polygon"]] if selected else [c["polygon"] for c in candidates if c["status"] == "accepted"]
            if index is not None or (not automatic and manual):
                check_selection_signature(source, self.project.signature)
                polygons = [manual[index]] if index is not None else manual
                settings = source
                model = source.get("astrometry") or (frame.get("astrometry") if request["review"].get("status") == "applied" else None)
                source_size, _ = self.image_info(source["path"])
            else:
                polygons, settings = automatic, frame
                model = None if frame.get("alignment_error") else frame.get("astrometry")
                source_size = frame.get("source_size")
            if not model or not polygons:
                raise ValueError(tr("当前素材没有可用于天球预览的定位选区。"))
            self._check_model(source, model)
            self._check_sky_region(self._sky_mask(source, model), source_size, polygons,
                                   selection_parameters(settings))
            transform = self.astrometry.mapping_factory(snapshot)({**source, "astrometry": model})
            size = [transform.target.image_width_px, transform.target.image_height_px]
            color, opacity = self._aligned(source, transform, size, settings, polygons, cancelled)
            if not opacity.any():
                raise ValueError(tr("该选区没有落入当前底图的可见预览像素。"))
            rgb = self._display_rgba(color, opacity)
        else:
            rgb, size = self._composite(request, progress, cancelled)
        if cancelled():
            raise InterruptedError(tr("流星预览已取消。"))
        progress(1, 1, tr("流星预览已生成。"))
        return np.ascontiguousarray(rgb), {**record, "source_size": size}

    def _composite(self, request, progress, cancelled):
        snapshot = request["snapshot"]
        reference = snapshot["reference"]
        size, encoding = self.image_info(reference, allow_alpha=True)
        from meteor_align.ha_adoption import enhance_reference_preview
        base = enhance_reference_preview(self.pixels.read_pixels(reference), snapshot, cancelled)
        width, height = _fit(size)
        preview_size = (width, height)
        if base.shape[2] == 4:
            # Resample premultiplied color one channel at a time to avoid dark
            # transparency fringes and a full-size three-channel float buffer.
            alpha = base[:, :, 3].astype(np.float32)
            alpha /= 65535
            opacity = cv2.resize(alpha, preview_size, interpolation=cv2.INTER_AREA)
            color = np.empty((height, width, 3), np.float32)
            for channel in range(3):
                color[:, :, channel] = cv2.resize(
                    base[:, :, channel] * alpha, preview_size, interpolation=cv2.INTER_AREA,
                )
            del alpha
        else:
            opacity = np.ones((height, width), np.float32)
            color = cv2.resize(base[:, :, :3], preview_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        del base
        visible = opacity > 1e-6
        base_white = max(1., float(np.percentile(color[visible] / opacity[visible, None], 99.8))) if visible.any() else 1.
        mapper = self.astrometry.mapping_factory(snapshot)
        review_status = request["review"].get("status")
        frames = mapping(request["review"].get("frames")) if review_status != "stale" else {}
        sources = snapshot["sources"]
        for index, source in enumerate(sources, 1):
            if cancelled():
                raise InterruptedError(tr("流星预览已取消。"))
            frame = mapping(frames.get(source["id"]))
            manual = source.get("polygons", [])
            automatic = [c["polygon"] for c in frame.get("candidates", []) if c["status"] == "accepted"]
            if not manual and not automatic:
                continue
            if manual:
                check_selection_signature(source, self.project.signature)
            progress(index - 1, len(sources), tr("{v0}：正在合成保留选区。", v0=source['id']))
            source_size, source_encoding = self.image_info(source["path"])
            manual_model = source.get("astrometry") or (frame.get("astrometry") if review_status == "applied" else None)
            sections = [(source, manual, manual_model),
                        (frame, automatic, frame.get("astrometry"))]
            for parameters, polygons, astrometry in sections:
                if not polygons:
                    continue
                if not astrometry:
                    raise ValueError(tr("{v0} 的保留选区缺少可靠定位，无法完成合成预览。", v0=source['id']))
                self._check_model(source, astrometry)
                self._check_sky_region(self._sky_mask(source, astrometry), source_size, polygons,
                                       selection_parameters(parameters))
                transform = mapper({**source, "astrometry": astrometry})
                trail, alpha = self._aligned(source, transform, size, parameters, polygons, cancelled,
                                             encodings=(source_encoding, encoding))
                remaining = 1 - alpha
                color = color * remaining[:, :, None] + trail
                opacity = opacity * remaining + alpha
        return self._display_rgba(color, opacity, base_white), size

    def _display_rgba(self, color, opacity, white=None):
        visible = opacity > 1e-6
        straight = np.divide(color, opacity[:, :, None], out=np.zeros_like(color), where=visible[:, :, None])
        if white is None and visible.any():
            white = max(1., float(np.percentile(straight[visible], 99.8)))
        rgb = self.project.display_rgb(straight, white)
        return np.dstack((rgb, np.uint8(np.rint(opacity.clip(0, 1) * 255))))

    def _aligned(self, source, transform, size, frame, polygons, cancelled, encodings=None):
        parameters = selection_parameters(frame)
        premultiplied, alpha, cropped, _ = self.core.prepare_region(
            source["path"], transform, polygons, parameters["feather_px"], parameters["expansion_px"],
        )
        if encodings is not None and encodings[0] != encodings[1]:
            factor = alpha[:, :, None] * 65535
            rgb = np.divide(premultiplied, factor, out=np.zeros_like(premultiplied), where=factor > 1e-6)
            convert = self.color.srgb_to_linear if encodings[0] == "srgb" else self.color.linear_to_srgb
            premultiplied = (convert(rgb) * factor).astype(np.float32)
        width, height = _fit(size)
        color = np.zeros((height, width, 3), np.float32)
        opacity = np.zeros((height, width), np.float32)
        for top in range(0, height, 32):
            if cancelled():
                raise InterruptedError(tr("流星预览已取消。"))
            bottom = min(top + 32, height)
            yy, xx = np.mgrid[top:bottom, :width]
            points = np.column_stack(((xx.ravel() + .5) * size[0] / width - .5,
                                      (yy.ravel() + .5) * size[1] / height - .5))
            coords = cropped.inverse(points)
            coords[~np.isfinite(coords).all(axis=1)] = -1e6
            coords = coords.astype(np.float32).reshape(bottom - top, width, 2)
            for dest, pixels in ((opacity, alpha), (color, premultiplied)):
                dest[top:bottom] = cv2.remap(pixels, coords[:, :, 0], coords[:, :, 1], cv2.INTER_LINEAR)
        return color, opacity

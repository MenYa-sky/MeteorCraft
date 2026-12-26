"""Run material preparation against the backend verified by ProjectBackend."""

from meteor_align.i18n import tr
import copy
import json
import math
import stat
from collections import Counter
from datetime import date
from pathlib import Path
from uuid import uuid4

from ..sky_hints import merge_hint_settings
from .intake_evidence import review_candidate


ROLES = ("unclassified", "sky", "mixed", "ground")
MODES = ("local", "surround")
SETTINGS_FIELDS = ("focal_mm", "sensor_width_mm", "date")
CLASSIFICATION_FIELDS = (
    "classification_suggestion", "content_role", "role_confirmed_by",
    "sky_edge_exclusion_required",
)
SKY_ROLES = ("sky", "mixed")
_DEFAULT_SETTINGS = {"centroid_method": "processed_tiff", "max_centroid_stars": 1200}
_BATCH_SETTINGS = {
    "independent": True, "batch_neighbors": True, "reuse_existing": True,
    "include_mixed": True, "blind_enabled": True,
}


def mapping(value):
    return value if isinstance(value, dict) else {}


def material_role(source):
    role = source.get("content_role")
    return role if role in ROLES else "unclassified"


def panorama_mode(project):
    mode = mapping(project.get("panorama")).get("mode")
    return mode if mode in MODES else "local"


def _regional(source):
    return source["content_role"] == "mixed" or bool(source.get("sky_edge_exclusion_required"))


def _file_identity(path):
    try:
        info = Path(path).stat()
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    except OSError:
        return None


def input_identities(project):
    return {source["path"]: _file_identity(source["path"]) for source in project["sources"]}


def inputs_current(identities):
    return all(_file_identity(path) == value for path, value in identities.items())


def _plain_path(path):
    if path.resolve() != path:
        raise ValueError(tr("任务路径不能通过符号链接或目录联接：{path}", path=path))
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError(tr("任务路径不能通过符号链接或目录联接：{path}", path=path))
    return path


def _safe_windows_filename(name):
    stem = name.split(".", 1)[0].rstrip(" ").upper()
    reserved = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    reserved.update(f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³")
    return (
        not any(char in '<>:"/\\|?*' or ord(char) < 32 for char in name)
        and stem not in reserved and len(name.encode("utf-16-le", "surrogatepass")) <= 510
        and not any(0xD800 <= ord(char) <= 0xDFFF for char in name)
    )


def _contained_path(root, value, *, directory=False):
    path = root / value
    resolved = path.resolve(strict=True)
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(tr("任务产物超出任务目录：{path}", path=path))
    if path != resolved or (not resolved.is_dir() if directory else not resolved.is_file()):
        raise ValueError(tr("任务产物无效：{path}", path=path))
    return _plain_path(resolved)


def _json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(tr("任务记录格式无效：{path}", path=path))
    return value


def _row(source, state, message):
    return {"id": source["id"], "path": source["path"], "state": state, "message": message}


def _result(kind, state, message, **values):
    return dict(kind=kind, state=state, message=message, **values)


def _setting_value(key, value):
    try:
        if key == "date":
            observed = date.fromisoformat(value)
            return observed.isoformat() if 1900 <= observed.year <= 2100 else None
        number = float(value)
        low, high = (14, 200) if key == "focal_mm" else (10, 60)
        return number if math.isfinite(number) and low <= number <= high else None
    except (TypeError, ValueError):
        return None


class PreparationBackend:
    def __init__(self, root, modules):
        self.root = root
        self.astrometry = modules["astrometry"]
        self.classifier = modules["auto_classify"]
        self.catalog = modules["catalog_solver"]
        self.batch = modules["batch_solver"]
        self.local = modules["local_prepare"]
        self.projection = modules["local_projection"]
        self.project = modules["project"]
        self.runtime = modules["runtime"]
        self.region = modules["sky_region"]
        self.storage = modules["storage"]

    def run(self, request, progress, cancelled):
        kind = request["kind"]
        if kind not in ("settings", "solve", "classify"):
            return _result(kind, "failed", tr("未知素材任务。"))
        snapshot = copy.deepcopy(request["snapshot"])
        identities = input_identities(snapshot)
        try:
            if cancelled():
                raise InterruptedError(tr("任务已取消。"))
            if kind == "settings":
                result = self._settings(snapshot, request["settings"], cancelled)
            elif kind == "classify":
                result = self._classify(request, snapshot, progress, cancelled)
            else:
                result = self._solve(request, snapshot, progress, cancelled)
        except InterruptedError as error:
            result = _result(kind, "cancelled", str(error))
        except Exception as error:
            result = _result(kind, "failed", str(error))
        result["_inputs"] = identities
        return result

    def _output(self, request):
        files = _plain_path(request["files_dir"])
        outputs = self.storage.task_data_path(files / "outputs")
        _plain_path(outputs).mkdir(exist_ok=True)
        output = outputs / (request["kind"] + "-" + uuid4().hex)
        output.mkdir()
        return _plain_path(output)

    def _settings(self, snapshot, supplied, cancelled):
        stored = mapping(snapshot.get("catalog_solver_settings"))
        settings = {
            **_DEFAULT_SETTINGS, **stored, **supplied, **_BATCH_SETTINGS,
            **merge_hint_settings(stored, supplied),
        }
        sources = [source for source in snapshot["sources"] if source["content_role"] in SKY_ROLES]
        values = {key: set() for key in SETTINGS_FIELDS}
        for source in sources:
            if cancelled():
                raise InterruptedError(tr("定位设置检查已取消。"))
            try:
                metadata = self.batch.frame_metadata(source["path"])
                candidate = {
                    **metadata,
                    "date": metadata["capture_time"][:10].replace(":", "-")
                    if metadata.get("time_seconds") is not None else None,
                }
            except (OSError, ValueError, KeyError, TypeError):
                continue
            for key in SETTINGS_FIELDS:
                value = _setting_value(key, candidate.get(key))
                if value is not None:
                    values[key].add(value)
        missing = []
        for key, candidates in values.items():
            value = _setting_value(key, settings.get(key))
            if value is None and key not in supplied and len(candidates) == 1:
                value = next(iter(candidates))
            if value is None:
                missing.append(key)
                settings.pop(key, None)
            else:
                settings[key] = value
        return _result("settings", "completed", tr("已读取定位设置。"), settings=settings, missing=missing)

    def _classify(self, request, snapshot, progress, cancelled):
        output = self._output(request)
        sources = snapshot["sources"]
        items = []
        patches = {}
        def verify_origin(root, record):
            origin = _contained_path(root, record["origin"])
            if _json(origin) != record["payload"]:
                raise ValueError(tr("星表复核模型与发布记录不一致。"))

        for index, source in enumerate(sources, 1):
            if cancelled():
                break
            progress(len(items), len(sources), tr("分类：{v0}", v0=source['id']))
            try:
                if not isinstance(source.get("astrometry"), dict):
                    source.pop("astrometry", None)
                suggestion = self.classifier.classification_for(source)
                if suggestion.get("image_signature") != self.project.signature(source["path"]):
                    raise ValueError(tr("照片已变化，请重新分类。"))
                previous = source.get("classification_suggestion")
                adopted = self.classifier.apply_suggestion(source, suggestion)
                verified = {}
                if not adopted:
                    verified = review_candidate(
                        self, snapshot, request, source, suggestion, previous, output, index,
                        lambda message: progress(len(items), len(sources), f"{source['id']} · {message}"),
                        cancelled, verify_origin,
                    )
                adopted = adopted or bool(verified)
                source.update(verified)
                fields = CLASSIFICATION_FIELDS if adopted else ("classification_suggestion",)
                patches[source["id"]] = {**{key: source[key] for key in fields if key in source}, **verified}
                state = "classified" if adopted else (
                    "review" if source["content_role"] == "unclassified" else "retained"
                )
                row = _row(source, state, suggestion["reason"])
                row["suggestion"] = suggestion
            except InterruptedError:
                break
            except Exception as error:
                row = _row(source, "failed", str(error))
            items.append(row)
            progress(len(items), len(sources), row["message"])
        stopped = cancelled()
        result = _result(
            "classify", "cancelled" if stopped else "completed",
            tr("分类已取消。") if stopped else tr("分类检查已结束。"),
            items=items, output=str(output), _source_patches=patches,
        )
        self.project.save_project(output / "classification-result.json", {
            key: value for key, value in result.items() if not key.startswith("_")
        })
        return result

    def _check_model(self, source, record, *, require_rectilinear=False):
        if not isinstance(record, dict) or not record:
            raise ValueError(tr("尚未自动定位，请先完成定位。"))
        model = self.astrometry.bound_model(record, source["path"])
        profile = model.camera_calibration_profile
        if require_rectilinear and profile.base_projection_type != "rectilinear":
            raise ValueError(tr("底图准备仅支持普通镜头模型。"))
        with self.batch.tifffile.TiffFile(source["path"]) as image:
            page = image.pages[0]
            self.batch.validate_page(page)
            if page.shape[:2] != (model.image_height_px, model.image_width_px):
                raise ValueError(tr("定位模型尺寸与当前照片不一致。"))
        region_input = source.get("calibration_sky_region")
        if record.get("region_input") != region_input:
            raise ValueError(tr("校准天空区域已变化，请重新定位。"))
        if _regional(source):
            self.region.calibration_region({**source, "astrometry": record})
        elif region_input is not None or record.get("sky_region"):
            raise ValueError(tr("此定位仅限天空区域，请先核对素材分类及区域。"))

    def _solve(self, request, snapshot, progress, cancelled):
        sources = snapshot["sources"]
        items, patches = {}, {}
        eligible = []
        for source in sources:
            if source["content_role"] not in SKY_ROLES:
                items[source["id"]] = _row(
                    source, "skipped", tr("纯地景由底图准备连接。") if source["content_role"] == "ground"
                    else tr("请先确认素材分类。"),
                )
            elif source.get("calibration_sky_region") is not None and not _regional(source):
                items[source["id"]] = _row(source, "failed", tr("请先确认天空排除区域及素材分类。"))
            else:
                eligible.append(source)
        if not eligible:
            return _result("solve", "failed", tr("请先确认至少一张可定位的含天空照片。"), items=list(items.values()))
        settings_result = self._settings({**snapshot, "sources": eligible}, request["settings"], cancelled)
        if settings_result["missing"]:
            return _result(
                "solve", "failed", tr("请补充焦距、相机画幅或拍摄日期后再定位。"),
                settings=settings_result["settings"], missing=settings_result["missing"],
                items=list(items.values()),
            )
        settings = self.catalog.validate_settings(settings_result["settings"])
        output = self._output(request)
        for source in eligible:
            if cancelled():
                raise InterruptedError(tr("定位已取消。"))
            if source.get("astrometry") is not None:
                try:
                    self._check_model(source, source["astrometry"])
                except Exception:
                    # run_batch_job's reuse path tests only signature and region_input.
                    source.pop("astrometry")
        allowed = {source["id"] for source in eligible}
        snapshot["sources"] = [
            source for source in sources if source["id"] in allowed or source["content_role"] == "ground"
        ]
        for source in snapshot["sources"]:
            if source["content_role"] == "ground":
                source.pop("astrometry", None)
        saved_journal = mapping(snapshot.get("auto_attempts_v2"))
        snapshot["auto_attempts_v2"] = {
            key: value for key, value in saved_journal.items()
            if isinstance(value, dict)
        }

        def on_result(index, record, backend_row):
            if not 0 <= index < len(snapshot["sources"]):
                return
            source = snapshot["sources"][index]
            if source["id"] not in allowed:
                return
            status = backend_row.get("status", "failed")
            reason = backend_row.get("reason", "")
            patch = {}
            if status in ("solved", "reused"):
                try:
                    self._check_model(source, record)
                    if status == "solved":
                        origin = _contained_path(output, record["origin"])
                        if _json(origin) != record["payload"]:
                            raise ValueError(tr("定位模型与发布记录不一致。"))
                        patch["astrometry"] = record
                except Exception as error:
                    status, reason = "failed", str(error)
            summary = {**backend_row, "status": status}
            if reason:
                summary["reason"] = reason
            patch["last_catalog_solve"] = summary
            patches[source["id"]] = patch
            messages = {"solved": tr("定位完成。"), "reused": tr("已复用有效定位。")}
            items[source["id"]] = _row(source, status, reason or messages.get(status, "定位未完成。"))

        def on_progress(message):
            if message.startswith("@@FLOW "):
                message = json.loads(message[7:]).get("message", "")
            progress(len(items), len(sources), message)

        report = self.catalog.run_catalog_job(snapshot, settings, output, on_result, on_progress, cancelled)
        stopped = cancelled() or report.get("status") == "cancelled"
        failed = report.get("status") not in ("completed", "completed_with_failures", "cancelled")
        cached = int(report.get("cached_attempts", 0))
        message = report.get("reason") or (tr("定位已取消。") if stopped else tr("定位检查已结束。"))
        if cached:
            message += tr("有 {cached} 次先前失败的尝试沿用原结果，未重复执行。", cached=cached)
        state = "cancelled" if stopped else ("failed" if failed else "completed")
        for source in eligible:
            if source["id"] not in items and not stopped:
                items[source["id"]] = _row(source, "failed", message)
        return _result(
            "solve", state, message, output=str(output), report=report,
            items=[items[source["id"]] for source in sources if source["id"] in items],
            _source_patches=patches, _settings=settings,
            _journal={key: value for key, value in snapshot["auto_attempts_v2"].items()
                      if value != saved_journal.get(key)},
        )

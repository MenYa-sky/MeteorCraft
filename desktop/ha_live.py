"""Asynchronous Hα draft previews owned by one workbench session."""

from localization import tr
import re
import json
import task_center

from PyQt6.QtCore import QObject, QTimer
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from ha_registration import adopted_current, adopted_models, draft_key, mask_row, model_key
from processing import WORK, Job, changed, selected
from ha_preview_service import PreviewService, PreviewServiceError


_PREVIEW_FILES = re.compile(r"(?:signal-\d+|composite|emission)\.tif")


class _LivePreview(QObject):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.job = None
        self.service = None
        self.service_failed = False
        self.service_options = None
        self.active_force = None
        self.data = None
        self.frames = []
        self.completed = []
        self.retiring = False
        self.models = adopted_models(host.doc)
        self.submitted = self.failure = None
        self.force = None
        self.requested = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.start)
        self.poll = QTimer(self)
        self.poll.setInterval(70)
        self.poll.timeout.connect(self.finish)

    def result(self):
        doc = self.host.doc
        if not self.data or not doc.get("base") or not doc["fusion"] or not selected(doc, "ha"):
            return None
        if self.data["base"] != doc["base"]["stamp"]:
            return None
        if (doc["ha"] or {}).get("path") != self.data["adoption"]:
            return None
        return self.data

    def cache(self):
        host = self.host
        keys = {model_key(host.doc, row) for row in host.doc["photos"] if row["role"] == "ha"}
        return {key: value for key, value in self.models.items() if key in keys}

    def available(self):
        host = self.host
        return (not self.retiring and host.page == 2 and not host.closing and not host.task and not host.canvas.file_path
                and host.doc["base"] and host.doc["fusion"] and selected(host.doc, "ha"))

    def ready(self):
        doc = self.host.doc
        cached = self.cache()
        return all(model_key(doc, row) in cached or row.get("ha_mode") == "identity"
                   for row in selected(doc, "ha"))

    def can_preview(self):
        doc = self.host.doc
        if self.ready():
            return True
        if not doc.get("ha_draft_dirty") or self.host.tool == "pairs":
            return False
        return all(row.get("ha_mode") == "identity" or not 0 < len(row.get("pairs", [])) < 8
                   for row in selected(doc, "ha"))

    def schedule(self, *, register=False, force=None):
        if not self.available():
            return
        key = draft_key(self.host.doc)
        if register:
            if self.job and not self.job.cancelled and key==self.submitted and getattr(self.job,"registration",False):
                self.host.indicator.show()
                self.host.indicator.place()
                return
            self.requested, self.force = True, force
            self.failure = None
        elif not self.requested and (has_current_result(self.host) or key == self.failure
                                      or (self.job and key == self.submitted) or not self.can_preview()):
            return
        self.timer.start(120)

    def open_job(self, doc):
        args = dict(models=self.cache(), force=self.force)
        if not self.service_failed:
            try:
                options=tuple(self.host.preferences.get(k) for k in ("max_workers","performance_mode","gpu_sky","cache_mb"))
                if self.service and self.service_options!=options:
                    self.service.close()
                    self.service=None
                if self.service is None:
                    self.service = PreviewService()
                    self.service_options=options
                return self.service.submit(doc, **args)
            except (OSError, PreviewServiceError):
                self.disable_service()
        return Job("ha_preview", doc, **args)

    def disable_service(self):
        self.service_failed = True
        if self.service is not None:
            self.service.close()
            self.service = None

    def start(self):
        if not self.available():
            return
        if self.job:
            # A registration may finish while controls are being adjusted. Keep
            # its matching models and render the most recent draft next.
            return
        doc = self.host.doc
        if not self.requested and not self.can_preview():
            return
        registration = self.requested or not self.ready()
        self.submitted = draft_key(doc)
        self.requested = False
        try:
            self.job = self.open_job(doc)
        except (OSError, ValueError) as exc:
            self.failure = self.submitted
            self.host.notice(str(exc))
            return
        self.active_force, self.force = self.force, None
        if registration:
            task_center.begin_registration(self.host,self.job)
            self.host._ha_sync()
        else:
            self.host.notice("正在更新 Hα 预览")
        self.host.sync_status()
        self.poll.start()

    def finish(self):
        host = self.host
        job = self.job
        registration=getattr(job,'registration',False)
        error=''
        try:
            finished = job.finish()
            if finished is None:
                if registration and not host.task and not self.retiring and not host.closing:
                    host.indicator.refresh()
                return
        except PreviewServiceError as exc:
            error=str(exc)
            self.disable_service()
            if not job.cancelled and self.available():
                self.requested = True
                self.force = self.active_force
            finished = None
        except (OSError, RuntimeError, ValueError) as exc:
            error=str(exc)
            if not job.cancelled and self.available() and self.submitted==draft_key(host.doc):
                self.failure = self.submitted
                try:
                    partial=json.loads((job.folder/'ha_failures.json').read_bytes())
                except (OSError, ValueError):
                    partial=None
                if partial and partial["draft_key"]==self.submitted:
                    self.data=None
                    remember_partial(host,partial)
                    host.notice("Hα 配准失败 · 请查看照片提示或任务记录")
                else:
                    host.notice(error)
            finished = None
        self.poll.stop()
        self.job = None
        if registration:
            failed=(finished or {}).get('_ha_preview',{}).get('failures',{})
            state='已取消' if job.cancelled else '失败' if error else '部分失败' if failed else '完成'
            detail='Hα 配准已取消' if job.cancelled else error or '\n'.join(failed.values()) or 'Hα 配准完成'
            task_center.record(host,job,state,status=detail)
            if not self.retiring and not host.task and not host.closing:
                host.indicator.hide()
                if self.available() and not finished:host._ha_sync()
        self.completed.append(job.folder)
        if not self.retiring and not host.closing:host.sync_status()
        if not job.cancelled and finished:
            result = finished["_ha_preview"]
            base = finished["base"]["stamp"]
            current_base = (host.doc["base"] or {}).get("stamp")
            if base == current_base:
                self.models = self.cache()
                for entry in result["info"].values():
                    self.models[entry["model_key"]] = {k: v for k, v in entry.items() if k != "signal"}
                if self.available() and result["draft_key"] == draft_key(host.doc):
                    self.data = dict(result, base=base, adoption=(finished["ha"] or {}).get("path"))
                    self.frames = (self.frames + [job.folder])[-2:]
                    if result.get("failures"):
                        remember_partial(host, result)
                        host.notice(f"Hα 配准成功 {len(result['info'])} 张，失败 {len(result['failures'])} 张 · 请核对失败片")
                    else:
                        self.partial = None
                        host.notice("Hα 草稿预览已更新")
                    host._ha_sync()
        self.prune()
        if self.retiring:
            self.deleteLater()
        else:
            self.schedule()

    def prune(self):
        keep = {path.resolve() for path in self.frames}
        root = WORK.resolve()
        remaining = []
        for folder in self.completed:
            if folder.resolve() in keep:
                remaining.append(folder)
                continue
            if (folder.is_symlink() or folder.resolve().parent != root
                    or not re.fullmatch(r"[0-9a-f]{32}", folder.name)):
                continue
            try:
                for path in folder.iterdir():
                    if not path.is_symlink() and path.is_file() and (
                        _PREVIEW_FILES.fullmatch(path.name)
                        or path.name in ("request.json", "status.json", "run.log", "result.json", "cancel", "ha_failures.json", "coarse.png", "coarse-part.png")
                    ):
                        path.unlink()
                if not any(folder.iterdir()):
                    folder.rmdir()
            except OSError:
                # A decoder may still hold the previous image. Retry later.
                remaining.append(folder)
        self.completed = remaining

    def pause(self):
        self.timer.stop()
        self.requested, self.force = False, None
        if self.job:
            if (getattr(self.job,"registration",False) and not self.host.task
                    and getattr(self.host,"_ha_live",None) is self and hasattr(self.host,"indicator")):
                self.host.indicator.hide()
            try:
                self.job.cancel()
            except OSError:
                # The finished result is still screened by its draft and base.
                pass


def _live(host):
    controller = getattr(host, "_ha_live", None)
    if controller is None:
        controller = host._ha_live = _LivePreview(host)
    return controller


def pause(host):
    if controller := getattr(host, "_ha_live", None):
        controller.pause()


def reset(host):
    if controller := getattr(host, "_ha_live", None):
        controller.pause()
        controller.disable_service()
        controller.retiring = True
        controller.frames = []
        controller.data = None
        controller.prune()
        if not controller.job:
            controller.deleteLater()
        host._ha_live = None


def schedule(host):
    if host.doc["base"] and selected(host.doc, "ha"):
        _live(host).schedule()


def remember_partial(host, result):
    live = _live(host)
    live.partial = result
    live.failure = result["draft_key"]
    for value in result["info"].values():
        live.models[value["model_key"]] = {k:v for k,v in value.items() if k != "signal"}
    return f"仅预览成功片 {len(result['info'])} 张，未采用 · " + "\n".join(result["failures"].values())


def failures(host):
    partial = getattr(getattr(host, "_ha_live", None), "partial", None)
    if partial and partial["draft_key"] == draft_key(host.doc):
        return partial["failures"]
    return {}


def register(host):
    if host.task:
        return
    if not host.doc["fusion"]:
        host.notice("请先开启 Hα 星云融合")
        return
    if not host.doc["base"] or not selected(host.doc, "ha"):
        host.notice("请先采用底图并启用 Hα 照片")
        return
    photo = host.current
    if not failures(host) and photo and photo.get("ha_mode") != "identity" and 0 < len(photo.get("pairs", [])) < 8:
        host.notice("至少标记八对分散的同名星")
        return
    if host.view[2] in (0, 4):
        host.mode(3)
    uid = photo["id"] if photo and photo.get("enabled") else None
    _live(host).schedule(register=True, force=list(failures(host)) or uid)


def adopt(host):
    if host.task:
        return
    if not host.doc["fusion"] or not selected(host.doc, "ha"):
        if host.doc["ha"]:
            prompt=tr("恢复原底图将移除已采用的 Hα，并使流星定位、合成及导出检查失效。保留原片和选区，可撤销。继续吗？")
            if QMessageBox.question(host,tr("恢复原底图"),prompt,
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:
                return
            host.checkpoint()
            reset(host)
            changed(host.doc,"ha")
            host.doc["ha_draft_dirty"]=False
        host.go(3)
    elif adopted_current(host.doc) and not preview_data(host) and not failures(host):
        host.go(3)
    elif host.doc["base"]:
        failed = failures(host)
        if failed:
            if all(row["id"] in failed for row in selected(host.doc,"ha")):
                host.notice("没有通过配准的 Hα 照片，请核对失败原因后重试")
                return
            prompt = "\n".join(map(tr, failed.values())) + "\n" + tr("停用以上失败片，仅采用成功片？取消后可重试失败片。")
            if QMessageBox.question(host, tr("Hα 配准"), prompt,
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            from copy import deepcopy
            pending = deepcopy(host.doc)
            for row in selected(pending, "ha"):
                if row["id"] in failed:
                    row["enabled"] = False
            changed(pending, "ha_draft")
            host.submit("ha", models=_live(host).cache(), _document=pending)
            return
        host.submit("ha", models=_live(host).cache())


def preview_data(host):
    controller = getattr(host, "_ha_live", None)
    return controller.result() if controller else None


def has_current_result(host):
    result = preview_data(host)
    if result:
        return result["draft_key"] == draft_key(host.doc)
    return adopted_current(host.doc)


def layer_info(host, photo):
    if not photo or not host.doc["base"]:
        return {}
    if photo["id"] in failures(host):
        return {}
    key = model_key(host.doc, photo)
    pending = preview_data(host)
    if pending and host.doc["fusion"] and pending["draft_key"] == draft_key(host.doc):
        entry = pending["info"].get(photo["id"])
        if entry and entry["model_key"] == key:
            return entry
    controller = getattr(host, "_ha_live", None)
    adopted = adopted_models(host.doc)
    if controller and key in controller.models:
        entry = controller.models[key]
        # A matching model may be reused after tone changes. Signal pixels
        # belong to the specific draft that rendered them.
        if adopted_current(host.doc) and key in adopted:
            return adopted[key]
        return entry
    if adopted_current(host.doc):
        return adopted.get(key) or host.doc["ha"]["info"].get(photo["id"], {})
    return {}


def signal_path(host, index):
    rows = host.rows
    if not 0 <= index < len(rows):
        return None
    photo = rows[index]
    pending = preview_data(host)
    if pending and photo["enabled"]:
        entry = pending["info"].get(photo["id"], {})
        if entry.get("model_key") == model_key(host.doc, photo):
            return entry.get("signal")
    return layer_info(host, photo).get("signal")


def canvas_paths(host, paths):
    mode = host.view[2]
    if mode not in (2, 3):
        return paths
    doc = host.doc
    base = (doc["base"] or {}).get("path")
    show_base = getattr(host, "ha_base_visible", True)
    if not doc["fusion"] or not selected(doc, "ha"):
        return (base if mode == 3 and show_base else None,)
    preview = preview_data(host)
    adopted = doc.get("ha") or {}
    if mode == 3:
        if not show_base:
            return ((preview or adopted).get("emission"),)
        return ((preview or adopted).get("path") or base,)
    node = host.ha_layer
    if node and node.isdecimal():
        return (signal_path(host, int(node)),)
    return ((preview or adopted).get("emission"),)


def mask_path(host):
    doc = host.doc
    row = mask_row(doc)
    if row is None and doc.get("sky"):
        from sky_mask import terrain_row
        row = terrain_row(doc["sky"], required=False)
    return (row or {}).get("path")


def pick_mask(host):
    if host.task or not host.doc["base"]:
        return
    path, _ = QFileDialog.getOpenFileName(host, tr("选择 Hα 灰度遮罩 TIFF"), "", "TIFF (*.tif *.tiff)")
    if path:
        host.submit("ha_mask", path=path)


def set_project_mask(host, enabled):
    if host.task:
        return
    if enabled and host.doc.get("ha_mask"):
        host.checkpoint()
        host.doc["ha_mask"] = None
        host.doc["use_sky"] = True
        changed(host.doc, "ha_draft")
        host.refresh()
    else:
        host.edit(host.doc, "use_sky", enabled, "ha_draft")


def clear_mask(host):
    host.edit(host.doc, "ha_mask", None, "ha_draft")


def identity_size(photo, base):
    size = [photo["width"], photo["height"]]
    return size == [base["width"], base["height"]] or size == (base.get("adopted_pano") or {}).get("native")


def set_identity(host):
    photo, base = host.current, host.doc["base"]
    if host.task or not photo or not base:
        return
    if photo.get("ha_mode") == "identity":
        next_mode = "register"
    elif identity_size(photo, base):
        next_mode = "identity"
    else:
        host.notice("Hα 与底图宽高必须一致，才能标为已配准片")
        return
    host.edit(photo, "ha_mode", next_mode, "ha_draft")

"""Generate and publish the adopted panorama's target matte independently of UI tasks."""
from meteor_align.i18n import tr
import logging
from threading import Event
from time import perf_counter, sleep

from PyQt5 import QtCore, QtWidgets

from .calibration_actions import CalibrationThread
from .ui.task_progress import TaskProgress


def _mask_key(token, base):
    if not base:
        return (token, None)
    from meteor_align.target_sky import cloud_key, mask_identity
    return (token, *mask_identity(base, automatic=True), cloud_key(base))


class SkyMasks(QtCore.QObject):
    def __init__(self, reference):
        super().__init__(reference)
        self.reference = reference
        self.controller = reference.controller
        self.session = reference.session
        self.page = reference.window._meteors
        self.worker = self.failed = self.checked = None
        self.valid = self.upgrade = False
        self.adopted = None
        self.requested = self.paused = None
        self.failed_preview = None
        self.overlay = TaskProgress(reference.window, stop=self.cancel)
        self.page.ensure_composite_mask = self.request_preview
        self.page.composite_mask_ready = self.can_render
        self.error = ""
        self.foreground = Event()
        self.priority = QtCore.QTimer(self)
        self.priority.setInterval(60)
        self.priority.timeout.connect(self.check_priority)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        self.page.sky_retry_button.clicked.connect(self.retry)
        reference.window.settings_project_busy_changed.connect(lambda _: self.update_overlay())
        reference.window.page_requested.connect(lambda _: self.timer.start(0))
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.stop)

    def stop(self):
        self.timer.stop()
        self.priority.stop()
        if self.worker:
            self.worker.cancelled.set()
            self.worker.wait()

    def current_key(self):
        meta = (self.session.project or {}).get("meteorcraft_ui", {})
        base = meta.get("selected_reference") or {}
        return _mask_key(self.session.material_token, base)

    def request_preview(self):
        key = self.current_key()
        if self.worker and self.worker.cancelled.is_set() and self.paused == key:
            return False
        self.requested = key
        if self.paused == key:
            self.paused = None
        if self.failed == key:
            self.failed = None
        self.refresh()
        if self.ready:
            self.requested = None
        return self.ready

    def can_render(self):
        stamp = self.page._project_stamp
        if not self.checked or not stamp or not self.valid:
            return False
        _, base, digest, flags, clouds = stamp
        key, mask = self.checked
        field = mask.get("clouds")
        return (key == _mask_key(self.session.material_token, base)
                and (digest, flags) == (mask.get("digest"), mask.get("uncertain_digest"))
                and clouds == (field.get("digest") if isinstance(field, dict) else None))

    def resume_preview(self, key):
        if (self.requested == key == self.current_key() and self.ready
                and self.reference.window.current_page == "meteors"):
            self.requested = None
            self.page.resume_composite()

    def cancel(self):
        if self.worker:
            self.paused = self.worker.captured
            self.requested = None
            self.worker.cancelled.set()
            self.update_overlay()

    def update_overlay(self):
        worker = self.worker
        window = self.reference.window
        owns_stop = worker and (self.requested == worker.captured or self.paused == worker.captured)
        visible = (worker and window.current_page == "meteors" and worker.captured == self.current_key()
                   and (owns_stop or not (self.controller.busy or window._task_kind)))
        window.priority_progress = self.overlay if visible and owns_stop else None
        if visible:
            stopping = worker.cancelled.is_set()
            self.overlay.stop_button.setEnabled(not stopping)
            self.overlay.show_progress(tr("正在停止…") if stopping else tr("正在生成天空遮罩"),
                                       0, 0, indeterminate=True)
            if owns_stop:
                window.progress_overlay.progress_card.hide()
        elif self.overlay.progress_active:
            self.overlay.finish_progress(False)

    def check_priority(self):
        meteors = getattr(self.controller,"meteors",None)
        details = (getattr(meteors,"detail",None), getattr(meteors,"dialog_detail",None),
                   getattr(getattr(self.controller,"stitching",None),"detail",None))
        if self.controller.busy or self.page._editing_stitch or any(getattr(detail,"worker",None) for detail in details):
            self.foreground.set()
        else:
            self.foreground.clear()

    def retry(self):
        key = self.current_key()
        if self.failed != key or self.worker or self.controller.busy:
            return
        self.failed = None
        if self.failed_preview == key or self.page.view == "composite":
            self.requested = key
        self.failed_preview = None
        self.refresh()

    def status(self, message, *, failed=False):
        self.page.sky_status.setText(message)
        self.page.sky_status.setVisible(bool(message))
        self.page.sky_retry_button.setVisible(failed)
        self.page.sky_actions.setVisible(failed)

    def refresh(self):
        project = self.session.project or {}
        meta = project.get("meteorcraft_ui", {})
        base = meta.get("selected_reference") or {}
        key = _mask_key(self.session.material_token, base)
        self.ready = False
        if self.requested != key or self.reference.window.current_page != "meteors":
            self.requested = None
        if self.worker and self.worker.captured != key:
            self.worker.cancelled.set()
        self.update_overlay()
        from meteor_align.project import spherical_reference
        if (not spherical_reference(project)
                or base.get("flavor") == "desktop_stitch" and not base.get("stitch_geometry")):
            if self.worker:
                self.worker.cancelled.set()
            self.status("")
            return
        from meteor_align import target_sky
        mask = meta.get("target_sky_mask")
        if target_sky.matches(project):
            changed = self.checked != (key, mask)
            if changed:
                self.checked = (key,mask)
                self.upgrade = False
                try:
                    target_sky.load_mask(project)
                    self.valid = target_sky.clouds_ready(base, mask)
                    self.upgrade = not self.valid
                except (ValueError, TypeError, KeyError, OSError):
                    self.valid = False
            if self.valid:
                self.ready = True
                self.failed_preview = None
                if self.worker:
                    self.worker.cancelled.set()
                if self.requested == key:
                    QtCore.QTimer.singleShot(0, lambda: self.resume_preview(key))
                elif changed and self.page.view == "composite" and self.paused != key:
                    self.page._schedule_preview()
                self.status("")
                return
        else:
            self.checked = None
            self.upgrade = self.valid = False
        upgrade = mask if self.upgrade else None
        if self.paused == key:
            self.status(tr("正在停止…") if self.worker else tr("天空遮罩已停止。点击查看整组合成预览可重试。"))
            return
        if self.failed == key:
            self.status(tr("自动天空遮罩未完成：") + self.error, failed=True)
            if self.requested == key:
                self.failed_preview = key
                self.requested = None
            return
        if self.worker:
            self.status(tr("正在后台生成天空遮罩…"))
            return
        self.status(tr("等待为当前底图生成天空遮罩…"))
        page = self.reference.window.current_page
        if page != "meteors" and key != self.adopted and not (page == "export" and upgrade is not None):
            return
        if self.controller.busy:
            self.timer.start(500)
            return
        self.status(tr("正在后台生成天空遮罩…"))
        def generate(cancelled):
            from meteor_align.auto_target_sky import meteor_mask
            def yield_to_view():
                while self.foreground.is_set() and not cancelled():
                    sleep(.04)
                return cancelled()
            return meteor_mask(base, yield_to_view, upgrade)
        self.started = perf_counter()
        self.previous = mask
        self.worker = CalibrationThread(generate, None, key, tr("自动天空遮罩"), self)
        self.worker.finished.connect(self.finished)
        self.check_priority()
        self.priority.start()
        self.worker.start(QtCore.QThread.LowPriority)
        self.update_overlay()

    def finished(self):
        worker = self.worker
        if worker is None or self.sender() is not worker:
            return
        self.priority.stop()
        logging.getLogger(__name__).info(tr("自动天空遮罩后台耗时 %.3f 秒"), perf_counter()-self.started)
        self.finish_when_idle()

    def finish_when_idle(self):
        worker = self.worker
        if worker is None:
            return
        self.check_priority()
        if self.foreground.is_set() and not worker.cancelled.is_set():
            QtCore.QTimer.singleShot(100, self.finish_when_idle)
            return
        self.worker = None
        self.update_overlay()
        worker.deleteLater()
        with self.session._mutex:
            active = self.session._active
            if active:
                meta = active.loaded.get("meteorcraft_ui", {})
                base = meta.get("selected_reference") or {}
                current = _mask_key(active.material_token, base)
                if (current == worker.captured and not worker.cancelled.is_set()
                        and meta.get("target_sky_mask") == self.previous):
                    if worker.error:
                        self.failed, self.error = current, worker.error
                    else:
                        self.publish(active, worker.result)
        if self.session.path:
            self.controller._refresh()

    @staticmethod
    def publish(active, mask):
        for document in (active.original, active.loaded):
            document["meteorcraft_ui"]["target_sky_mask"] = mask
        active.meteor_token, active.export_token = object(), object()
        active.export_inspection = active.export_delivery = None
        active.changed()

"""GUI-owned task lifecycle; checkpoint inspection stays off the UI thread."""
from meteor_align.i18n import tr
from datetime import datetime
import json
import time

from PyQt5 import QtCore, QtGui, QtWidgets

from .application.processing_tasks import ProcessingThread
from .application.tasks import TaskStore
from .backend.tasks import RECOVERY_KINDS, inspect_recovery


NAMES = {
    "stitch_export": tr("独立全景导出"), "stitch_preview": tr("全景底图预览"), "import": tr("导入素材"), "classify": tr("自动分类"), "settings": tr("读取定位参数"),
    "solve": tr("自动定位"), "meteor_detect": tr("流星检测"), "meteor_preview": tr("候选检查"),
    "meteor_adopt": tr("采用流星"), "export_inspect": tr("输出检查"),
    "export_preview": tr("输出预览"), "export_run": tr("正式输出"),
}
STATES = {"running": tr("处理中"), "stopping": tr("正在停止"), "completed": tr("完成"),
          "cancelled": tr("已停止"), "failed": "失败", "blocked": "需处理",
          "stale": tr("需重新计算"), "unconfirmed": tr("上次运行未确认")}


class TaskController(QtCore.QObject):
    def __init__(self, controller):
        super().__init__(controller)
        self.controller = controller
        self.session, self.window = controller.session, controller.window
        self.store = None
        self.token = None
        self.current = None
        self.worker = None
        self.rows = []
        self._generation = 0
        self._last_write = 0.
        self._started = 0.
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._render)
        self.window.tasks_requested.connect(self.inspect)
        self.window.task_resume_requested.connect(self.resume)
        self.window.task_directory_requested.connect(self.open_directory)
        self.window.task_reason_requested.connect(self.show_reason)

    @property
    def running(self):
        return self.worker is not None

    def bind(self):
        token = (self.session.path, self.session.material_token)
        if self.token == token:
            return
        self._generation += 1
        self.token = token
        try:
            self.store = TaskStore(self.session.files_dir, self.session.mark_files_changed) if self.session.path else None
        except Exception as error:
            self.store = None
            self.window.show_error(tr("无法读取工程任务记录：{error}", error=error))
        self.current = None
        self.rows = self._rows()
        self._render()

    def _rows(self):
        try:
            return [self._row(item) for item in self.store.records()] if self.store else []
        except Exception as error:
            self.window.show_error(tr("无法读取任务历史：{error}", error=error))
            return []

    def _row(self, item):
        row = dict(item)
        state = row.get("state", "unconfirmed")
        stamp = row.get("started_at", "")
        try:
            when = datetime.fromtimestamp(stamp) if isinstance(stamp, (int, float)) else datetime.fromisoformat(stamp)
            stamp = when.strftime("%H:%M" if when.date() == datetime.now().date() else "%m-%d")
        except (ValueError, TypeError, OSError):
            stamp = "—"
        row.update(name=NAMES.get(row.get("kind"), "任务"), status=STATES.get(state, "需检查"),
                   time=stamp, phase=row.get("phase", "") or "—", can_resume=False)
        return row

    def begin(self, kind, resumed_from=None):
        self.bind()
        if self.store is None or self.current is not None:
            raise ValueError(tr("当前工程无法建立任务记录。"))
        task_id = self.store.begin(kind, resumed_from=resumed_from)
        self.current = self._row(self.store.get(task_id))
        self._generation += 1
        self._started = time.monotonic()
        self._last_write = 0.
        self.rows = self._rows()
        self._timer.start()
        self._render()

    def launched(self, launch):
        if self.current:
            self.store.launched(self.current["id"], launch)

    def progress(self, done, total, message, stopping=False):
        if self.current is None:
            return
        if stopping:
            done, total = self.current.get("done", 0), self.current.get("total", 0)
        self.current.update(done=done, total=total, message=message,
                            phase=self.current.get("phase", "") if stopping else message,
                            state="stopping" if stopping else "running",
                            status=tr("正在停止") if stopping else tr("处理中"), stopping=stopping)
        now = time.monotonic()
        if now - self._last_write >= 1 or stopping:
            try:
                self.store.progress(self.current["id"], done, total, message, stopping=stopping)
            except Exception as error:
                self.window.show_error(tr("任务记录写入失败：{error}", error=error))
            self._last_write = now
        self._render()

    def finish(self, result):
        if self.current and result.get("state") == "failed":
            from . import diagnostics

            diagnostics.record(self.current["name"] + "失败", result.get("message") or tr("任务未完成。"))
        if self.current:
            try:
                self.store.finish(self.current["id"], result)
            except Exception as error:
                self.window.show_error(tr("任务已结束，但记录未保存：{error}", error=error))
        self.current = None
        self._timer.stop()
        self.rows = self._rows()
        self._render()
        if self.window.tasks_visible:
            QtCore.QTimer.singleShot(0, self.inspect)

    def _render(self):
        current = dict(self.current) if self.current else None
        if current:
            elapsed = int(time.monotonic() - self._started)
            current["time"] = f"{elapsed // 60:02d}:{elapsed % 60:02d}"
        rows = [r for r in self.rows if not current or r["id"] != current["id"]]
        self.window.set_tasks(current, rows, busy=self.controller.busy or self.running)

    def inspect(self):
        self.bind()
        if self.running or self.controller.busy or not self.store:
            self._render()
            return
        rows = self._rows()
        requests, reasons = {}, {}
        candidates = {row["kind"] for row in rows if row["state"] in ("cancelled", "failed", "unconfirmed")}
        for kind in candidates & RECOVERY_KINDS:
            try:
                requests[kind] = self.session.create_processing_request(kind)
            except Exception as error:
                reasons[kind] = str(error)
        generation = self._generation = self._generation + 1
        backend = self.session._backend
        bindings = {kind: json.dumps(request, sort_keys=True, default=str) for kind, request in requests.items()}

        def check(progress, cancelled):
            inspected = {}
            export_inputs = export_error = None
            resumed = {row.get("resumed_from") for row in rows if row["state"] == "completed"}
            deliveries = {row.get("output") for row in rows
                          if row["kind"] == "export_run" and row["state"] == "completed" and row.get("output")}
            for row in rows:
                if cancelled():
                    break
                if row["state"] not in ("cancelled", "failed", "unconfirmed"):
                    continue
                if row["id"] in resumed or (row["kind"] == "export_run" and row.get("output") in deliveries):
                    row.update(status=tr("已恢复"), can_resume=False,
                               recovery_reason=tr("此任务已由后续尝试完成。"), can_show_reason=True)
                    continue
                kind = row["kind"]
                if kind in requests:
                    key = (kind, row.get("output", ""))
                    export = backend.export if kind == "export_run" else None
                    if export is not None and export_inputs is None and export_error is None:
                        try:
                            export_inputs = export.recovery_inputs(requests[kind], cancelled)
                        except (ValueError, OSError, TypeError, KeyError, IndexError) as error:
                            export_error = str(error)
                    if export is not None and export_error is not None:
                        validity = {"can_resume": False, "message": export_error}
                    else:
                        if key not in inspected:
                            inspected[key] = inspect_recovery(backend.panorama, requests[kind], row, export=export,
                                                              export_inputs=export_inputs, cancelled=cancelled)
                        validity = inspected[key]
                else:
                    validity = {"can_resume": False, "message": reasons.get(kind, "此任务没有恢复记录。")}
                row.update(can_resume=bool(validity.get("can_resume")), restart=bool(validity.get("restart")),
                           recovery_reason=validity.get("message", ""), can_show_reason=True)
                if row["can_resume"]:
                    action = tr("可重启") if row["restart"] else tr("可恢复")
                    row["status"] = STATES.get(row["state"], "需检查") + "·" + action
                elif row["state"] == "cancelled":
                    row["status"] = tr("需重新计算")
            return rows

        worker = ProcessingThread(check, self)
        self.worker = worker

        def finished():
            worker.wait()
            self.worker = None
            if generation == self._generation:
                if worker.error:
                    self.window.show_error(tr("检查恢复资料失败：{v0}", v0=worker.error))
                else:
                    self.rows = worker.result
                    changed = set()
                    for kind, binding in bindings.items():
                        try:
                            current_request = self.session.create_processing_request(kind)
                            current_binding = json.dumps(current_request, sort_keys=True, default=str)
                        except Exception:
                            current_binding = None
                        if binding != current_binding:
                            changed.add(kind)
                    for row in self.rows:
                        if row.get("can_resume") and row["kind"] in changed:
                            row.update(can_resume=False, status=tr("需重新计算"),
                                       recovery_reason=tr("检查期间工程输入发生变化，请重新检查任务。"))
            worker.deleteLater()
            self._render()

        worker.finished.connect(finished)
        worker.start()
        self._render()

    def resume(self, task_id):
        if self.controller.busy or self.running or self.window._meteors.block_manual_draft():
            return
        row = next((r for r in self.rows if r["id"] == task_id), None)
        if not row or not row.get("can_resume"):
            self.window.show_error(tr("此任务尚未通过恢复检查，请重新检查任务列表。"))
            return
        try:
            record = self.store.get(task_id)
            self.controller.processing.start(record["kind"], resume_record=record)
        except Exception as error:
            self.window.show_error(tr("无法恢复任务：{error}", error=error))

    def open_directory(self, task_id):
        try:
            record = self.store.get(task_id) if self.store else None
            output = record.get("output") if record else None
            if not output or not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(output))):
                raise ValueError(tr("任务目录不存在或无法打开。"))
        except Exception as error:
            self.window.show_error(str(error))

    def show_reason(self, task_id):
        row = next((r for r in self.rows if r["id"] == task_id), None)
        if row:
            QtWidgets.QMessageBox.information(self.window, tr("任务详情"), "\n\n".join(
                str(row[k]) for k in ("message", "recovery_reason") if row.get(k)))

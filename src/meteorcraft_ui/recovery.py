"""Schedule verified recovery IO away from the Qt event loop."""

from meteor_align.i18n import tr
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from .application.processing_tasks import ProcessingThread
from .application.project_package import package_path
from .ui.recovery import RecoveryDialog


def _available_recovery_path(source: Path) -> Path:
    candidate = source.with_name(f"{source.stem}-恢复.mcproj")
    number = 2
    while candidate.exists():
        candidate = source.with_name(f"{source.stem}-恢复{number}.mcproj")
        number += 1
    return candidate


class RecoveryController(QtCore.QObject):
    finished = QtCore.pyqtSignal()

    def __init__(self, controller, store=None):
        super().__init__(controller)
        self.controller = controller
        self.session = controller.session
        self.window = controller.window
        self._store = store
        self._worker = None
        self._callback = None
        self.capturing = False
        self._recorded_revision = None
        self._failed_revision = None
        self._retirements = []
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(2500)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._availability_timer = QtCore.QTimer(self)
        self._availability_timer.setInterval(300)
        self._availability_timer.setSingleShot(True)
        self._availability_timer.timeout.connect(self._refresh_tasks_page)
        self.window.recover_project_requested.connect(self.choose_snapshot)
        self.window.tasks_requested.connect(self.refresh_availability)

    def _service(self):
        if self._store is None:
            from .application.recovery import RecoveryStore

            self._store = RecoveryStore(self.session._backend._root)
        return self._store

    @property
    def running(self):
        return self._worker is not None

    def _tick(self):
        if self.controller.busy or self.controller.tasks.running or QtWidgets.QApplication.activeModalWidget():
            return
        if self._retirements:
            token = self._retirements.pop(0)
            self._start(lambda: self._service().retire(token), self._quiet)
            return
        revision = self.session.recovery_revision
        if revision is not None and revision not in (self._recorded_revision, self._failed_revision):
            self._start(self._capture, lambda value, error: self._captured(revision, value, error),
                        capturing=True)

    def _capture(self):
        snapshot = self.session.capture_recovery_snapshot()
        return self._service().write(snapshot) if snapshot is not None else None

    def _captured(self, revision, value, error):
        if error:
            self._failed_revision = revision
            self.window.show_error(tr("自动快照未保存：{error}", error=error))
        elif value is not None:
            self._recorded_revision = revision
            self._failed_revision = None

    def _start(self, action, callback, *, loading=False, capturing=False):
        if self.controller.busy:
            return False
        self.controller.busy = True
        self.capturing = capturing
        self._callback = callback
        self._worker = ProcessingThread(lambda report, cancelled: action(), self)
        self._worker.setProperty("loading", loading)
        if loading:
            self.window.set_loading(True)
        self.window.set_recovery_busy(True)
        self._worker.finished.connect(self._finished)
        self._worker.start()
        return True

    @QtCore.pyqtSlot()
    def _finished(self):
        worker = self._worker
        if worker is None or worker is not self.sender():
            return
        worker.wait()
        self._worker = None
        was_capturing, self.capturing = self.capturing, False
        callback, self._callback = self._callback, None
        self.controller.busy = False
        self.window.set_recovery_busy(False)
        if worker.property("loading"):
            self.window.set_loading(False)
        try:
            callback(worker.result, worker.error)
        finally:
            worker.deleteLater()
            if was_capturing:
                self.controller.stitching.flush_mode()
            QtCore.QTimer.singleShot(0, self.controller.meteors.flush)
            QtCore.QTimer.singleShot(0, self.controller.exports.flush)
            self.finished.emit()

    def retire(self, token, callback=None):
        if not token:
            if callback:
                callback()
            return

        def finished(value, error):
            if error:
                self.window.show_error(tr("无法标记已放弃的快照：{error}", error=error))
            elif callback:
                callback()

        if not self._start(lambda: self._service().retire(token), finished):
            if callback:
                self.window.show_error(tr("当前有任务运行，请等待结束后重试。"))
            else:
                self._retirements.append(token)

    def _quiet(self, value, error):
        if error:
            self.window.show_error(tr("无法标记已放弃的快照：{error}", error=error))

    def refresh_availability(self):
        if self.controller.tasks.running or self.controller.busy:
            self._availability_timer.start()
        else:
            self._list("availability")

    def _refresh_tasks_page(self):
        if self.window.tasks_visible:
            self.refresh_availability()

    def choose_snapshot(self):
        self._list("choose")

    def choose_open(self):
        self._list("open")

    def _list(self, purpose):
        def listed(rows, error):
            if error:
                self.window.show_error(tr("无法读取恢复快照：{error}", error=error))
                if purpose == "open":
                    self.controller.choose_project_file()
                return
            available = bool(rows)
            self.window.set_recovery_available(available)
            if purpose == "availability":
                return
            if purpose == "open" and not available:
                self.controller.choose_project_file()
                return
            if purpose == "choose" and not self.window.tasks_visible:
                return
            dialog = RecoveryDialog(rows, self.window, offer_open_file=purpose == "open")
            choice = dialog.exec_()
            if choice == RecoveryDialog.OPEN_FILE:
                self.controller.choose_project_file()
            elif choice == QtWidgets.QDialog.Accepted and dialog.selection.get("can_restore"):
                self._choose_destination(dialog.selection)

        self._start(lambda: self._service().list_snapshots(), listed, loading=purpose == "open")

    def _choose_destination(self, record):
        source = Path(record["source_path"])
        folder = source.parent
        while True:
            suggested = _available_recovery_path(folder / source.name)
            destination, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.window, tr("选择新工程保存位置"), str(suggested), tr("MeteorCraft 工程 (*.mcproj)"),
                options=QtWidgets.QFileDialog.DontConfirmOverwrite,
            )
            if not destination:
                return
            destination = package_path(destination)
            if not destination.exists():
                self.restore(record["id"], destination)
                return
            QtWidgets.QMessageBox.warning(
                self.window, tr("恢复项目"), tr("已有同名工程文件。恢复不会覆盖已有内容，请选择其他名称或位置。"),
            )
            folder = destination.parent

    def restore(self, snapshot_id, destination):
        if not self.controller._may_leave():
            return
        token = self.controller._take_recovery_retirement()

        def publish():
            snapshot = self._service().get(snapshot_id)
            self.session.restore_recovery_snapshot(snapshot, destination)

        def restored(value, error):
            if error:
                self.window.show_error(tr("无法恢复项目：{error}", error=error))
                return
            self.controller._refresh()
            self.retire(token)
            self.window.show_error("")

        self._start(publish, restored, loading=True)

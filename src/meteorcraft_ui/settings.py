"""Serialize storage settings IO with project tasks."""

from datetime import datetime
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from meteor_align.i18n import language, save_language, tr
from meteor_align.storage import settings_home
from .application.processing_tasks import ProcessingThread
from .ui.settings import CleanupDialog
from .ui.appearance import change_theme
from .ui.theme import TOKENS
from .ui.widgets import frame, label


def _notices_browser(text):
    browser = QtWidgets.QTextBrowser()
    browser.setAccessibleName(tr("第三方声明"))
    browser.setReadOnly(True)
    browser.setFrameShape(QtWidgets.QFrame.NoFrame)
    browser.setStyleSheet("QTextBrowser { border: none; background: transparent; color: %s; }"
                          % TOKENS["text_primary"])
    # The Markdown divider becomes whitespace between the table and acknowledgements.
    browser.setMarkdown(text.replace("\n---\n", "\n"))
    doc = browser.document()
    doc.setDocumentMargin(0)
    secondary = QtGui.QTextCharFormat()
    secondary.setForeground(QtGui.QColor(TOKENS["text_secondary"]))
    for table in doc.rootFrame().childFrames():
        if not isinstance(table, QtGui.QTextTable):
            continue
        fmt = table.format()
        fmt.setWidth(QtGui.QTextLength(QtGui.QTextLength.PercentageLength, 100))
        fmt.setBorder(0)
        fmt.setCellSpacing(0)
        fmt.setCellPadding(8)
        table.setFormat(fmt)
        for row in range(table.rows()):
            for column in range(table.columns()):
                cell = table.cellAt(row, column)
                style = cell.format().toTableCellFormat()
                style.setLeftPadding(12)
                style.setRightPadding(12)
                if row % 2 == 0:
                    style.setBackground(QtGui.QColor(TOKENS["surface_2"] if row == 0 else TOKENS["surface_card"]))
                cell.setFormat(style)
                if row == 0:
                    cursor = cell.firstCursorPosition()
                    cursor.setPosition(cell.lastCursorPosition().position(), QtGui.QTextCursor.KeepAnchor)
                    cursor.mergeCharFormat(secondary)
    cursor = QtGui.QTextCursor(doc.lastBlock())
    if cursor.block().text() and cursor.currentTable() is None:
        paragraph = cursor.blockFormat()
        paragraph.setTopMargin(16)
        paragraph.setLineHeight(135, QtGui.QTextBlockFormat.ProportionalHeight)
        cursor.setBlockFormat(paragraph)
        cursor.select(QtGui.QTextCursor.BlockUnderCursor)
        cursor.mergeCharFormat(secondary)
    return browser


class SettingsController(QtCore.QObject):
    def __init__(self, controller, backend=None):
        super().__init__(controller)
        self.controller = controller
        self.window = controller.window
        self.page = self.window._settings
        self.backend = backend
        self._worker = None
        self._owns_busy = False
        self._read_after_busy = False
        self._confirmation_open = False
        self._record = {}
        self.window.settings_requested.connect(self.refresh)
        self.window.settings_project_busy_changed.connect(self._project_busy_changed)
        self.page.save_requested.connect(self.save)
        self.page.theme_requested.connect(self._change_theme)
        self.page.language_requested.connect(self._change_language)
        self.page.usage_requested.connect(self.usage)
        self.page.cleanup_requested.connect(self.cleanup)
        self.page.directory_requested.connect(self.open_directory)
        self.page.notices_requested.connect(self.show_notices)
        self.page.export_logs_requested.connect(self.export_logs)

    @property
    def running(self):
        return self._worker is not None or self._confirmation_open

    def _change_theme(self, mode):
        try:
            change_theme(self.window, mode)
        except (OSError, ValueError) as error:
            current = QtWidgets.QApplication.instance().property("meteorcraftTheme")
            self.page.theme_choices[current].setChecked(True)
            self.page.set_message(str(error))

    def _change_language(self, code):
        try:
            save_language(settings_home(), code)
        except (OSError, ValueError):
            self.page.language_choices[language()].setChecked(True)
            self.page.set_message(tr("无法保存语言设置。"))
            return
        self.page.set_message(tr("重启 MeteorCraft 后生效。"))

    def _service(self):
        if self.backend is None:
            from .backend.settings import SettingsBackend

            self.backend = SettingsBackend(self.controller.session._backend._root)
        return self.backend

    def refresh(self):
        if self.running:
            return
        if self.controller.busy:
            self._read_after_busy = True
            self.page.set_message(tr("当前有任务运行。任务结束后读取设置。"))
            return
        self._read_after_busy = False
        self._start("load", message=tr("正在读取设置…"))

    def _project_busy_changed(self, busy):
        if not busy and self._read_after_busy:
            QtCore.QTimer.singleShot(0, self._refresh_if_visible)

    def _refresh_if_visible(self):
        if self.window.settings_visible:
            self.refresh()
        else:
            self._read_after_busy = False

    def _start(self, method, *args, message="", action=None):
        if self._worker is not None or self._confirmation_open or self.controller.busy and not self._owns_busy:
            return False
        if not self._owns_busy:
            self.controller.busy = True
            self._owns_busy = True
            self.window.set_settings_busy(True)
        self.page.set_worker_busy(True)
        self.page.set_message(message)
        if action is None:
            action = lambda: getattr(self._service(), method)(*args)
        worker = ProcessingThread(lambda report, cancelled: action(), self)
        self._worker = worker
        worker.finished.connect(self._finished)
        worker.setProperty("method", method)
        worker.setProperty("kind", args[0] if args and isinstance(args[0], str) else "")
        worker.start()
        return True

    @QtCore.pyqtSlot()
    def _finished(self):
        worker = self._worker
        if worker is None or self.sender() is not worker:
            return
        worker.wait()
        self._worker = None
        method = worker.property("method")
        kind = worker.property("kind")
        try:
            if worker.error:
                self.page.set_message(worker.error)
                self.window.show_error(worker.error)
            elif method in ("load", "save"):
                self._record = worker.result
                self.page.set_settings(self._record, preserve_draft=method == "load")
                message = tr("有其他处理任务运行，暂不能更改设置。") if self._record.get("busy") else ""
                self.page.set_message(message or (tr("设置已保存。") if method == "save" else ""))
            elif method == "usage":
                self.page.set_usage(kind, worker.result)
                self.page.set_backend_busy(worker.result.get("busy"))
                self.page.set_message(tr("占用统计已更新。"))
            elif method == "plan_cleanup":
                if self._confirm_cleanup(worker.result):
                    return
            elif method == "apply_cleanup":
                result = worker.result
                usage = result.get("usage")
                if usage:
                    self.page.set_usage(result["kind"], usage)
                self.page.set_message(tr("已清理 {v0:,} 个文件 · {v1:,} 字节。", v0=result['removed_count'], v1=result['removed_bytes']))
            elif method == "read_notices":
                self._display_notices(worker.result)
                self.page.set_message("")
        finally:
            worker.deleteLater()
            if self._worker is None:
                self._release()

    def save(self, patch):
        if patch:
            self._start("save", patch, message=tr("正在保存设置…"))

    def usage(self, kind):
        if kind in ("cache", "logs"):
            self._start("usage", kind, message=tr("正在计算占用…"))

    def cleanup(self, kind):
        if kind in ("cache", "logs"):
            self._start("plan_cleanup", kind, message=tr("正在检查可清理文件…"))

    def _confirm_cleanup(self, plan):
        if plan.get("busy"):
            self.page.set_backend_busy(True)
            self.page.set_message(tr("有处理任务运行，当前无法清理。"))
        elif not plan.get("items"):
            self.page.set_message(tr("当前没有符合条件的清理文件。"))
        else:
            self._confirmation_open = True
            try:
                approved = CleanupDialog(plan, self.window).exec_() == QtWidgets.QDialog.Accepted
            finally:
                self._confirmation_open = False
            if approved:
                return self._start("apply_cleanup", plan, message=tr("正在清理已确认的文件…"))
            self.page.set_message(tr("已取消清理。"))
        return False

    def _release(self):
        self.page.set_worker_busy(False)
        if self._owns_busy:
            self._owns_busy = False
            self.controller.busy = False
            self.window.set_settings_busy(False)
            QtCore.QTimer.singleShot(0, self.controller.meteors.flush)
            QtCore.QTimer.singleShot(0, self.controller.exports.flush)

    def open_directory(self, kind):
        if kind in ("cache", "logs"):
            directory = self._record.get(f"{kind}_dir")
            if directory and not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(directory)):
                self.window.show_error(tr("无法打开当前存储目录。"))

    def export_logs(self):
        name = tr("MeteorCraft-日志-{v0:%Y%m%d-%H%M%S}.log", v0=datetime.now())
        documents = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.window, tr("导出日志"), str(Path(documents) / name), tr("日志文件 (*.log)"),
        )
        if not path:
            return
        try:
            destination = Path(path)
            if not destination.suffix:
                destination = destination.with_suffix(".log")
            payload = self._service().diagnostic_log(destination).encode("utf-8")
            output = QtCore.QSaveFile(str(destination))
            if not output.open(QtCore.QIODevice.WriteOnly):
                raise OSError(output.errorString())
            if output.write(payload) != len(payload):
                message = output.errorString()
                output.cancelWriting()
                raise OSError(message)
            if not output.commit():
                raise OSError(output.errorString())
        except (OSError, RuntimeError, ValueError) as error:
            self.window.show_error(tr("无法导出日志：{error}", error=error))
        else:
            self.page.set_message(tr("日志已导出：{v0}", v0=destination.name))

    def show_notices(self):
        path = self.controller.session._backend._root / "THIRD_PARTY_NOTICES.md"
        self._start("read_notices", message=tr("正在读取第三方声明…"),
                    action=lambda: path.read_text(encoding="utf-8"))

    def _display_notices(self, text):
        self._confirmation_open = True
        try:
            dialog = QtWidgets.QDialog(self.window, QtCore.Qt.Dialog | QtCore.Qt.FramelessWindowHint)
            dialog.setWindowTitle(tr("第三方声明"))
            dialog.setAttribute(QtCore.Qt.WA_TranslucentBackground)
            dialog.setWindowModality(QtCore.Qt.WindowModal)
            layout = QtWidgets.QVBoxLayout(dialog)
            layout.setContentsMargins(20, 20, 20, 20)
            panel = frame("noticesPanel")
            panel.setStyleSheet(
                "QFrame#noticesPanel {{ background: {surface_1}; border: 0; "
                "border-top: 1px solid {highlight_top}; border-radius: {radius_panel}px; }}".format(**TOKENS)
            )
            shadow = QtWidgets.QGraphicsDropShadowEffect(panel)
            shadow.setColor(QtGui.QColor(TOKENS["float_shadow"]))
            shadow.setBlurRadius(22)
            shadow.setOffset(0, 6)
            panel.setGraphicsEffect(shadow)
            layout.addWidget(panel)
            body = QtWidgets.QVBoxLayout(panel)
            body.setContentsMargins(24, 18, 24, 18)
            body.setSpacing(12)
            heading = QtWidgets.QHBoxLayout()
            title = label(tr("第三方声明"), "tileTitle")
            title.setStyleSheet("font-size: 15px; font-weight: 600;")
            heading.addWidget(title, 1)
            dismiss = QtWidgets.QPushButton("×")
            dismiss.setObjectName("importClose")
            dismiss.setAccessibleName(tr("关闭第三方声明"))
            dismiss.setFixedSize(28, 28)
            dismiss.setAutoDefault(False)
            dismiss.clicked.connect(dialog.reject)
            heading.addWidget(dismiss)
            body.addLayout(heading)
            body.addWidget(_notices_browser(text), 1)
            close = QtWidgets.QPushButton(tr("关闭"))
            close.setFixedHeight(32)
            close.clicked.connect(dialog.accept)
            body.addWidget(close, 0, QtCore.Qt.AlignRight)
            dialog.resize(720, 480)
            dialog.move(self.window.frameGeometry().center() - dialog.rect().center())
            dialog.exec_()
        finally:
            self._confirmation_open = False

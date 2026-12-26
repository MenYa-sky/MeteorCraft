"""Explicit color working copies; source records and source files stay intact."""
from meteor_align.i18n import tr
from pathlib import Path

from PyQt5 import QtCore, QtWidgets


class ColorCopyThread(QtCore.QThread):
    def __init__(self, backend, source, destination, parent=None):
        super().__init__(parent)
        self.backend, self.source, self.destination = backend, source, destination
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = self.backend.create_srgb_working_copy(self.source, self.destination)
        except Exception as error:
            self.error = str(error)


class ColorCopies(QtCore.QObject):
    def __init__(self, controller):
        super().__init__(controller)
        self.controller = controller

    def create(self, source):
        controller = self.controller
        if controller.busy or controller.session.path is None:
            return
        window = controller.window
        choice = QtWidgets.QMessageBox.question(
            window, tr("创建 sRGB 工作副本"),
            tr("支持带 Adobe RGB (1998) 配置的 8／16 位 RGB TIFF。\n"
            "转为 sRGB 时，超出目标色域的颜色会被裁切；完成后显示统计。\n"
            "原片和当前工程素材保持不变，副本可通过“导入照片”加入工程。"),
            QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if choice != QtWidgets.QMessageBox.Ok:
            return
        suggested = controller.session.path.parent / (Path(source).stem + "_sRGB.tif")
        target, _ = QtWidgets.QFileDialog.getSaveFileName(
            window, tr("另存 sRGB 工作副本"), str(suggested), tr("TIFF 照片 (*.tif)"),
        )
        if not target:
            return
        loop = QtCore.QEventLoop(self)
        worker = ColorCopyThread(controller.session._backend, source, target, self)
        worker.finished.connect(loop.quit)
        controller.busy = True
        try:
            window.set_processing_state(True, message=tr("正在转换颜色并核对工作副本…"))
            window.progress_overlay.stop_button.setEnabled(False)
            worker.start()
            loop.exec_()
            worker.wait()
        finally:
            controller.busy = False
            window.set_processing_state(False)
            worker.deleteLater()
            loop.deleteLater()
        if worker.result is None:
            window.show_error(tr("未能创建工作副本：{v0}", v0=worker.error or tr('转换未完成，未获得有效结果。')))
            return
        result = worker.result
        width, height = result.get("size", (0, 0))
        count = result.get("clipped_pixels", 0)
        fraction = count / max(1, width * height)
        QtWidgets.QMessageBox.information(
            window, tr("工作副本已保存"),
            tr("{target}\n\n超出 sRGB 色域并发生裁切：{count:,} 像素（{fraction:.2%}）。\n原片未变；如需处理此副本，请导入并确认原片与副本的参与状态，避免重复参与。", target=target, count=count, fraction=fraction),
        )

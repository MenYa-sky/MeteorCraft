"""Read-only material jobs. Session changes always happen on the GUI thread."""

from meteor_align.i18n import tr
from threading import Event

from PyQt5 import QtCore, QtGui


class MaterialScanThread(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int, str)

    def __init__(self, session, paths, purpose, token, parent=None):
        super().__init__(parent)
        self.session = session
        self.paths = tuple(paths)
        self.purpose = purpose
        self.token = token
        self.cancelled = Event()
        self.result = None
        self.error = ""

    def run(self):
        try:
            options = {"allow_ha": True} if self.purpose == "ha" else {}
            self.result = self.session.scan_materials(
                self.paths, progress=self.progress.emit,
                cancelled=self.cancelled.is_set, **options,
            )
        except Exception as error:
            self.error = str(error)


class MaterialPreviewThread(QtCore.QThread):
    def __init__(self, session, request, parent=None):
        super().__init__(parent)
        self.session = session
        self.request = request
        self.image = None
        self.error = ""

    def run(self):
        try:
            pixels = self.session.read_material_preview(self.request[2])
            height, width, channels = pixels.shape
            if channels != 3 or str(pixels.dtype) != "uint8":
                raise ValueError(tr("预览必须为 8 位 RGB 图像。"))
            # Own the pixels after the numpy array leaves the worker's scope.
            self.image = QtGui.QImage(
                pixels.data, width, height, pixels.strides[0], QtGui.QImage.Format_RGB888,
            ).copy()
        except Exception as error:
            self.error = tr("无法读取预览：{error}", error=error)

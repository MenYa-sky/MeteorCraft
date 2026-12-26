"""Background work with cooperative cancellation; GUI owns result publication."""
from meteor_align.i18n import tr
from threading import Event

from PyQt5.QtCore import QThread, pyqtSignal

from .. import diagnostics


class ProcessingThread(QThread):
    progress = pyqtSignal(int, int, str)

    def __init__(self, action, parent=None):
        super().__init__(parent)
        self.action = action
        self.cancelled = Event()
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = self.action(self.progress.emit, self.cancelled.is_set)
        except Exception as error:
            self.error = str(error)
            diagnostics.record(tr("后台任务异常"), error, error.__traceback__)

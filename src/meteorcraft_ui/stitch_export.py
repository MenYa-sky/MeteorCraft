"""Publish an independent panorama from the composition displayed in the editor."""
from meteor_align.i18n import tr
import os
from pathlib import Path
from threading import Event

from PyQt5 import QtCore


def publish_new_file(staged, destination):
    if os.name == "nt":
        staged.rename(destination)
    else:
        os.link(staged, destination)


class StitchExportWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(str)
    total_progress = QtCore.pyqtSignal(str, int)

    def __init__(self, paths, signatures, composition, native_size, options, destination, parent, *, work_parent=None):
        super().__init__(parent)
        self.paths = paths
        self.signatures = signatures
        self.composition = composition
        self.native_size = native_size
        self.options = options
        self.destination = Path(destination)
        self.work_parent = work_parent
        self.cancelled = Event()
        self.error = ""
        self.published = False
        self.color_detail = ""

    def run(self):
        try:
            self._render()
        except Exception as error:
            self.error = str(error) or type(error).__name__

    def _render(self):
        from meteor_align import storage
        from meteor_align.formal_workspace import workspace
        from meteor_align.desktop_stitch import export_requirements, render_export
        from .stitching import _signature

        destination = storage.persistent_path(self.destination)
        if not destination.is_absolute() or not destination.parent.is_dir():
            raise ValueError(tr("请选择已有目录中的输出文件。"))
        if os.path.lexists(destination):
            raise FileExistsError(tr("目标文件已存在，请选择新文件名。"))
        if self.signatures != _signature(self.paths):
            raise ValueError(tr("素材已变化，请先重新生成预览。"))
        work_bytes, output_bytes = export_requirements(self.composition, self.native_size, self.options)
        from meteor_align.export_progress import ExportProgress
        def report(done, total, message):
            if message.startswith((tr("色彩转换："), tr("输出色彩空间与原片一致"))):
                self.color_detail = message
            self.progress.emit(message)
            self.total_progress.emit(message, done)

        with workspace(destination, self.work_parent, work_bytes, output_bytes) as (work, output):
            render_export(self.paths, self.composition, self.native_size, self.options, work,
                          output, ExportProgress(report), self.cancelled.is_set)
            if self.cancelled.is_set():
                return
            if self.signatures != _signature(self.paths):
                raise ValueError(tr("原片在导出期间发生变化，请重新生成预览。"))
            publish_new_file(output, destination)
            self.published = True

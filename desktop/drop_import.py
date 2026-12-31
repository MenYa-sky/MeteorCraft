"""Explorer file drops. Only copy references into the existing project."""
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QVBoxLayout, QLabel, QPushButton

from processing import ROLES


def local_paths(mime):
    return [Path(url.toLocalFile()) for url in mime.urls()
            if url.isLocalFile() and url.toLocalFile() and Path(url.toLocalFile()).is_absolute()]


def collect_tiffs(paths):
    # Match 1.3.1: preserve drop order, expand a directory just one level.
    result = {}
    for path in paths:
        try:
            if any(part.is_symlink() or part.is_junction() for part in (path,*path.parents)):continue
            files = sorted(path.iterdir(), key=lambda p: (p.name.casefold(), p.name)) if path.is_dir() else [path]
        except (ValueError, OSError):
            continue
        for item in files:
            try:
                if item.suffix.lower() in ('.tif', '.tiff') and not item.is_symlink() and not item.is_junction() and item.is_file():
                    result.setdefault(item, str(item))
            except (ValueError, OSError):
                continue
    return list(result.values())


class ImportDialog(QDialog):
    def __init__(self, host, paths):
        super().__init__(host)
        self.setWindowTitle('导入素材')
        self.setMinimumWidth(356)
        self.role = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(10)
        title = QLabel(f'为 {len(paths)} 张 TIFF 照片选择用途')
        title.setStyleSheet('font-size:14px;font-weight:600;color:#f5f6f8')
        layout.addWidget(title)
        default = {2:'ha', 3:'meteor'}.get(host.page, 'pano')
        for role in ('pano', 'ha', 'meteor'):
            button = QPushButton(ROLES[role])
            button.setObjectName('drop_' + role)
            button.setFixedHeight(40)
            button.setStyleSheet('QPushButton{font-size:13px;border:1px solid #46474b;border-radius:5px}'
                                 'QPushButton:focus,QPushButton:hover{border-color:#ff604e}')
            button.clicked.connect(lambda _, r=role: self.choose(r))
            layout.addWidget(button)
            if role == default:
                button.setDefault(True)
                button.setFocus()
        cancel = QPushButton('取消')
        cancel.clicked.connect(self.reject)
        layout.addWidget(cancel, alignment=Qt.AlignmentFlag.AlignRight)

    def choose(self, role):
        self.role = role
        self.accept()


class DropImport:
    drop_dialog = None
    drop_active = False

    def can_import_drop(self):
        return not (self.closing or self.task or self.canvas.file_path or self.drop_dialog
                    or self.canvas.points or self.pair_start is not None)

    def show_drop(self, active):
        if active != self.drop_active:
            self.drop_active = active
            self.sync_status()
            self.canvas.update()

    def dragEnterEvent(self, event):
        if self.can_import_drop() and event.possibleActions() & Qt.DropAction.CopyAction:
            paths = local_paths(event.mimeData())
            if paths:
                self.show_drop(any(p.suffix.lower() in ('.tif', '.tiff') or p.is_dir() for p in paths))
                event.setDropAction(Qt.DropAction.CopyAction)
                event.accept()
                return
        event.ignore()

    def dragMoveEvent(self, event):
        if self.can_import_drop() and event.possibleActions() & Qt.DropAction.CopyAction:
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            self.show_drop(False)
            event.ignore()

    def dragLeaveEvent(self, event):
        self.show_drop(False)
        event.accept()

    def dropEvent(self, event):
        self.show_drop(False)
        if not self.can_import_drop() or not event.possibleActions() & Qt.DropAction.CopyAction:
            event.ignore()
            return
        inputs = local_paths(event.mimeData())
        if any(p.suffix.lower()=='.mcproj' and not p.is_dir() for p in inputs):
            if (len(inputs)!=1 or not inputs[0].is_file()
                    or any(part.is_symlink() or part.is_junction() for part in (inputs[0],*inputs[0].parents))):
                self.notice('请单独拖入一个本地工程文件')
                event.ignore()
                return
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self.open_slot(inputs[0])
            return
        paths = collect_tiffs(inputs)
        if not paths:
            self.notice('未找到可导入的 TIFF 照片，仅检查文件夹第一层')
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        doc = self.doc
        dialog = self.drop_dialog = ImportDialog(self, paths)

        def finished(result):
            self.drop_dialog = None
            dialog.deleteLater()
            if (result == QDialog.DialogCode.Accepted and dialog.role
                    and self.doc is doc and self.can_import_drop()):
                self.submit('scan', role=dialog.role, paths=paths)

        dialog.finished.connect(finished)
        dialog.open()

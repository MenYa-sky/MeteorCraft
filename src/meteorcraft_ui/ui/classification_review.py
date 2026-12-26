"""Confirm the unresolved photos in one pass with a read-only preview."""

from meteor_align.i18n import tr
from PyQt5 import QtWidgets

from ..application.material_tasks import MaterialPreviewThread
from .materials import Material, MaterialPreview, ROLES
from .motion import highlight
from .widgets import label


class ClassificationReview(QtWidgets.QDialog):
    def __init__(self, session, token, sources, parent):
        super().__init__(parent)
        self.session = session
        self.token = token
        self.sources = [Material.from_source(source) for source in sources]
        self.index = 0
        self.worker = None
        self.close_code = None
        self.setWindowTitle(tr("确认照片类型"))
        self.resize(700, 540)
        layout = QtWidgets.QVBoxLayout(self)
        self.photo_name = label(role="tileTitle", wrap=True)
        self.reason = label(role="muted", wrap=True)
        layout.addWidget(self.photo_name)
        layout.addWidget(self.reason)
        self.preview = MaterialPreview()
        self.preview.setMinimumHeight(280)
        self.preview.setMaximumHeight(16777215)
        layout.addWidget(self.preview, 1)
        self.choice = QtWidgets.QComboBox()
        self.choice.setAccessibleName(tr("照片类型"))
        self.choice.addItem(tr("请选择照片类型"), None)
        for role, name in ROLES.items():
            self.choice.addItem(name, role)
        self.choice.currentIndexChanged.connect(self._update_confirm)
        layout.addWidget(self.choice)
        self.error = label(role="error", wrap=True)
        layout.addWidget(self.error)

        buttons = QtWidgets.QHBoxLayout()
        layout.addLayout(buttons)
        self.later = QtWidgets.QPushButton(tr("稍后继续"))
        self.later.clicked.connect(self.reject)
        buttons.addWidget(self.later)
        buttons.addStretch()
        self.skip = QtWidgets.QPushButton(tr("暂缓，下一张"))
        self.skip.clicked.connect(self._advance)
        buttons.addWidget(self.skip)
        self.confirm = QtWidgets.QPushButton()
        self.confirm.setProperty("role", "primary")
        self.confirm.clicked.connect(self._confirm)
        buttons.addWidget(self.confirm)
        self._show_current()

    def _show_current(self):
        material = self.sources[self.index]
        position = f"{self.index + 1} / {len(self.sources)}"
        self.photo_name.setText(f"{position} · {material.name}")
        self.reason.setText(material.classification_reason or tr("请根据照片内容选择类型。"))
        last = self.index == len(self.sources) - 1
        self.skip.setVisible(not last)
        self.later.setText(tr("暂缓并关闭") if last else tr("稍后继续"))
        self.confirm.setText(tr("确认并完成") if last else tr("确认并下一张"))
        self.choice.setCurrentIndex(0)
        self.error.clear()
        self.preview.set_result(message=tr("正在读取预览…"))
        self.worker = MaterialPreviewThread(
            self.session, (self.token, material.source_id, material.path), self,
        )
        self.worker.finished.connect(self._loaded_preview)
        self.skip.setEnabled(False)
        self._update_confirm()
        self.worker.start()

    def _loaded_preview(self):
        worker = self.worker
        worker.wait()
        self.worker = None
        worker.deleteLater()
        if self.close_code is not None:
            self.done(self.close_code)
            return
        self.preview.set_result(worker.image, worker.error)
        self.skip.setEnabled(True)
        self._update_confirm()

    def _update_confirm(self):
        self.confirm.setEnabled(self.worker is None and bool(self.choice.currentData()))

    def _confirm(self):
        if self.token is not self.session.material_token:
            self.reject()
            return
        material = self.sources[self.index]
        project = self.session.project or {}
        source = next((source for source in project.get("sources", [])
                       if source["id"] == material.source_id and source["path"] == material.path), None)
        if source is None:
            self.error.setText(tr("照片已变化，请重新打开分类确认。"))
            return
        if source.get("content_role") in ROLES:
            self._advance()
            return
        try:
            self.session.set_material_role(material.source_id, self.choice.currentData())
        except Exception as error:
            self.error.setText(str(error))
            return
        self._advance()

    def _advance(self):
        self.index += 1
        if self.index == len(self.sources):
            self.accept()
        else:
            self._show_current()
            highlight(self.photo_name)

    def done(self, code):
        if self.worker is not None:
            # Let the decode finish before disposing of its Qt owner.
            self.close_code = code
            self.setEnabled(False)
            return
        super().done(code)

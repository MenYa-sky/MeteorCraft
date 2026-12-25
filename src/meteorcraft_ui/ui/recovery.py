"""Choose a verified project snapshot without changing the homepage layout."""

from meteor_align.i18n import tr
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QPushButton, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout,
)

from .motion import highlight
from .widgets import label


class RecoveryDialog(QDialog):
    OPEN_FILE = 2

    def __init__(self, snapshots, parent, *, offer_open_file=False):
        super().__init__(parent)
        self.setWindowTitle(tr("恢复未保存项目"))
        self.setMinimumSize(530, 310)
        self.resize(700, 410)
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 20, 22, 18)
        box.setSpacing(12)
        box.addWidget(label(tr("恢复未保存项目"), "heading"))
        box.addWidget(label(tr("选择快照后恢复到新工程，保留原工程和原片。"), "caption", wrap=True))
        self.tree = QTreeWidget()
        self.tree.setObjectName("recoveryTree")
        self.tree.setAccessibleName(tr("项目恢复快照"))
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tree.setHeaderLabels([tr("工程"), tr("快照时间")])
        self.tree.setColumnWidth(0, 330)
        box.addWidget(self.tree, 1)
        self.note = label(role="caption", wrap=True)
        self.note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.note)
        row = QHBoxLayout()
        self.cancel = QPushButton(tr("取消"))
        self.cancel.clicked.connect(self.reject)
        row.addWidget(self.cancel)
        row.addStretch()
        self.open_file = QPushButton(tr("打开工程文件…"))
        self.open_file.clicked.connect(lambda: self.done(self.OPEN_FILE))
        self.open_file.setVisible(offer_open_file)
        row.addWidget(self.open_file)
        self.restore = QPushButton(tr("恢复到新工程…"))
        self.restore.setProperty("role", "primary")
        self.restore.clicked.connect(self.accept)
        self.restore.setEnabled(False)
        row.addWidget(self.restore)
        box.addLayout(row)

        first = None
        for record in snapshots:
            source = record.get("source_path", "")
            name = record.get("name") or Path(source).stem or tr("项目")
            item = QTreeWidgetItem(self.tree, [name, _when(record.get("updated_at"))])
            item.setData(0, Qt.UserRole, record)
            item.setToolTip(0, source)
            if record.get("can_restore") and first is None:
                first = item
        self.tree.currentItemChanged.connect(self._show_selection)
        self.tree.setCurrentItem(first or self.tree.topLevelItem(0))
        self._show_selection(self.tree.currentItem(), None)

    @property
    def selection(self):
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else {}

    def _show_selection(self, item, previous):
        record = self.selection
        was_enabled = self.restore.isEnabled()
        self.restore.setEnabled(bool(record.get("can_restore")))
        if previous is not None and self.restore.isEnabled() and not was_enabled:
            highlight(self.restore)
        lines = [record.get("source_path"), record.get("message")]
        self.note.setText("\n".join(str(value) for value in lines if value) or tr("尚无可恢复快照。"))


def _when(value):
    try:
        if isinstance(value, (int, float)):
            value = datetime.fromtimestamp(value)
        else:
            value = datetime.fromisoformat(value)
        if value.tzinfo is not None:
            value = value.astimezone()
        return value.strftime("%Y-%m-%d %H:%M:%S")
    except (OSError, TypeError, ValueError):
        return "—"

"""Edit a copy of a photo's manual polygons on its verified source preview."""

from meteor_align.i18n import tr
from copy import deepcopy

from PyQt5.QtCore import QEvent, QPointF, QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QKeySequence, QPen
from PyQt5.QtWidgets import QComboBox, QDialog, QHBoxLayout, QPushButton, QShortcut, QVBoxLayout

from .theme import TOKENS
from .widgets import frame, label


def scene_point(view, point):
    size = view._source_size
    rect = view._pixmap.boundingRect()
    return QPointF((point[0] + .5) * rect.width() / size[0], (point[1] + .5) * rect.height() / size[1])


def source_point(view, point, *, clamp=False):
    if view._pixmap is None or not view._source_size:
        return None
    bounds = view._pixmap.boundingRect()
    position = view.mapToScene(point)
    if not clamp and not bounds.contains(position):
        return None
    w, h = view._source_size
    x = position.x() * w / bounds.width() - .5
    y = position.y() * h / bounds.height() - .5
    return [min(max(x, 0), w - 1), min(max(y, 0), h - 1)]


def manual_outline(index, polygon, *, stale=False):
    return {"id": f"manual:{index}", "polygon": polygon, "applied": not stale, "stale": stale}


class ManualDialog(QDialog):
    apply_requested = pyqtSignal(dict, list)

    def __init__(self, parent, image_view):
        super().__init__(parent)
        self.setModal(True)
        self.setWindowTitle(tr("修改已有选区"))
        self.setMinimumSize(560, 440)
        self.resize(900, 600)
        self.edit = {}
        self.polygons = []
        self._handles = []
        self._drag = None
        box = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        toolbar.addWidget(label(tr("手工选区"), "caption"))
        self.selection = QComboBox()
        self.selection.setAccessibleName(tr("手工选区"))
        self.selection.currentIndexChanged.connect(self._refresh_selection)
        toolbar.addWidget(self.selection)
        toolbar.addStretch()
        self.image = image_view
        self.image.setAccessibleName(tr("手工选区原图画布"))
        self.image.viewport().installEventFilter(self)
        self.image.view_changed.connect(self._refresh_handles)
        for text, action in ((tr("适应"), self.image.fit_image), ("100%", self.image.original_pixels)):
            button = QPushButton(text)
            button.setProperty("role", "canvasTool")
            button.clicked.connect(action)
            toolbar.addWidget(button)
        for key, action in (("0", self.image.fit_image), ("1", self.image.original_pixels)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)
        box.addLayout(toolbar)
        panel = frame("stage")
        drawing = QVBoxLayout(panel)
        drawing.setContentsMargins(0, 0, 0, 0)
        drawing.addWidget(self.image)
        box.addWidget(panel, 1)
        box.addWidget(label(tr("拖动顶点调整选区。应用后保存到当前工程。"), "caption", wrap=True))
        self.error = label(role="error", wrap=True)
        self.error.hide()
        box.addWidget(self.error)
        footer = QHBoxLayout()
        footer.addStretch()
        self.cancel_button = QPushButton(tr("取消"))
        self.cancel_button.clicked.connect(self.reject)
        footer.addWidget(self.cancel_button)
        self.apply_button = QPushButton(tr("应用修改"))
        self.apply_button.setProperty("role", "primary")
        self.apply_button.clicked.connect(self._apply)
        footer.addWidget(self.apply_button)
        box.addLayout(footer)

    def open_edit(self, edit, image, selected):
        self.edit = edit
        self.polygons = deepcopy(edit["polygons"])
        self._clear_handles()
        self.image.set_preview(image, edit["source_size"])
        with QSignalBlocker(self.selection):
            self.selection.clear()
            self.selection.addItems([tr("手工选区 #{v0}", v0=index + 1) for index in range(len(self.polygons))])
            self.selection.setCurrentIndex(min(max(selected, 0), len(self.polygons) - 1))
        self.set_error("")
        self._refresh_selection()
        self.show()
        self.image.fit_image()

    def set_error(self, message):
        self.error.setText(message)
        self.error.setVisible(bool(message))

    def _apply(self):
        self.apply_requested.emit(self.edit, self.polygons)

    def _clear_handles(self):
        for handle in self._handles:
            self.image.scene().removeItem(handle)
        self._handles.clear()

    def _refresh_handles(self):
        self._clear_handles()
        index = self.selection.currentIndex()
        if self.image._pixmap is None or not 0 <= index < len(self.polygons):
            return
        for point in self.polygons[index]:
            handle = self.image.scene().addEllipse(
                -4, -4, 8, 8, QPen(QColor(TOKENS["canvas_accent"])), QColor(TOKENS["canvas"]),
            )
            handle.setPos(scene_point(self.image, point))
            handle.setFlag(handle.ItemIgnoresTransformations)
            handle.setZValue(4)
            self._handles.append(handle)

    def _refresh_selection(self):
        index = self.selection.currentIndex()
        self.image.set_outlines([manual_outline(i, polygon) for i, polygon in enumerate(self.polygons)],
                                f"manual:{index}")
        self._refresh_handles()

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            distances = [(self.image.mapFromScene(handle.pos()) - event.pos()).manhattanLength()
                         for handle in self._handles]
            if distances and min(distances) <= 10:
                self._drag = distances.index(min(distances))
                return True
        if self._drag is not None and (kind == QEvent.MouseMove or
                                      kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton):
            point = source_point(self.image, event.pos(), clamp=True)
            if point is not None:
                self.polygons[self.selection.currentIndex()][self._drag] = point
                self._refresh_selection()
            if kind == QEvent.MouseButtonRelease:
                self._drag = None
            return True
        return super().eventFilter(watched, event)

    def done(self, result):
        self._drag = None
        self._clear_handles()
        self.image.set_preview(None, ())
        self.polygons = []
        self.edit = {}
        super().done(result)

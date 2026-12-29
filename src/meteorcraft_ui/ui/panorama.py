"""Shared viewer widgets for TIFF references and meteor processing."""

from PyQt6.QtCore import QEvent, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PyQt6.QtWidgets import (
    QFrame, QGraphicsDropShadowEffect, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from .theme import TOKENS
from .widgets import frame, label


class ImageView(QGraphicsView):
    point_selected = pyqtSignal(float, float)
    zoom_changed = pyqtSignal(int)
    view_changed = pyqtSignal()
    viewport_resized = pyqtSignal()
    compare_toggled = pyqtSignal(bool)
    direction_dragged = pyqtSignal(float, float)

    def __init__(self, selectable=False, *, viewport_checker=True):
        super().__init__()
        self.setObjectName("panoramaImage")
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor(TOKENS["canvas"]))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(0, 0)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._selectable = selectable
        self._viewport_checker = viewport_checker
        self._press = None
        self._direction_enabled = False
        self._direction_start = None
        self._pixmap = None
        tile = QPixmap(32, 32)
        tile.fill(QColor(TOKENS["canvas"]))
        painter = QPainter(tile)
        shade = QColor(TOKENS["canvas_checker"])
        painter.fillRect(16, 0, 16, 16, shade)
        painter.fillRect(0, 16, 16, 16, shade)
        painter.end()
        self._checker = QBrush(tile)
        self._fit = True
        self._changing_view = False
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._roi = None
        self._region = None
        self._guide = None
        self._mask_marker = None
        self._point = None
        self._guide_visible = False
        self._crop_overlay = None
        self.horizontalScrollBar().valueChanged.connect(self._scrolled)
        self.verticalScrollBar().valueChanged.connect(self._scrolled)

    def set_image(self, image):
        self.scene().clear()
        self._pixmap = self._roi = self._guide = self._mask_marker = None
        if image is not None and not image.isNull():
            pixmap = QPixmap.fromImage(image)
            pixmap.setDevicePixelRatio(1.0)
            self._pixmap = self.scene().addPixmap(pixmap)
            self._pixmap.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            bounds = self._pixmap.boundingRect()
            if not self._viewport_checker:
                checker = self.scene().addRect(bounds, QPen(Qt.PenStyle.NoPen), self._checker)
                checker.setZValue(-1)
            self.setSceneRect(bounds)
            if self._fit:
                self.fit_image()
            self.set_point(self._point, self._region)
            self.set_guide(self._guide_visible)
        else:
            self.setSceneRect(0, 0, 0, 0)
            self.zoom_changed.emit(0)

    def drawBackground(self, painter, rect):
        if self._viewport_checker:
            painter.save()
            painter.resetTransform()
            painter.fillRect(self.viewport().rect(), self._checker)
            painter.restore()
        else:
            super().drawBackground(painter, rect)

    def set_crop_overlay(self, crop):
        self._crop_overlay = crop
        self.viewport().update()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if not self._crop_overlay or self._pixmap is None:
            return
        bounds = self._pixmap.boundingRect()
        left, top, right, bottom = self._crop_overlay
        keep = QRectF(left * bounds.width(), top * bounds.height(),
                      (right - left) * bounds.width(), (bottom - top) * bounds.height())
        shade, opening = QPainterPath(), QPainterPath()
        shade.addRect(bounds)
        opening.addRect(keep)
        painter.fillPath(shade.subtracted(opening), QColor(0, 0, 0, 130))
        pen = QPen(QColor(TOKENS["canvas_accent"]))
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(keep)

    def set_point(self, point, region=None):
        self._point = point
        self._region = region
        if self._roi is not None:
            self.scene().removeItem(self._roi)
            self._roi = None
        if self._pixmap is not None and point is not None:
            size = self._pixmap.boundingRect()
            pen = QPen(QColor(TOKENS["canvas_run"]))
            pen.setWidth(2)
            pen.setCosmetic(True)
            if isinstance(region, (list, tuple)) and len(region) == 4:
                x, y, width, height = region
                self._roi = self.scene().addRect(
                    .5+x*(size.width()-1), .5+y*(size.height()-1),
                    width*(size.width()-1), height*(size.height()-1), pen,
                )
            else:
                # Indicate the requested point while the worker calculates the actual sampling region.
                x, y = .5+point[0]*(size.width()-1), .5+point[1]*(size.height()-1)
                radius = 4 / max(.02, self.transform().m11())
                self._roi = self.scene().addEllipse(x - radius, y - radius, 2 * radius, 2 * radius, pen)

    def set_mask_marker(self, point, radius):
        if self._mask_marker is not None:
            self.scene().removeItem(self._mask_marker)
            self._mask_marker = None
        if self._pixmap is not None and point is not None:
            rect = self._pixmap.boundingRect()
            x, y = .5 + point[0] * (rect.width() - 1), .5 + point[1] * (rect.height() - 1)
            pen = QPen(QColor(TOKENS["canvas_accent"]))
            pen.setCosmetic(True)
            self._mask_marker = self.scene().addEllipse(x - radius, y - radius, 2 * radius, 2 * radius, pen)

    def set_guide(self, visible):
        self._guide_visible = visible
        if self._guide is not None:
            self.scene().removeItem(self._guide)
            self._guide = None
        if self._pixmap is not None and visible:
            size = self._pixmap.boundingRect()
            pen = QPen(QColor(TOKENS["canvas_guide"]))
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._guide = self.scene().addLine(0, size.center().y(), size.width(), size.center().y(), pen)

    def _scrollbars(self, fit):
        policy = Qt.ScrollBarPolicy.ScrollBarAlwaysOff if fit else Qt.ScrollBarPolicy.ScrollBarAsNeeded
        self.setHorizontalScrollBarPolicy(policy)
        self.setVerticalScrollBarPolicy(policy)

    def fit_image(self):
        if self._changing_view:
            return
        self._fit = True
        self._changing_view = True
        try:
            self._scrollbars(fit=True)
            if self._pixmap is not None:
                self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
                self._show_zoom()
        finally:
            self._changing_view = False

    def original_pixels(self):
        if self._pixmap is not None:
            self._fit = False
            self._changing_view = True
            try:
                self.resetTransform()
                ratio = self.devicePixelRatioF()
                self.scale(1 / ratio, 1 / ratio)
                self._scrollbars(fit=False)
                self._show_zoom()
            finally:
                self._changing_view = False
            self.view_changed.emit()

    def zoom(self, factor):
        if self._pixmap is not None:
            scale = self.transform().m11() * self.devicePixelRatioF()
            if .02 <= scale * factor <= 8:
                self._fit = False
                self._changing_view = True
                try:
                    self.scale(factor, factor)
                    self._scrollbars(fit=False)
                    self._show_zoom()
                finally:
                    self._changing_view = False
                self.view_changed.emit()

    def _show_zoom(self):
        self.zoom_changed.emit(round(self.transform().m11() * self.devicePixelRatioF() * 100))

    def _scrolled(self):
        if not self._fit and not self._changing_view:
            self.view_changed.emit()

    def sync_from(self, source):
        if self._changing_view or self._pixmap is None or source._pixmap is None:
            return
        if source._fit:
            if not self._fit:
                self.fit_image()
            return
        point = source.mapToScene(source.viewport().rect().center())
        size = source._pixmap.boundingRect()
        bounds = self._pixmap.boundingRect()
        self._changing_view = True
        try:
            self._fit = False
            self.setTransform(source.transform())
            self._scrollbars(fit=False)
            self.centerOn(point.x() * bounds.width() / size.width(), point.y() * bounds.height() / size.height())
            self._show_zoom()
        finally:
            self._changing_view = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit and not self._changing_view:
            self.fit_image()
        self.viewport_resized.emit()

    def wheelEvent(self, event):
        self.zoom(1.2 if event.angleDelta().y() > 0 else 1 / 1.2)
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.compare_toggled.emit(True)
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.compare_toggled.emit(False)
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self.compare_toggled.emit(False)
        super().focusOutEvent(event)

    def set_direction_mode(self, enabled):
        self._direction_enabled = enabled
        self._direction_start = None
        self.setDragMode(QGraphicsView.DragMode.NoDrag if enabled else QGraphicsView.DragMode.ScrollHandDrag)
        if enabled:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewport().unsetCursor()

    def mousePressEvent(self, event):
        if self._direction_enabled and self._pixmap is not None and event.button() == Qt.MouseButton.LeftButton:
            if self._pixmap.boundingRect().contains(self.mapToScene(event.pos())):
                self._direction_start = event.pos()
            event.accept()
            return
        if self._selectable and event.button() == Qt.MouseButton.LeftButton:
            self._press = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._direction_enabled and self._direction_start is not None and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.pos() - self._direction_start
            if delta.manhattanLength() >= 5:
                self._direction_start = event.pos()
                self.direction_dragged.emit(delta.x() / max(1, self.viewport().width()),
                                            delta.y() / max(1, self.viewport().height()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._direction_enabled and event.button() == Qt.MouseButton.LeftButton:
            start, self._direction_start = self._direction_start, None
            if start is not None:
                delta = event.pos() - start
                if delta.manhattanLength() >= 5:
                    self.direction_dragged.emit(
                        delta.x() / max(1, self.viewport().width()),
                        delta.y() / max(1, self.viewport().height()),
                    )
            event.accept()
            return
        press, self._press = self._press, None
        super().mouseReleaseEvent(event)
        if press is not None and self._pixmap is not None and (event.pos() - press).manhattanLength() < 5:
            point = self.mapToScene(event.pos())
            rect = self._pixmap.boundingRect()
            if rect.contains(point):
                self.point_selected.emit(*(max(0., min(1., (v-.5)/max(1., length-1)))
                                           for v, length in ((point.x(),rect.width()),(point.y(),rect.height()))))


class PreviewImageView(ImageView):
    """Express zoom relative to the source pixels of a reduced preview."""
    def __init__(self, *args, **kwargs):
        self._source_size = ()
        super().__init__(*args, **kwargs)

    def _preview_scale(self):
        if self._pixmap is None or not self._source_size:
            return 1
        return self._pixmap.boundingRect().width() / self._source_size[0]

    def original_pixels(self):
        if self._pixmap is None:
            return
        self._fit = False
        self._changing_view = True
        try:
            ratio = self.devicePixelRatioF()
            size = self._source_size
            rect = self._pixmap.boundingRect()
            sx = size[0] / rect.width() if size else 1
            sy = size[1] / rect.height() if size else 1
            self.setTransform(QTransform.fromScale(sx / ratio, sy / ratio))
            self._scrollbars(fit=False)
            self._show_zoom()
        finally:
            self._changing_view = False
        self.view_changed.emit()

    def zoom(self, factor):
        if self._pixmap is None:
            return
        scale = self.transform().m11() * self.devicePixelRatioF() * self._preview_scale()
        if .001 <= scale * factor <= 8:
            self._fit = False
            self._changing_view = True
            try:
                self.scale(factor, factor)
                self._scrollbars(fit=False)
                self._show_zoom()
            finally:
                self._changing_view = False
            self.view_changed.emit()

    def _show_zoom(self):
        self.zoom_changed.emit(round(
            self.transform().m11() * self.devicePixelRatioF() * self._preview_scale() * 100,
        ))


class CanvasZoomBar(QFrame):
    """Floating controls shared by the inspection canvases."""
    def __init__(self, image, layers):
        super().__init__()
        self.setObjectName("meteorZoomBar")
        self.setFixedHeight(TOKENS["control_md"])
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(12)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(TOKENS["float_shadow"]))
        self.setGraphicsEffect(shadow)
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 0, 6, 0)
        row.setSpacing(6)
        self.fit = PanoramaCanvas._button("适应", image.fit_image)
        self.fit.setToolTip("适应窗口（0）")
        self.pixels = PanoramaCanvas._button("100%", image.original_pixels)
        self.pixels.setMinimumWidth(self.pixels.fontMetrics().horizontalAdvance("100%") + 20)
        self.pixels.setToolTip("按原像素比例查看预览（1）")
        self.minus = PanoramaCanvas._button("−", lambda: image.zoom(1 / 1.2))
        self.plus = PanoramaCanvas._button("＋", lambda: image.zoom(1.2))
        self.scale = label("—", "numeric")
        image.zoom_changed.connect(self._show_scale)
        for control in (self.fit, self.pixels, self.minus, self.scale, self.plus):
            row.addWidget(control)
        floating = QVBoxLayout()
        floating.setContentsMargins(0, 0, 0, 8)
        floating.addStretch()
        floating.addWidget(self, 0, Qt.AlignmentFlag.AlignHCenter)
        layers.addLayout(floating, 0, 0)
        self.raise_()

    def _show_scale(self, value):
        self.scale.setText(f"{value}%" if value else "—")

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and self.graphicsEffect():
            self.graphicsEffect().setColor(QColor(TOKENS["float_shadow"]))


class PanoramaCanvas(QWidget):
    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        top = frame("panoramaStageTop")
        top_row = QHBoxLayout(top)
        top_row.setContentsMargins(12, 0, 12, 0)
        top.setFixedHeight(36)
        self.title = label(role="caption")
        top_row.addWidget(self.title, 1)
        self.description = label(role="caption")
        top_row.addWidget(self.description)
        outer.addWidget(top)
        self.image = ImageView()
        outer.addWidget(self.image, 1)
        self.tag = label(role="badge")
        self.tag.setParent(self.image.viewport())
        self.tag.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.tag.move(12, 12)
        bottom = frame("panoramaStageBottom")
        row = QHBoxLayout(bottom)
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(4)
        for name, action in (("适应", self.image.fit_image), ("100%", self.image.original_pixels),
                             ("−", lambda: self.image.zoom(1 / 1.2))):
            row.addWidget(self._button(name, action))
        self.zoom_label = label("—", "numeric")
        row.addWidget(self.zoom_label)
        self.image.zoom_changed.connect(lambda value: self.zoom_label.setText(f"{value}%" if value else "—"))
        row.addWidget(self._button("＋", lambda: self.image.zoom(1.2)))
        row.addStretch()
        outer.addWidget(bottom)

    @staticmethod
    def _button(text, action=None):
        button = QPushButton(text)
        button.setProperty("role", "canvasTool")
        if action is not None:
            button.clicked.connect(action)
        return button

    def set_status(self, title, tag, description):
        self.title.setText(title)
        self.description.setText(description)
        self.tag.setText(tag)
        self.tag.adjustSize()
        self.tag.raise_()


class ResetLabel(QLabel):
    reset_requested = pyqtSignal()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_requested.emit()

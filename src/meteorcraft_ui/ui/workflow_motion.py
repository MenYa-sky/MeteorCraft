"""Local feedback for material drops, table rows and inspector disclosures."""

from PyQt6.QtCore import QEasingCurve, QElapsedTimer, QEvent, QPoint, QPointF, QRect, QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF, QRegion
from PyQt6.QtWidgets import QApplication, QLayout, QTableView, QToolButton, QVBoxLayout, QWidget, QWIDGETSIZE_MAX

from .motion import SpringValue, highlight, reduced_motion
from .theme import TOKENS


class EmptyPreviewExit(QWidget):
    """Draw just the outgoing glyph and hint over a live, immediately interactive preview."""

    def __init__(self, host, empty):
        super().__init__(host)
        self.empty = empty
        self.seen = False
        self._glyph = None
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._fade = QVariantAnimation(self)
        self._fade.setStartValue(0.)
        self._fade.setEndValue(1.)
        self._fade.setDuration(160)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.valueChanged.connect(lambda value: self.update())
        self._fade.finished.connect(self.hide)
        host.installEventFilter(self)
        self.hide()

    def reset(self):
        self.hide()
        self._glyph = None
        self.seen = False

    def prepare(self, ready):
        if not ready:
            self.hide()
            return False
        if self.seen:
            self.hide()
            return False
        self.seen = True
        if reduced_motion() or not self.empty.isVisible():
            return False
        icon, hint = self.empty.icon, self.empty.hint
        self._glyph = icon.pixmap()
        if self._glyph is None or self._glyph.isNull():
            return False
        host = self.parentWidget()
        self._icon_rect = QRect(icon.mapTo(host, QPoint()), icon.size())
        self._hint_rect = hint.contentsRect().translated(hint.mapTo(host, QPoint()))
        self._text = hint.text()
        self._font = hint.font()
        self._ink = hint.palette().color(hint.foregroundRole())
        self._alignment = int(hint.alignment()) | Qt.TextFlag.TextWordWrap
        text_bounds = hint.fontMetrics().boundingRect(self._hint_rect, self._alignment, self._text)
        geometry = self._icon_rect.united(text_bounds.intersected(self._hint_rect)).adjusted(-1, -1, 1, 1)
        self.setGeometry(geometry)
        origin = geometry.topLeft()
        self._icon_rect.translate(-origin)
        self._hint_rect.translate(-origin)
        return True

    def play(self):
        self.raise_()
        self.show()
        self._fade.start()

    def hideEvent(self, event):
        self._fade.stop()
        self._glyph = None
        self.hide()
        super().hideEvent(event)

    def eventFilter(self, host, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Hide):
            self.hide()
        return False

    def paintEvent(self, event):
        if self._glyph is None:
            return
        progress = self._fade.currentValue() or 0.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setOpacity(1. - progress)
        painter.setFont(self._font)
        painter.setPen(self._ink)
        painter.drawText(self._hint_rect, self._alignment, self._text)
        target = QRectF(self._icon_rect)
        inset_x, inset_y = .02 * progress * target.width(), .02 * progress * target.height()
        painter.drawPixmap(target.adjusted(inset_x, inset_y, -inset_x, -inset_y),
                           self._glyph, QRectF(self._glyph.rect()))


def confirm_review(widget):
    clock = getattr(widget, "_review_feedback_clock", None)
    if clock is None:
        clock = widget._review_feedback_clock = QElapsedTimer()
    rapid = clock.isValid() and clock.elapsed() < 180
    clock.start()
    if not rapid:
        highlight(widget)


class DisclosureButton(QToolButton):
    """Programmatic setChecked settles immediately; activation can be reversed."""

    def bind_body(self, body, arrow):
        self.body, self.arrow = body, arrow
        self._viewport = QWidget(self.parentWidget())
        layout = QVBoxLayout(self._viewport)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(body, 0, Qt.AlignmentFlag.AlignTop)
        self._activating = False
        self._animating = False
        self._progress = SpringValue(self, self._display, settle_ms=190)
        self.toggled.connect(self._set_open)
        self._settle()
        return self._viewport

    def nextCheckState(self):
        self._activating = True
        try:
            super().nextCheckState()
        finally:
            self._activating = False

    def _set_open(self, opened):
        focused = QApplication.focusWidget()
        if not opened and focused and self.body.isAncestorOf(focused):
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        self.body.setEnabled(opened)
        if self._activating and self.isVisible() and not reduced_motion():
            if not self._animating:
                start = 0 if self._viewport.isHidden() else self._viewport.height()
                self._progress.snap(start)
                self._viewport.show()
                self._animating = True
            self._retarget()
        else:
            self._settle()

    def _retarget(self):
        # The form stays at full height inside the clipped viewport.
        layout = self.body.layout()
        height = (layout.totalHeightForWidth(self.width()) if layout.hasHeightForWidth()
                  else layout.sizeHint().height())
        self.body.setFixedHeight(height)
        self._open_height = height + self._viewport.layout().contentsMargins().top()
        self._progress.move_to(self._open_height if self.isChecked() else 0)
        self._display(self._progress.value)

    def _display(self, value):
        if not self._animating:
            return
        if value == self._progress.target:
            self._settle()
        else:
            self.arrow.set_fraction(max(0., min(1., value / self._open_height)))
            self._viewport.setFixedHeight(max(0, round(value)))

    def _settle(self):
        self._animating = False
        self._progress.stop()
        self._viewport.setVisible(self.isChecked())
        self._viewport.setMinimumHeight(0)
        self._viewport.setMaximumHeight(QWIDGETSIZE_MAX if self.isChecked() else 0)
        self.body.setMinimumHeight(0)
        self.body.setMaximumHeight(QWIDGETSIZE_MAX)
        self.arrow.set_fraction(float(self.isChecked()))

    def hideEvent(self, event):
        if hasattr(self, "_progress"):
            self._settle()
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "_animating", False) and event.size().width() != event.oldSize().width():
            self._retarget()


class DisclosureArrow(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(16, 16)
        self._angle = 0

    def set_fraction(self, fraction):
        self._angle = min(1., fraction / .8) * 90
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.width() / 2, self.height() / 2)
        painter.rotate(self._angle)
        painter.setPen(QPen(QColor(TOKENS["text_secondary"]), 1.55, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline(QPolygonF([QPointF(-1.75, -3.5), QPointF(1.75, 0), QPointF(-1.75, 3.5)]))


def _corners(width, height, inset):
    return ((inset, inset, 1, 1), (width - 1 - inset, inset, -1, 1),
            (inset, height - 1 - inset, 1, -1), (width - 1 - inset, height - 1 - inset, -1, -1))


def _draw_corners(painter, rect, color, inset):
    painter.setPen(QPen(color, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for x, y, dx, dy in _corners(rect.width(), rect.height(), inset):
        painter.drawLine(x + 12 * dx, y, x, y)
        painter.drawLine(x, y, x, y + 12 * dy)


class _DropReceipt(QWidget):
    """Only the four corners remain briefly after the drop target is dismissed."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(160)
        self._fade.setStartValue(0.)
        self._fade.setEndValue(1.)
        self._fade.valueChanged.connect(self.update)
        self._fade.finished.connect(self.hide)
        self.hide()

    def play(self):
        self._fade.stop()
        self.setGeometry(self.parentWidget().rect())
        region = QRegion()
        for x, y, dx, dy in _corners(self.width(), self.height(), 0):
            region |= QRegion(QRect(x if dx > 0 else x - 21, y if dy > 0 else y - 21, 22, 22))
        self.setMask(region)
        self.raise_()
        self.show()
        self._fade.start()

    def hideEvent(self, event):
        self._fade.stop()
        self.hide()
        super().hideEvent(event)

    def paintEvent(self, event):
        value = self._fade.currentValue() or 0.
        color = QColor(TOKENS["accent"])
        color.setAlpha(round(255 * (1. - value)))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _draw_corners(painter, self.rect(), color, 2 + round(4 * value))


class MaterialDropOverlay(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._fill = SpringValue(self, self._paint_fill, 0., settle_ms=160)
        self._receipt = _DropReceipt(parent)

    def _paint_fill(self, value):
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._receipt.hide()
        self._fill.move_to(1.)

    def confirm_drop(self):
        if self.parentWidget().isVisible() and not reduced_motion():
            self._receipt.play()

    def resizeEvent(self, event):
        self._receipt.hide()
        super().resizeEvent(event)

    def hideEvent(self, event):
        self._fill.snap(0.)
        super().hideEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(TOKENS["accent"])
        fill = QColor(color)
        fill.setAlpha(round(32 * min(1., max(0., self._fill.value))))
        painter.setPen(QPen(color, 1.5, Qt.PenStyle.DashLine))
        painter.setBrush(fill)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8., 8.)
        _draw_corners(painter, self.rect(), color, 2)


class MaterialTable(QTableView):
    def __init__(self):
        super().__init__()
        self._import_row = -1
        self._pulse = QVariantAnimation(self)
        self._pulse.setDuration(220)
        self._pulse.setStartValue(1.)
        self._pulse.setEndValue(0.)
        self._pulse.valueChanged.connect(self._repaint_import_row)

    def _row_rect(self):
        rect = self.viewport().rect()
        rect.setTop(self.rowViewportPosition(self._import_row))
        rect.setHeight(self.rowHeight(self._import_row))
        return rect

    def _repaint_import_row(self):
        if self._import_row >= 0:
            self.viewport().update(self._row_rect())

    def stop_import_feedback(self):
        self._pulse.stop()
        self._repaint_import_row()
        self._import_row = -1

    def confirm_import(self, row):
        self.stop_import_feedback()
        if not reduced_motion():
            self._import_row = row
            self._pulse.start()

    def hideEvent(self, event):
        self.stop_import_feedback()
        super().hideEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._import_row >= 0 and self._pulse.state() == self._pulse.State.Running:
            color = QColor(TOKENS["accent"])
            color.setAlpha(round(56 * self._pulse.currentValue()))
            QPainter(self.viewport()).fillRect(self._row_rect(), color)

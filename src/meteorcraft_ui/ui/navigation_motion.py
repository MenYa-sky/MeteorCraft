"""Small sidebar and workspace decorations. All geometry is in logical pixels."""

from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QGraphicsEffect, QWidget

from . import motion
from .theme import TOKENS


class _Marker(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedSize(3, 18)
        self.opacity = 1.0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(TOKENS["accent"]))
        painter.setOpacity(self.opacity)
        painter.drawRoundedRect(QRectF(self.rect()), 1.5, 1.5)


class NavigationMarker(_Marker):
    def __init__(self, sidebar, buttons):
        super().__init__(sidebar)
        self.buttons = buttons
        self.selected = None
        self.position = motion.SpringValue(self, self._move)
        self._old = _Marker(sidebar)
        self._old.hide()
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(145)
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self._fade.valueChanged.connect(self._blend)
        self._fade.finished.connect(self._old.hide)
        for button in buttons.values():
            button.installEventFilter(self)
        self.hide()

    def _move(self, y):
        if self.selected is not None:
            self.move(self.buttons[self.selected].x() + 3, round(y))

    def _blend(self, value):
        self.opacity = value
        self._old.opacity = (1.0 - value) * self._old_start
        self.update()
        self._old.update()

    def _rest(self):
        self._fade.stop()
        self._old.hide()
        self.opacity = 1.0
        self.update()

    def select(self, key, animate=False):
        prev = self.selected
        button = self.buttons[key]
        y = button.y() + (button.height() - self.height()) // 2
        if prev == key and self.position.target == y:
            return
        self.selected = key
        self.raise_()
        self.show()
        if not (prev and animate and self.isVisible()) or motion.reduced_motion():
            self._rest()
            self.position.snap(y)
            return
        keys = list(self.buttons)
        if "settings" not in (prev, key) and abs(keys.index(key) - keys.index(prev)) == 1:
            self._rest()
            self.position.move_to(y)
        else:
            self._fade.stop()
            self._old_start = self.opacity
            self._old.move(self.pos())
            self._old.raise_()
            self._old.show()
            self._blend(0.0)
            self.position.snap(y)
            self._fade.start()

    def sync(self):
        if self.selected is not None:
            button = self.buttons[self.selected]
            self._rest()
            self.position.snap(button.y() + (button.height() - self.height()) // 2)

    def eventFilter(self, watched, event):
        if (self.selected and watched is self.buttons[self.selected]
                and event.type() in (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show)):
            self.sync()
        return False

    def hideEvent(self, event):
        self.sync()
        super().hideEvent(event)


class _SlidingTitle(QGraphicsEffect):
    def __init__(self, direction):
        super().__init__()
        self.direction = direction
        self.progress = 1.0

    def draw(self, painter):
        painter.save()
        painter.setOpacity(self.progress)
        offset = self.direction * (1.0 - self.progress)
        painter.translate(offset.x(), offset.y())
        self.drawSource(painter)
        painter.restore()


class _DepartingTitle(QWidget):
    """Only a small piece of chrome is retained after its layout closes."""

    def __init__(self, host, source, direction):
        super().__init__(host)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        rect = QRect(0, 0, min(240, source.width()), min(48, source.height()))
        self.snapshot = source.grab(rect)
        self.anchor = source.mapTo(host, QPoint())
        self.direction = direction
        self.progress = 1.0
        self.resize(rect.size())

    def set_progress(self, value):
        self.progress = value
        self.move(self.anchor + self.direction * (1.0 - value))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setOpacity(self.progress)
        painter.drawPixmap(0, 0, self.snapshot)


class ChromeTransition(QObject):
    """Slide a live title into place, or let its outgoing copy retire at the edge."""

    def __init__(self, host, direction):
        super().__init__(host)
        self.host = host
        self.direction = direction
        self.travel = motion.SpringValue(self, self._advance)
        self._source = None
        self._destination = None
        self._effect = None
        self._outgoing = None
        host.installEventFilter(self)

    def _clear(self):
        if self._effect is not None:
            self._source.setGraphicsEffect(None)
            self._effect = None
        if self._outgoing is not None:
            self._outgoing.hide()
            self._outgoing.deleteLater()
            self._outgoing = None
        self._source = None

    def _advance(self, value):
        value = max(0.0, min(1.0, value))
        if self._effect is not None:
            self._effect.progress = value
            self._effect.update()
        if self._outgoing is not None:
            self._outgoing.set_progress(value)
        if value == self._destination and value == self.travel.target:
            self._clear()

    def switch(self, source, visible, layout):
        if not self.host.isVisible() or motion.reduced_motion() or source is None:
            self.cancel()
            layout()
            return
        running = self._source is source
        self._clear()
        if not running:
            self.travel.snap(float(not visible))
        self._destination = float(visible)
        self._source = source
        if not visible and source.isVisible():
            self._outgoing = _DepartingTitle(self.host, source, self.direction)
            self._outgoing.set_progress(self.travel.value)
        layout()
        if visible and source.isVisible() and source.graphicsEffect() is None:
            self._effect = _SlidingTitle(self.direction)
            self._effect.progress = self.travel.value
            source.setGraphicsEffect(self._effect)
        elif self._outgoing is not None:
            self._outgoing.show()
            self._outgoing.raise_()
        else:
            self.cancel()
            return
        self.travel.move_to(float(visible))

    def cancel(self):
        self.travel.stop()
        self._clear()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Hide:
            self.cancel()
        return False

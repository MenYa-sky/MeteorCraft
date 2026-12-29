"""Local button rendering and the traveling background of segmented controls."""
from PyQt6 import sip
from PyQt6.QtCore import QEasingCurve, QEvent, QObject, QSize, Qt, QVariantAnimation
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtWidgets import (
    QAbstractButton, QDialogButtonBox, QFrame, QPushButton, QStyle, QStyleOptionButton, QStyleOptionToolButton, QToolButton,
)

from .motion import SpringValue, reduced_motion
from .press_ripple import ACTIVATION_KEYS, ripple_for


def _repolish(button):
    button.style().unpolish(button)
    button.style().polish(button)
    button.update()


class _SegmentSlide(QFrame):
    """Move a single surface behind the native, stationary option labels."""

    def __init__(self, bar):
        super().__init__(bar)
        self.setObjectName("motionSegmentSurface")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.left = SpringValue(self, self._place)
        self.right = SpringValue(self, self._place)
        self.destination = self.previous = None
        self.configuring = False
        self.hide()

    def remember(self, button):
        self.previous = next((b for b in button.group().buttons()
                              if b.parentWidget() is self.parentWidget() and b.isChecked()), None)

    def go(self, button):
        previous, self.previous = self.previous, None
        if (not button.isChecked() or previous is None or previous is button or
                not button.isVisible() or reduced_motion()):
            return
        self.configuring = True
        if self.destination is None:
            self.left.snap(previous.x())
            self.right.snap(previous.x() + previous.width())
        else:
            self._restore_button()
        self.destination = button
        self.setProperty("themeChoice", button.property("role") == "themeChoice")
        _repolish(self)
        button.setProperty("motionSliding", True)
        _repolish(button)
        self.lower()
        self.show()
        self.left.move_to(button.x())
        self.right.move_to(button.x() + button.width())
        self.configuring = False
        self._place()

    def _restore_button(self):
        button = self.destination
        self.destination = None
        if button is not None and not sip.isdeleted(button):
            button.setProperty("motionSliding", None)
            _repolish(button)

    def finish(self):
        self.left.stop()
        self.right.stop()
        self._restore_button()
        self.hide()

    def _place(self, value=None):
        button = self.destination
        if self.configuring or button is None:
            return
        if (sip.isdeleted(button) or not button.isVisible() or not button.isChecked()
                or button.x() != self.left.target or button.x() + button.width() != self.right.target
                or all(abs(edge.value - edge.target) < .35 and abs(edge.velocity) < 16
                       for edge in (self.left, self.right))):
            self.finish()
            return
        left = round(self.left.value)
        self.setGeometry(left, button.y(), max(1, round(self.right.value) - left), button.height())


class _ButtonSurface(QObject):
    """Blend two small Qt style drawings only while the pointer state changes."""

    def __init__(self, button):
        super().__init__(button)
        self.button = button
        self.state = self._pointer_state()
        self.first = self.last = None
        self.signature = None
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.valueChanged.connect(lambda value: button.update())
        self.animation.finished.connect(self.finish)
        self.slide = None
        if button.property("role") in ("panoramaMode", "themeChoice", "materialPurpose") and button.group():
            bar = button.parentWidget()
            self.slide = getattr(bar, "_motion_segment", None)
            if self.slide is None:
                self.slide = bar._motion_segment = _SegmentSlide(bar)
            button.pressed.connect(lambda: self.slide.remember(button))
            button.clicked.connect(lambda: self.slide.go(button))
        button.pressed.connect(lambda: self.change("pressed"))
        button.released.connect(lambda: self.change(self._pointer_state()))
        button.installEventFilter(self)

    def _pointer_state(self):
        return "hover" if self.button.underMouse() or self.button.property("rowHover") else "idle"

    def _signature(self):
        button = self.button
        return (button.text(), button.icon().cacheKey(), button.isChecked(), button.property("motionSliding"),
                button.hasFocus(), button.property("keyboardFocus"), button.size())

    def _draw(self, painter, state):
        # Paint with the production style. It owns borders, icons, menu arrows,
        # padding and keyboard focus. No window, widget, or canvas is captured.
        button = self.button
        tool = isinstance(button, QToolButton)
        option = QStyleOptionToolButton() if tool else QStyleOptionButton()
        button.initStyleOption(option)
        option.state &= ~(QStyle.StateFlag.State_MouseOver | QStyle.StateFlag.State_Sunken)
        if state != "idle":
            option.state |= QStyle.StateFlag.State_MouseOver
        if state == "pressed":
            option.state |= QStyle.StateFlag.State_Sunken
        if tool:
            button.style().drawComplexControl(QStyle.ComplexControl.CC_ToolButton, option, painter, button)
        else:
            button.style().drawControl(QStyle.ControlElement.CE_PushButton, option, painter, button)

    def _render(self, state):
        button = self.button
        ratio = button.devicePixelRatioF()
        size = QSize(round(button.width() * ratio), round(button.height() * ratio))
        image = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        self._draw(painter, state)
        painter.end()
        return image

    def _blend(self):
        progress = self.animation.currentValue() or 0.0
        mixed = self.first.copy()
        painter = QPainter(mixed)
        # Source with partial coverage interpolates premultiplied RGBA, including
        # the edges of translucent tool buttons in both directions.
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.setOpacity(progress)
        painter.drawImage(0, 0, self.last)
        painter.end()
        return mixed

    def change(self, state):
        if state == self.state:
            return
        button = self.button
        previous, self.state = self.state, state
        if not button.isVisible() or not button.isEnabled() or reduced_motion():
            self.finish()
            return
        signature = self._signature()
        first = self._blend() if self.first is not None and self.signature == signature else self._render(previous)
        self.animation.stop()
        self.first, self.last = first, self._render(state)
        self.signature = signature
        self.animation.setEasingCurve(QEasingCurve.Type.OutQuad if state == "pressed" else QEasingCurve.Type.InOutSine)
        self.animation.setDuration({"pressed": 65, "hover": 160, "idle": 190}[state])
        self.animation.start()
        button.update()

    def finish(self):
        self.animation.stop()
        self.first = self.last = None
        self.button.update()

    def eventFilter(self, button, event):
        kind = event.type()
        if kind in (QEvent.Type.Hide, QEvent.Type.Resize, QEvent.Type.EnabledChange,
                    QEvent.Type.PaletteChange, QEvent.Type.StyleChange, QEvent.Type.FontChange):
            if self.first is not None:
                self.finish()
            if self.slide is not None and self.slide.destination is button and kind in (
                    QEvent.Type.Hide, QEvent.Type.Resize, QEvent.Type.EnabledChange):
                self.slide.finish()
            self.state = self._pointer_state()
        elif kind == QEvent.Type.Enter:
            self.change("pressed" if button.isDown() else "hover")
        elif kind == QEvent.Type.Leave:
            self.change("hover" if button.property("rowHover") else "idle")
        elif kind == QEvent.Type.DynamicPropertyChange and event.propertyName() == b"rowHover":
            self.change("pressed" if button.isDown() else self._pointer_state())
        elif kind == QEvent.Type.Paint:
            if self.first is not None and self.signature != self._signature():
                self.finish()
            if self.first is not None:
                painter = QPainter(button)
                painter.drawImage(0, 0, self._blend())
                painter.end()
                return True
            if button.property("rowHover") and button.isEnabled() and not button.underMouse():
                painter = QPainter(button)
                self._draw(painter, self.state)
                painter.end()
                return True
        return False


class ControlMotionInstaller(QObject):
    """Enroll application buttons as they appear, including late-created dialogs."""

    def eventFilter(self, widget, event):
        kind = event.type()
        if kind not in (QEvent.Type.Show, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.KeyPress):
            return False
        if not isinstance(widget, QAbstractButton):
            return False
        if not sip.ispycreated(widget):
            box = widget.parentWidget()
            if not isinstance(box, QDialogButtonBox):
                return False
            if kind == QEvent.Type.Show:
                # Qt owns standard buttons. Keep their Python wrappers (and
                # motion filters) alive with the box, even across cyclic GC.
                box._motion_buttons = box.buttons()
        if (kind == QEvent.Type.Show and isinstance(widget, (QPushButton, QToolButton))
                and widget.property("role") != "nav" and not hasattr(widget, "_motion_surface")):
            widget._motion_surface = _ButtonSurface(widget)
        elif widget.isVisible() and widget.isEnabled():
            if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
                if event.button() == Qt.MouseButton.LeftButton and widget.hitButton(event.pos()):
                    ripple_for(widget).start(event.pos())
            elif kind == QEvent.Type.KeyPress and not event.isAutoRepeat() and event.key() in ACTIVATION_KEYS:
                ripple_for(widget).keyboard_armed = True
        return False

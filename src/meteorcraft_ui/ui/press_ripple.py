"""Local press highlights for buttons, including the native Windows caption."""
from math import hypot

from PyQt6.QtCore import QEasingCurve, QEvent, QPointF, QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QRadialGradient
from PyQt6.QtWidgets import QApplication, QWidget

from .motion import reduced_motion
from .theme import TOKENS

ACTIVATION_KEYS = (Qt.Key.Key_Space, Qt.Key.Key_Select, Qt.Key.Key_Enter, Qt.Key.Key_Return)


class _PressRipple(QWidget):
    def __init__(self, button):
        card = button.findChild(QWidget, "homeTileSurface", Qt.FindChildOption.FindDirectChildrenOnly)
        surface = card if card is not None else button
        super().__init__(surface)
        self.button = button
        self.corner = button.property("rippleRadius")
        if self.corner is None:
            self.corner = TOKENS["radius_panel" if card is not None else "radius_control"]
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.keyboard_armed = False
        self.static = False
        self.origin = QPointF()
        self.brighten = self._animation(110, QEasingCurve.Type.OutCubic)
        self.fade = self._animation(165, QEasingCurve.Type.InOutSine)
        self.brighten.finished.connect(self._press_settled)
        self.fade.finished.connect(self.hide)
        button.pressed.connect(self._key_press)
        button.released.connect(self.release)
        button.installEventFilter(self)
        self.hide()

    def _animation(self, duration, curve):
        animation = QVariantAnimation(self)
        animation.setStartValue(0.)
        animation.setEndValue(1.)
        animation.setDuration(duration)
        animation.setEasingCurve(curve)
        animation.valueChanged.connect(lambda _: self.update())
        return animation

    def _key_press(self):
        if self.keyboard_armed:
            self.start(self.button.rect().center())

    def start(self, point):
        self.keyboard_armed = False
        self.brighten.stop()
        self.fade.stop()
        self.fade.setCurrentTime(0)
        self.static = reduced_motion()
        surface = self.parentWidget()
        self.setGeometry(surface.rect())
        self.origin = QPointF(surface.mapFrom(self.button, point) if surface is not self.button else point)
        self.show()
        self.raise_()
        if not self.static:
            self.brighten.start()
        self.update()

    def release(self):
        self.keyboard_armed = False
        if self.isHidden():
            return
        if self.static:
            self.hide()
        elif self.fade.state() != self.fade.State.Running:
            self.fade.start()

    def _press_settled(self):
        # A popup can take the grab before the initiating button sees a release.
        if not self.button.isDown() or QApplication.activePopupWidget() is not None:
            self.release()

    def eventFilter(self, button, event):
        kind = event.type()
        if kind in (QEvent.Type.Hide, QEvent.Type.WindowDeactivate) or (kind == QEvent.Type.EnabledChange and not button.isEnabled()):
            self.keyboard_armed = False
            self.hide()
        elif kind == QEvent.Type.Resize and not self.isHidden():
            self.setGeometry(self.parentWidget().rect())
        elif ((kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton)
              or (kind == QEvent.Type.KeyRelease and not event.isAutoRepeat() and event.key() in ACTIVATION_KEYS)):
            self.release()
        return False

    def hideEvent(self, event):
        self.brighten.stop()
        self.fade.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        light = QApplication.instance().property("meteorcraftTheme") == "light"
        bounds = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if bounds.isEmpty():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(bounds, self.corner, self.corner)
        painter.setClipPath(path)
        if not self.static:
            painter.setOpacity((.4 + .6 * self.brighten.currentValue()) * (1. - self.fade.currentValue()))
        dx = max(self.origin.x(), self.width() - self.origin.x())
        dy = max(self.origin.y(), self.height() - self.origin.y())
        # Keep the footprint stationary. The gentle falloff ends beyond the
        # farthest corner so no circular front travels across text or icons.
        glow = QRadialGradient(self.origin, 1.15 * hypot(dx, dy))
        peak = 46 if light else 27
        for distance in (0., .25, .5, .75, 1.):
            weight = 1 - distance * distance * (3 - 2 * distance)
            glow.setColorAt(distance, QColor(255, 251, 243, round(peak * weight)))
        painter.fillRect(bounds, glow)


def ripple_for(button):
    effect = getattr(button, "_press_ripple", None)
    if effect is None:
        effect = button._press_ripple = _PressRipple(button)
    return effect

"""Small, interruptible animations for desktop controls."""
import ctypes
from functools import lru_cache
import math
import sys
from time import monotonic

from PyQt5.QtCore import QEasingCurve, QEvent, QObject, QRectF, Qt, QTimer, QVariantAnimation
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import QApplication, QGraphicsDropShadowEffect, QWidget

from .theme import TOKENS

HOVER_SETTLE_MS = 210

_preference_expires = 0.0
_system_reduced = False


@lru_cache(maxsize=1)
def _mac_motion_reader():
    # Qt loads AppKit on Cocoa. Load it explicitly for headless Qt sessions, too.
    ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    pointer = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = pointer
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = pointer
    send_object = ctypes.CFUNCTYPE(pointer, pointer, pointer)(("objc_msgSend", objc))
    send_bool = ctypes.CFUNCTYPE(ctypes.c_bool, pointer, pointer)(("objc_msgSend", objc))
    workspace = send_object(objc.objc_getClass(b"NSWorkspace"), objc.sel_registerName(b"sharedWorkspace"))
    selector = objc.sel_registerName(b"accessibilityDisplayShouldReduceMotion")
    return lambda: bool(send_bool(workspace, selector))


def reduced_motion():
    """Follow the system animation preference, including changes during a session."""
    global _preference_expires, _system_reduced
    app = QApplication.instance()
    override = app.property("meteorcraftReducedMotion") if app is not None else None
    if override is not None:
        return bool(override)
    if sys.platform not in ("darwin", "win32"):
        return False
    now = monotonic()
    if now < _preference_expires:
        return _system_reduced
    try:
        if sys.platform == "darwin":
            _system_reduced = _mac_motion_reader()()
        else:
            enabled = ctypes.c_int()
            ok = ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0)
            _system_reduced = not (ok and enabled.value)
    except (AttributeError, OSError):
        _system_reduced = True
    _preference_expires = now + 0.5
    return _system_reduced


class SpringValue(QObject):
    """Critically damped scalar. Retargeting preserves position and velocity."""

    def __init__(self, owner, update, initial=0.0, *, settle_ms=210):
        super().__init__(owner)
        self.value = self.target = float(initial)
        self.velocity = 0.0
        self._update = update
        self._omega = 7.0 / (max(1, settle_ms) / 1000)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._advance)
        self._last = 0.0
        self._epsilon = 0.001

    def stop(self):
        self._timer.stop()
        self.velocity = 0.0
        self.target = self.value

    def snap(self, value):
        self.stop()
        self.value = self.target = float(value)
        self._update(self.value)

    def move_to(self, value):
        value = float(value)
        if reduced_motion():
            self.snap(value)
            return
        if value == self.target:
            return
        self.target = value
        self._epsilon = max(0.0001, abs(self.value - value) * 0.006)
        self._last = monotonic()
        self._timer.start()

    def _advance(self):
        now = monotonic()
        dt = now - self._last
        self._last = now
        distance = self.value - self.target
        rate = self.velocity + self._omega * distance
        decay = math.exp(-self._omega * dt)
        remaining = (distance + rate * dt) * decay
        self.velocity = (self.velocity - self._omega * rate * dt) * decay
        if distance * remaining < 0 or (
                abs(remaining) <= self._epsilon and abs(self.velocity) <= self._omega * self._epsilon):
            self.snap(self.target)
        else:
            self.value = self.target + remaining
            self._update(self.value)


class _Accent(QWidget):
    """A short overlay on a label, button or tool strip; never samples its pixels."""

    def __init__(self, host):
        super().__init__(host)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        self.animation.valueChanged.connect(lambda value: self.update())
        self.animation.finished.connect(self.hide)
        self.entering = False
        self.error = False
        host.installEventFilter(self)

    def play(self, entering, error):
        host = self.parentWidget()
        self.animation.stop()
        self.entering = entering
        self.error = error
        # The decoration stays small even when the caller supplies a whole toolbar.
        width = min(host.width(), 192)
        height = min(host.height(), 42)
        self.setGeometry(0, (host.height() - height) // 2, width, height)
        self.show()
        self.raise_()
        self.animation.setDuration(180 if entering else 230)
        self.animation.start()

    def hideEvent(self, event):
        self.animation.stop()
        self.hide()  # Do not reappear when a previously hidden page returns.
        super().hideEvent(event)

    def eventFilter(self, host, event):
        if event.type() == QEvent.Resize or (event.type() == QEvent.EnabledChange and not host.isEnabled()):
            self.hide()
        return False

    def paintEvent(self, event):
        progress = self.animation.currentValue() or 0.0
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        ink = QColor(TOKENS["st_err" if self.error else "accent_outline"])
        painter.setOpacity(1.0 - progress)
        if self.entering:
            ink.setAlpha(155)
            painter.setPen(QPen(ink, 2, Qt.SolidLine, Qt.RoundCap))
            x = 2 + (1 - progress) * 4
            painter.drawLine(int(x), int(rect.center().y() - min(8, rect.height()/3)),
                             int(x), int(rect.center().y() + min(8, rect.height()/3)))
        else:
            ink.setAlpha(130)
            painter.setPen(QPen(ink, 1))
            fill = QColor(ink)
            fill.setAlpha(30)
            painter.setBrush(fill)
            painter.drawRoundedRect(rect, 6, 6)


def _accent(widget, entering, error=False):
    if widget is None:
        return
    effect = getattr(widget, "_motion_accent", None)
    if not widget.isVisible() or reduced_motion():
        if effect is not None:
            effect.hide()
        return
    if effect is None:
        effect = widget._motion_accent = _Accent(widget)
    effect.play(entering, error)


def reveal(widget):
    _accent(widget, True)


def highlight(widget, *, error=False):
    _accent(widget, False, error)


class PanelEntranceShadow(QGraphicsDropShadowEffect):
    """Use the purpose chooser's existing shadow pass to scale its opening."""

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.scale = 1.0
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.985)
        self.animation.setEndValue(1.0)
        self.animation.setDuration(175)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        self.animation.valueChanged.connect(self._scale)

    def _scale(self, value):
        self.scale = value
        self.update()

    def play(self):
        self.animation.stop()
        if reduced_motion():
            self._scale(1.0)
        else:
            self._scale(0.985)
            self.animation.start()

    def finish(self):
        self.animation.stop()
        self._scale(1.0)

    def draw(self, painter):
        if self.scale == 1.0:
            return super().draw(painter)
        center = QRectF(self.host.rect()).center()
        painter.save()
        painter.translate(center)
        painter.scale(self.scale, self.scale)
        painter.translate(-center)
        super().draw(painter)
        painter.restore()

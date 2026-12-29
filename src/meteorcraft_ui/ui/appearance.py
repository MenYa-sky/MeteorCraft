"""Desktop appearance preference and the transition between workspace palettes."""

from PyQt6.QtCore import QEasingCurve, QSettings, Qt, QVariantAnimation
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QApplication, QWidget

from meteor_align.storage import settings_home
from .motion import reduced_motion
from .theme import apply_theme
from .widgets import refresh_glyphs


def _settings():
    return QSettings(str(settings_home() / "appearance.ini"), QSettings.Format.IniFormat)


def saved_theme():
    return "light" if _settings().value("theme") == "light" else "dark"


class _ThemeFade(QWidget):
    """Fade the previous client area over the live, newly themed widgets."""

    def __init__(self, host, snapshot):
        super().__init__(host)
        self.snapshot = snapshot
        self.opacity = 1.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setGeometry(host.rect())
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(260)
        self.animation.setStartValue(1.0)
        self.animation.setEndValue(0.0)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutSine)
        self.animation.valueChanged.connect(self._advance)
        self.animation.finished.connect(self.close)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

    def _advance(self, value):
        self.opacity = value
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setOpacity(self.opacity)
        painter.drawPixmap(0, 0, self.snapshot)


def change_theme(window, mode):
    app = QApplication.instance()
    if mode not in ("light", "dark") or mode == app.property("meteorcraftTheme"):
        return
    settings = _settings()
    settings.setValue("theme", mode)
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise OSError("无法保存主题设置。")

    host = window.centralWidget()
    # On a quick second change, grab the visible mixture before retiring the first fade.
    snapshot = host.grab() if host.isVisible() and not reduced_motion() else None
    for earlier in host.findChildren(_ThemeFade, options=Qt.FindChildOption.FindDirectChildrenOnly):
        earlier.close()
    fade = _ThemeFade(host, snapshot) if snapshot is not None else None
    if fade is not None:
        fade.show()
        fade.raise_()
    apply_theme(app, mode)
    refresh_glyphs(window)
    if fade is not None:
        fade.animation.start()

"""MeteorCraft V2.1 color adaptation for Qt chrome and explicit drawing roles."""

from functools import lru_cache
import re

from PyQt6.QtCore import QEvent, QObject, QSize
from PyQt6.QtGui import QColor, QIcon, QIconEngine, QPalette
from PyQt6.QtWidgets import QApplication, QDialog, QFileDialog, QLabel, QWidget


_SOURCE_SHEET = "_meteorcraftSourceSheet82"
_RENDERED_SHEET = "_meteorcraftRenderedSheet82"
_FIXED_SHEET = "meteorcraftKeepColors"
_LABEL_ICON = "_meteorcraftLabelIcon82"
_LABEL_ICON_SIZE = "_meteorcraftLabelIconSize82"

# The light surfaces follow the neutral scale used in 1.3.1. V2.1's coral
# accent remains in fills and is darkened for thin outlines and light-surface ink.
_SURFACES = {
    "#101113": "#c9cbcf",
    "#151618": "#dedfe2",
    "#161719": "#f1f1f1",
    "#17181a": "#ffffff",
    "#18191b": "#fdfdfd",
    "#1a1b1d": "#f1f1f1",
    "#1d1e20": "#eeeeef",
    "#1e1f21": "#f1f1f1",
    "#202123": "#f6f6f6",
    "#212224": "#ffffff",
    "#232426": "#fafafa",
    "#242527": "#ececee",
    "#242528": "#f6f6f6",
    "#252628": "#f5f5f5",
    "#262729": "#eaeaea",
    "#27282a": "#ebebec",
    "#27282b": "#fafafa",
    "#292a2d": "#e8e8ea",
    "#343639": "#e2e3e5",
    "#393b3f": "#dce3ed",
    "#424347": "#d2ddec",
    "#434547": "#dbe5f2",
    "#494b50": "#ccd8e8",
}
_STATUS = (
    ("#285e38", "#dceee2"),  # Success and enabled
    ("#005774", "#dceaf3"),  # Running and information
    ("#754700", "#f7e8c9"),  # Warning and pending
    ("#a12630", "#f5dee0"),  # Error and rejected
    ("#503e94", "#e9e3f5"),  # Review
)

_QUOTED = r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' '''.rstrip()
_QSS_DECLARATION = re.compile(
    rf"{_QUOTED}|/\*[\s\S]*?\*/"
    r"|(?:(?<=;)|(?<={)|\A)(?P<key>\s*(?:background(?:-color)?|"
    r"(?:selection-)?color|selection-background-color|alternate-background-color|"
    r"(?:border|outline)(?:-(?:left|right|top|bottom))?(?:-color)?)\s*:\s*)"
    r"(?P<value>[^;{}]*)",
    re.IGNORECASE,
)
_QSS_COLOR = re.compile(
    rf"{_QUOTED}|/\*[\s\S]*?\*/|url\([^)]*\)"
    r"|(?<![-\w#])(?P<color>\#[0-9a-f]{8}\b|\#[0-9a-f]{6}\b|\#[0-9a-f]{3}\b|white\b|black\b)",
    re.IGNORECASE,
)


def current_theme(app=None):
    app = app if app is not None else QApplication.instance()
    return "light" if app is not None and app.property("meteorcraftTheme") == "light" else "dark"


def _gray(level):
    return QColor(level, level, level)


def _neutral(source, role):
    r, g, b = source.red(), source.green(), source.blue()
    level = round(0.2126 * r + 0.7152 * g + 0.0722 * b)
    if role == "surface":
        explicit = _SURFACES.get(source.name())
        if explicit:
            return QColor(explicit)
        # Keep controls, selected backgrounds, and bright slider thumbs distinct.
        if level >= 100:
            return _gray(round(170 - (level - 100) * 0.60))
        return _gray(round(250 - max(0, level - 27) * 0.92))
    if role == "border":
        return _gray(round(213 - max(0, level - 18) * 0.56))
    if level < 49:
        # Dark ink on the coral primary action and dark check mark on its light face.
        return source
    return _gray(round(119 - max(0, level - 100) * 0.58))


def _chromatic(source, role):
    hue, saturation, value, _ = source.getHsv()
    if (hue <= 16 or hue >= 350) and saturation >= 79 and source.green() > source.blue() + 10:
        if role == "surface":
            return source if value > 215 and saturation > 114 else QColor("#f5e1dd")
        return QColor("#a33427")
    if 17 <= hue < 68:
        ink, surface = _STATUS[2]
        if role == "surface" and value > 185:
            return source
    elif 68 <= hue < 167:
        ink, surface = _STATUS[0]
    elif 167 <= hue < 252:
        ink, surface = _STATUS[1]
    elif 252 <= hue < 335:
        ink, surface = _STATUS[4]
    else:
        ink, surface = _STATUS[3]
    if role == "surface":
        return QColor(surface) if value < 185 else source
    return QColor(ink)


@lru_cache(maxsize=1024)
def _light_argb(argb, role):
    source = QColor.fromRgba(argb)
    channels = source.red(), source.green(), source.blue()
    if role == "on_accent":
        mapped = QColor("#2d1512")
    elif max(channels) - min(channels) <= 22:
        mapped = _neutral(source, role)
    else:
        mapped = _chromatic(source, role)
    mapped.setAlpha(source.alpha())
    return mapped.rgba()


def theme_color(value, role="ink"):
    """Resolve chrome ink, surface, border, accent or on_accent for custom painting.

    Call at paint time. Image pixels, photo frames, guides, and overlay colors
    keep using QColor directly, even when a chrome swatch uses the same literal.
    """
    source = QColor(value)
    if current_theme() == "dark" or not source.isValid():
        return source
    return QColor.fromRgba(_light_argb(source.rgba(), role))


@lru_cache(maxsize=512)
def light_stylesheet(stylesheet):
    """Adapt color declarations while preserving Qt selectors and size metrics."""
    def translate_declaration(match):
        key = match.group("key")
        if key is None:
            return match.group()
        property_name = key.strip().rstrip(":").strip().lower()
        if "background" in property_name:
            role = "surface"
        elif property_name.startswith(("border", "outline")):
            role = "border"
        else:
            role = "ink"

        def translate_color(color_match):
            token = color_match.group("color")
            if token is None:
                return color_match.group()
            color = QColor(token)
            if not color.isValid():
                return token
            result = QColor.fromRgba(_light_argb(color.rgba(), role))
            color_format = QColor.NameFormat.HexArgb if len(token) == 9 else QColor.NameFormat.HexRgb
            return result.name(color_format)

        return key + _QSS_COLOR.sub(translate_color, match.group("value"))

    return _QSS_DECLARATION.sub(translate_declaration, stylesheet)


def _light_palette(base):
    palette = QPalette(base)
    role = QPalette.ColorRole
    for item, color in (
        (role.Window, "#f1f1f1"), (role.Base, "#ffffff"),
        (role.AlternateBase, "#f6f6f6"), (role.Button, "#eaeaea"),
        (role.WindowText, "#242424"), (role.Text, "#242424"),
        (role.ButtonText, "#242424"), (role.PlaceholderText, "#626262"),
        (role.Highlight, "#d2ddec"), (role.HighlightedText, "#242424"),
        (role.Accent, "#a33427"), (role.ToolTipBase, "#fafafa"),
        (role.ToolTipText, "#242424"), (role.Link, "#005774"),
        (role.LinkVisited, "#503e94"),
    ):
        palette.setColor(item, QColor(color))
    for item in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, item, QColor("#757575"))
    return palette


class _Theme(QObject):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.dark_palette = None
        self.updating = False

    def eventFilter(self, widget, event):
        if (event.type()==QEvent.Type.Show and isinstance(widget,QDialog)
                and not isinstance(widget,QFileDialog) and self.app.platformName()=="windows"):
            # Match the non-client caption to the current palette. Older Windows
            # releases may ignore immersive dark mode; keep native controls.
            import ctypes
            dark=ctypes.c_int(current_theme(self.app)=="dark")
            try:
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    ctypes.c_void_p(int(widget.winId())),20,ctypes.byref(dark),ctypes.sizeof(dark))
            except (AttributeError,OSError):
                pass
        if (not self.updating
                and event.type() in (QEvent.Type.StyleChange, QEvent.Type.Polish, QEvent.Type.Show)
                and isinstance(widget, QWidget) and current_theme(self.app) == "light"):
            self.updating = True
            try:
                self.update_sheet(widget, light=True)
            finally:
                self.updating = False
        return False

    @staticmethod
    def update_sheet(widget, light):
        current = widget.styleSheet()
        original = widget.property(_SOURCE_SHEET)
        rendered = widget.property(_RENDERED_SHEET)
        if current != rendered:
            # Some existing widgets extend their current local stylesheet.
            if rendered and current.startswith(rendered):
                original += current[len(rendered):]
            else:
                original = current
        if not original and not current:
            return
        mapped = light_stylesheet(original) if light and not widget.property(_FIXED_SHEET) else original
        if mapped != original:
            widget.setProperty(_SOURCE_SHEET, original)
            widget.setProperty(_RENDERED_SHEET, mapped)
        else:
            if rendered is not None:
                widget.setProperty(_RENDERED_SHEET, None)
                widget.setProperty(_SOURCE_SHEET, None)
        if mapped != current:
            widget.setStyleSheet(mapped)

    def apply(self, mode):
        if current_theme(self.app) == mode:
            return
        self.updating = True
        try:
            self.app.setProperty("meteorcraftTheme", mode)
            if mode == "light":
                self.dark_palette = self.app.palette()
                self.app.setPalette(_light_palette(self.dark_palette))
            elif self.dark_palette is not None:
                self.app.setPalette(self.dark_palette)
            for widget in self.app.allWidgets():
                self.update_sheet(widget, mode == "light")
                if isinstance(widget, QLabel):
                    icon = widget.property(_LABEL_ICON)
                    if isinstance(icon, QIcon):
                        _refresh_label_icon(widget, icon, widget.property(_LABEL_ICON_SIZE))
                widget.update()
        finally:
            self.updating = False


def install_theme(app, mode="dark"):
    """Install once after choosing QApplication's normal Qt style."""
    if not hasattr(app, "_meteorcraft_theme82"):
        controller = _Theme(app)
        app._meteorcraft_theme82 = controller
        app.setProperty("meteorcraftTheme", "dark")
        app.installEventFilter(controller)
    apply_theme(app, mode)


def apply_theme(app, mode):
    """Change application chrome in place without rebuilding workspaces."""
    if not hasattr(app, "_meteorcraft_theme82"):
        install_theme(app, mode)
        return
    app._meteorcraft_theme82.apply("light" if mode == "light" else "dark")


class _ThemeIcon(QIconEngine):
    def __init__(self, render, name, size, color):
        super().__init__()
        self.render = render
        self.name = name
        self.size = size
        self.color = color

    def _icon(self):
        color = self.color
        if current_theme() == "light":
            color = theme_color(color).name()
        return self.render(self.name, self.size, color)

    def clone(self):
        return _ThemeIcon(self.render, self.name, self.size, self.color)

    def actualSize(self, size, mode, state):
        return self._icon().actualSize(size, mode, state)

    def paint(self, painter, rect, mode, state):
        self._icon().paint(painter, rect, mode=mode, state=state)

    def pixmap(self, size, mode, state):
        return self._icon().pixmap(size, mode, state)

    def scaledPixmap(self, size, mode, state, scale):
        return self._icon().pixmap(size, scale, mode, state)


@lru_cache(maxsize=256)
def themed_icon(render, name, size, color):
    """Wrap the existing icon renderer; only these UI glyphs follow the theme."""
    return QIcon(_ThemeIcon(render, name, size, color))


def _refresh_label_icon(label, icon, size):
    label.setPixmap(icon.pixmap(QSize(size, size)))


def set_label_icon(label, icon, size):
    """Keep a QLabel's standalone glyph responsive to theme changes."""
    label.setProperty(_LABEL_ICON, icon)
    label.setProperty(_LABEL_ICON_SIZE, size)
    _refresh_label_icon(label, icon, size)

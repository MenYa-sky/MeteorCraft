"""Shared Qt Widgets and vector artwork for the workspace."""

from math import ceil
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QByteArray, QEvent, QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import (
    QAbstractButton, QApplication, QFrame, QHBoxLayout,
    QLabel, QPushButton, QScrollArea, QSizePolicy, QStyle, QStyleOption, QStyleOptionToolButton, QToolButton,
    QVBoxLayout, QWidget,
)

from .theme import TOKENS
from . import motion
from .home_motion import HomeCardShadow


BRAND_ASSET = Path(__file__).resolve().parents[1] / "assets" / "meteorcraft-icon.svg"

GLYPHS = {
    "undo": '<path d="m9 5-5 5 5 5M4 10h9a7 7 0 0 1 7 7v2" stroke-linecap="round" stroke-linejoin="round"/>',
    "redo": '<path d="m15 5 5 5-5 5m5-5h-9a7 7 0 0 0-7 7v2" stroke-linecap="round" stroke-linejoin="round"/>',
    "home": '<path d="m3 10 9-7 9 7M5 9v11h5v-6h4v6h5V9" stroke-linecap="round" stroke-linejoin="round"/>',
    "new": '<path d="M12 5v14M5 12h14" stroke-linecap="round"/>',
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "materials": '<rect x="3" y="7" width="15" height="13" rx="2.5"/><path d="M7 4h12a2 2 0 0 1 2 2v10M5.5 17l3.5-4 3 3 2-2 2 2"/>',
    "panorama": '<path d="M2.5 6.5c5 3 14 3 19 0v11c-5-3-14-3-19 0z" stroke-linejoin="round"/>',
    "meteors": '<path d="M3 20 15 8M9 19l6-6" stroke-linecap="round"/><circle cx="18" cy="6" r="2.5"/>',
    "ha": '<path d="M2 17h5l3-4 3 2 3-11 2 13h4" stroke-linecap="round" stroke-linejoin="round"/>',
    "export": '<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4" stroke-linecap="round" stroke-linejoin="round"/>',
    "appearance": '<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/>',
    "performance": ('<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4" rx=".5"/>'
                    '<path d="M9 3v3m6-3v3m-6 12v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3"/>'),
    "storage": '<rect x="4" y="7" width="16" height="10" rx="2"/><path d="M4 13h16m-5 2h2"/>',
    "info": '<circle cx="12" cy="12" r="8"/><path d="M12 11v5M12 8v1" stroke-linecap="round"/>',
    "settings": ('<path stroke-linejoin="round" d="M10 2h4l.6 2.7 1.6.9 2.6-.9 2 3.5-2 1.8v2l2 1.8-2 3.5-2.6-.8-1.6.9L14 21h-4l-.6-2.6-1.6-.9-2.6.8-2-3.5 2-1.8v-2l-2-1.8 2-3.5 2.6.9 1.6-.9z"/>'
                 '<circle cx="12" cy="11.6" r="3.1"/>'),
}


class WrappedLabel(QLabel):
    """Use the actual text width to reserve every wrapped line."""
    def _update_height(self):
        margins = self.contentsMargins()
        width = max(1, self.width() - margins.left() - margins.right())
        bounds = self.fontMetrics().boundingRect(
            QRect(0, 0, width, 100000), Qt.TextFlag.TextWordWrap, self.text(),
        )
        self.setFixedHeight(bounds.height() + margins.top() + margins.bottom() + 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_height()

    def setText(self, text):
        super().setText(text)
        self._update_height()


def label(text="", role=None, wrap=False):
    widget = WrappedLabel(text) if wrap else QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    if role:
        widget.setProperty("role", role)
    return widget


def frame(name):
    widget = QFrame()
    widget.setObjectName(name)
    return widget


def set_action_height(button):
    # Qt's application stylesheet reapplies its minimum height when the theme changes.
    button.setProperty("workspaceAction", True)
    button.setFixedHeight(TOKENS["action_height"])


class CanvasStage(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("stage")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(8, 6, 8, 8)
        self.body.setSpacing(0)


class PhotoStepper(QWidget):
    def __init__(self, step):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 4)
        row.setSpacing(6)
        self.previous = QPushButton("上一张")
        self.previous.clicked.connect(lambda: step(-1))
        self.position = label(role="caption")
        self.next = QPushButton("下一张")
        self.next.clicked.connect(lambda: step(1))
        self.filename = label(role="caption")
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status = label(role="caption")
        for control in (self.previous, self.position, self.next):
            row.addWidget(control)
        row.addSpacing(6)
        row.addWidget(self.filename, 1)
        row.addWidget(self.status)

    def set_photo(self, index, total, name, enabled, status=""):
        self.position.setText(f"{index + 1} / {total}")
        self.previous.setEnabled(enabled and index > 0)
        self.next.setEnabled(enabled and index + 1 < total)
        self.filename.setToolTip(name)
        self._fit_filename()
        self.status.setText(status)
        self.status.setVisible(bool(status))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_filename()

    def _fit_filename(self):
        self.filename.setText(self.filename.fontMetrics().elidedText(
            self.filename.toolTip(), Qt.TextElideMode.ElideMiddle, self.filename.width()))


class CanvasEmptyState(QFrame):
    def __init__(self, glyph, message=""):
        super().__init__()
        self.setObjectName("emptyCanvas")
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 12, 14, 12)
        box.setSpacing(8)
        box.addStretch(1)
        self.icon = label()
        bind_glyph(self.icon, glyph, 40, "text_tertiary")
        box.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignHCenter)
        self.hint = label(message, "muted", wrap=True)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.hint)
        box.addStretch(1)

    def add_action(self, button):
        button.setProperty("role", "subtle")
        box = self.layout()
        box.insertWidget(box.count() - 1, button, 0, Qt.AlignmentFlag.AlignHCenter)


def scroll_area(widget):
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(widget)
    widget.setAutoFillBackground(False)
    scroll.viewport().setAutoFillBackground(False)
    return scroll


def brand_pixmap(size):
    return QIcon(str(BRAND_ASSET)).pixmap(size, size)


def glyph_pixmap(key, size, token="text_secondary", stroke_width=1.5):
    color = TOKENS[token]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" color="{color}" stroke="{color}" stroke-width="{stroke_width}">{GLYPHS[key]}</svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    ratio = QApplication.instance().devicePixelRatio()
    pixels = round(size * ratio)
    pixmap = QPixmap(pixels, pixels)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def bind_glyph(widget, key, size, token="text_secondary", stroke_width=1.5, *, disabled_token=None):
    widget._meteorcraft_glyph = (key, size, token, stroke_width, disabled_token)
    _refresh_glyph(widget)


def _refresh_glyph(widget):
    glyph = getattr(widget, "_meteorcraft_glyph", None)
    if glyph is None:
        return
    key, size, token, stroke_width, disabled_token = glyph
    pixmap = glyph_pixmap(key, size, token, stroke_width)
    if isinstance(widget, QLabel):
        widget.setPixmap(pixmap)
    else:
        icon = QIcon(pixmap)
        if disabled_token:
            icon.addPixmap(glyph_pixmap(key, size, disabled_token, stroke_width), QIcon.Mode.Disabled)
        widget.setIcon(icon)


def refresh_glyphs(root):
    for widget in (root, *root.findChildren(QWidget)):
        _refresh_glyph(widget)


_BACKDROP_STRIP = 64
# Interleaved Gradient Noise provides aperiodic, high-frequency blue-noise-like
# dithering across the full canvas with zero tiling or dark-gray clumping.
_IGN_X = np.float32(0.06711056)
_IGN_Y = np.float32(0.00583715)
_IGN_SCALE = np.float32(52.9829189)
_IGN_MAX = np.float32(0.999999)


class HomeBackdrop(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._backdrop_key = None
        self._backdrop = QPixmap()
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    @staticmethod
    def _render_backdrop(width, height, ratio, glow, base):
        pixel_width, pixel_height = ceil(width * ratio), ceil(height * ratio)
        radius = max(width, height) * ratio * 0.58
        xs = np.arange(pixel_width, dtype=np.float32)
        ys = np.arange(pixel_height, dtype=np.float32)
        x2 = ((xs + 0.5 - width * ratio * 0.5) / radius) ** 2
        y2 = ((ys + 0.5 - height * ratio * 0.44) / radius) ** 2
        x_ign = xs * _IGN_X
        y_ign = ys * _IGN_Y
        # Combine channels with equal endpoints so neutral themes are rounded once.
        channels = {}
        for shift, start, end in zip((16, 8, 0), QColor(glow).getRgb(), QColor(base).getRgb()):
            channels[start, end] = channels.get((start, end), 0) | (1 << shift)
        image = QImage(pixel_width, pixel_height, QImage.Format.Format_RGB32)
        buffer = image.bits()
        buffer.setsize(image.sizeInBytes())
        pixels = np.frombuffer(buffer, dtype=np.uint32).reshape(pixel_height, pixel_width)

        for y in range(0, pixel_height, _BACKDROP_STRIP):
            rows = slice(y, y + _BACKDROP_STRIP)
            distance = y2[rows, None] + x2
            np.sqrt(distance, out=distance)
            np.minimum(distance, 1, out=distance)
            # Smoothstep joins the flat outer background with a zero slope.
            blend = distance * distance * (3 - 2 * distance)
            noise = np.mod(_IGN_SCALE * np.mod(y_ign[rows, None] + x_ign, np.float32(1.0)), np.float32(1.0))
            np.minimum(noise, _IGN_MAX, out=noise)
            block = pixels[rows]
            block.fill(0xff000000)
            for (start, end), mask in channels.items():
                shade = (start + (end - start) * blend + noise).astype(np.uint32)
                block |= shade * mask

        image.setDevicePixelRatio(ratio)
        return QPixmap.fromImage(image)

    def paintEvent(self, event):
        key = self.width(), self.height(), self.devicePixelRatioF(), TOKENS["bg_home_glow"], TOKENS["bg_base"]
        if key != self._backdrop_key:
            self._backdrop = self._render_backdrop(*key)
            self._backdrop_key = key
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._backdrop)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            self.update()


class _TileSurface(QFrame):
    """Blend the previous theme surface beneath the live text and glyphs."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("homeTileSurface")
        self._previous = None
        self.warmth = 0.0

    def remember_surface(self):
        ratio = self.devicePixelRatioF()
        surface = QPixmap(round(self.width() * ratio), round(self.height() * ratio))
        surface.setDevicePixelRatio(ratio)
        surface.fill(Qt.GlobalColor.transparent)
        option = QStyleOption()
        option.initFrom(self)
        painter = QPainter(surface)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, option, painter, self)
        painter.end()
        self._previous = surface

    def set_warmth(self, value):
        self.warmth = value
        if value == float(bool(self.property("active"))):
            self._previous = None
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._previous is not None:
            painter = QPainter(self)
            painter.setOpacity(1 - self.warmth if self.property("active") else self.warmth)
            painter.drawPixmap(0, 0, self._previous)


class HomeTile(QAbstractButton):
    glyph_size = 18

    def __init__(self, key, title, description, *, width=312, height=139, lift_on_focus=True):
        super().__init__()
        self._lift_on_focus = lift_on_focus
        self.setFixedSize(width, height)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(title)
        self.setAccessibleDescription(description)
        self.setText(title)
        primary = key == "new"

        self._card = _TileSurface(self)
        self._card.setProperty("primary", primary)
        self._card.setProperty("active", False)
        self._card.setProperty("focused", False)
        self._card.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._card.setGeometry(0, 3, width, height - 3)
        card_layout = QVBoxLayout(self._card)
        side = 22 if width >= 312 else 20
        card_layout.setContentsMargins(side, 20, side, 20)
        card_layout.setSpacing(3)
        icon_row = QHBoxLayout()
        icon = label()
        icon.setProperty("role", "homeGlyph")
        icon.setProperty("primary", primary)
        icon.setFixedSize(36, 36)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bind_glyph(icon, key, self.glyph_size, "on_accent" if primary else "text_primary", 2.2 if primary else 1.8)
        icon_row.addWidget(icon)
        icon_row.addStretch()
        self._arrow = label("→", "homeArrow")
        self._arrow.setProperty("primary", primary)
        self._arrow.setFixedWidth(20)
        self._arrow.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._arrow.setContentsMargins(0, 0, 3, 0)
        icon_row.addWidget(self._arrow)
        card_layout.addLayout(icon_row)
        card_layout.addStretch()
        card_layout.addWidget(label(title, "tileTitle"))
        card_layout.addWidget(label(description, "caption"))

        self._shadow = HomeCardShadow(self)
        self._lift = motion.SpringValue(self, self._paint_lift, settle_ms=155)
        self._paint_lift(0.0)
        self.setGraphicsEffect(self._shadow)
        self.pressed.connect(self._refresh)
        self.released.connect(self._refresh)

    def paintEvent(self, event):
        # The child frame renders the card. QAbstractButton handles interaction.
        pass

    def enterEvent(self, event):
        super().enterEvent(event)
        self._refresh()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._refresh()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            return
        super().keyPressEvent(event)

    def _refresh(self):
        focused = self.hasFocus() and bool(self.property("keyboardFocus"))
        active = self.underMouse() or (focused and self._lift_on_focus)
        if self._card.property("focused") != focused:
            self._card._previous = None
        elif active != bool(self._card.property("active")) and self.isVisible() and not motion.reduced_motion():
            self._card.remember_surface()
        for widget, states in ((self._card, {"active": active, "focused": focused}),
                               (self._arrow, {"active": active})):
            if any(widget.property(key) != value for key, value in states.items()):
                for key, value in states.items():
                    widget.setProperty(key, value)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
                widget.update()
        target = float(active)
        if self.isDown() and active:
            target -= 1.0 / 3.0
        if self.isVisible():
            self._lift.move_to(target)
        else:
            self._lift.snap(target)

    def _paint_lift(self, value):
        warmth = max(0.0, min(1.0, value))
        self._card.set_warmth(warmth)
        self._card.move(0, round(3 - value * 3))
        self._arrow.setContentsMargins(0, 0, round(3 - warmth * 2), 0)
        self._shadow.setBlurRadius(6 + 26 * warmth)
        self._shadow.setOffset(0, 2 + 10 * warmth)
        color = QColor(TOKENS["tile_shadow"])
        active_alpha = QColor(TOKENS["tile_shadow_active"]).alpha()
        color.setAlpha(round(color.alpha() + warmth * (active_alpha - color.alpha())))
        self._shadow.setColor(color)

    def hideEvent(self, event):
        self._lift.snap(0.0)
        super().hideEvent(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange) and hasattr(self, "_lift"):
            self._card._previous = None
            self._paint_lift(self._lift.value)

    def event(self, event):
        if event.type() == QEvent.Type.DynamicPropertyChange and event.propertyName() == b"keyboardFocus":
            if hasattr(self, "_lift"):
                self._refresh()
        return super().event(event)


class ProjectTitle(QLabel):
    """Use the space left by the caption controls, keeping the full project name accessible."""

    def __init__(self):
        super().__init__()
        self.setProperty("role", "tileTitle")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)

    def minimumSizeHint(self):
        size = super().minimumSizeHint()
        size.setWidth(0)
        return size

    def paintEvent(self, event):
        rect = self.contentsRect()
        painter = QPainter(self)
        painter.setPen(QColor(TOKENS["text_primary"]))
        painter.drawText(rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine,
                         self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, rect.width()))


class NavigationButton(QToolButton):
    """Selection uses the short side marker; an outline denotes keyboard focus only."""

    def __init__(self):
        super().__init__()
        self._hover = motion.SpringValue(self, lambda _: self.update(), settle_ms=250)
        self._press = motion.SpringValue(self, lambda _: self.update(), settle_ms=100)
        self.pressed.connect(lambda: self._press.snap(1))
        self.released.connect(lambda: self._press.move_to(0))

    def enterEvent(self, event):
        super().enterEvent(event)
        self._hover.move_to(1)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._hover.move_to(0)

    def hideEvent(self, event):
        self._hover.snap(0)
        self._press.snap(0)
        super().hideEvent(event)

    def _keyboard_focus(self, value):
        self.setProperty("keyboardFocus", value)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._keyboard_focus(event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason, Qt.FocusReason.ShortcutFocusReason))

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._keyboard_focus(False)

    def mousePressEvent(self, event):
        self._keyboard_focus(False)
        super().mousePressEvent(event)

    def paintEvent(self, event):
        if self.property("role") == "nav":
            option = QStyleOptionToolButton()
            self.initStyleOption(option)
            option.icon = QIcon()
            option.text = ""
            painter = QPainter(self)
            option.state &= ~QStyle.StateFlag.State_MouseOver
            self.style().drawComplexControl(QStyle.ComplexControl.CC_ToolButton, option, painter, self)
            if self._hover.value > 0 and not self.isChecked():
                option.state |= QStyle.StateFlag.State_MouseOver
                painter.setOpacity(self._hover.value)
                self.style().drawComplexControl(QStyle.ComplexControl.CC_ToolButton, option, painter, self)
                painter.setOpacity(1.0)
            if self._press.value > 0:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(TOKENS["button_press"]))
                painter.setOpacity(self._press.value)
                radius = TOKENS["radius_control"]
                painter.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), radius, radius)
                painter.setOpacity(1.0)
            size = self.iconSize().width()
            icon_only = self.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
            x = (self.width() - size) // 2 if icon_only else 12
            self.icon().paint(painter, QRect(x, (self.height() - size) // 2, size, size))
            if not icon_only:
                secondary, primary = QColor(TOKENS["text_secondary"]), QColor(TOKENS["text_primary"])
                amount = 1 if self.isChecked() else self._hover.value
                channels = zip(secondary.getRgb()[:3], primary.getRgb()[:3])
                painter.setPen(QColor(*(round(a + (b - a) * amount) for a, b in channels)))
                painter.drawText(self.rect().adjusted(12 + size + 10, 0, -12, 0),
                                 Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
            painter.end()
        else:
            super().paintEvent(event)


class SaveStatus(QLabel):
    def __init__(self):
        super().__init__()
        self.setContentsMargins(12, 0, 0, 0)
        self.setProperty("role", "caption")
        self._dot = motion.SpringValue(self, lambda _: self.update(), settle_ms=160)

    def set_state(self, dirty, saved_at="", *, confirmed_change=False):
        self.setText("有未保存修改" if dirty else f"已保存 {saved_at}".strip())
        role = "dirty" if dirty else "caption"
        if self.property("role") != role:
            self.setProperty("role", role)
            self.style().unpolish(self)
            self.style().polish(self)
        if confirmed_change and self.isVisible() and not motion.reduced_motion():
            self._dot.snap(1.0)
            self._dot.move_to(0.0)
        elif dirty or self._dot.target != 0.0:
            self._dot.snap(float(dirty))

    def paintEvent(self, event):
        super().paintEvent(event)
        radius = 3 * self._dot.value
        if radius > 0.05:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(TOKENS["accent_text"]))
            painter.drawEllipse(QPointF(5, self.height() / 2), radius, radius)

    def hideEvent(self, event):
        self._dot.snap(self._dot.target)
        super().hideEvent(event)


class ErrorStripe(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("errorStripe")
        self.setFixedWidth(3)
        self._warmth = motion.SpringValue(self, lambda _: self.update(), settle_ms=180)

    def announce(self):
        if self.isVisible() and not motion.reduced_motion():
            self._warmth.snap(1.0)
            self._warmth.move_to(0.0)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(TOKENS["st_err"]))
        painter.setOpacity(self._warmth.value)
        painter.fillRect(self.rect(), QColor(TOKENS["accent"]))

    def hideEvent(self, event):
        self._warmth.snap(0.0)
        super().hideEvent(event)


class InspectorGroup(QFrame):
    def __init__(self, title, description):
        super().__init__()
        self.setObjectName("group")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 10)
        layout.setSpacing(3)

        heading = QToolButton()
        heading.setProperty("role", "group")
        heading.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        heading.setCheckable(True)
        heading.setChecked(True)
        heading.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        heading.setAccessibleName(title)
        heading.setMinimumHeight(32)
        heading_row = QHBoxLayout(heading)
        heading_row.setContentsMargins(6, 0, 6, 0)
        title_label = label(title)
        arrow = label("⌄")
        for child in (title_label, arrow):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        heading_row.addWidget(title_label)
        heading_row.addStretch()
        heading_row.addWidget(arrow)
        layout.addWidget(heading)

        body = label(description, "muted", wrap=True)
        body.setContentsMargins(6, 0, 6, 0)
        layout.addWidget(body)

        def toggle(expanded):
            arrow.setText("⌄" if expanded else "›")
            body.setVisible(expanded)

        heading.toggled.connect(toggle)
        toggle(True)

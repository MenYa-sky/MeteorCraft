"""Custom Windows caption with native sizing, system menu and Snap hit tests."""
from meteor_align.i18n import tr
import ctypes
from ctypes import wintypes as wt
import sys

from PyQt5 import sip
from PyQt5.QtCore import QEvent, QPoint, Qt
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QPainter
from PyQt5.QtWidgets import QApplication, QAbstractButton, QHBoxLayout, QWidget

from .motion import HOVER_SETTLE_MS, SpringValue
from .press_ripple import ripple_for
from .theme import TOKENS


class CaptionButton(QAbstractButton):
    def __init__(self, action, window):
        super().__init__()
        self.action = action
        self.setProperty("rippleRadius", 0)
        self.owner = window
        self.native_hover = False
        self.pointer_hover = False
        self.hover_fade = SpringValue(self, lambda _: self.update(), settle_ms=HOVER_SETTLE_MS)
        self.setFixedSize(46, TOKENS["header_height"])
        self.setFocusPolicy(Qt.TabFocus)
        families = QFontDatabase().families()
        self.family = next((f for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets") if f in families), None)
        self.sync()
        window.installEventFilter(self)

    def sync(self):
        title = {"min": tr("最小化"), "max": tr("还原") if self.owner.isMaximized() else tr("最大化"), "close": tr("关闭")}[self.action]
        self.setAccessibleName(title)
        self.setToolTip(title)
        self.update()

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.WindowStateChange, QEvent.ActivationChange) and not sip.isdeleted(self.owner):
            self.sync()
        return False

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.PaletteChange, QEvent.StyleChange):
            self.update()

    def set_native_hover(self, active):
        self.native_hover = active
        self.hover_fade.move_to(float(active or self.pointer_hover))

    def enterEvent(self, event):
        super().enterEvent(event)
        self.pointer_hover = True
        self.hover_fade.move_to(1)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.pointer_hover = False
        self.hover_fade.move_to(float(self.native_hover))

    def hideEvent(self, event):
        self.pointer_hover = self.native_hover = False
        self.hover_fade.snap(0)
        super().hideEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        amount = 1.0 if self.isDown() else self.hover_fade.value
        color = QColor(TOKENS["text_secondary" if self.owner.isActiveWindow() else "text_tertiary"])
        if amount > 0:
            p.setOpacity(amount)
            if self.action == "close":
                p.fillRect(self.rect(), QColor(196, 43, 28, 204 if self.isDown() else 255))
                color = QColor(*(round(c + (255 - c) * amount) for c in color.getRgb()[:3]))
            else:
                p.fillRect(self.rect(), QColor(TOKENS["caption_press" if self.isDown() else "caption_hover"]))
            p.setOpacity(1)
        p.setPen(color)
        restored = self.action == "max" and self.owner.isMaximized()
        if self.family:
            font = QFont(self.family)
            font.setPixelSize(10)
            p.setFont(font)
            glyph = {"min": 0xE921, "max": 0xE923 if restored else 0xE922, "close": 0xE8BB}[self.action]
            p.drawText(self.rect(), Qt.AlignCenter, chr(glyph))
        else:
            p.save()
            p.translate(self.width() / 2, self.height() / 2)
            if self.action == "min":
                p.drawLine(-5, 0, 5, 0)
            elif self.action == "max":
                if restored:
                    p.drawLine(-3, -5, 5, -5)
                    p.drawLine(5, -5, 5, 3)
                p.drawRect(-5, -3 if restored else -5, 8 if restored else 10, 8 if restored else 10)
            else:
                p.drawLine(-4, -4, 4, 4)
                p.drawLine(-4, 4, 4, -4)
            p.restore()
        if self.hasFocus():
            p.setPen(QColor(TOKENS["accent_outline"]))
            p.drawRect(self.rect().adjusted(2, 2, -3, -3))


class WindowControls(QWidget):
    def __init__(self, window):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        for action, callback in (("min", window.showMinimized),
                                 ("max", lambda: window.showNormal() if window.isMaximized() else window.showMaximized()),
                                 ("close", window.close)):
            button = CaptionButton(action, window)
            button.clicked.connect(callback)
            row.addWidget(button)
            if action == "max":
                self.max_button = button
        self.setFixedSize(138, TOKENS["header_height"])


class MonitorInfo(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("monitor", wt.RECT), ("work", wt.RECT), ("flags", wt.DWORD)]


class MouseTracking(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("flags", wt.DWORD), ("hwnd", wt.HWND), ("time", wt.DWORD)]


class WindowPlacement(ctypes.Structure):
    _fields_ = [("length", wt.UINT), ("flags", wt.UINT), ("showCmd", wt.UINT),
                ("minPosition", wt.POINT), ("maxPosition", wt.POINT), ("normal", wt.RECT)]


class MinMaxInfo(ctypes.Structure):
    _fields_ = [(name, wt.POINT) for name in
                ("reserved", "maxSize", "maxPosition", "minTrackSize", "maxTrackSize")]


class NativeFrame:
    def __init__(self, window):
        self.window = window
        self.hwnd = None
        self.pressed = None
        self.hovered = None
        self.bars = []

    def placement(self):
        value = WindowPlacement()
        value.length = ctypes.sizeof(value)
        if self.user.GetWindowPlacement(self.hwnd, ctypes.byref(value)):
            return value

    def save(self, settings):
        value = self.placement()
        if value:
            rect = value.normal
            settings.setValue("normalBounds", [rect.left, rect.top, rect.right, rect.bottom])
            settings.setValue("maximized", value.showCmd == 3 or bool(value.flags & 2))

    def restore(self, settings):
        bounds = settings.value("normalBounds")
        if not isinstance(bounds, list) or len(bounds) != 4:
            return
        try:
            rect = wt.RECT(*map(int, bounds))
        except (TypeError, ValueError, OverflowError):
            return
        value = self.placement()
        if value and rect.right > rect.left and rect.bottom > rect.top:
            value.normal = rect
            value.showCmd = 3 if settings.value("maximized", False, type=bool) else 1
            self.user.SetWindowPlacement(self.hwnd, ctypes.byref(value))

    def install(self):
        if sys.platform != "win32" or QApplication.platformName() != "windows":
            return False
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        dwm = ctypes.WinDLL("dwmapi")
        hwnd = wt.HWND(int(self.window.winId()))
        # Style is a 32-bit LONG on both 32-bit and 64-bit Windows.
        required = 0x00CF0000  # CAPTION, THICKFRAME, SYSMENU, MINIMIZEBOX, MAXIMIZEBOX
        style = self.user.GetWindowLongW(hwnd, -16)
        ctypes.set_last_error(0)
        if not self.user.SetWindowLongW(hwnd, -16, style | required) and ctypes.get_last_error():
            return False
        margins = (ctypes.c_int * 4)(1, 1, 1, 1)
        if dwm.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(margins)) < 0:
            return False
        self.user.MonitorFromRect.restype = wt.HANDLE
        self.hwnd = hwnd
        if not self.user.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x37):
            self.hwnd = None
            dwm.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref((ctypes.c_int * 4)()))
            return False
        return True

    def local_point(self, lparam):
        point = wt.POINT(ctypes.c_short(lparam & 0xffff).value, ctypes.c_short(lparam >> 16).value)
        self.user.ScreenToClient(self.hwnd, ctypes.byref(point))
        scale = self.window.devicePixelRatioF()
        return QPoint(int(point.x // scale), int(point.y // scale))

    def hit(self, pos):
        if not self.window.isMaximized():
            x, y = pos.x(), pos.y()
            col = 0 if x < 6 else 2 if x >= self.window.width()-6 else 1
            row = 0 if y < 6 else 2 if y >= self.window.height()-6 else 1
            if (col, row) != (1, 1):
                return ((13, 12, 14), (10, 1, 11), (16, 15, 17))[row][col], None
        for bar, controls, title in self.bars:
            pt = bar.mapFrom(self.window, pos)
            if bar.isVisible() and bar.rect().contains(pt):
                child = bar.childAt(pt)
                if child is controls.max_button:
                    return 9, child
                return (2 if child is None or child is title else 1), None
        return 1, None

    def hover(self, button):
        if button is not self.hovered:
            if self.hovered:
                self.hovered.set_native_hover(False)
            self.hovered = button
            if button:
                button.set_native_hover(True)

    def event(self, kind, message):
        if not self.hwnd or bytes(kind) != b"windows_generic_MSG":
            return None
        msg = wt.MSG.from_address(int(message))
        if msg.hWnd != self.hwnd.value:
            return None
        code = msg.message
        if code == 0x24 and msg.lParam:  # GETMINMAXINFO
            # Our client fills the normal window. Adding caption margins here
            # would enlarge a minimum-size window each time Windows restores it.
            limits = MinMaxInfo.from_address(msg.lParam)
            scale = self.window.devicePixelRatioF()
            limits.minTrackSize = wt.POINT(round(self.window.minimumWidth() * scale),
                                           round(self.window.minimumHeight() * scale))
            return True, 0
        if code == 0x83 and msg.lParam:  # NCCALCSIZE, first RECT in either form
            if self.user.IsZoomed(self.hwnd) and not self.window.isFullScreen():
                rect = wt.RECT.from_address(msg.lParam)
                monitor = self.user.MonitorFromRect(ctypes.byref(rect), 2)
                info = MonitorInfo()
                info.size = ctypes.sizeof(info)
                if self.user.GetMonitorInfoW(wt.HANDLE(monitor), ctypes.byref(info)):
                    rect.left, rect.top = max(rect.left, info.work.left), max(rect.top, info.work.top)
                    rect.right, rect.bottom = min(rect.right, info.work.right), min(rect.bottom, info.work.bottom)
            return True, 0
        if code == 0x84:  # NCHITTEST
            return True, self.hit(self.local_point(msg.lParam))[0]
        if code in (0xA0, 0xA1, 0xA3):
            button = self.hit(self.local_point(msg.lParam))[1]
            self.hover(button)
            if code == 0xA0 and button:
                track = MouseTracking(ctypes.sizeof(MouseTracking), 0x12, self.hwnd, 0)
                self.user.TrackMouseEvent(ctypes.byref(track))
                # Let the window procedure process NC hover for Windows 11 Snap.
            elif code in (0xA1, 0xA3) and button:
                self.pressed = button
                button.setDown(True)
                ripple_for(button).start(button.mapFrom(self.window, self.local_point(msg.lParam)))
                self.user.SetCapture(self.hwnd)
                return True, 0
        elif code == 0x2A2:
            self.hover(None)
        elif self.pressed and code in (0x200, 0x202, 0xA2, 0x215, 0x1F):
            button = self.pressed
            cursor = wt.POINT()
            self.user.GetCursorPos(ctypes.byref(cursor))
            inside = self.hit(self.local_point((cursor.y << 16) | (cursor.x & 0xffff)))[1] is button
            if code == 0x200:
                button.setDown(inside)
                return True, 0
            self.pressed = None
            button.setDown(False)
            ripple_for(button).release()
            self.hover(None)
            if code != 0x215:
                self.user.ReleaseCapture()
            if inside and code in (0x202, 0xA2):
                button.click()
            return True, 0
        return None

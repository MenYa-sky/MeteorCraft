"""Hα workspace for the MeteorCraft V2.1 desktop prototype."""

from localization import tr
from functools import partial
from math import hypot

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import (
    QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient,
)
from PyQt6.QtWidgets import (
    QAbstractButton, QAbstractSlider, QFrame,
    QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QVBoxLayout, QWidget,
)

from theme import current_theme, theme_color

CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.MouseButton.LeftButton
EXPAND = QSizePolicy.Policy.Expanding
IGNORE = QSizePolicy.Policy.Ignored
PANEL = "#232426"
INK = "#d4d7db"
MUTED = "#a1a4aa"
GREEN = "#65d5ac"
ACCENT = "#ff7159"
HA_KEYS = (
    "strength", "protect", "bg", "extract", "overlap", "haHidden", "fusion",
    "haMask", "region", "samples", "haFile", "haReady",
)
DIALS = (
    ("strength", "星云强度", "全局", 65, "#ff6e53"),
    ("protect", "底图星点保护", "全局", 80, "#ef8d69"),
    ("separate", "背景分离", "仅当前片", 50, "#d6a99a"),
)


def _column(widget=None, margins=(0, 0, 0, 0), gap=0):
    box = QVBoxLayout(widget)
    box.setContentsMargins(*margins)
    box.setSpacing(gap)
    return box


def _row(widget=None, margins=(0, 0, 0, 0), gap=0):
    box = QHBoxLayout(widget)
    box.setContentsMargins(*margins)
    box.setSpacing(gap)
    return box


def _label(text="", color=INK, size=12, bold=False):
    label = QLabel(text)
    label.setStyleSheet(
        f"background:transparent; color:{color}; font-size:{size}px;"
        + ("font-weight:600;" if bold else "")
    )
    return label


def _button(host, text, action, icon="", *, tooltip="", height=29):
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.clicked.connect(lambda checked: action())
    button.setFixedHeight(height)
    button.setSizePolicy(IGNORE, QSizePolicy.Policy.Fixed)
    button.setToolTip(tooltip or text)
    if icon:
        button.setIcon(host.icon(icon, 14, INK))
        button.setIconSize(QSize(14, 14))
    button.setStyleSheet(
        "QPushButton{background:#37383c;border:1px solid #484a50;border-radius:3px;padding:0 3px;}"
        "QPushButton:hover{background:#45474c;}"
        "QPushButton:disabled{background:transparent;border:0;color:#66686d;}"
    )
    return button


def _icon(host, name, text, action, *, color=INK, size=15, width=27):
    button = _button(host, "", action, tooltip=text, height=25)
    button.setAccessibleName(text)
    button.setIcon(host.icon(name, size, color))
    button.setIconSize(QSize(size, size))
    button.setFixedWidth(width)
    button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    button.setStyleSheet(
        "QPushButton{background:transparent;border:0;padding:0;}"
        "QPushButton:hover,QPushButton:checked{background:#393b40;}"
    )
    return button


def _header(text, height, *, margins=14, icon=None):
    widget = QFrame()
    widget.setFixedHeight(height)
    widget.setStyleSheet("QFrame{background:#27282a;border-bottom:1px solid #171819;}")
    row = _row(widget, (margins, 0, margins, 0), 7)
    if icon is not None:
        image = _label()
        image.setPixmap(icon.pixmap(16, 16))
        row.addWidget(image)
    row.addWidget(_label(text, "#e5e5e7", 13, True))
    row.addStretch()
    return widget, row


def _scroll(widget, *, name="", background=PANEL):
    scroll = QScrollArea()
    scroll.setObjectName(name)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setSizePolicy(IGNORE, IGNORE)
    scroll.viewport().setObjectName("haScrollViewport")
    scroll.viewport().setStyleSheet(f"QWidget#haScrollViewport{{background:{background};}}")
    if not widget.objectName():
        widget.setObjectName("haScrollContents")
    widget.setStyleSheet(f"QWidget#{widget.objectName()}{{background:{background};}}")
    scroll.setWidget(widget)
    return scroll


def _fill_picture(painter, pixmap, rect):
    if pixmap.isNull() or not rect.isValid():
        return
    scale = max(rect.width() / pixmap.width(), rect.height() / pixmap.height())
    width = rect.width() / scale
    height = rect.height() / scale
    src = QRectF((pixmap.width() - width) / 2, (pixmap.height() - height) / 2, width, height)
    painter.drawPixmap(rect, pixmap, src)


def _total(host):
    return host.data["total"][1]


def _ready(host, index):
    return index < len(host.data["haReady"]) and host.data["haReady"][index]


def _hidden(host, index):
    return bool(host.data["haHidden"].get(str(index)))


def _count(host):
    return sum(_ready(host, i) and not _hidden(host, i) for i in range(_total(host)))


def _status(host, index):
    if hasattr(host,'status') and hasattr(host,'rows') and callable(host.status):
        return host.status(host.rows[index])
    if not _ready(host, index):
        return "待配准", "#efb96b"
    if _hidden(host, index):
        return "未参与", MUTED
    return "已对齐", GREEN


def _separation(host, index):
    return host.data["bg"].get(str(index), 50)


def _from_external(host):
    return bool(host.data["panoUsed"].get("source"))


class _AssetRow(QFrame):

    def fit(self, width, height):
        self.setFixedHeight(height)
        thumb_width = max(43, min(72, round(width * .26), round((height - 12) * 1.68)))
        self.picture.setFixedSize(thumb_width, round(thumb_width / 1.68))


class _Panel(QWidget):
    def minimumSizeHint(self):
        return QSize(0, 0)


class _Assets(_Panel):

    def resizeEvent(self, event):
        small = self.height() < 580
        self.layout().itemAt(0).widget().setFixedHeight(34 if small else 40)
        self.add.setFixedHeight(27 if small else 33)
        for entry in self.entries:
            entry.fit(self.width(), max(45, min(79, round(self.height() * .113))))
        self.base.fit(self.width(), max(44, min(78, round(self.height() * .115))))
        if self.selected:
            self.scroll.ensureWidgetVisible(self.selected, 0, 8)
        super().resizeEvent(event)


class _Node(QAbstractButton):
    """A focusable card in the graph's 360-unit coordinate system."""

    def __init__(self, graph, key, title, width, position, pixmap):
        super().__init__(graph)
        self.graph = graph
        self.key = key
        self.logical_width = width
        self.initial = position
        from thumbnails import bind
        bind(self, pixmap)
        self.setObjectName(f"haNode_{key}")
        self.setText(tr(title))
        self.setAccessibleName(title)
        self.setToolTip(f"{title} · 拖动排列")
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._drag = None
        self._moved = False

    def position(self):
        return self.graph.host.positions.get(self.key, self.initial)

    def details(self):
        host, key = self.graph.host, self.key
        if key == "mix":
            return ("取平均" if host.data["overlap"] else "取最强", not _count(host))
        if key == "base":
            return ("底图", not host.data["haSky"])
        if key == "blend":
            return (f"强度 {host.data['strength']}%", not host.data["fusion"])
        index = int(key)
        if _hidden(host, index) or not _ready(host, index):
            return (_status(host, index)[0], True)
        if host.data["extract"]:
            return (f"分离 {_separation(host, index)}%", False)
        return ("原始信号", False)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        note, off = self.details()
        if off:
            painter.setOpacity(.48)
        chosen = self.graph.host.activeNode == self.key
        s = self.graph.scale
        title_h = 18.7 * s
        thumb_h = 49 * s
        card = QRectF(3, title_h, self.width() - 6, self.height() - title_h - 2)
        clip = QPainterPath()
        clip.addRoundedRect(card, 3, 3)
        painter.save()
        painter.setClipPath(clip)
        painter.fillRect(card, theme_color("#373940", "surface"))
        img = QRectF(card.left(), card.top(), card.width(), thumb_h)
        if self.key == "mix":
            painter.fillRect(img, theme_color("#282a2f", "surface"))
            icon = self.graph.host.icon("stack", 18, "#b9bec8").pixmap(18, 18)
            painter.drawPixmap(round(img.center().x() - 9), round(img.center().y() - 9), icon)
        else:
            painter.fillRect(img, QColor("#101113"))
            _fill_picture(painter, self.pixmap, img.adjusted(3, 2, -3, 0))
        painter.restore()
        painter.setPen(QPen(theme_color(ACCENT if chosen else "#4a4d53", "border"), 2 if chosen else 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(card, 3, 3)
        font = QFont(self.font())
        font.setPixelSize(max(10, min(12, round(11.5 * s))))
        painter.setFont(font)
        painter.setPen(theme_color("#ffd1c4" if chosen else "#b2b5be"))
        painter.drawText(QRectF(2, 0, self.width() - 4, title_h - 2), CENTER, self.text())
        painter.setPen(theme_color(INK))
        caption = QRectF(card.left(), img.bottom(), card.width(), card.bottom() - img.bottom())
        if self.key == "base":
            caption.adjust(-6, 0, -6, 0)
            lock = self.graph.host.icon("lock", 9, "#bec2c8").pixmap(9, 9)
            painter.drawPixmap(round(card.center().x() + 11), round(caption.center().y() - 4), lock)
        painter.drawText(caption, CENTER, tr(note))
        for x, color in ((card.left(), "#76c789"), (card.right(), "#79b6e0")):
            if x == card.left() and self.key not in ("mix", "blend"):
                continue
            painter.setBrush(QColor(color))
            painter.setPen(QPen(theme_color("#101113", "border"), 1))
            painter.drawEllipse(QPointF(x, 51 * s), 3, 3)
        if self.hasFocus():
            painter.setPen(QPen(theme_color("#a3a6af", "border"), 1, Qt.PenStyle.DotLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(card.adjusted(-2, -2, 2, 2), 4, 4)

    def mousePressEvent(self, event):
        if event.button() == LEFT:
            self._drag = event.globalPosition(), self.position()
            self._moved = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return super().mouseMoveEvent(event)
        start, pos = self._drag
        delta = event.globalPosition() - start
        if not self._moved and hypot(delta.x(), delta.y()) < 4:
            return
        self._moved = True
        self.graph.move_node(self, pos[0] + delta.x() / self.graph.scale,
                             pos[1] + delta.y() / self.graph.scale)

    def mouseReleaseEvent(self, event):
        self._drag = None
        if self._moved:
            self._moved = False
            self.setDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
        else:
            super().keyPressEvent(event)


class _Graph(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setObjectName("haGraph")
        self.scale = 1
        count = _total(host)
        self.logical_height = max(344, count * 96 + 18)
        mid = 14 + max(0, count - 1) * 48
        self.nodes = {}
        for i in range(count):
            self.add(str(i), f"Hα {i + 1:02}", 92, 16, 12 + i * 96, 1, i, "haSlice")
        self.add("mix", "重叠区域", 76, 142, mid - 13)
        base = "外部全景" if _from_external(host) else "工程全景"
        self.add("base", base, 92, 134, min(self.logical_height - 100, mid + 130), 0, 0, "layer")
        self.add("blend", "星云融合", 92, 256, mid + 42, 0, 0, "haResult")
        self.tile_theme = None

    def grid_tile(self):
        mode = current_theme()
        if self.tile_theme == mode:
            return self.tile
        self.tile = QPixmap(16, 16)
        self.tile.fill(theme_color("#1b1c20", "surface"))
        dots = QPainter(self.tile)
        dots.setRenderHint(QPainter.RenderHint.Antialiasing)
        dots.setPen(Qt.PenStyle.NoPen)
        dots.setBrush(theme_color("#383a41", "border"))
        dots.drawEllipse(QPointF(12.5, 13.5), .9, .9)
        dots.end()
        self.tile_theme = mode
        return self.tile

    def add(self, key, text, width, x, y, group=0, index=0, kind=""):
        pixmap = self.host.thumb(group, index, 328, 180, kind) if kind else QPixmap()
        self.nodes[key] = _Node(self, key, text, width, (x, y), pixmap)

    def resizeEvent(self, event):
        self.scale = max(self.width(), 1) / 360
        # Use the full scroll area width for overflow, even when its scrollbar
        # reduces the available drawing width. Otherwise it can oscillate.
        full_width = self.parentWidget().parentWidget().width()
        self.setMinimumHeight(round(self.logical_height * full_width / 360) + 7)
        self.layout_nodes()
        super().resizeEvent(event)

    def layout_nodes(self):
        for node in self.nodes.values():
            x, y = node.position()
            node.setGeometry(
                round(x * self.scale) - 3, 7 + round(y * self.scale),
                round(node.logical_width * self.scale) + 6, round(87.5 * self.scale),
            )
            node.update()
        self.update()

    def move_node(self, node, x, y):
        self.host.positions[node.key] = [
            max(4, min(360 - node.logical_width - 4, x)),
            max(0, min(self.logical_height - 90.5, y)),
        ]
        self.layout_nodes()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawTiledPixmap(self.rect(), self.grid_tile())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(0, 7)
        painter.scale(self.scale, self.scale)
        connections = [
            (str(i), "mix", _hidden(self.host, i) or not _ready(self.host, i))
            for i in range(_total(self.host))
        ]
        connections.extend((
            ("mix", "blend", not self.host.data["fusion"]),
            ("base", "blend", not self.host.data["haSky"]),
        ))
        for a, b, off in connections:
            node = self.nodes[a]
            x, y = node.position()
            x += node.logical_width
            end_x, end_y = self.nodes[b].position()
            reach = max(19, abs(end_x - x) * .48)
            cable = QPainterPath(QPointF(x, y + 51))
            cable.cubicTo(x + reach, y + 51, end_x - reach, end_y + 51, end_x, end_y + 51)
            pen = QPen(theme_color("#8a929e"), 1.3)
            if off:
                pen.setDashPattern([4, 4])
            painter.setPen(pen)
            painter.setOpacity(.35 if off else 1)
            painter.drawPath(cable)


class _Inspector(_Panel):

    def reset(self):
        self.host.positions.clear()
        self.graph.layout_nodes()
        self.scroll.verticalScrollBar().setValue(0)

    def remember_scroll(self, value):
        if not self.restore_scroll:
            self.host._ha_graph_scroll = value

    def restore_graph_scroll(self, lower, upper):
        if upper > lower and self.restore_scroll:
            desired = self.restore_scroll
            self.restore_scroll = 0
            self.scroll.verticalScrollBar().setValue(desired)


    def add_detail(self, key, value):
        line = QWidget()
        line.setMinimumHeight(20)
        pair = _row(line)
        pair.addWidget(_label(key, "#b2b5bc", 13))
        pair.addStretch()
        label = _label(value, size=13)
        pair.addWidget(label)
        self.fields.addWidget(line)
        self.detail_rows.append(line)
        return label


    def resizeEvent(self, event):
        height = self.height()
        small = height < 620
        self.heading.setFixedHeight(34 if small else 39)
        self.info_header.setFixedHeight(28 if small else 32)
        self.fields.setContentsMargins(11 if small else 14, 7 if small else 10, 11 if small else 14, 9 if small else 13)
        self.fields.setSpacing(5 if small else 9)
        self.footer_box.setContentsMargins(12 if small else 16, 8 if small else 12, 12 if small else 16, 8 if small else 12)
        self.advance.setFixedHeight(29 if small else 32)
        for i, row in enumerate(self.detail_rows):
            row.setVisible(height >= 480 and (not small or i == 0))
        super().resizeEvent(event)


class _Dial(QAbstractSlider):
    def __init__(self, name, color, value, reset, apply):
        super().__init__()
        self.setRange(0, 100)
        self.setValue(value)
        self.setAccessibleName(name)
        self.setToolTip("拖动或滚轮微调 · Shift 慢调 · 双击复位")
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(EXPAND, EXPAND)
        self.accent = QColor(color)
        self.default = reset
        self.apply = apply
        self.drag = None
        self.changed_on_drag = False

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(.38)
        diameter = min(88, self.width(), self.height())
        p.translate((self.width() - diameter) / 2, (self.height() - diameter) / 2)
        p.scale(diameter / 84, diameter / 84)
        rim = QRectF(6, 6, 72, 72)
        for color, arc in ((theme_color("#111215", "border"), 273.6), (theme_color(self.accent, "accent"), 273.6 * self.value() / 100)):
            pen = QPen(color, 4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            if arc:
                p.drawArc(rim, round(226.8 * 16), round(-arc * 16))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme_color("#121317", "border"))
        p.drawEllipse(QRectF(11, 13, 62, 62))
        gradient = QRadialGradient(QPointF(42, 42), 31)
        gradient.setColorAt(.48, theme_color("#484a50" if self.underMouse() else "#3d3f45", "surface"))
        gradient.setColorAt(.90, theme_color("#303239", "surface"))
        gradient.setColorAt(1, theme_color("#27292d", "surface"))
        p.setBrush(gradient)
        p.setPen(QPen(theme_color("#51545b", "border"), 1))
        p.drawEllipse(QRectF(12.5, 12.5, 59, 59))
        if self.hasFocus():
            p.setPen(QPen(theme_color("#acadb5", "border"), 1, Qt.PenStyle.DotLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(9.5, 9.5, 65, 65))
        p.translate(42, 42)
        p.rotate(self.value() * 2.736 - 136.8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme_color("#f8f9f9"))
        p.drawRoundedRect(QRectF(-1, -24, 2, 17), 1, 1)

    def update_value(self, value, *, dragging=False):
        value = max(0, min(100, round(value)))
        if value == self.value():
            return
        self.apply(value, not dragging or not self.changed_on_drag)
        self.changed_on_drag = dragging

    def mousePressEvent(self, event):
        if event.button() == LEFT:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.drag = event.globalPosition(), self.value()
            self.changed_on_drag = False
            event.accept()
        else:
            event.ignore()

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            start, initial = self.drag
            delta = event.globalPosition() - start
            gain = .12 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else .65
            self.update_value(initial + (delta.x() - delta.y()) * gain, dragging=True)
            event.accept()

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.changed_on_drag = False
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.drag = None
        self.update_value(self.default)
        event.accept()

    def wheelEvent(self, event):
        offset = event.angleDelta().y() or event.pixelDelta().y()
        if offset:
            self.update_value(self.value() + (1 if offset > 0 else -1))
        event.accept()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_Left):
            self.update_value(self.value() + (1 if key in (Qt.Key.Key_Up, Qt.Key.Key_Right) else -1))
            event.accept()
        else:
            event.ignore()


class _FusionSwitch(QAbstractButton):
    def __init__(self, checked):
        super().__init__()
        self.setFixedSize(25, 16)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setAccessibleName("Hα 星云融合")
        self.setToolTip("启用 Hα 星云融合")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme_color("#de6355" if self.isChecked() else "#53565d", "surface"))
        painter.drawRoundedRect(QRectF(0, 1, 25, 14), 7, 7)
        painter.setBrush(theme_color("#f4f4f6"))
        painter.drawEllipse(QPointF(17.5 if self.isChecked() else 7.5, 8), 5, 5)


class _Console(_Panel):

    def section(self, title, *, separator=True, scroll=True):
        frame = QFrame()
        frame.setObjectName("haSection")
        frame.setSizePolicy(IGNORE, IGNORE)
        frame.setStyleSheet("QFrame#haSection{background:#242528;}")
        if separator:
            line = QFrame(frame)
            line.setObjectName("haDivider")
            line.setStyleSheet("QFrame#haDivider{background:#101113;border:0;}")
            line.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            def position(event):
                line.setGeometry(frame.width()-2, 0, 2, frame.height())
                line.raise_()
            frame.resizeEvent = position
        layout = _column(frame)
        heading, bar = _header(title, 36, margins=18)
        heading.setStyleSheet("QFrame{background:#292a2d;border-bottom:1px solid #171819;}")
        self.headers.append(heading)
        layout.addWidget(heading)
        content = QWidget()
        body = _column(content, (19, 1, 19, 4))
        if scroll:
            self.contents.append(body)
            content = _scroll(content, background="#242528")
        elif not separator:
            content.setObjectName("residualBody")
            content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
            content.setStyleSheet("#residualBody{background:#1a1b1e;}")
        layout.addWidget(content, 1)
        return frame, bar, body

    def resizeEvent(self, event):
        wide = self.width() >= 1440
        squeezed = self.width() < 1160
        for heading in self.headers:
            heading.setFixedHeight(max(27, min(37, round(self.height() * .2))))
            edge = max(8, min(18, round(self.width() * .008)))
            heading.layout().setContentsMargins(edge, 0, edge, 0)
            heading.layout().setSpacing(5 if squeezed else 9)
        for body in self.contents:
            edge = max(8, min(19, round(self.width() * .009)))
            body.setContentsMargins(edge, 1, edge, 4)
        self.overlap_label.setVisible(wide)
        self.overlap.setFixedWidth(116 if wide else (92 if squeezed else 108))
        self.overlap.setStyleSheet(f"font-size:{11 if squeezed else 12}px;")
        self.extract.setStyleSheet(f"font-size:{11 if squeezed else 12}px;")
        super().resizeEvent(event)

    def make_dial(self, key, label, scope, default, color):
        widget = QWidget()
        widget.setObjectName(f"haDial_{key}")
        widget.setSizePolicy(IGNORE, EXPAND)
        widget.setToolTip(f"{label} · {scope}")
        layout = _column(widget, gap=1)
        reset_row = _row(gap=1)
        reset_row.addStretch()
        reset_row.addWidget(_label(label, "#cdd0d5", 12))
        reset = _icon(self.host, "reset", f"重置{label}", partial(self.set_dial, key, default, True),
                      size=10, color="#92949a", width=16)
        reset.setFixedHeight(18)
        reset_row.addWidget(reset)
        reset_row.addStretch()
        layout.addLayout(reset_row)
        value = _separation(self.host, self.host.sel[1]) if key == "separate" else self.host.data[key]
        dial = _Dial(label, color, value, default, partial(self.set_dial, key))
        dial.setObjectName(f"haSlider_{key}")
        layout.addWidget(dial, 1)
        spin = QSpinBox()
        spin.setObjectName(f"haValue_{key}")
        spin.setAccessibleName(f"{label}数值")
        spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        spin.setRange(0, 100)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        spin.setSuffix(" %")
        spin.setAlignment(CENTER)
        spin.setFixedSize(60, 22)
        spin.setStyleSheet(
            "QSpinBox{border:1px solid #3b3c41;background:#1a1b1d;border-radius:2px;"
            "font-family:Consolas;font-size:11px;font-weight:600;}"
            "QSpinBox:focus{border-color:#cb6b5c;}"
        )
        spin.valueChanged.connect(partial(self.set_dial, key))
        layout.addWidget(spin, 0, Qt.AlignmentFlag.AlignHCenter)
        self.dials[key] = dial, spin
        if key == "separate" and not self.host.data["extract"]:
            widget.setEnabled(False)
            widget.setStyleSheet("QLabel{color:#73757a;}")
        return widget

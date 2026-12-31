"""V2.1 components for meteor review and output."""

from localization import tr
from collections import defaultdict
from math import hypot
from controls import info_label
from theme import set_label_icon, theme_color

from PyQt6.QtCore import QPoint, QRect, QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygon
from PyQt6.QtWidgets import (
    QAbstractButton, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

ACCENT = "#ff604e"
TEXT = "#d7d9dc"
MUTED = "#aab0b7"
GREEN = "#65d5ac"
AMBER = "#efb96b"
RED = "#f3a59c"
LINE = "#121315"
SIDEBAR = "#232426"
HEADER = "#27282b"
VOTES = ("待定", "保留", "排除", "无候选", "定位失败")
VOTE_ICONS = ("clock", "check", "close", "search", "warning")
VOTE_COLORS = (AMBER, GREEN, "#9b9faa", MUTED, RED)
PRESETS = (
    ("完整交付", "stack", (True, True, False, False, False, False)),
    ("仅全景", "pano", (True, False, False, False, False, False)),
    ("流星层", "meteor", (False, False, False, False, False, True)),
    ("Hα 图层", "alpha", (False, False, True, True, True, False)),
    ("自定义", "sliders", ()),
)
OUTPUT_KEYS = ("base", "meteors", "merge", "separateHa", "rgbHa", "layerOnly")
PLAIN = """
QPushButton {background: transparent; border: 0; color: #c9cbd1; padding: 0 4px;}
QPushButton:hover {background: #34363a; color: white;}
QPushButton:checked {background: #3a3c40; color: #f6f6f7;}
QPushButton:disabled {color: #72757a;}
"""
STANDARD = """
QPushButton {background:#36373b; border:1px solid #4b4d52; border-radius:4px;
  color:#e4e5e8; padding:2px 7px;}
QPushButton:hover {background:#46484d; border-color:#5a5d62;}
QPushButton:disabled {color:#73767b; background:#292a2e; border-color:#333438;}
"""
ACCENT_BUTTON = """
QPushButton {background:#ff6354; border:1px solid #ff7264; border-radius:4px;
  color:#18191b; font-weight:600; padding:2px 7px;}
QPushButton:hover {background:#ff7e6d;}
QPushButton:disabled {background:#3b3c3f; border-color:#48494c; color:#838589;}
"""


def _container(vertical=True, margins=(0, 0, 0, 0), gap=0):
    widget = QWidget()
    layout = QVBoxLayout(widget) if vertical else QHBoxLayout(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    return widget, layout


def _background(widget, color, border=""):
    widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    name = f"meteor_{id(widget)}"
    widget.setObjectName(name)
    suffix = f"border-bottom:1px solid {border};" if border else ""
    widget.setStyleSheet(f"QWidget#{name} {{background:{color}; {suffix}}}")


def _label(text, color=TEXT, size=12, mono=False, bold=False):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    font = "Consolas" if mono else '"Segoe UI", "Microsoft YaHei UI"'
    label.setStyleSheet(
        f"color:{color}; font-family:{font}; font-size:{size}px; "
        f"font-weight:{'600' if bold else '400'}; background:transparent;"
    )
    return label


def _icon(host, name, color=TEXT, size=15):
    label = QLabel()
    label.setFixedSize(size, size)
    set_label_icon(label, host.icon(name, size, color), size)
    return label


def _button(host, text, callback, icon="", color=TEXT, style=STANDARD, height=29,
            tooltip="", width=0, checked=None):
    button = QPushButton(text)
    button.setMinimumWidth(0)
    button.setFixedHeight(height)
    button.setStyleSheet(style)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon:
        button.setIcon(host.icon(icon, 15, color))
        button.setIconSize(QSize(15, 15))
    if width:
        button.setFixedWidth(width)
    if tooltip:
        button.setToolTip(tooltip)
        if not text:
            button.setAccessibleName(tooltip)
    if checked is not None:
        button.setCheckable(True)
        button.setChecked(checked)
    button.clicked.connect(lambda _checked=False: callback())
    return button


def _tool(host, icon, tooltip, callback, checked=False, width=28):
    style = PLAIN
    if checked:
        style = PLAIN + "QPushButton {background:#382c2b;}"
    return _button(
        host, "", callback, icon, "#ff826b" if checked else MUTED, style, 26,
        tooltip, width,
    )


def _line():
    line = QFrame()
    line.setFixedSize(1, 16)
    line.setStyleSheet("background:#38393d; border:0;")
    return line


def _dot(color):
    dot = QWidget()
    dot.setFixedSize(5, 5)
    dot.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    dot.setStyleSheet(f"background:{color}; border-radius:2px;")
    return dot


def _state(host, text, color=GREEN, icon=""):
    widget, row = _container(False, gap=5)
    row.addWidget(_icon(host, icon, color, 13) if icon else _dot(color))
    row.addWidget(_label(text, color, 11))
    return widget


def _info(title, value, color=TEXT):
    widget, row = _container(False, gap=4)
    widget.setMinimumHeight(20)
    row.addWidget(info_label(title, MUTED))
    row.addStretch()
    row.addWidget(info_label(value, color) if isinstance(value, str) else value)
    return widget


def _note(text, color=MUTED):
    label = _label(text, color)
    label.setWordWrap(True)
    return label


def _body(gap=10, side=16, top=12, bottom=13):
    return _container(True, (side, top, side, bottom), gap)


def _bar(title, trailing=None):
    bar, row = _container(False, (14, 0, 13, 0), 6)
    _background(bar, HEADER, LINE)
    bar.setFixedHeight(39)
    row.addWidget(_label(title, size=13, bold=True))
    row.addStretch()
    if trailing is not None:
        row.addWidget(_label(trailing, MUTED, 11, True) if isinstance(trailing, str) else trailing)
    return bar


def _section(host, key, title, body, tail=None, opened=True):
    panel, layout = _container()
    head, row = _container(False, (9, 0, 12, 0), 4)
    _background(head, HEADER, LINE)
    head.setFixedHeight(39)
    if not hasattr(host, "_meteor_sections"):
        host._meteor_sections = {}
    opened = host._meteor_sections.get(key, opened)
    button = _button(host, title, lambda: toggle(), "down" if opened else "right",
                     MUTED, PLAIN + "QPushButton {font-size:13px;font-weight:600;}", 33)
    button.setIconSize(QSize(15,11))
    row.addWidget(button)
    row.addStretch()
    if tail is not None:
        row.addWidget(_label(tail, MUTED, 11, True) if isinstance(tail, str) else tail)
    layout.addWidget(head)
    layout.addWidget(body)
    body.setVisible(opened)

    def toggle():
        expanded = body.isHidden()
        host._meteor_sections[key] = expanded
        button.setIcon(host.icon("down" if expanded else "right", 15, MUTED))
        body.setVisible(expanded)

    return panel


def _scroll_area(horizontal=False):
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setMinimumSize(0, 0)
    scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    scroll.setStyleSheet("QScrollArea {background:transparent; border:0;}")
    off = Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    if horizontal:
        scroll.setHorizontalScrollBarPolicy(off)
        scroll.setVerticalScrollBarPolicy(off)
    else:
        scroll.setHorizontalScrollBarPolicy(off)
    return scroll


def _scroll_memory(host, key, bar, restore):
    if not hasattr(host, "_meteor_scroll"):
        host._meteor_scroll = {}
    stored = host._meteor_scroll.get(key, 0)

    def initialize():
        from PyQt6 import sip
        if sip.isdeleted(bar):return
        bar.setValue(stored)
        restore()
        bar.valueChanged.connect(lambda val: host._meteor_scroll.update({key: val}))

    return initialize


def _set(host, attr, value):
    setattr(host, attr, value)
    host.refresh()


def _manual_draft(host):
    if host.tool == "manual" and getattr(getattr(host, "canvas", None), "points", ()):
        host.notice("请先闭合选区或按 Esc 退出")
        return True
    return False


def _select_candidate(host, candidate):
    if not _manual_draft(host):
        host.choose(candidate)


def _set_filter(host, state):
    if _manual_draft(host):
        return
    host.filter = state
    ordered = host.ordered()
    if ordered and host.sel[2] not in ordered:
        host.choose(ordered[0])
    else:
        host.refresh()


def _show_issue(host, candidate):
    host.sel[2] = candidate
    if callable(getattr(host, "locate_issue", None)):
        host.locate_issue(candidate)
        return
    host.currentIssue = candidate
    host.panel = 1
    host.mode(3)


def _back_to_track(host):
    if host.currentIssue >= 0:
        host.sel[2] = host.currentIssue
    host.go(3)


class _ResetSlider(QSlider):
    def __init__(self, reset):
        super().__init__(Qt.Orientation.Horizontal)
        self._reset = reset

    def mouseDoubleClickEvent(self, event):
        self._reset()
        event.accept()


class _ImageButton(QAbstractButton):
    """A keyboard-focusable thumbnail with image and independent status overlays."""

    def __init__(self, host, pixmap, name, click, mode, candidate=None, selected=False):
        super().__init__()
        self.host = host
        from thumbnails import bind
        bind(self, pixmap)
        self.mode = mode
        self.candidate = candidate
        self.selected = selected
        self.mark = None
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(lambda: click())
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        if candidate is not None:
            self.state = host.data["states"][candidate]
            self.issue = host.issue(candidate)
            self.spans = _pixels(host, candidate)
            self.hand = str(candidate) in host.data["polys"]
        else:
            self.state, self.issue, self.spans, self.hand = 0, "", 0, False

    def mousePressEvent(self, event):
        if self.mode == "pair" and event.button() == Qt.MouseButton.LeftButton:
            self.mark = event.position().toPoint()
            self.update()
        super().mousePressEvent(event)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = self.rect().adjusted(0, 0, -1, -1)
        painter.fillRect(self.rect(), QColor("#0f1318"))
        if not self.pixmap.isNull():
            size = self.pixmap.size()
            size.scale(self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding)
            target = QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
                           size.width(), size.height())
            if self.mode == "clip" and self.state == 2:
                painter.setOpacity(0.48)
            painter.drawPixmap(target, self.pixmap)
            painter.setOpacity(1.0)
        if self.mode == "clip":
            self._paint_clip(painter)
        elif self.mode == "output":
            self._paint_issue(painter)
        elif self.mode == "detail":
            pen = QPen(QColor("#ff7666"), 1.0, Qt.PenStyle.DashLine)
            painter.save()
            painter.translate(self.width() / 2, self.height() / 2)
            painter.rotate(-14)
            half = round(self.width() * 0.315)
            painter.setPen(pen)
            painter.drawRoundedRect(-half, -4, half * 2, 8, 4, 4)
            painter.restore()
            self.host.icon("search", 15, "#f1f2f4", adaptive=False).paint(
                painter, self.width() - 22, self.height() - 22, 15, 15
            )
        elif self.mark is not None:
            painter.setPen(QPen(QColor("#ffe284"), 1.5))
            painter.drawEllipse(self.mark, 5, 5)
        color = ACCENT if self.selected else "#bfc7d3" if self.underMouse() or self.hasFocus() else "#22ffffff"
        stroke = 2 if self.selected else 1
        painter.setPen(QPen(QColor(color), stroke))
        painter.drawRoundedRect(bounds.adjusted(stroke // 2, stroke // 2, 0, 0), 3, 3)
        painter.end()

    def _paint_clip(self, painter):
        if self.state >= 3:
            bg = "#482427" if self.state == 4 else "#292b30"
            painter.fillRect(self.rect(), theme_color(bg, "surface"))
            font = painter.font()
            font.setPixelSize(12)
            painter.setFont(font)
            text = VOTES[self.state]
            width = painter.fontMetrics().horizontalAdvance(tr(text))
            left = (self.width() - (width + 20)) // 2
            color = VOTE_COLORS[self.state]
            self.host.icon(VOTE_ICONS[self.state], 14, color).paint(
                painter, left, (self.height() - 14) // 2, 14, 14
            )
            painter.setPen(theme_color(color))
            painter.drawText(QRect(left + 20, 0, width + 1, self.height()),
                             Qt.AlignmentFlag.AlignVCenter, tr(text))
            return
        height = 16 if self.window().height() <= 875 else 20
        y = self.height() - height
        painter.fillRect(QRect(0, y, self.width(), height),
                         QColor(("#eb83511a", "#ed255975", "#ea40424a")[self.state]))
        mid = y + (height - 11) // 2
        self.host.icon(VOTE_ICONS[self.state], 11, "#f4f8fb", adaptive=False).paint(painter, 6, mid, 11, 11)
        painter.setPen(QColor("#f4f8fb"))
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        tag = "手工" if self.hand else f"#{self.candidate + 1:02d}"
        painter.drawText(QRect(22, y, self.width() - 22, height), Qt.AlignmentFlag.AlignVCenter, tr(tag))
        if self.width() >= 68:
            font.setFamily("Consolas")
            font.setBold(True)
            font.setPixelSize(10)
            painter.setFont(font)
            painter.drawText(QRect(44, y, self.width() - 49, height),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                             tr(f"{self.spans} px"))

    def _paint_issue(self, painter):
        font = painter.font()
        font.setFamily("Consolas")
        font.setPixelSize(11)
        painter.setFont(font)
        painter.fillRect(QRect(3, 3, 22, 16), QColor("#dc191a1d"))
        painter.setPen(QColor("#f1f2f4"))
        painter.drawText(QRect(3, 3, 22, 16), Qt.AlignmentFlag.AlignCenter, tr(f"{self.candidate + 1:02d}"))
        confirmed = self.issue == "触及边界" and self.host.data["clipOK"]
        tag = "已确认裁切" if confirmed else self.issue
        font.setFamily("Microsoft YaHei UI")
        painter.setFont(font)
        width = painter.fontMetrics().horizontalAdvance(tr(tag)) + 8
        box = QRect(self.width() - width - 3, self.height() - 21, width, 18)
        painter.fillRect(box, QColor("#eb191a1c"))
        color = GREEN if confirmed or self.issue == "画布内" else RED if self.issue == "画布外" else AMBER
        painter.setPen(QColor(color))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, tr(tag))


def _pixels(host, candidate):
    x, y, end_x, end_y = host.track(candidate)
    return int(hypot(end_x - x, end_y - y) * 8256 / 1672 + 0.5)


def _toggle_brush(host):
    if host.tool != "brush" and not host.data["mask"]:
        host.checkpoint()
        host.data["mask"] = True
    host.toggle_tool("brush")


def _filter_button(host, state, count, active):
    name = "全部" if state == -1 else VOTES[state]
    button = _button(host, "", lambda: _set_filter(host, state), style=PLAIN, height=24,
                     checked=active)
    button.setAccessibleName(f"{name} {count}")
    layout = QHBoxLayout(button)
    layout.setContentsMargins(6, 0, 6, 0)
    layout.setSpacing(4)
    if state >= 0:
        layout.addWidget(_dot(VOTE_COLORS[state]))
    for text, mono in ((name, False), (str(count), True)):
        label = _label(text, TEXT if active else "#bec1c7", 11 if mono else 12, mono)
        layout.addWidget(label)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    button.setMinimumWidth(layout.sizeHint().width())
    return button


class _StripScroll(QScrollArea):
    def __init__(self, content):
        super().__init__()
        self.setWidget(content)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet("QScrollArea {background:transparent; border:0;}")

    def wheelEvent(self, event):
        delta = event.pixelDelta()
        step = delta.x() or delta.y()
        if not step:
            delta = event.angleDelta()
            step = (delta.x() or delta.y()) // 2
        bar = self.horizontalScrollBar()
        bar.setValue(bar.value() - step)
        event.accept()


class _Marker(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, _event):
        painter = QPainter(self)
        half = self.width() // 2
        painter.fillRect(half, 0, 1, self.height(), QColor("#acff7666"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ACCENT))
        painter.drawPolygon(QPolygon([
            QPoint(half - 5, 0), QPoint(half + 5, 0), QPoint(half + 5, 6),
            QPoint(half, 10), QPoint(half - 5, 6),
        ]))
        painter.end()


class _Lane(QWidget):
    def __init__(self, host, ids, active):
        super().__init__()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 1, 0)
        column.setSpacing(0)
        self.setMinimumHeight(0)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Ignored)
        file = host.file(2, ids[0]).rsplit(".", 1)[0]
        header = _label(file, "#ffffff" if active else "#a9acb5", 11, True)
        header.setStyleSheet(header.styleSheet() + (
            "background:#393535; padding-left:8px;" if active else
            "background:#26272c; padding-left:8px;"
        ))
        header.setFixedHeight(21)
        column.addWidget(header)
        tracks, tracks_layout = _container(True, (2, 3, 1, 0), 2)
        column.addWidget(tracks, 1)
        self.current = None
        for i in ids:
            state = host.data["states"][i]
            hint = f"{host.file(2, i)} · {VOTES[state]}"
            if state < 3:
                hint = f"{host.file(2, i)} · 候选 {i + 1:02d} · {VOTES[state]}"
            clip = _ImageButton(host, host.thumb(2, i, 204, 115, "track") if state < 3 else QPixmap(),
                                hint, lambda j=i: _select_candidate(host, j), "clip", i, host.sel[2] == i)
            clip.setObjectName(f"meteor_candidate_{i}")
            tracks_layout.addWidget(clip, 1)
            if host.sel[2] == i:
                self.current = clip
        self.marker = _Marker(self) if active else None
        if self.marker is not None:
            self.marker.raise_()

    def resizeEvent(self, event):
        if self.marker is not None:
            self.marker.setGeometry(self.rect())
        super().resizeEvent(event)


def _strip_tiles(host):
    output = host.page == 4
    margin = (15, 9, 15, 14) if output else (13, 0, 13, 6)
    content, row = _container(False, margin, 10 if output else 0)
    _background(content, "#1e1f21" if output else "#191a1d")
    tiles = []
    selected = None
    if output:
        for i in host.output_ids():
            tile, layout = _container(gap=3)
            button = _ImageButton(host, host.thumb(2, i, 204, 115, "track"),
                                  f"候选 {i + 1:02d} · {host.issue(i)}",
                                  lambda j=i: _show_issue(host, j), "output", i,
                                  host.currentIssue == i)
            button.setObjectName(f"meteor_issue_{i}")
            name = _label(f"候选 {i + 1:02d}", MUTED, 11)
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(button, 1)
            layout.addWidget(name)
            if host.currentIssue == i:
                selected = button
            tiles.append(tile)
    else:
        ids = list(host.ordered())
        if host.filter == -1:
            ids.extend(i for i, state in enumerate(host.data["states"]) if state >= 3)
        by_photo = defaultdict(list)
        sources = host.data["sourceIds"]
        for i in ids:
            by_photo[sources[i] if i < len(sources) else i].append(i)
        for _, candidates in sorted(by_photo.items()):
            track = _Lane(host, candidates, host.sel[2] in candidates)
            if track.current is not None:
                selected = track.current
            tiles.append(track)

    for tile in tiles:
        tile.setFixedWidth(host.thumbnail_width)
        row.addWidget(tile)
    if not tiles:
        message = "没有符合条件的选区" if output else "当前筛选下没有候选"
        row.addWidget(_label(message, MUTED))
        if not output:
            row.addSpacing(10)
            row.addWidget(_button(host, "查看全部", lambda: _set_filter(host, -1)))
    row.addStretch(1)
    return _StripScroll(content), tiles, selected


def _bottom_panel(host):
    output = host.page == 4
    panel, column = _container()
    panel.setMinimumSize(0, 0)
    bar, row = _container(False, (13, 0, 9, 0), 6)
    _background(bar, "#262729", "#141517")
    bar.setFixedHeight(37)
    row.addWidget(_icon(host, "target" if output else "strip", TEXT, 16))
    title = _label("范围检查" if output else "候选审阅", TEXT, 13, bold=True)
    row.addWidget(title)
    title_divider = _line()
    row.addWidget(title_divider)

    if output:
        count = _label(f"启用选区   {len(host.kept())}", MUTED)
        row.addWidget(count)
        row.addWidget(_line())
        issues = sum(host.issue(i) != "画布内" for i in host.kept())
        wording = "显示全部" if host.onlyIssues else "只看异常"
        only_issues = _button(host, f"{wording}   {issues}", lambda: _set(
            host, "onlyIssues", not host.onlyIssues
        ), "warning", AMBER, PLAIN + f"QPushButton {{color:{AMBER};}}", 26)
        row.addWidget(only_issues)
        row.addWidget(_button(host, "返回流星审阅", lambda: _back_to_track(host),
                              "meteor", MUTED, PLAIN, 26))
    else:
        def select_tool():
            if host.tool:
                host.toggle_tool(host.tool)

        row.addWidget(_tool(host, "select", "选择", select_tool, not host.tool))
        row.addWidget(_tool(host, "polygon", "手工圈选流星  P", lambda: host.toggle_tool("manual"),
                            host.tool == "manual"))
        row.addWidget(_tool(host, "brush", "修正天空遮罩  M", lambda: _toggle_brush(host),
                            host.tool == "brush"))
        row.addWidget(_line())
        states = host.data["states"]
        for state in (-1, 1, 0, 2):
            count = sum(v < 3 for v in states) if state == -1 else states.count(state)
            row.addWidget(_filter_button(host, state, count, state == host.filter))

    row.addStretch(1)
    quick = None
    if not output:
        quick, actions = _container(False, gap=1)
        for vote, hotkey in ((1, "A"), (0, "U"), (2, "X")):
            button = _tool(host, VOTE_ICONS[vote], f"{VOTES[vote]}  {hotkey}", lambda v=vote: host.vote(v))
            button.setEnabled(host.data["states"][host.sel[2]] < 3)
            actions.addWidget(button)
        actions.addWidget(_line())
        actions.addWidget(_tool(host, "skip", "下一条待定  N", host.next_pending))
        row.addWidget(quick)
        row.addStretch(1)

    scroll, tiles, selected = _strip_tiles(host)
    scale, scale_row = _container(False, gap=2)
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(86, 180)
    slider.setValue(host.thumbnail_width)
    slider.setAccessibleName("缩略图尺寸")
    slider.setFixedWidth(82)
    slider.setStyleSheet("""
        QSlider::groove:horizontal {height:3px; background:#101113; border-radius:1px;}
        QSlider::sub-page:horizontal {background:#bfc1c5;}
        QSlider::handle:horizontal {background:#d8dadd; width:10px; margin:-4px 0; border-radius:5px;}
    """)

    def resize_tiles(value):
        host.thumbnail_width = value
        for tile in tiles:
            tile.setFixedWidth(value)

    slider.valueChanged.connect(resize_tiles)
    scale_row.addWidget(_tool(host, "minus", "缩小缩略图", lambda: slider.setValue(slider.value() - 12),
                              width=20))
    scale_row.addWidget(slider)
    scale_row.addWidget(_tool(host, "plus", "放大缩略图", lambda: slider.setValue(slider.value() + 12),
                              width=20))
    scale_row.addWidget(_line())
    row.addWidget(scale)
    bar_value = scroll.horizontalScrollBar()

    def step(direction):
        bar_value.setValue(bar_value.value() + direction * int(scroll.viewport().width() * 0.76))

    row.addWidget(_tool(host, "left", "向前滚动", lambda: step(-1), width=24))
    row.addWidget(_tool(host, "right", "向后滚动", lambda: step(1), width=24))
    column.addWidget(bar)
    column.addWidget(scroll, 1)

    def reveal():
        if selected is not None:
            left = selected.mapTo(scroll.widget(), QPoint()).x()
            end = left + selected.width()
            visible_left = bar_value.value()
            span = scroll.viewport().width()
            if left < visible_left or end > visible_left + span:
                bar_value.setValue(left + (selected.width() - span) // 2)

    key = ("bottom", host.page, host.onlyIssues if output else host.filter)
    last_key = getattr(host, "_meteor_last_strip", None)
    last_selection = getattr(host, "_meteor_last_selection", None)
    selection = host.currentIssue if output else host.sel[2]
    host._meteor_last_strip = key
    host._meteor_last_selection = selection
    init = _scroll_memory(host, key, bar_value,
                          reveal if selection != last_selection or last_key != key else lambda: None)
    QTimer.singleShot(0, init)

    def resize(event):
        width = event.size().width()
        compact = width < 740
        scale.setVisible(not compact)
        title.setVisible(not compact)
        title_divider.setVisible(not compact)
        if quick is not None:
            quick.setVisible(width >= 1000)
        height = panel.window().height()
        bar.setFixedHeight(40 if width >= 1680 and height >= 950 else 33 if height <= 810 else 37)

    panel.resizeEvent = resize
    return panel

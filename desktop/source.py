"""V2.1 素材池与全景拼接共用控件。"""

from localization import tr
from dataclasses import dataclass
from controls import inspector_tabs, info_label
from theme import set_label_icon, theme_color

from PyQt6.QtCore import QPoint, QRect, QRectF, QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QAbstractButton, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

GROUPS = ("底图照片", "Hα 照片", "流星照片")
BINS = ("全部素材", *GROUPS, "待确认", "需处理", "未参与", "", "")
BIN_ICONS = ("opened", "folder", "folder", "folder", "clock", "warning", "blind", "", "")
STATUSES = ("已就绪", "待确认", "需处理", "未参与")
STATUS_COLORS = ("#65d5ac", "#efb96b", "#ff9386", "#aeb1b5")
PROJECTIONS = ("按覆盖范围自动选择", "直线投影", "圆柱投影", "等距柱状展开", "立体投影", "墨卡托", "纵向墨卡托")
ANGLES = {
    "pitch": ("球面俯仰", -60, 60),
    "roll": ("球面倾斜", -45, 45),
    "rotate": ("画面旋转", -180, 180),
    "wrap": ("展开起点", -180, 180),
}
PANO_KEYS = ("source", "kind", "projection", *ANGLES)
MUTED = "#aeb1b5"
TEXT = "#e0e1e4"
ACCENT = "#ff604e"
GREEN = "#65d5ac"
WAIT = "#efb96b"
HORIZONTAL = Qt.Orientation.Horizontal
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


@dataclass(frozen=True)
class Asset:
    g: int
    i: int
    name: str
    status: int


def _large(h):
    return h.width() >= 1680 and h.height() >= 950


def _vbox(widget=None, margins=(0, 0, 0, 0), spacing=0):
    layout = QVBoxLayout(widget) if widget is not None else QVBoxLayout()
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return layout


def _hbox(widget=None, margins=(0, 0, 0, 0), spacing=0):
    layout = QHBoxLayout(widget) if widget is not None else QHBoxLayout()
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return layout


def _after(widget, callback):
    timer = QTimer(widget)
    timer.setSingleShot(True)
    timer.timeout.connect(callback)
    timer.start(0)


def _line(height=1):
    line = QWidget()
    line.setFixedHeight(height)
    line.setStyleSheet("background: #101113")
    return line


def _label(text, color=TEXT, size=12, bold=False):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setStyleSheet(f"color: {color}; font-size: {size}px; font-weight: {600 if bold else 400}")
    label.setMinimumWidth(0)
    return label


def _icon(h, name, size=15, color=TEXT):
    label = QLabel()
    set_label_icon(label, h.icon(name, size, color), size)
    label.setFixedSize(size, size)
    return label


def _button(h, text, callback, icon="", *, kind="standard", tooltip=""):
    button = QPushButton(text)
    button.setMinimumWidth(0)
    if tooltip:
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
    if icon:
        button.setIcon(h.icon(icon, 14, "#c3c6cb"))
        button.setIconSize(QSize(14, 14))
    button.clicked.connect(callback)
    if kind == "tool":
        button.setFixedSize(23, 24)
        button.setStyleSheet(
            "QPushButton{background:transparent;padding:0;border:0;border-radius:3px}"
            "QPushButton:hover,QPushButton:checked{background:#414348}"
        )
    elif kind == "plain":
        button.setFixedHeight(23)
        button.setStyleSheet(
            "QPushButton{background:transparent;color:#b9bdc4;border:0}"
            "QPushButton:hover{background:#333538;color:#fff}"
        )
    else:
        primary = kind == "primary"
        border = "#616266" if primary else "#494b4e"
        background = "#3c3d41" if primary else "#37393c"
        button.setFixedHeight(32 if primary else 29)
        button.setStyleSheet(
            f"QPushButton{{background:{background};border:1px solid {border};padding:0 8px;"
            f"border-radius:{5 if primary else 4}px;color:#e2e3e5;font-size:{13 if _large(h) else 12}px;font-weight:{550 if primary else 400}}}"
            "QPushButton:hover{background:#414346;border-color:#626468}"
        )
    return button


def _bar(h, text, tail=None):
    bar = QWidget()
    bar.setObjectName("sourceSideBar")
    bar.setStyleSheet("QWidget#sourceSideBar{background:#262729;border-bottom:1px solid #17181a}")
    bar.setFixedHeight(39 if _large(h) else 30 if h.height() <= 810 else 35)
    layout = _hbox(bar, (15, 0, 12, 0), 5)
    layout.addWidget(_label(text, size=14 if _large(h) else 13, bold=True))
    layout.addStretch()
    if tail is not None:
        layout.addWidget(tail)
    return bar


def _good(h, text):
    item = QWidget()
    row = _hbox(item, spacing=5)
    row.addWidget(_icon(h, "ok", 13, GREEN))
    row.addWidget(_label(text, GREEN, 11))
    return item


def _info(label, value):
    widget = QWidget()
    widget.setMinimumHeight(20)
    row = _hbox(widget, spacing=7)
    row.addWidget(info_label(label, MUTED), 0)
    row.addStretch()
    row.addWidget(info_label(value, TEXT) if isinstance(value, str) else value, 0, Qt.AlignmentFlag.AlignRight)
    return widget


class _Scroll(QScrollArea):
    def __init__(self, *, horizontal=False):
        super().__init__()
        self.horizontal = horizontal
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        viewport = self.viewport()
        viewport.setObjectName("sourceViewport")
        color = "#1e1f21" if horizontal else "#232426"
        viewport.setStyleSheet(f"QWidget#sourceViewport{{background:{color}}}")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        if horizontal:
            self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumSize(0, 0)

    def minimumSizeHint(self):
        return QSize(0, 0)

    def wheelEvent(self, event):
        if self.horizontal:
            bar = self.horizontalScrollBar()
            delta = event.pixelDelta().x() or event.pixelDelta().y()
            if not delta:
                delta = (event.angleDelta().x() or event.angleDelta().y()) // 2
            bar.setValue(bar.value() - delta)
            event.accept()
        else:
            super().wheelEvent(event)


def _panel(h, name, scroll=None):
    if scroll is None:
        scroll = _Scroll()
    body = QWidget()
    layout = _vbox(body)
    scroll.setWidget(body)
    bar = scroll.verticalScrollBar()
    previous = getattr(h, name, 0)
    bar.valueChanged.connect(lambda value: setattr(h, name, value))
    _after(scroll, lambda: bar.setValue(previous))
    return scroll, layout


def _section(h, key, title, *widgets):
    outer = QWidget()
    stack = _vbox(outer)
    head = QPushButton(title)
    head.setStyleSheet(
        "QPushButton{background:#292a2d;color:#e6e7e8;border-radius:0;"
        "padding:0 13px;text-align:left;font-size:13px;font-weight:600}"
        "QPushButton:hover{background:#303135}"
    )
    head.setFixedHeight(39 if _large(h) else 33)
    head.setIconSize(QSize(15, 11))
    stack.addWidget(head)
    content = QWidget()
    margins = (19, 14, 19, 17) if _large(h) else (14, 9, 14, 12)
    if h.height() <= 810:
        # Leave room for the scrollbar while keeping compact controls centred.
        margins = (10, 9, 10 if h.width()*.217 >= 292 else 9, 12)
    fields = _vbox(content, margins, 13 if _large(h) else 8)
    for widget in widgets:
        fields.addWidget(widget)
    stack.addWidget(content)
    stack.addWidget(_line())
    if not hasattr(h, "source_closed"):
        h.source_closed = set()

    def update():
        opened = key not in h.source_closed
        content.setVisible(opened)
        head.setIcon(h.icon("down" if opened else "right", 11, MUTED))
        head.setAccessibleDescription("已展开" if opened else "已折叠")

    def toggle():
        if key in h.source_closed:
            h.source_closed.remove(key)
        else:
            h.source_closed.add(key)
        update()

    head.clicked.connect(toggle)
    update()
    return outer

class _BinRow(QAbstractButton):
    def __init__(self, h, index, count, active):
        super().__init__()
        self.title = BINS[index]
        self.count = str(count)
        self.active = active
        self.index = index
        self.glyph = h.icon(BIN_ICONS[index], 16, TEXT if active else "#b6b9bd") if index < 7 else None
        self.setFixedHeight(34 if _large(h) else 23 if h.height() <= 810 else 24 if h.height() <= 875 else 29)
        self.text_size = 14 if _large(h) else 13
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(f"{self.title}，{count} 张")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.active:
            painter.fillRect(self.rect(), theme_color("#3a3c3f", "surface"))
        elif self.underMouse() or self.hasFocus():
            painter.fillRect(self.rect(), theme_color("#303135", "surface"))
        if self.glyph:
            self.glyph.paint(painter, 16, (self.height() - 16) // 2, 16, 16)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(theme_color(WAIT if self.index == 7 else "#92b7e9"))
            painter.drawEllipse(QPoint(24, self.height() // 2), 3, 3)
        font = self.font()
        font.setBold(self.active)
        font.setPixelSize(self.text_size)
        painter.setFont(font)
        painter.setPen(theme_color("#f7f8f8" if self.active else "#c3c5c9"))
        width = max(0, self.width() - 83)
        name = painter.fontMetrics().elidedText(tr(self.title), Qt.TextElideMode.ElideRight, width)
        painter.drawText(QRect(42, 0, width, self.height()), LEFT, name)
        font.setFamily("Consolas")
        font.setPixelSize(11)
        painter.setFont(font)
        painter.setPen(theme_color(WAIT if self.index in (4, 5) else "#f6f6f8" if self.active else MUTED))
        painter.drawText(QRect(self.width() - 45, 0, 29, self.height()), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tr(self.count))


def _inspector(h, labels, icons, index):
    root = QWidget()
    shell = _vbox(root)
    shell.addWidget(inspector_tabs(h, list(zip(labels, icons)), index, lambda i: _set_panel(h, i)))
    panel, body = _panel(h, "source_inspector_y" if h.page == 0 else "pano_inspector_y")
    shell.addWidget(panel, 1)

    actions = QWidget()
    actions.setObjectName("sourceActions")
    actions.setStyleSheet("QWidget#sourceActions{background:#252628;border-top:1px solid #101113}")
    action_layout = _vbox(actions, (16, 12, 16, 12), 6)
    shell.addWidget(actions)
    return root, body, action_layout


class _PanoPreview(QAbstractButton):
    def __init__(self, h):
        super().__init__()
        self.host = h
        self.pixmap = h.thumb(0, 0, 480, 270, "ref")
        self.enlarge = h.icon("expand", 16, adaptive=False)
        self.setToolTip("全景预览")
        self.setAccessibleName("全景预览")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFixedHeight(160 if _large(h) else 113)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 3, 3)
        painter.save()
        painter.setClipPath(clip)
        painter.fillRect(self.rect(), QColor("#17181a"))
        if not self.pixmap.isNull():
            _draw_cover(painter, self.rect(), self.pixmap)
        painter.restore()
        painter.setPen(QPen(QColor("#b0b3b9" if self.underMouse() or self.hasFocus() else "#16171a")))
        painter.drawRoundedRect(rect, 3, 3)
        self.enlarge.paint(painter, self.width() - 24, self.height() - 22, 16, 16)


class _PanoScroll(_Scroll):
    def __init__(self):
        super().__init__()
        self.preview = None
        self.picture = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.preview is None:
            return
        height = self.picture.host.workspace_height
        if height <= 680:
            self.preview.layout().setContentsMargins(12, 7, 12, 7)
            self.picture.setFixedHeight(max(54, min(90, round(.14 * height))))
        else:
            self.preview.layout().setContentsMargins(14, min(14, round(.015 * height)), 14, 10)
            self.picture.setFixedHeight(max(63, min(160, round(.19 * height))))


def _set_panel(h, index):
    if h.panel != index:
        h.panel = index
        h.pano_inspector_y = 0
        h.refresh()


def _draw_cover(painter, target, pixmap):
    source = QRectF(pixmap.rect())
    ratio = target.width() / max(1, target.height())
    if source.width() > ratio * source.height():
        width = ratio * source.height()
        source.adjust((source.width() - width) / 2, 0, (width - source.width()) / 2, 0)
    else:
        height = source.width() / max(.01, ratio)
        source.adjust(0, (source.height() - height) / 2, 0, (height - source.height()) / 2)
    painter.drawPixmap(QRectF(target), pixmap, source)


class _Card(QAbstractButton):
    def __init__(self, h, asset, role, selected=False):
        super().__init__()
        self.host = h
        self.asset = asset
        self.role = role
        self.selected = selected
        self.pixmap = None
        self.last_size = None
        group, index, name, state = asset.g, asset.i, asset.name, asset.status
        self.tag = STATUSES[state] if state else ""
        self.tint = STATUS_COLORS[state]
        self.clicked.connect(lambda: h.select_asset(group, index))
        name = name + " · " + self.tag if self.tag else name
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        font = self.font()
        is_list = self.role == "list"
        if is_list:
            background = "#393b40" if self.selected else "#323438" if self.underMouse() else "#27292c"
            painter.fillRect(self.rect(), theme_color(background, "surface"))
            tile = QRect(8, 3, max(1, round(self.width() * .28)), max(1, self.height() - 6))
            text = QRect(tile.right() + 11, 0, max(0, self.width() - tile.right() - 16), self.height() // 2 - 1)
        else:
            text_height = 26 if self.role == "grid" else 22
            show_name = self.role == "grid" or not getattr(self.host, "hide_names", False)
            tile = QRect(0, 0, self.width(), max(1, self.height() - text_height))
            text = QRect(0, tile.bottom() + 1, self.width(), text_height if show_name else 0)
        tile_path = QPainterPath()
        tile_path.addRoundedRect(QRectF(tile), 3, 3)
        painter.save()
        painter.setClipPath(tile_path)
        painter.fillRect(tile, QColor("#131517"))
        size = tile.size()
        if size != self.last_size:
            from thumbnails import bind
            group, index = self.asset.g, self.asset.i
            bind(self, self.host.thumb(group, index, size.width(), size.height()))
            self.last_size = size
        if self.pixmap and not self.pixmap.isNull():
            _draw_cover(painter, tile, self.pixmap)
        painter.restore()
        color = ACCENT if self.selected else "#a2a4aa" if self.underMouse() or self.hasFocus() else "#25ffffff"
        painter.setPen(QPen(QColor(color), 2 if self.selected else 1))
        inset = 1 if self.selected else .5
        painter.drawRoundedRect(QRectF(tile).adjusted(inset, inset, -inset, -inset), 3, 3)

        if not is_list:
            self._badges(painter, tile)
        font.setPixelSize(12 if is_list or _large(self.host) or self.role == "grid" else 11)
        font.setBold(self.selected)
        painter.setFont(font)
        selected_color = "#ff988c" if self.role == "grid" else "#ffffff"
        painter.setPen(theme_color(selected_color if self.selected else MUTED))
        name = painter.fontMetrics().elidedText(tr(self.asset.name), Qt.TextElideMode.ElideMiddle, text.width())
        painter.drawText(text, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom if is_list else CENTER, name)
        if is_list:
            font.setPixelSize(11)
            font.setBold(False)
            painter.setFont(font)
            painter.setPen(theme_color(MUTED))
            bottom = QRect(text.x(), self.height() // 2 + 1, text.width(), self.height() // 2)
            painter.drawText(bottom, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, tr(f"{GROUPS[self.asset.g]}　16 位 TIFF"))

    def _badges(self, painter, tile):
        font = QFont("Consolas")
        font.setPixelSize(10)
        painter.setFont(font)
        index = QRect(tile.x() + 5, tile.y() + 4, 23, 14)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#9c0a0c0f"))
        painter.drawRoundedRect(QRectF(index), 2, 2)
        painter.setPen(QColor("#f1f2f3"))
        painter.drawText(index, CENTER, tr(f"{self.asset.i + 1:02}"))
        if self.tag:
            font = self.font()
            font.setPixelSize(11)
            painter.setFont(font)
            width = painter.fontMetrics().horizontalAdvance(tr(self.tag)) + 10
            badge = QRect(tile.right() - width - 4, tile.bottom() - 21, width, 17)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#d90b0e12"))
            painter.drawRoundedRect(QRectF(badge), 3, 3)
            painter.setPen(QColor(self.tint))
            painter.drawText(badge, CENTER, tr(self.tag))

class _GridContents(QWidget):

    def resizeEvent(self, event):
        self._arrange()
        super().resizeEvent(event)

    def _arrange(self):
        margin, gap, min_width = (20, 13, 178) if self.width() >= 650 else (12, 10, 135)
        if not self.cards:
            self.empty.setGeometry(margin, margin, max(0, self.width() - margin * 2), 27)
            self.setMinimumHeight(margin * 2 + 27)
            return
        available = max(1, self.width() - margin * 2)
        columns = max(1, (available + gap) // (min_width + gap))
        card_width = (available - (columns - 1) * gap) // columns
        card_height = round(card_width * 9 / 16) + 26
        for index, card in enumerate(self.cards):
            row, col = divmod(index, columns)
            card.setGeometry(margin + col * (card_width + gap), margin + row * (card_height + 16), card_width, card_height)
        rows = (len(self.cards) + columns - 1) // columns
        self.setMinimumHeight(margin * 2 + rows * card_height + (rows - 1) * 16)


def _divider():
    divider = QWidget()
    divider.setFixedSize(1, 18)
    divider.setStyleSheet("background:#414245")
    return divider

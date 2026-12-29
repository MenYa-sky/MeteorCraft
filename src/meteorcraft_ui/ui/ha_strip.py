"""Single-row contact sheet for Hα emission previews."""
from PyQt6.QtCore import QRect, QRectF, QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QAbstractItemView, QFrame, QListView, QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate

from .ha_thumbnails import ThumbnailLoader
from .item_hover import IndexHover
from .theme import TOKENS


SOURCE = Qt.ItemDataRole.UserRole
SIGNATURE = SOURCE + 1
STATUS = SOURCE + 2
COVERAGE = SOURCE + 3
CELL = QSize(178, 140)


def thumbnail_key(index):
    stamp = index.data(SIGNATURE)
    return (index.data(SOURCE), tuple(stamp)) if stamp else None


def card_rect(rect):
    return rect.adjusted(2, 2, -6, -3)


def check_rect(rect):
    card = card_rect(rect)
    return QRect(card.right() - 23, card.top() + 6, 18, 18)


class LayerCard(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return CELL

    def editorEvent(self, event, model, option, index):
        # The strip handles the painted indicator independently of item selection.
        return False

    def paint(self, painter, option, index):
        view = self.parent()
        key = thumbnail_key(index)
        thumbs = view.loader.get(key) if key else None
        enabled = index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.save()
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        card = card_rect(option.rect)
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(card), 7, 7)
        painter.setClipPath(shape)
        painter.fillPath(shape, QColor(TOKENS["surface_card"]))
        hover = QColor(TOKENS["surface_card_hover"])
        hover.setAlphaF(view.card_hover.value(index))
        painter.fillPath(shape, hover)
        image = QRect(card.left(), card.top(), card.width(), card.height() - 43)
        painter.fillRect(image, QColor(TOKENS["recessed"]))
        if thumbs:
            pixmap = thumbs[0 if enabled else 1]
            size = pixmap.size().scaled(image.size(), Qt.AspectRatioMode.KeepAspectRatio)
            dest = QRect(0, 0, size.width(), size.height())
            dest.moveCenter(image.center())
            painter.drawPixmap(dest, pixmap)
        else:
            painter.setPen(QColor(TOKENS["text_secondary"]))
            missing = not key or view.loader.failed(key)
            painter.drawText(image, Qt.AlignmentFlag.AlignCenter, "缩略图不可用" if missing else "正在载入…")

        indicator = check_rect(option.rect)
        painter.setBrush(QColor(TOKENS["accent"]) if enabled else QColor(TOKENS["surface_2"]))
        painter.setPen(QPen(QColor(TOKENS["accent"] if enabled else TOKENS["text_secondary"]), 1.2))
        painter.drawRoundedRect(indicator, 4, 4)
        if enabled:
            mark = QPainterPath()
            mark.moveTo(indicator.x()+4, indicator.y()+9)
            mark.lineTo(indicator.x()+8, indicator.y()+13)
            mark.lineTo(indicator.x()+14, indicator.y()+5)
            painter.setPen(QPen(QColor(TOKENS["on_accent"]), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(mark)

        footer = QRect(card.left()+8, image.bottom()+3, card.width()-16, 18)
        font = QFont(option.font)
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(TOKENS["text_primary" if enabled else "text_tertiary"]))
        name = painter.fontMetrics().elidedText(index.data(Qt.ItemDataRole.DisplayRole), Qt.TextElideMode.ElideMiddle, footer.width())
        painter.drawText(footer, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, name)
        line = footer.translated(0, 17)
        font.setWeight(QFont.Weight.Normal)
        font.setPixelSize(11)
        painter.setFont(font)
        status = index.data(STATUS)
        status_color = "st_err" if status in ("处理失败", "文件已变化") else "text_secondary"
        painter.setPen(QColor(TOKENS[status_color if enabled else "text_tertiary"]))
        painter.drawText(line, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, status)
        painter.setPen(QColor(TOKENS["text_secondary" if enabled else "text_tertiary"]))
        painter.drawText(line, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "覆盖 " + index.data(COVERAGE))
        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        edge = "accent_outline" if selected else "surface_3"
        painter.setPen(QPen(QColor(TOKENS[edge]), 2 if selected else 1))
        painter.drawRoundedRect(QRectF(card).adjusted(.5, .5, -.5, -.5), 7, 7)
        painter.restore()


class HaStrip(QListWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName("Hα 素材缩略图栏")
        self.setViewMode(QListView.ViewMode.ListMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setUniformItemSizes(True)
        self.setGridSize(CELL)
        self.setSpacing(0)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setObjectName("haStrip")
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFixedHeight(CELL.height() + self.horizontalScrollBar().sizeHint().height() + 2)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)
        self.card_hover = IndexHover(self)
        self.loader = ThumbnailLoader(self)
        self.loader.ready.connect(self._thumbnail_ready)
        self.setItemDelegate(LayerCard(self))
        self._pressed_check = None
        self._refresh = QTimer(self)
        self._refresh.setSingleShot(True)
        self._refresh.timeout.connect(self._request_visible)
        self.horizontalScrollBar().valueChanged.connect(self.schedule)

    def schedule(self):
        self._refresh.start(0)

    def sync_layers(self, layers, current, status_of):
        from pathlib import Path
        from PyQt6.QtCore import QSignalBlocker

        with QSignalBlocker(self):
            while self.count() > len(layers):
                self.takeItem(self.count() - 1)
            for index, layer in enumerate(layers):
                item = self.item(index) or QListWidgetItem(self)
                item.setText(Path(layer["path"]).name)
                item.setData(SOURCE, layer["path"])
                item.setData(SIGNATURE, layer["signature"])
                item.setData(STATUS, status_of(layer))
                coverage = layer.get("coverage")
                item.setData(COVERAGE, f"{coverage['ratio']:.1%}" if coverage else "—")
                item.setCheckState(Qt.CheckState.Checked if layer["include"] else Qt.CheckState.Unchecked)
            if layers and self.currentRow() != current:
                self.setCurrentRow(current)
                self.scrollToItem(self.currentItem())
        self.schedule()

    def _visible_rows(self):
        left = self.horizontalScrollBar().value()
        return range(left // CELL.width(), min(self.count(), (left + self.viewport().width()) // CELL.width() + 1))

    def _request_visible(self):
        keys = (thumbnail_key(self.model().index(row, 0)) for row in self._visible_rows())
        self.loader.set_visible([key for key in keys if key] if self.isVisible() else [])

    def _thumbnail_ready(self, key):
        for row in self._visible_rows():
            index = self.model().index(row, 0)
            if thumbnail_key(index) == key:
                self.viewport().update(self.visualRect(index))

    def showEvent(self, event):
        super().showEvent(event)
        self.schedule()

    def hideEvent(self, event):
        super().hideEvent(event)
        self.loader.set_visible([])

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.schedule()

    def wheelEvent(self, event):
        bar = self.horizontalScrollBar()
        if bar.maximum() and not (event.angleDelta().x() or event.pixelDelta().x()):
            delta = event.pixelDelta().y() or round(event.angleDelta().y() * CELL.width() / 120)
            bar.setValue(bar.value() - delta)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event):
        index = self.indexAt(event.pos())
        if (event.button() == Qt.MouseButton.LeftButton and index.isValid()
                and check_rect(self.visualRect(index)).adjusted(-3, -3, 3, 3).contains(event.pos())):
            self._pressed_check = self.item(index.row())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pressed_check is not None and event.button() == Qt.MouseButton.LeftButton:
            item, self._pressed_check = self._pressed_check, None
            index = self.indexAt(event.pos())
            if (index.isValid() and self.item(index.row()) is item
                    and check_rect(self.visualRect(index)).adjusted(-3, -3, 3, 3).contains(event.pos())):
                self._toggle(item)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and self.currentItem():
            self._toggle(self.currentItem())
            event.accept()
            return
        super().keyPressEvent(event)

    @staticmethod
    def _toggle(item):
        item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked else Qt.CheckState.Checked)

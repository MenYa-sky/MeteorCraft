"""Pointer feedback for popup choices, review lists and scroll handles."""
from PyQt5 import sip
from PyQt5.QtCore import QEvent, QModelIndex, QObject, QPersistentModelIndex, Qt
from PyQt5.QtGui import QColor, QCursor, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView, QAbstractScrollArea, QComboBox, QMenu, QScrollBar, QStyle, QStyledItemDelegate,
    QStyleOptionMenuItem, QStyleOptionSlider, QStyleOptionViewItem, QTreeWidget,
)

from .motion import HOVER_SETTLE_MS, SpringValue
from .theme import TOKENS


class _HoverLevels:
    """Keep a value only for the current item and items still fading out."""

    def __init__(self, owner, update):
        self.owner = owner
        self.update = update
        self.current = None
        self.levels = {}

    def _changed(self, key, amount):
        self.update(key)
        spring = self.levels.get(key)
        if spring is not None and amount == spring.target == 0:
            self.levels.pop(key).deleteLater()

    def move(self, key):
        if key == self.current:
            return
        old, self.current = self.current, key
        if old in self.levels:
            self.levels[old].move_to(0)
        if key is not None:
            spring = self.levels.get(key)
            if spring is None:
                spring = self.levels[key] = SpringValue(
                    self.owner, lambda value: self._changed(key, value), settle_ms=HOVER_SETTLE_MS)
            spring.move_to(1)
        self.update(key)

    def value(self, key):
        spring = self.levels.get(key)
        return spring.value if spring is not None else 0.0

    def start_at(self, key):
        if key is not None and self.current is None:
            self.move(key)
            self.levels[key].snap(1)

    def reset(self):
        self.current = None
        for spring in self.levels.values():
            spring.stop()
            spring.deleteLater()
        self.levels.clear()


class IndexHover(QObject):
    """Use persistent indexes so row removal and sorting cannot transfer a fade."""

    def __init__(self, view, *, popup=False):
        super().__init__(view)
        self.view = view
        self.popup = popup
        self.pointer = False
        self.rows = isinstance(view, QTreeWidget) and view.selectionBehavior() == QAbstractItemView.SelectRows
        self.levels = _HoverLevels(self, self._update)
        view.setMouseTracking(True)
        view.viewport().installEventFilter(self)
        view.installEventFilter(self)
        for bar in (view.horizontalScrollBar(), view.verticalScrollBar()):
            bar.valueChanged.connect(self._scroll)

    def _key(self, index):
        if index.isValid():
            return QPersistentModelIndex(index.sibling(index.row(), 0) if self.rows else index)

    def _update(self, key):
        if key is not None and key.isValid():
            rect = self.view.visualRect(QModelIndex(key))
            if self.rows:
                rect.setLeft(0)
                rect.setRight(self.view.viewport().width() - 1)
            self.view.viewport().update(rect)

    def _point(self, pos):
        if self.popup and not self.pointer:
            self.levels.start_at(self._key(self.view.currentIndex()))
        self.pointer = True
        index = self.view.indexAt(pos)
        self.levels.move(self._key(index) if index.flags() & Qt.ItemIsEnabled else None)

    def _scroll(self):
        if not sip.isdeleted(self.view) and self.pointer:
            viewport = self.view.viewport()
            self._point(viewport.mapFromGlobal(QCursor.pos()))

    def value(self, index):
        return self.levels.value(self._key(index))

    def eventFilter(self, widget, event):
        kind = event.type()
        if kind == QEvent.Hide or (self.popup and kind == QEvent.KeyPress):
            self.pointer = False
            self.levels.reset()
            if kind == QEvent.KeyPress:
                self.view.viewport().update()
        elif kind in (QEvent.MouseMove, QEvent.HoverMove, QEvent.HoverEnter, QEvent.Leave, QEvent.HoverLeave):
            if widget is not self.view.viewport():
                return False
            if kind in (QEvent.MouseMove, QEvent.HoverMove, QEvent.HoverEnter):
                self._point(event.pos())
            elif kind in (QEvent.Leave, QEvent.HoverLeave):
                self.levels.move(None)
        return False


def _draw_states(painter, rect, widget, amount, draw):
    """Use native style drawings for text, checks, icons and theme-dependent colors."""
    if amount <= 0 or amount >= 1:
        draw(painter, amount >= 1)
        return
    draw(painter, False)
    ratio = widget.devicePixelRatioF()
    layer = QPixmap(round(rect.width() * ratio), round(rect.height() * ratio))
    layer.setDevicePixelRatio(ratio)
    layer.fill(QColor(TOKENS["surface_1"]))
    local = QPainter(layer)
    local.translate(-rect.topLeft())
    draw(local, True)
    local.end()
    painter.save()
    painter.setOpacity(amount)
    painter.drawPixmap(rect.topLeft(), layer)
    painter.restore()


class _ChoiceDelegate(QStyledItemDelegate):
    def __init__(self, view, popup):
        super().__init__(view)
        self.original = view.itemDelegate()
        self.hover = IndexHover(view, popup=popup)

    def sizeHint(self, option, index):
        return self.original.sizeHint(option, index)

    def paint(self, painter, option, index):
        popup = self.hover.popup
        if popup and not self.hover.pointer or not option.state & QStyle.State_Enabled:
            self.original.paint(painter, option, index)
            return
        if not popup and option.state & QStyle.State_Selected:
            selected = QStyleOptionViewItem(option)
            selected.state &= ~QStyle.State_MouseOver
            self.original.paint(painter, selected, index)
            return
        def draw(target, active):
            state = QStyleOptionViewItem(option)
            flags = QStyle.State_MouseOver
            if popup:
                flags |= QStyle.State_Selected
            state.state &= ~flags
            if active:
                state.state |= flags
            self.original.paint(target, state, index)

        _draw_states(painter, option.rect, self.parent(), self.hover.value(index), draw)


class HoverMenu(QMenu):
    """Qt still owns action activation, keyboard navigation and menu geometry."""

    def __init__(self, *args):
        super().__init__(*args)
        self.levels = _HoverLevels(self, self._update_action)
        self.pointer = False

    def _update_action(self, action):
        if action is not None and not sip.isdeleted(action):
            self.update(self.actionGeometry(action))

    def mouseMoveEvent(self, event):
        if not self.pointer:
            self.levels.start_at(self.activeAction())
            self.pointer = True
        super().mouseMoveEvent(event)
        action = self.actionAt(event.pos())
        self.levels.move(action if action and action.isEnabled() and not action.isSeparator() else None)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.levels.move(None)

    def keyPressEvent(self, event):
        self.pointer = False
        self.levels.reset()
        super().keyPressEvent(event)
        self.update()

    def hideEvent(self, event):
        self.pointer = False
        self.levels.reset()
        super().hideEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        for action, spring in self.levels.levels.items():
            if sip.isdeleted(action) or not action.isVisible():
                continue
            rect = self.actionGeometry(action)
            if not rect.intersects(event.rect()):
                continue
            option = QStyleOptionMenuItem()
            self.initStyleOption(option, action)
            option.rect = rect
            def draw(target, active):
                option.state &= ~QStyle.State_Selected
                if active:
                    option.state |= QStyle.State_Selected
                self.style().drawControl(QStyle.CE_MenuItem, option, target, self)

            painter.fillRect(rect, QColor(TOKENS["surface_1"]))
            _draw_states(painter, rect, self, spring.value, draw)


class _ScrollHover(QObject):
    def __init__(self, bar):
        super().__init__(bar)
        self.bar = bar
        self.pos = None
        self.fade = SpringValue(self, lambda _: bar.update(), settle_ms=HOVER_SETTLE_MS)
        bar.setAttribute(Qt.WA_Hover)
        bar.installEventFilter(self)
        bar.valueChanged.connect(self._target)
        bar.rangeChanged.connect(self._target)

    def _option(self):
        option = QStyleOptionSlider()
        bar = self.bar
        if sip.ispycreated(bar):
            bar.initStyleOption(option)
        else:
            option.initFrom(bar)
            option.orientation = bar.orientation()
            option.minimum = bar.minimum()
            option.maximum = bar.maximum()
            option.sliderPosition = bar.sliderPosition()
            option.sliderValue = bar.value()
            option.singleStep = bar.singleStep()
            option.pageStep = bar.pageStep()
            option.upsideDown = bar.invertedAppearance()
            if bar.orientation() == Qt.Horizontal:
                option.state |= QStyle.State_Horizontal
        return option

    def _target(self):
        inside = (self.pos is not None and self.bar.isEnabled() and self.bar.style().hitTestComplexControl(
            QStyle.CC_ScrollBar, self._option(), self.pos, self.bar) == QStyle.SC_ScrollBarSlider)
        if self.fade.target != float(inside):
            self.fade.move_to(float(inside))

    def eventFilter(self, bar, event):
        kind = event.type()
        if kind in (QEvent.HoverEnter, QEvent.HoverMove, QEvent.MouseMove):
            self.pos = event.pos()
            self._target()
        elif kind in (QEvent.HoverLeave, QEvent.Leave, QEvent.EnabledChange):
            self.pos = None
            self._target()
        elif kind == QEvent.Hide:
            self.pos = None
            self.fade.snap(0)
        elif kind == QEvent.Paint and self.fade.value != self.fade.target:
            option = self._option()
            rect = bar.style().subControlRect(QStyle.CC_ScrollBar, option, QStyle.SC_ScrollBarSlider, bar)
            # All other subcontrols in the themed scrollbar are transparent.
            idle, active = (QColor(*map(int, TOKENS[token][5:-1].split(","))) for token in
                            ("scroll_handle", "scroll_handle_hover"))
            idle.setAlpha(round(idle.alpha() + (active.alpha() - idle.alpha()) * self.fade.value))
            painter = QPainter(bar)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(idle)
            painter.drawRoundedRect(rect, 4, 4)
            return True
        return False


class _ItemInstaller(QObject):
    def __init__(self, app):
        super().__init__(app)
        # Qt creates scroll-area handles and popup views in C++. Retain
        # Python virtual methods even when their wrappers would otherwise be
        # garbage collected while the native widget is still visible.
        self.controllers = {}

    def _retain(self, widget, controller):
        key = id(widget)
        self.controllers[key] = controller
        widget.destroyed.connect(lambda _=None: self.controllers.pop(key, None))

    def eventFilter(self, widget, event):
        if event.type() != QEvent.Show:
            return False
        if isinstance(widget, QScrollBar) and not hasattr(widget, "_handle_hover"):
            owner = widget
            # Embedded scrollbars belong to the nearest scroll area. File
            # pickers and other Qt-created dialogs own their internal views.
            while owner and owner is not widget.window() and not isinstance(owner, QAbstractScrollArea):
                owner = owner.parentWidget()
            if sip.ispycreated(widget) or (isinstance(owner, QAbstractScrollArea) and
                    (sip.ispycreated(owner) or self._combo_popup(owner))):
                widget._handle_hover = _ScrollHover(widget)
                self._retain(widget, widget._handle_hover)
        elif isinstance(widget, QAbstractItemView) and not isinstance(widget.itemDelegate(), _ChoiceDelegate):
            popup = self._combo_popup(widget)
            if popup or (isinstance(widget, QTreeWidget) and widget.objectName() in ("meteorTree", "recoveryTree")):
                delegate = _ChoiceDelegate(widget, popup)
                widget.setItemDelegate(delegate)
                self._retain(widget, delegate)
        return False

    @staticmethod
    def _combo_popup(view):
        combo = view.window().parentWidget()
        return (view.metaObject().className() == "QComboBoxListView"
                and isinstance(combo, QComboBox) and sip.ispycreated(combo))


def install_item_hover(app):
    app._item_hover_installer = _ItemInstaller(app)
    app.installEventFilter(app._item_hover_installer)

"""Real popup and review widgets keep native input during pointer fades."""
import gc
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtCore as C, QtGui as G, QtTest as T, QtWidgets as W, sip

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.frameless import NativeFrame, WindowControls
from meteorcraft_ui.ui.ha_strip import COVERAGE, STATUS, HaStrip
from meteorcraft_ui.ui.item_hover import HoverMenu
from meteorcraft_ui.ui.theme import apply_theme


class HoverTests(unittest.TestCase):
    def test_review_widgets_popups_and_native_caption(self):
        prepare_qt()
        app = W.QApplication.instance() or W.QApplication([])
        apply_theme(app)
        previous = app.property("meteorcraftReducedMotion")
        self.addCleanup(app.setProperty, "meteorcraftReducedMotion", previous)
        app.setProperty("meteorcraftReducedMotion", False)
        panel = W.QWidget()
        self.addCleanup(sip.delete, panel)
        row = W.QVBoxLayout(panel)
        controls = WindowControls(panel)
        tree = W.QTreeWidget()
        tree.setObjectName("recoveryTree")
        tree.addTopLevelItems([W.QTreeWidgetItem([name]) for name in ("First", "Second")])
        strip = HaStrip()
        item = W.QListWidgetItem("Layer", strip)
        item.setData(STATUS, "Ready")
        item.setData(COVERAGE, "100%")
        area = W.QScrollArea()
        content = W.QWidget()
        content.setFixedSize(800, 1000)
        area.setFixedSize(160, 64)
        area.setWidget(content)
        combo = W.QComboBox()
        combo.addItems(["First", "Second", "Third"])
        for widget in (controls, tree, strip, area, combo):
            row.addWidget(widget)
        panel.show()
        app.processEvents()

        def point(widget, pos):
            app.sendEvent(widget, G.QMouseEvent(C.QEvent.Type.MouseMove, C.QPointF(pos),
                          C.Qt.MouseButton.NoButton, C.Qt.MouseButton.NoButton, C.Qt.KeyboardModifier.NoModifier))

        def check_partial(value):
            T.QTest.qWait(45)
            self.assertGreater(value(), 0)
            self.assertLess(value(), 1)

        for view, hover, idx in ((tree, tree.itemDelegate().hover, tree.model().index(1, 0)),
                                 (strip, strip.card_hover, strip.model().index(0, 0))):
            point(view.viewport(), view.visualRect(idx).center())
            check_partial(lambda: hover.value(idx))
            app.sendEvent(view.viewport(), C.QEvent(C.QEvent.Type.Leave))
            T.QTest.qWait(360)
            self.assertEqual(hover.value(idx), 0)
        gc.collect()
        for bar in (area.verticalScrollBar(), area.horizontalScrollBar()):
            self.assertTrue(bar.isVisible())
            self.assertGreater(bar.maximum(), 0)
            option = W.QStyleOptionSlider()
            bar.initStyleOption(option)
            handle = bar.style().subControlRect(W.QStyle.ComplexControl.CC_ScrollBar, option, W.QStyle.SubControl.SC_ScrollBarSlider, bar)
            point(bar, handle.center())
            check_partial(lambda: bar._handle_hover.fade.value)
            self.assertEqual(bar.value(), 0)
        frame = NativeFrame(panel)
        frame.hover(controls.max_button)
        check_partial(lambda: controls.max_button.hover_fade.value)
        frame.hover(None)
        self.assertEqual(controls.max_button.hover_fade.target, 0)

        combo.showPopup()
        app.processEvents()
        gc.collect()
        view = combo.view()
        idx = view.model().index(1, 0)
        point(view.viewport(), view.visualRect(idx).center())
        check_partial(lambda: view.itemDelegate().hover.value(idx))
        T.QTest.keyClick(view, C.Qt.Key.Key_Down)
        self.assertFalse(view.itemDelegate().hover.pointer)
        T.QTest.keyClick(view, C.Qt.Key.Key_Return)
        self.assertEqual(combo.currentIndex(), 2)

        menu = HoverMenu(panel)
        first, second = (menu.addAction(name) for name in ("First", "Second"))
        menu.popup(panel.pos())
        app.processEvents()
        point(menu, menu.actionGeometry(second).center())
        check_partial(lambda: menu.levels.value(second))
        self.assertIs(menu.activeAction(), second)
        app.setProperty("meteorcraftReducedMotion", True)
        point(menu, menu.actionGeometry(first).center())
        self.assertEqual(menu.levels.value(first), 1)
        self.assertEqual(menu.levels.value(second), 0)
        menu.close()
        panel.close()

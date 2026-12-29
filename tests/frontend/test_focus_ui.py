"""Initial and mouse focus must not look like a selected action."""
import os
import unittest
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt6 import QtCore, QtWidgets, QtTest
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import HomeTile
from meteorcraft_ui.ui.window import MainWindow


class FocusTests(unittest.TestCase):
    def test_all_controls_only_outline_for_keyboard_navigation(self):
        prepare_qt()
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(app)
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        button = QtWidgets.QPushButton('目录')
        group = QtWidgets.QToolButton()
        group.setProperty('role', 'group')
        group.setText('分组')
        search = QtWidgets.QLineEdit()
        combo = QtWidgets.QComboBox()
        combo.addItems(['底图', '流星'])
        table = QtWidgets.QTableWidget(1, 1)
        table.setObjectName('materialsTable')
        table.setItem(0, 0, QtWidgets.QTableWidgetItem('照片'))
        check = QtWidgets.QCheckBox('提供大致天区')
        report = QtWidgets.QPlainTextEdit('逐张问题')
        report.setReadOnly(True)
        mode = QtWidgets.QPushButton('局部接片')
        mode.setProperty('role', 'panoramaMode')
        mode.setCheckable(True)
        mode.setChecked(True)
        controls = (button, group, search, combo, table, check, report, mode)
        for widget in controls:
            layout.addWidget(widget)
        panel.show()
        panel.activateWindow()
        app.processEvents()

        def amber_edge(widget):
            image = widget.grab().toImage()
            color = image.pixelColor(image.width() // 2, 1)
            return color.red() > 200 and 120 < color.green() < 210 and color.blue() < 130

        for widget in controls:
            widget.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
            app.processEvents()
            self.assertFalse(widget.property('keyboardFocus'))
            self.assertFalse(amber_edge(widget), type(widget).__name__)
            widget.clearFocus()
            widget.setFocus(QtCore.Qt.FocusReason.TabFocusReason)
            app.processEvents()
            self.assertTrue(widget.property('keyboardFocus'))
            self.assertTrue(amber_edge(widget), type(widget).__name__)
            target = widget.viewport() if widget in (table, report) else widget
            QtTest.QTest.mousePress(target, QtCore.Qt.MouseButton.LeftButton)
            app.processEvents()
            self.assertFalse(widget.property('keyboardFocus'))
            self.assertFalse(amber_edge(widget), type(widget).__name__)
            QtTest.QTest.mouseRelease(target, QtCore.Qt.MouseButton.LeftButton)
            combo.hidePopup()
        panel.close()

    def test_initial_home_and_mouse_navigation_preserve_keyboard_focus(self):
        prepare_qt()
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(app)
        window = MainWindow()
        window.show()
        window.activateWindow()
        app.processEvents()
        tiles = window._home.findChildren(HomeTile)
        self.assertTrue(all(not tile._card.property('focused') for tile in tiles))
        self.assertTrue(all(tile._arrow.isVisible() for tile in tiles))
        self.assertTrue(all(tile._card.size() == QtCore.QSize(312, 136) for tile in tiles))
        self.assertEqual([tile._card.property('primary') for tile in tiles], [True, False])
        QtTest.QTest.keyClick(window._home, QtCore.Qt.Key.Key_Tab)
        app.processEvents()
        self.assertTrue(tiles[0]._card.property('focused'))
        QtTest.QTest.mouseClick(window._home, QtCore.Qt.MouseButton.LeftButton, pos=QtCore.QPoint(2, 2))
        app.processEvents()
        self.assertTrue(all(not tile._card.property('focused') for tile in tiles))
        window.show_project('工程', 'focus-test.mcproj', False)
        button = window._nav_buttons['panorama']
        QtTest.QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
        app.processEvents()
        self.assertTrue(button.isChecked())
        self.assertFalse(button.property('keyboardFocus'))
        button.clearFocus()
        button.setFocus(QtCore.Qt.FocusReason.TabFocusReason)
        app.processEvents()
        self.assertTrue(button.property('keyboardFocus'))
        window.show_home()
        app.processEvents()
        self.assertTrue(all(not tile._card.property('focused') for tile in tiles))
        window.allow_close = True
        window.close()
        # Dispose this widget tree before unittest releases its QApplication.
        window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)

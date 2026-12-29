"""The panorama page explains the current availability in the desktop app."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.window import MainWindow


class PanoramaUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])

    def test_local_angle_double_click_resets_only_one_slider(self):
        window = MainWindow()
        try:
            panel = window._panorama
            sliders = {key: widget for key, (widget, _) in panel.local_sliders.items()}
            self.assertEqual(list(sliders), ["pitch", "roll", "rotation"])
            for slider in (panel.wrap_slider, panel.rotation_slider, *sliders.values()):
                with self.subTest(slider=slider.accessibleName()):
                    self.assertEqual(slider.property("role"), "panoramaParameter")
            for key, slider in sliders.items():
                for widget in sliders.values():
                    widget.setValue(35)
                QTest.mouseDClick(slider, Qt.MouseButton.LeftButton)
                self.assertEqual({name: widget.value() for name, widget in sliders.items()},
                                 {name: 0 if name == key else 35 for name in sliders})
        finally:
            window.allow_close = True
            window.close()
            window.deleteLater()
            self.app.processEvents()

    def test_type_then_preview_controls(self):
        window = MainWindow()
        try:
            window.show_project("全景", "panorama-ui-test.mcproj", False, "panorama")
            window.show()
            self.app.processEvents()
            self.assertEqual(window.current_page, "panorama")
            page = window._panorama
            page.update("", "auto", 8, False, None)
            self.assertEqual(page.step.text(), "选择底图类型")
            self.assertFalse(page.start.isEnabled())
            page.update("surround", "surround", 8, False, None)
            self.assertTrue(page.start.isEnabled())
            self.assertTrue(page.projection.isHidden())
            page.update("local", "auto", 8, False, None)
            self.assertFalse(page.projection.isHidden())
            self.assertEqual(page.projection.currentData(), "auto")
        finally:
            window.allow_close = True
            window.close()
            window.deleteLater()
            self.app.processEvents()

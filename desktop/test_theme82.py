"""Offscreen tests for dynamic chrome styles, glyphs, and image isolation."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPalette, QPixmap
from PyQt6.QtWidgets import QApplication, QComboBox, QDialog, QLabel, QMenu, QWidget

from theme import (
    apply_theme, current_theme, install_theme, light_stylesheet, set_label_icon,
    theme_color, themed_icon,
)


class ThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")
        install_theme(cls.app)

    def tearDown(self):
        apply_theme(self.app, "dark")
        self.app.closeAllWindows()
        self.app.processEvents()

    def test_default_keeps_original_sheet_and_palette(self):
        palette = self.app.palette()
        host = QWidget()
        qss = "QWidget{background:#232426; color:#d7d9dc; padding:3px;}"
        host.setStyleSheet(qss)
        host.show()
        install_theme(self.app)
        self.app.processEvents()
        self.assertEqual(host.styleSheet(), qss)
        self.assertEqual(self.app.palette(), palette)
        self.assertEqual(theme_color("#101113", "surface"), QColor("#101113"))

    def test_restyle_during_light_mode_restores_current_dark_source(self):
        host = QWidget()
        qss = "QWidget{background:#232426; color:#d7d9dc; padding:3px;}"
        extra_qss = "QLabel{background:transparent;color:#65d5ac;}"
        host.setStyleSheet(qss)
        host.show()
        baseline_geometry = host.geometry()
        palette = self.app.palette()
        apply_theme(self.app, "light")
        self.assertEqual(host.styleSheet(), light_stylesheet(qss))
        self.assertEqual(host.geometry(), baseline_geometry)
        self.assertEqual(self.app.palette().color(QPalette.ColorRole.Window), QColor("#f1f1f1"))

        host.setStyleSheet(host.styleSheet() + extra_qss)
        child = QLabel("New", host)
        child.setStyleSheet("color:#efb96b;")
        child.show()
        self.app.processEvents()
        self.assertEqual(host.styleSheet(), light_stylesheet(qss + extra_qss))
        self.assertEqual(child.styleSheet(), light_stylesheet("color:#efb96b;"))

        dark_sheet = qss + extra_qss
        apply_theme(self.app, "dark")
        self.assertEqual(host.styleSheet(), dark_sheet)
        self.assertEqual(child.styleSheet(), "color:#efb96b;")
        self.assertEqual(self.app.palette(), palette)
        apply_theme(self.app, "light")
        apply_theme(self.app, "dark")
        self.assertEqual(host.styleSheet(), dark_sheet)

    def test_dialog_menu_and_combo_popup_created_in_light_mode(self):
        apply_theme(self.app, "light")
        self.assertEqual(current_theme(self.app), "light")
        menu = QMenu()
        menu.addAction("Copy")
        menu.setStyleSheet("QMenu{background:#27282b;} QMenu::item:selected{color:white;}")
        dialog = QDialog()
        combo = QComboBox(dialog)
        combo.addItems(["A", "B"])
        popup_sheet = "QListView::item:selected{background:#424347;color:white;}"
        combo.view().setStyleSheet(popup_sheet)
        dialog.show()
        combo.showPopup()
        self.app.processEvents()
        self.assertIn("#fafafa", menu.styleSheet())
        self.assertEqual(combo.view().styleSheet(), light_stylesheet(popup_sheet))
        self.assertEqual(dialog.palette().color(QPalette.ColorRole.Window), QColor("#f1f1f1"))
        combo.hidePopup()
        apply_theme(self.app, "dark")
        self.assertEqual(combo.view().styleSheet(), popup_sheet)

    def test_only_declaration_colors_and_opt_in_chrome_are_adapted(self):
        stylesheet = (
            'QLabel#beaded[text=";color:#ffffff;"]{color:white;'
            'background:url(:/img/#d7d9dc.png); border:1px solid #ff604e;'
            '/* color: #000000 */ padding:12px;}'
        )
        light = light_stylesheet(stylesheet)
        self.assertIn('QLabel#beaded[text=";color:#ffffff;"]', light)
        self.assertIn('url(:/img/#d7d9dc.png)', light)
        self.assertIn('/* color: #000000 */', light)
        self.assertIn('padding:12px', light)
        self.assertIn('border:1px solid #a33427', light)

        fixed = QLabel()
        fixed.setProperty("meteorcraftKeepColors", True)
        fixed.setStyleSheet("background:#101113;")
        apply_theme(self.app, "light")
        self.assertEqual(fixed.styleSheet(), "background:#101113;")
        self.assertEqual(theme_color("#60ffffff").alpha(), 0x60)
        self.assertNotEqual(theme_color("#101113", "surface"), QColor("#101113"))

    def test_stored_glyph_repaints_but_photo_pixels_are_identical(self):
        def render(_name, size, color):
            pixmap = QPixmap(size, size)
            pixmap.fill(QColor(color))
            return QIcon(pixmap)

        icon = themed_icon(render, "browse", 16, "#d7d9dc")
        glyph = QLabel()
        glyph.resize(16, 16)
        set_label_icon(glyph, icon, 16)
        self.assertEqual(glyph.pixmap().toImage().pixelColor(0, 0), QColor("#d7d9dc"))
        photo = QLabel()
        image = QImage(16, 16, QImage.Format.Format_RGB32)
        image.fill(QColor("#d7d9dc"))
        photo.setPixmap(QPixmap.fromImage(image))

        apply_theme(self.app, "light")
        ink = theme_color("#d7d9dc")
        self.assertEqual(glyph.pixmap().toImage().pixelColor(0, 0), ink)
        self.assertEqual(icon.pixmap(16, 16).toImage().pixelColor(0, 0), ink)
        output = QPixmap(16, 16)
        output.fill(Qt.GlobalColor.transparent)
        with QPainter(output) as painter:
            icon.paint(painter, 0, 0, 16, 16)
        self.assertEqual(output.toImage().pixelColor(0, 0), ink)
        self.assertEqual(photo.pixmap().toImage(), image)
        apply_theme(self.app, "dark")
        self.assertEqual(glyph.pixmap().toImage().pixelColor(0, 0), QColor("#d7d9dc"))


if __name__ == "__main__":
    unittest.main()

"""Exercise the interruptible workspace decorations through their real Qt entry points."""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QEvent, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.home_motion import HomeBrand
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import HomeTile
from meteorcraft_ui.ui.window import MainWindow


class ShellMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep one Qt event dispatcher alive across both animation tests.
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])

    def test_opening_lands_on_resized_home_and_reveals_real_content(self):
        app = self.app
        previous = app.property("meteorcraftReducedMotion")
        self.addCleanup(app.setProperty, "meteorcraftReducedMotion", previous)
        apply_theme(app)
        for reduced in (False, True):
            with self.subTest(reduced=reduced), patch.object(HomeBrand, "_seen", False):
                app.setProperty("meteorcraftReducedMotion", reduced)
                window = MainWindow()
                window.allow_close = True
                try:
                    window.resize(1280, 826)
                    window.show()
                    home = window._home
                    brand = home.findChild(HomeBrand)
                    if reduced:
                        self.assertIsNone(brand._opening)
                        self.assertFalse(brand._entrances)
                        continue
                    brand._animation.pause()
                    opening = brand._opening
                    self.assertGreater(opening.width(), home.height() // 2)
                    self.assertLess((opening.geometry().center() - home.rect().center()).manhattanLength(), 3)
                    brand._animation.setCurrentTime(645)
                    self.assertEqual(opening.assembly, 1)
                    self.assertTrue(all(effect.amount == 0 for _, effect, _ in brand._entrances))
                    window.resize(1060, 720)
                    brand._animation.setCurrentTime(1190)
                    self.assertEqual(opening.geometry(), brand.geometry())

                    # Check the painted title, not just its timeline. Qt can
                    # bypass a painter's opacity on an optimized widget path.
                    title = brand._content[0][0]
                    def title_ink(time):
                        brand._animation.setCurrentTime(time)
                        image = home.grab(title.geometry().adjusted(0, 0, 0, 12)).toImage()
                        rows = [max(image.pixelColor(x, y).red() for x in range(image.width()))
                                for y in range(image.height())]
                        peak = max(rows)
                        return peak, next(y for y, value in enumerate(rows) if value > peak * .8)
                    pale, lower = title_ink(1100)
                    bright, upper = title_ink(brand._duration - 1)
                    self.assertLess(pale, bright - 35)
                    self.assertGreater(lower, upper)
                    brand._animation.resume()
                    # Wait for an actual event-loop tick even on a loaded runner.
                    for _ in range(25):
                        if brand._opening is None:
                            break
                        QTest.qWait(20)
                    self.assertIsNone(brand._opening)
                    self.assertIsNone(title.graphicsEffect())
                    window.show_project("测试", "opening-test.mcproj", False)
                    window.show_home()
                    self.assertIsNone(brand._opening)
                finally:
                    window.close()
                    window.deleteLater()
                    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_first_home_interruptible_navigation_and_static_mode(self):
        app = self.app
        preference = app.property("meteorcraftReducedMotion")
        app.setProperty("meteorcraftReducedMotion", False)
        apply_theme(app)
        self.addCleanup(app.setProperty, "meteorcraftReducedMotion", preference)
        with patch.object(HomeBrand, "_seen", False):
            window = MainWindow()
            window.allow_close = True
            try:
                window.show()
                brand = window._home.findChild(HomeBrand)
                self.assertEqual(len(brand._layers), 5)
                self.assertTrue(all(layer.isValid() for layer in brand._layers))
                card = window._home.findChildren(HomeTile)[0]
                hit_area = card.geometry()
                QTest.mouseMove(card, card.rect().center())
                QTest.mousePress(card, Qt.MouseButton.LeftButton)
                self.assertTrue(card.isDown())
                self.assertIsNone(brand._opening)
                QTest.mouseRelease(card, Qt.MouseButton.LeftButton)
                self.assertEqual(card.geometry(), hit_area)
                window.show_project("测试", "shell-test.mcproj", True)
                self.assertFalse(brand._layers)
                marker = window._nav_marker
                start = marker.y()
                window._nav_buttons["panorama"].click()
                # Capture the first moving frame without assuming a frame fits in 32 ms.
                for _ in range(25):
                    if marker.y() != start:
                        break
                    QTest.qWait(12)
                self.assertGreater(marker.y(), start)
                self.assertGreater(marker.position.velocity, 0)
                window._nav_buttons["ha"].click()
                toolbar = window._ha.toolbar
                self.assertTrue(toolbar.isVisible())
                edge = toolbar.rect()
                edge.setWidth(8)
                on_entry = toolbar.grab(edge).toImage()
                QTest.qWait(240)
                self.assertEqual(on_entry, toolbar.grab(edge).toImage(),
                                 "The Hα toolbar edge must stay steady while the sidebar marker moves")
                window._nav_buttons["materials"].click()
                self.assertEqual(window.current_page, "materials")
                self.assertEqual(marker.position.target, start)
                self.assertGreaterEqual(marker.y(), start)
                window._nav_buttons["settings"].click()
                self.assertTrue(marker._old.isVisible())
                window.resize(760, 600)
                window._nav_buttons["export"].click()
                window._drawer_button.click()
                self.assertTrue(window._inspector.isVisible())
                self.assertFalse(window._stage_pages.isVisible())
                window._drawer_button.click()
                self.assertTrue(window._stage_pages.isVisible())
                self.assertFalse(window._inspector.isVisible())
                window._export.toggle_canvas()
                self.assertFalse(window._sidebar.isVisible())
                window._escape_workspace()
                self.assertTrue(window._sidebar.isVisible())
                window.set_save_state(False, "12:34", confirmed_change=True)
                self.assertIn("12:34", window._save_state.text())
                self.assertEqual(window._save_state._dot.target, 0)
                window.show_error("验证错误")
                self.assertTrue(window._error_stripe.isVisible())
                window.show_home()
                self.assertFalse(brand._layers)
                app.setProperty("meteorcraftReducedMotion", True)
                window.show_project("测试", "shell-test.mcproj", False)
                window._nav_buttons["ha"].click()
                self.assertEqual(marker.y(), marker.position.target)
                self.assertFalse(marker._old.isVisible())
                self.assertFalse(marker.position._timer.isActive())
                window._drawer_button.click()
                self.assertIsNone(window._drawer_cue._effect)
            finally:
                window.close()
                window.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

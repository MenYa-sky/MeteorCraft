"""Exercise the press highlight through actual input and sample its soft falloff."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.frameless import CaptionButton
from meteorcraft_ui.ui.materials import detail_group
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import HomeTile, NavigationButton


class PressRippleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(self.app.setProperty, "meteorcraftReducedMotion",
                        self.app.property("meteorcraftReducedMotion"))
        self.addCleanup(apply_theme, self.app, self.app.property("meteorcraftTheme") or "dark")
        self.app.setProperty("meteorcraftReducedMotion", False)
        self.host = QWidget()
        self.layout = QVBoxLayout(self.host)
        self.addCleanup(self.host.close)

    def test_soft_highlight_falls_off_from_each_click_in_both_themes(self):
        button = QPushButton("Test")
        button.setFixedSize(200, 40)
        self.layout.addWidget(button)
        self.host.show()
        clicked = QSignalSpy(button.clicked)
        for mode in ("dark", "light"):
            with self.subTest(mode=mode):
                apply_theme(self.app, mode)
                pos = QPoint(19, 24)
                QTest.mousePress(button, Qt.MouseButton.LeftButton, pos=pos)
                wave = button._press_ripple
                wave.brighten.pause()
                wave.brighten.setCurrentTime(45)
                self.assertEqual(wave.origin.toPoint(), pos)
                early = wave.grab().toImage()
                self.assertGreater(early.pixelColor(pos).alpha(), 0)
                self.assertGreater(early.pixelColor(145, 24).alpha(), 0)
                wave.brighten.setCurrentTime(wave.brighten.duration())
                full = wave.grab().toImage()
                profile = [full.pixelColor(x, 24).alpha() for x in range(pos.x(), 195)]
                self.assertLessEqual(profile[0], 46)
                self.assertGreaterEqual(profile[0], early.pixelColor(pos).alpha())
                self.assertEqual(profile, sorted(profile, reverse=True))
                self.assertLess(profile[-1], profile[0] / 4)
                QTest.mouseRelease(button, Qt.MouseButton.LeftButton, pos=pos)
                right = QPoint(174, 11)
                QTest.mousePress(button, Qt.MouseButton.LeftButton, pos=right)
                self.assertIs(wave, button._press_ripple)
                self.assertEqual(wave.origin.toPoint(), right)
                self.assertEqual(wave.fade.currentTime(), 0)
                self.assertTrue(wave.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
                self.assertEqual(wave.focusPolicy(), Qt.FocusPolicy.NoFocus)
                QTest.mouseRelease(button, Qt.MouseButton.LeftButton, pos=right)
                QTest.qWait(260)
                self.assertTrue(wave.isHidden())
        self.assertEqual(len(clicked), 4)

    def test_custom_surfaces_keyboard_and_reduced_motion(self):
        apply_theme(self.app)
        card = HomeTile("open", "打开", "工程")
        navigation = NavigationButton()
        navigation.setProperty("role", "nav")
        group, _ = detail_group("参数")
        toggle = group.layout().itemAt(0).widget()
        caption = CaptionButton("max", self.host)
        for widget in (card, navigation, group, caption):
            self.layout.addWidget(widget)
        self.host.show()
        for button in (card, navigation, toggle, caption):
            with self.subTest(button=type(button).__name__):
                pos = QPoint(8, 8)
                QTest.mousePress(button, Qt.MouseButton.LeftButton, pos=pos)
                wave = button._press_ripple
                self.assertTrue(wave.isVisible())
                self.assertEqual(wave.mapTo(button, wave.origin.toPoint()), pos)
                QTest.mouseRelease(button, Qt.MouseButton.LeftButton, pos=pos)
        self.app.setProperty("meteorcraftReducedMotion", True)
        navigation.setFocus()
        QTest.keyPress(navigation, Qt.Key.Key_Space)
        wave = navigation._press_ripple
        self.assertEqual(wave.origin.toPoint(), navigation.rect().center())
        self.assertTrue(wave.static)
        self.assertEqual(wave.brighten.state(), wave.brighten.State.Stopped)
        QTest.keyRelease(navigation, Qt.Key.Key_Space)
        self.assertTrue(wave.isHidden())
        QTest.mouseClick(navigation, Qt.MouseButton.RightButton)
        self.assertTrue(wave.isHidden())

"""Check visible intermediate frames and the static reduced-motion route."""
import gc
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QButtonGroup, QDialogButtonBox, QHBoxLayout, QPushButton, QWidget

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import motion
from meteorcraft_ui.ui.settings import _segments
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import NavigationButton


class ControlMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        old = self.app.property("meteorcraftReducedMotion")
        self.addCleanup(self.app.setProperty, "meteorcraftReducedMotion", old)
        self.app.setProperty("meteorcraftReducedMotion", False)
        self.host = QWidget()
        self.layout = QHBoxLayout(self.host)
        self.addCleanup(self.host.close)

    def test_primary_surface_and_local_decoration(self):
        button = QPushButton("Run")
        button.setProperty("role", "primary")
        self.layout.addWidget(button)
        self.host.show()
        self.app.processEvents()
        surface = button._motion_surface
        QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
        surface.finish()
        QApplication.sendEvent(button, QEvent(QEvent.Type.Enter))
        surface.animation.pause()
        surface.animation.setCurrentTime(35)
        def face(image):
            return image.pixelColor(image.width() // 2, 5).green()
        sample = face(button.grab().toImage())
        self.assertLess(face(surface.first), sample)
        self.assertLess(sample, face(surface.last))
        surface.change("pressed")
        self.assertAlmostEqual(face(surface.first), sample, delta=1)
        motion.highlight(button)
        accent = button._motion_accent
        self.assertTrue(accent.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertEqual(accent.focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.host.hide()
        self.assertEqual(accent.animation.state(), accent.animation.State.Stopped)
        self.assertEqual(surface.animation.state(), surface.animation.State.Stopped)
        self.host.show()
        self.assertFalse(accent.isVisible())

    def test_segment_retargets_and_finishes_at_native_selection(self):
        choices = []
        bar, buttons = _segments(dict(a="One", b="Two", c="Three"), choices.append)
        self.layout.addWidget(bar)
        buttons["a"].setChecked(True)
        self.host.show()
        self.app.processEvents()
        buttons["c"].click()
        slide = bar._motion_segment
        self.assertEqual(choices, ["c"])
        self.assertTrue(buttons["c"].isChecked())
        QTest.qWait(50)
        self.assertLess(buttons["a"].x(), slide.x())
        self.assertLess(slide.x(), buttons["c"].x())
        previous = slide.x()
        buttons["b"].click()
        self.assertEqual(slide.x(), previous)
        self.assertIs(slide.destination, buttons["b"])
        QTest.qWait(380)
        self.assertFalse(slide.isVisible())
        self.assertIsNone(buttons["b"].property("motionSliding"))
        self.assertEqual(choices, ["c", "b"])
        self.app.setProperty("meteorcraftReducedMotion", True)
        buttons["a"].click()
        self.assertFalse(slide.isVisible())
        self.assertTrue(buttons["a"].isChecked())
        motion.reveal(buttons["a"])
        self.assertFalse(hasattr(buttons["a"], "_motion_accent"))

    def test_segment_and_remove_button_fade_in_both_directions(self):
        group = QButtonGroup(self.host)
        segment = QPushButton("Hα 照片 4")
        segment.setProperty("role", "materialPurpose")
        segment.setCheckable(True)
        group.addButton(segment)
        remove = QPushButton("×")
        remove.setProperty("role", "materialRemove")
        for button in (segment, remove):
            self.layout.addWidget(button)
        self.host.show()
        self.app.processEvents()
        for button in (segment, remove):
            with self.subTest(role=button.property("role")):
                surface = button._motion_surface
                QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
                surface.finish()
                if button is remove:
                    button.setProperty("rowHover", True)
                else:
                    QApplication.sendEvent(button, QEvent(QEvent.Type.Enter))
                surface.animation.pause()
                surface.animation.setCurrentTime(80)
                def alpha():
                    return button.grab().toImage().pixelColor(8, 8).alpha()
                middle = alpha()
                self.assertGreater(middle, 0)
                self.assertLess(middle, 255)
                if button is remove:
                    button.setProperty("rowHover", False)
                else:
                    QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
                self.assertAlmostEqual(alpha(), middle, delta=2)
                surface.animation.pause()
                surface.animation.setCurrentTime(95)
                self.assertLess(alpha(), middle)
                self.assertFalse(button.isChecked())

    def test_navigation_background_reverses_without_changing_selection(self):
        button = NavigationButton()
        button.setProperty("role", "nav")
        button.setText("返回首页")
        button.setCheckable(True)
        self.layout.addWidget(button)
        self.host.show()
        self.app.processEvents()
        QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
        button._hover.snap(0)
        QApplication.sendEvent(button, QEvent(QEvent.Type.Enter))
        QTest.qWait(65)
        def opacity():
            return button.grab().toImage().pixelColor(button.width() - 8, 8).alpha()
        middle = opacity()
        self.assertTrue(0 < middle < 255)
        QApplication.sendEvent(button, QEvent(QEvent.Type.Leave))
        self.assertAlmostEqual(opacity(), middle, delta=1)
        QTest.qWait(130)
        self.assertLess(opacity(), middle)
        self.assertFalse(button.isChecked())

    def test_windows_preference_failure_uses_static_feedback(self):
        self.app.setProperty("meteorcraftReducedMotion", None)
        with patch.object(motion.sys, "platform", "win32"), patch.object(
                motion.ctypes, "windll", create=True) as dll, patch.object(
                motion, "_preference_expires", 0.0), patch.object(motion, "_system_reduced", False):
            dll.user32.SystemParametersInfoW.return_value = 0
            self.assertTrue(motion.reduced_motion())
            dll.user32.SystemParametersInfoW.side_effect = OSError
            motion._preference_expires = 0.0
            self.assertTrue(motion.reduced_motion())

    def test_dialog_button_box_feedback_preserves_accepted_signal(self):
        choices = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.layout.addWidget(choices)
        accepted = []
        choices.accepted.connect(lambda: accepted.append(True))
        self.host.show()
        self.app.processEvents()
        gc.collect()
        button = choices.button(QDialogButtonBox.StandardButton.Ok)
        QTest.mousePress(button, Qt.MouseButton.LeftButton)
        self.assertEqual(button._motion_surface.state, "pressed")
        self.assertEqual(button._motion_surface.animation.state(), button._motion_surface.animation.State.Running)
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton)
        self.assertEqual(accepted, [True])

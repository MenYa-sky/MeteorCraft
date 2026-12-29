import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.preparation import PanoramaPreparation


class FirstPreviewMotionTests(unittest.TestCase):
    def test_live_preview_does_not_wait_or_replay_after_hidden_data_arrives(self):
        prepare_qt()
        app = QApplication.instance() or QApplication([])
        previous = app.property("meteorcraftReducedMotion")
        self.addCleanup(app.setProperty, "meteorcraftReducedMotion", previous)
        app.setProperty("meteorcraftReducedMotion", False)
        window = QWidget()
        page = PanoramaPreparation(window)
        self.addCleanup(page.stage.close)
        self.addCleanup(window.close)
        page.stage.resize(700, 400)
        page.stage.show()
        app.processEvents()
        view = page.view
        effect = view.empty_exit
        image = QImage(60, 32, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.red)
        page.set_shared_reference(None, "one.mcproj")
        view.set_image(image)
        self.assertTrue(effect.isVisible())
        self.assertTrue(effect.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertLess(effect.width(), view.viewport().width())
        self.assertLess(effect.height(), view.viewport().height() / 2)
        self.assertEqual(view._pixmap.pixmap().toImage().pixelColor(5, 4).red(), 255)
        self.assertFalse(view.empty_state.isVisible())
        QTest.qWait(230)
        self.assertFalse(effect.isVisible())
        view.set_image(None)
        view.set_image(image)
        self.assertFalse(effect.isVisible())

        page.set_shared_reference(None, "two.mcproj")
        view.set_image(None)
        view.set_image(image)
        self.assertTrue(effect.isVisible())
        page.stage.hide()
        self.assertEqual(effect._fade.state(), effect._fade.State.Stopped)
        page.set_shared_reference(None, "three.mcproj")
        view.set_image(None)
        view.set_image(image)
        page.stage.show()
        self.assertFalse(effect.isVisible())

        page.set_shared_reference(None, "four.mcproj")
        view.set_image(None)
        app.setProperty("meteorcraftReducedMotion", True)
        view.set_image(image)
        self.assertTrue(effect.seen)
        self.assertFalse(effect.isVisible())

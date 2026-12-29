"""Delayed panorama feedback follows only the active viewport request."""
import unittest
from unittest.mock import Mock, patch

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtTest import QTest

from meteorcraft_ui.ui.preparation import PanoramaPreviewView
from meteorcraft_ui.viewport_detail import ViewportDetail, _Request


class ControlledWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal()

    def __init__(self, request, generation, renderer, budget, parent):
        super().__init__(parent)
        self.request, self.generation = request, generation
        self.renderer = self.image = None
        self.error = ""
        self.interrupted = self.running = False
        self.display_box = request.box

    def start(self):
        self.running = True

    def isRunning(self):
        return self.running

    def requestInterruption(self):
        self.interrupted = True

    def isInterruptionRequested(self):
        return self.interrupted

    def finish(self, success=False):
        if success:
            self.image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGB32)
            self.image.fill(QtCore.Qt.GlobalColor.black)
        self.running = False
        self.finished.emit()


class WheelWaitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.view = PanoramaPreviewView()
        self.view.resize(420, 300)
        self.view.show()
        self.detail = ViewportDetail(self.view, lambda: None, True)
        self.detail.armed = True
        self.request = _Request(1, (b'geometry', (8, 8), ()), (0, 0, 8, 8))
        self.detail.snapshot = lambda: self.request if self.detail.armed else None
        self.detail._restore_visible = Mock(return_value=False)
        self.detail._display = Mock()
        worker = patch('meteorcraft_ui.viewport_detail._RenderThread', ControlledWorker)
        worker.start()
        self.addCleanup(worker.stop)

    def tearDown(self):
        self.detail.reset()
        if self.detail.worker:
            self.detail.worker.finish()
        self.detail.stop()
        self.view.close()

    def test_slow_render_then_cache_and_fast_failure(self):
        # This test explicitly exercises motion even on Windows with animations disabled.
        app = self.app
        self.addCleanup(app.setProperty, "meteorcraftReducedMotion", app.property("meteorcraftReducedMotion"))
        app.setProperty("meteorcraftReducedMotion", False)
        detail = self.detail
        detail.invalidate()
        QTest.qWait(300)
        self.assertFalse(detail.wait_hint.isVisible())
        QTest.qWait(320)
        hint = detail.wait_hint
        self.assertTrue(hint.isVisible())
        self.assertTrue(hint.spinner.isActive())
        self.assertEqual(hint.y(), 16)
        self.assertLessEqual(abs(2*hint.x()+hint.width()-detail.surface.width()), 1)
        self.assertTrue(hint.testAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        detail.worker.finish(success=True)
        self.assertFalse(hint.isVisible())
        self.assertFalse(hint.spinner.isActive())
        detail._restore_visible.return_value = True
        detail.invalidate()
        self.assertFalse(detail.wait_delay.isActive())
        QTest.qWait(530)
        self.assertFalse(hint.isVisible())
        detail._restore_visible.return_value = False
        detail.invalidate()
        QTest.qWait(280)
        detail.worker.finish()
        QTest.qWait(300)
        self.assertFalse(hint.isVisible())

    def test_invalidated_work_cannot_restore_an_old_notice(self):
        detail = self.detail
        detail.invalidate()
        QTest.qWait(600)
        old = detail.worker
        self.assertTrue(detail.wait_hint.isVisible())
        detail.invalidate()
        self.assertFalse(detail.wait_hint.isVisible())
        QTest.qWait(260)
        self.assertTrue(detail.pending)
        old.finish()
        self.assertFalse(detail.wait_hint.isVisible())
        QTest.qWait(320)
        self.assertTrue(detail.wait_hint.isVisible())
        detail.set_enabled(False)
        self.assertFalse(detail.wait_hint.isVisible())
        detail.worker.finish()
        QTest.qWait(520)
        self.assertFalse(detail.wait_hint.isVisible())

    def test_drag_and_leaving_page_remove_visible_feedback(self):
        detail = self.detail
        detail.invalidate()
        QTest.qWait(600)
        self.assertTrue(detail.wait_hint.isVisible())
        QTest.mousePress(detail.surface, QtCore.Qt.MouseButton.LeftButton)
        self.assertFalse(detail.wait_hint.isVisible())
        detail.worker.finish()
        QTest.qWait(520)
        self.assertFalse(detail.wait_hint.isVisible())
        QTest.mouseRelease(detail.surface, QtCore.Qt.MouseButton.LeftButton)
        QTest.qWait(600)
        self.assertTrue(detail.wait_hint.isVisible())
        self.view.hide()
        self.assertFalse(detail.wait_hint.isVisible())
        detail.worker.finish()
        self.assertFalse(detail.wait_delay.isActive())

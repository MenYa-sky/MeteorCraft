"""GUI ownership of worker cancellation and real child-process completion."""
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtCore, QtWidgets

from meteorcraft_ui.processing import ProcessingController
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow


class ControllerHarness(QtCore.QObject):
    def __init__(self, window, action):
        super().__init__(window)
        self.window = window
        self.busy = False
        self.applied = []
        self.collected = []
        self.tasks = Mock()
        self.meteors = Mock()
        self.session = SimpleNamespace(
            path=Path(__file__),
            create_processing_request=lambda kind, **kwargs: {"kind": kind, **kwargs},
            run_processing_request=action,
            collect_processing_result=self.collect,
            apply_processing_result=self.apply,
        )
        self.processing = ProcessingController(self)

    def _refresh(self):
        pass

    def apply(self, request, result):
        self.applied.append(result)
        return result

    def collect(self, request, launch, exit_code, cancelled):
        self.collected.append((exit_code, cancelled))
        return {"kind": request["kind"], "state": "cancelled" if cancelled else
                "completed" if exit_code == 0 else "failed", "message": "进程结束"}


class ProcessingControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.window.show_project("测试", str(Path(__file__)), False)
        self.window.show()

    def tearDown(self):
        if hasattr(self, "harness"):
            self.harness.processing.cancel()
            self.wait_until(lambda: not self.harness.busy)
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def wait_until(self, predicate, timeout=12):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.app.processEvents()
        self.assertTrue(predicate(), "task did not finish")

    def test_cancel_waits_and_publishes_validated_partial_only_after_exit(self):
        started, release = threading.Event(), threading.Event()

        def action(request, progress, cancelled):
            started.set()
            release.wait(5)
            return {"state": "cancelled", "partial": True, "items": [{"id": "1"}]}

        self.harness = ControllerHarness(self.window, action)
        processing = self.harness.processing
        processing.start("classify")
        self.wait_until(started.is_set)
        processing.cancel()
        self.assertTrue(self.harness.busy)
        self.assertFalse(self.harness.applied)
        self.assertFalse(processing.start("solve"))
        release.set()
        self.wait_until(lambda: not self.harness.busy)
        self.assertTrue(self.harness.applied[0]["partial"])
        self.assertEqual("cancelled", self.harness.tasks.finish.call_args.args[0]["state"])
        self.assertIsNone(processing.worker)

    def process_action(self, code):
        return lambda request, **kwargs: {
            "kind": request["kind"], "state": "launch", "process": {
                "program": sys.executable, "arguments": ["-c", code],
                "working_directory": str(Path(__file__).parent), "environment": {},
            },
        }

    def test_late_cancellation_reaches_meteor_controller(self):
        self.harness = ControllerHarness(self.window, lambda request, **kwargs: {
            "kind": "meteor_detect", "state": "completed",
        })
        processing = self.harness.processing
        processing.start("meteor_detect")
        # Wait without pumping Qt: the result exists but finished is queued.
        self.assertTrue(processing.worker.wait(5000))
        processing.cancel()
        self.wait_until(lambda: not self.harness.busy)
        self.assertEqual("cancelled", self.harness.applied[-1]["state"])
        self.assertFalse(self.harness.applied[-1]["partial"])
        self.assertEqual("cancelled", self.harness.meteors.completed.call_args.args[1]["state"])
        self.assertEqual("cancelled", self.harness.tasks.finish.call_args.args[0]["state"])

    def test_qprocess_collects_exit_before_publication_and_reports_start_failure(self):
        self.harness = ControllerHarness(self.window, self.process_action("print('detected')"))
        processing = self.harness.processing
        processing.start("meteor_detect")
        self.wait_until(lambda: not self.harness.busy)
        self.assertEqual([(0, False)], self.harness.collected)
        self.assertEqual("completed", self.harness.applied[0]["state"])
        self.assertIsNone(processing.process)

        action = self.process_action("")
        def invalid(request, **kwargs):
            result = action(request, **kwargs)
            result["process"]["program"] = "MeteorCraft-nonexistent-worker.exe"
            return result
        self.harness.session.run_processing_request = invalid
        processing.start("meteor_detect")
        self.wait_until(lambda: not self.harness.busy)
        self.assertEqual((-1, False), self.harness.collected[-1])
        self.assertEqual("failed", self.harness.applied[-1]["state"])

    def test_qprocess_cancel_waits_for_child_and_does_not_claim_completion(self):
        self.harness = ControllerHarness(self.window, self.process_action("import time; time.sleep(30)"))
        processing = self.harness.processing
        processing.start("meteor_detect")
        self.wait_until(lambda: processing.process is not None and
                        processing.process.state() == QtCore.QProcess.ProcessState.Running)
        processing.cancel()
        self.assertTrue(self.harness.busy)
        self.wait_until(lambda: not self.harness.busy)
        self.assertTrue(self.harness.collected[-1][1])
        self.assertEqual("cancelled", self.harness.applied[-1]["state"])
        self.assertIsNone(processing.process)

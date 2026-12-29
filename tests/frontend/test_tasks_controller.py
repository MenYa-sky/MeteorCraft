"""Task history failures and stale asynchronous recovery checks at the GUI boundary."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtWidgets

from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.window import MainWindow


class TaskControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.root = Path(__file__).resolve().parents[2]
        cls.cache = Path(os.environ["METEORCRAFT_TEST_CACHE_ROOT"])
        cls.cache.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=self.cache)
        self.session = ProjectSession(self.root)
        self.session.create("tasks", self.temp.name)
        self.window = MainWindow()
        self.owner = ProjectController(self.session, self.window)
        self.owner._refresh()
        self.tasks = self.owner.tasks

    def tearDown(self):
        self.wait()
        self.session.close()
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def wait(self):
        deadline = time.monotonic() + 10
        while self.tasks.running and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertFalse(self.tasks.running)

    def test_stop_retains_progress_and_history_failure_does_not_break_finish(self):
        self.tasks.begin("export_run")
        self.tasks.progress(3, 8, "采样")
        self.tasks.progress(0, 0, "正在停止", True)
        self.assertEqual((3, 8), (self.tasks.current["done"], self.tasks.current["total"]))
        with patch.object(self.tasks.store, "records", side_effect=OSError("损坏")):
            self.tasks.finish({"state": "cancelled", "message": "已停止"})
        self.assertIsNone(self.tasks.current)
        self.assertFalse(self.tasks._timer.isActive())
        self.assertEqual("cancelled", self.tasks.store.records()[0]["state"])

    def test_check_result_from_changed_inputs_cannot_offer_continue(self):
        self.tasks.begin("export_run")
        self.tasks.finish({"state": "cancelled", "message": "已停止"})
        with patch.object(self.session, "create_processing_request", side_effect=[{"inputs": [1]}, {"inputs": [2]}]), \
                patch.object(self.session._backend.export, "recovery_inputs", return_value={}), \
                patch("meteorcraft_ui.tasks.inspect_recovery", return_value={"can_resume": True, "message": "有效"}):
            self.tasks.inspect()
            self.wait()
        self.assertFalse(self.tasks.rows[0]["can_resume"])
        self.assertIn("检查期间", self.tasks.rows[0]["recovery_reason"])

    def test_history_survives_reopen_and_abandoned_running_is_unconfirmed(self):
        self.tasks.begin("export_run")
        task_id = self.tasks.current["id"]
        self.tasks._timer.stop()
        path = self.session.path
        self.session.save()
        self.session.close()
        self.session.open(path)
        self.tasks.bind()
        row = next(r for r in self.tasks.rows if r["id"] == task_id)
        self.assertEqual("unconfirmed", row["state"])
        self.assertFalse(row["can_resume"])

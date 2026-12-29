"""Meteor image ownership and queued selection at asynchronous Qt boundaries."""
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtCore, QtWidgets

from meteorcraft_ui.meteors import MeteorController
from meteorcraft_ui.qt_runtime import prepare_qt


class Window(QtCore.QObject):
    meteor_detect_requested = QtCore.pyqtSignal()
    meteor_adopt_requested = QtCore.pyqtSignal()
    meteor_decision_requested = QtCore.pyqtSignal(str, str, str)
    meteor_batch_decision_requested = QtCore.pyqtSignal(str, str)
    meteor_parameters_requested = QtCore.pyqtSignal(str, dict)
    meteor_preview_requested = QtCore.pyqtSignal(str, str, str)


class MeteorPage(QtCore.QObject):
    manual_status_requested = QtCore.pyqtSignal(str)
    manual_begin_requested = QtCore.pyqtSignal(str, bool)
    manual_apply_requested = QtCore.pyqtSignal(dict, list)
    manual_undo_requested = QtCore.pyqtSignal(str)
    manual_parameters_requested = QtCore.pyqtSignal(str, dict)
    manual_draft_blocked = QtCore.pyqtSignal(str)
    source_id = ""

    def block_manual_draft(self):
        return False


class MeteorControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def wait(self, predicate):
        deadline = time.monotonic() + 8
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.app.processEvents()
        self.assertTrue(predicate())

    def owner(self, root):
        owner = QtCore.QObject()
        owner.window = Window()
        owner.window._meteors = MeteorPage(owner.window)
        for name in ("set_meteor_preview", "set_meteor_task_result", "set_meteor_context", "show_error"):
            setattr(owner.window, name, Mock())
        owner.session = SimpleNamespace(path=root / "test.mcproj", material_token=object())
        owner.processing = SimpleNamespace(start=Mock())
        owner.busy = False
        owner.tasks = SimpleNamespace(running=False)
        return owner

    def test_busy_selection_queues_only_latest_and_cancel_does_not_read(self):
        owner = self.owner(Path("."))
        loader = MeteorController(owner)
        owner.busy = True
        loader.preview("a", "candidate-1", "source")
        loader.preview("b", "candidate-2", "aligned")
        owner.processing.start.assert_not_called()
        owner.busy = False
        loader.completed({"kind": "meteor_preview"}, {"kind": "meteor_preview", "state": "cancelled"})
        self.wait(lambda: owner.processing.start.called)
        owner.processing.start.assert_called_once_with("meteor_preview", purpose="meteor", settings={
            "source_id": "b", "candidate_id": "candidate-2", "view": "aligned",
        })
        self.assertFalse(loader.running)

    def test_legacy_metadata_pending_exit_and_old_terminal_state(self):
        from meteorcraft_ui.app import ProjectController
        owner = self.owner(Path("."))
        owner.session.meteor_status = {"valid_base": False, "can_adopt": False}
        loader = MeteorController(owner)
        loader.refresh({"meteorcraft_ui": None})
        loader.refresh({"meteorcraft_ui": ["legacy"]})
        owner.meteors = loader
        owner._preview_thread = None
        owner.panorama_images = SimpleNamespace(running=False)
        loader.pending = {"source_id": "b"}
        self.assertFalse(ProjectController._may_leave(owner))
        loader.active_query = ("a", "candidate-1", "source")
        loader.query = ("b", "candidate-1", "source")
        owner.busy = True
        loader.completed({"kind": "meteor_preview"}, {"state": "failed", "message": "old failure"})
        owner.window.set_meteor_task_result.assert_not_called()
        loader.pending = None

    def test_finished_group_preview_with_an_old_decision_cannot_be_shown(self):
        owner = self.owner(Path("."))
        loader = MeteorController(owner)
        current = {"base": "a", "frames": [{"decision": "accepted"}]}
        loader.page.generated_target = True
        loader.page._preview_key = lambda: current
        loader.preview("first", "", "composite")
        loader.flush()
        current["frames"][0]["decision"] = "rejected"
        request = dict(kind="meteor_preview", stitch_group=True)
        self.assertFalse(loader.is_current(request))
        owner.window.set_meteor_preview.reset_mock()
        loader.completed(request, dict(state="completed"))
        owner.window.set_meteor_preview.assert_not_called()

    def test_review_change_retires_cached_detail_before_replacement(self):
        owner = self.owner(Path("."))
        owner.session.meteor_status = {}
        loader = MeteorController(owner)
        loader.refresh({})
        page = loader.page
        page.view = "composite"
        page.generated_target = True
        page.canvas = Mock()
        page.dialog = Mock()
        page._preview = (object(), {"state": "completed"})
        page._preview_key = lambda: ("second revision",)
        loader.detail = Mock()
        loader.detail_source = SimpleNamespace(context=("adopted",))
        loader.group_preview_key = ("first revision",)
        self.assertEqual(loader._detail_context(), ("adopted",))
        page.view = "source"
        self.assertIsNone(loader._detail_context())
        page.view = "composite"
        loader.refresh({})
        loader.detail.reset.assert_called_once()
        self.assertIsNone(loader._detail_context())
        self.assertIsNone(loader.detail.renderer_factory)

    def test_memory_pixels_are_owned_and_old_selection_is_discarded(self):
        owner = self.owner(Path("."))
        loader = MeteorController(owner)
        pixels = np.full((6, 8, 4), 100, np.uint8)
        record = {"kind": "meteor_preview", "state": "completed", "pixels": pixels,
                  "source_id": "a", "candidate_id": "candidate-1", "view": "source"}
        request = {"kind": "meteor_preview"}
        loader.query = loader.active_query = ("a", "candidate-1", "source")
        loader.completed(request, record)
        image = owner.window.set_meteor_preview.call_args.args[0]
        pixels.fill(250)
        self.assertEqual(100, image.pixelColor(1, 1).alpha())
        self.assertNotIn("pixels", owner.window.set_meteor_preview.call_args.args[1])
        loader.reset()
        loader.query = ("b", "candidate-1", "source")
        owner.window.set_meteor_preview.reset_mock()
        loader.completed(request, record)
        owner.window.set_meteor_preview.assert_not_called()
        loader.active_query = loader.query
        loader.completed(request, dict(record, source_id="b", pixels=np.zeros((2, 2), np.uint8)))
        owner.window.set_meteor_preview.assert_not_called()
        owner.window.show_error.assert_called_once()

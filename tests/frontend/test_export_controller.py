"""Export queue ownership and explicit delivery UI actions."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtCore, QtWidgets

from meteorcraft_ui.exports import ExportController
from meteorcraft_ui.qt_runtime import prepare_qt


class Window(QtCore.QObject):
    export_settings_requested = QtCore.pyqtSignal(dict)
    export_inspect_requested = QtCore.pyqtSignal()
    export_preview_requested = QtCore.pyqtSignal(str)
    export_run_requested = QtCore.pyqtSignal()
    export_choose_directory_requested = QtCore.pyqtSignal()
    export_open_directory_requested = QtCore.pyqtSignal(str)
    export_navigation_requested = QtCore.pyqtSignal(str)


class ExportControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def owner(self):
        owner = QtCore.QObject()
        owner.window = Window()
        owner.window._meteors = SimpleNamespace(block_manual_draft=Mock(return_value=False))
        for name in ("set_export_preview", "set_export_task_result", "set_export_context", "show_error"):
            setattr(owner.window, name, Mock())
        owner.session = SimpleNamespace(path=Path("test.mcproj"), export_status={"route": "B"})
        owner.processing = SimpleNamespace(start=Mock(return_value=True))
        owner.busy = False
        owner.tasks = SimpleNamespace(running=False)
        return owner

    def test_inspection_precedes_latest_preview_without_automatic_export(self):
        owner = self.owner()
        export = ExportController(owner)
        owner.busy = True
        export.preview("base")
        export.preview("range")
        export.inspect()
        export.flush()
        owner.processing.start.assert_not_called()
        owner.busy = False
        export.flush()
        owner.processing.start.assert_called_once_with("export_inspect", settings=None)
        export.flush()
        self.assertEqual(owner.processing.start.call_args.args, ("export_preview",))
        self.assertEqual(owner.processing.start.call_args.kwargs, {"settings": {"view": "range"}})
        self.assertFalse(export.pending)
        self.assertNotIn("export_run", [call.args[0] for call in owner.processing.start.call_args_list])

    def test_old_preview_terminal_is_ignored_and_pixels_owned(self):
        owner = self.owner()
        export = ExportController(owner)
        export.active_query = "base"
        export.query = "meteors"
        export.completed({"kind": "export_preview"}, {"state": "failed", "message": "old failure"})
        owner.window.set_export_task_result.assert_not_called()
        # The UI may change its tab during a busy task before it requests the
        # next render. Old terminal errors must still be suppressed.
        export.query = export.active_query
        owner.window._export = SimpleNamespace(route="B", view="meteors", active=True)
        self.assertFalse(export.is_current({"kind": "export_preview"}))
        export.query = "meteors"
        export.active_query = export.query
        pixels = np.full((4, 6, 4), 120, np.uint8)
        export.completed({"kind": "export_preview"}, {"state": "completed", "pixels": pixels,
                                                       "route": "B", "view": "meteors"})
        shown = owner.window.set_export_preview.call_args.args
        pixels.fill(240)
        self.assertEqual(120, shown[0].pixelColor(0, 0).alpha())
        self.assertNotIn("pixels", shown[1])
        export.reset()

    def test_pending_blocks_leave_and_directory_picker_is_explicit(self):
        from meteorcraft_ui.app import ProjectController
        owner = self.owner()
        export = ExportController(owner)
        owner.exports = export
        owner._preview_thread = None
        owner.panorama_images = SimpleNamespace(running=False)
        owner.meteors = SimpleNamespace(running=False, pending=None)
        export.inspect_pending = True
        self.assertFalse(ProjectController._may_leave(owner))
        export.reset()
        owner.session.set_export_settings = Mock()
        owner._refresh = Mock()
        with patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=""):
            export.choose_directory()
        owner.session.set_export_settings.assert_not_called()
        owner.processing.start.assert_not_called()

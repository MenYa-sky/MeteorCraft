"""Check that manual controls bind changes to the source actually shown."""

import unittest
from unittest.mock import MagicMock, Mock

from PyQt6.QtCore import QObject

from meteorcraft_ui.meteors import MeteorController


class ManualControllerTests(unittest.TestCase):
    def setUp(self):
        self.owner = QObject()
        self.owner.busy = False
        self.owner.session = Mock()
        self.owner.session.path = "project.mcproj"
        self.owner.window = MagicMock()
        self.owner._refresh = Mock()
        self.controller = MeteorController(self.owner)
        self.page = self.owner.window._meteors
        self.page.manual_image_ready = True
        self.page.manual_dialog.isVisible.return_value = False
        self.edit = {
            "source_id": "photo", "signature": ["F:/sky.tif", 10000, 120],
            "source_size": [256, 128], "polygons": [],
        }
        self.owner.session.create_manual_edit.return_value = self.edit

    def test_begin_refuses_old_preview_signature_and_reloads(self):
        self.page.manual_image_record = {**self.edit, "signature": ["F:/sky.tif", 10000, 119]}
        self.controller.begin_manual("photo", False)
        self.page.start_manual_edit.assert_not_called()
        self.page.retry_preview.assert_called_once()
        self.assertIn("原图已变化", self.owner.window.show_error.call_args.args[0])
        self.page.manual_image_record = self.edit
        self.controller.begin_manual("photo", False)
        self.page.start_manual_edit.assert_called_once_with(self.edit, False)

    def test_failed_apply_keeps_draft_and_success_refreshes_session_snapshot(self):
        session = self.owner.session
        polygons = [[[1, 2], [30, 3], [22, 20]]]
        session.apply_manual_edit.side_effect = ValueError("选区已变化")
        self.controller.apply_manual(self.edit, polygons)
        self.page.manual_committed.assert_not_called()
        self.owner._refresh.assert_not_called()
        result = {"polygons": polygons}
        session.apply_manual_edit.side_effect = None
        session.apply_manual_edit.return_value = result
        self.controller.apply_manual(self.edit, polygons)
        self.page.manual_committed.assert_called_once_with(result, appending=True, modifying=False)
        self.owner._refresh.assert_called_once()

"""Exercise recovery surfaces and no-op or cancelled engine transitions."""

import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog

from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.dialogs import UnsavedChangesDialog
from meteorcraft_ui.ui.recovery import RecoveryDialog
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow


class SnapshotUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.session = Mock()
        self.session.project = {"sources": [], "meteorcraft_ui": {}}
        self.session.can_undo = self.session.can_redo = False
        self.session.material_token = object()
        self.session.path = Path("tests-project.mcproj")
        self.session.dirty = True
        self.session.recovery_revision = None
        self.controller = ProjectController(self.session, self.window)
        self.controller.recovery._timer.stop()
        self.store = Mock()
        self.controller.recovery._store = self.store
        self.window.show_project("工程", str(self.session.path), False)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_manual_save_during_snapshot_is_deferred_once(self):
        c = self.controller
        self.session.recovery_revision = ("same", 10)
        c.busy = c.recovery.capturing = True
        with patch.object(c, "save", return_value=True) as save:
            self.window.save_requested.emit()
            self.window.save_requested.emit()
            save.assert_not_called()
            c.busy = c.recovery.capturing = False
            c.recovery.finished.emit()
            c.recovery.finished.emit()
            save.assert_called_once_with()

    def test_deferred_save_cannot_follow_a_new_revision_or_session(self):
        c = self.controller
        with patch.object(c, "save") as save:
            for other in (("same", 11), ("different", 10), None):
                self.session.recovery_revision = ("same", 10)
                c.busy = c.recovery.capturing = True
                self.window.save_requested.emit()
                self.session.recovery_revision = other
                c.busy = c.recovery.capturing = False
                c.recovery.finished.emit()
            save.assert_not_called()

    def test_only_current_explicit_preview_resumes_after_snapshot(self):
        c = self.controller
        s = c.stitching
        self.session.recovery_revision = ("session", 7)
        self.window._current_page = "panorama"
        with patch.object(s, "_start_preview") as start:
            for where, changed in (("materials", False), ("panorama", True), ("panorama", False)):
                c.busy = c.recovery.capturing = True
                s.view_key = ("photos", "local", "mercator", 0)
                s.start()
                s.start()
                start.assert_not_called()
                self.window._current_page = where
                if changed:
                    s.view_key = ("photos", "local", "equirectangular", 0)
                c.busy = c.recovery.capturing = False
                c.recovery.finished.emit()
                c.recovery.finished.emit()
            start.assert_called_once_with()

    def wait(self, condition):
        for _ in range(200):
            if condition():
                return
            QTest.qWait(5)
        self.fail("等待 Qt 快照事件超时")

    def test_cancel_and_same_active_project_do_not_retire(self):
        self.controller._refresh = Mock()
        with patch.object(UnsavedChangesDialog, "exec", return_value=QDialog.DialogCode.Rejected):
            self.controller.return_home()
        self.store.retire.assert_not_called()
        self.session.close.assert_not_called()

        with patch.object(UnsavedChangesDialog, "exec", return_value=UnsavedChangesDialog.DISCARD):
            self.assertTrue(self.controller.open_project(self.session.path))
        self.store.retire.assert_not_called()

    def test_busy_availability_retries_and_damaged_rows_show_reason(self):
        damaged = {"id": "", "name": "snapshot-slot-0.json", "can_restore": False, "message": "快照损坏"}
        self.store.list_snapshots.return_value = [damaged]
        self.controller.busy = True
        self.window.show_tasks()
        self.assertFalse(self.window._tasks.recover_button.isEnabled())
        self.controller.busy = False
        self.controller.tasks._render()
        self.wait(lambda: self.window._tasks.recover_button.isEnabled())
        dialog = RecoveryDialog([damaged], self.window)
        self.assertFalse(dialog.restore.isEnabled())
        self.assertEqual(dialog.note.text(), "快照损坏")
        dialog.deleteLater()

    def test_snapshot_commits_latest_panorama_choice_after_capture(self):
        self.controller._refresh = Mock()
        self.session.recovery_revision = ("session", 1)
        recovery = self.controller.recovery
        recovery._tick()
        mode = self.controller.stitching.page.mode
        for choice in ("local", "surround"):
            mode.activated.emit(mode.findData(choice))
        self.session.set_panorama_mode.assert_not_called()
        self.wait(lambda: not recovery.running)
        self.session.set_panorama_mode.assert_called_once_with("surround")
        self.controller._refresh.assert_called_once()

    def test_each_snapshot_reschedules_visible_thumbnail_lookup(self):
        recovery = self.controller.recovery
        page = self.window._materials
        with patch.object(page, "next_visible_thumbnail", return_value=None) as lookup:
            for revision in (1, 2):
                self.session.recovery_revision = ("session", revision)
                recovery._tick()
                self.controller._thumbnail_timer.stop()
                self.controller._start_visible_thumbnail()
                lookup.assert_not_called()
                self.wait(lambda: lookup.called)
                self.assertFalse(recovery.running)
                lookup.reset_mock()

    def test_dirty_revision_is_captured_once_and_skips_active_tasks(self):
        self.session.recovery_revision = ("session", 1)
        self.session.capture_recovery_snapshot.return_value = {"revision": 1}
        self.store.write.return_value = {"id": "one"}
        recovery = self.controller.recovery
        self.controller.busy = True
        recovery._tick()
        self.store.write.assert_not_called()
        self.controller.busy = False
        recovery._tick()
        self.assertTrue(self.controller.busy)
        self.wait(lambda: not recovery.running)
        recovery._tick()
        self.store.write.assert_called_once_with(self.session.capture_recovery_snapshot.return_value)
        self.assertFalse(self.controller.busy)

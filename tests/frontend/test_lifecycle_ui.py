"""One small real-backend GUI lifecycle and its loss-prevention boundaries."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtWidgets

from tests.frontend.package_fixture import read_project
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectError, ProjectSession
from meteorcraft_ui.ui.dialogs import NewProjectDialog, UnsavedChangesDialog
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from meteorcraft_ui.qt_runtime import prepare_qt


ROOT = Path(__file__).resolve().parents[2]


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)
        cls.cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", ROOT / ".cache" / "entry-migration"))
        cls.cache.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lifecycle-", dir=self.cache)
        self.folder = Path(self.temp.name)
        self.session = ProjectSession(ROOT)
        self.window = MainWindow()
        self.controller = ProjectController(self.session, self.window)
        self.window.resize(1280, 800)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.session.close()
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def _create(self):
        def submit():
            dialog = QtWidgets.QApplication.activeModalWidget()
            if isinstance(dialog, NewProjectDialog):
                dialog.name_edit.setText("闭环验证")
                dialog.directory_edit.setText(str(self.folder))
                dialog.create_requested.emit("闭环验证", str(self.folder))
                if dialog.result() != QtWidgets.QDialog.DialogCode.Accepted:
                    dialog.reject()
        QtCore.QTimer.singleShot(0, submit)
        self.controller.new_project()
        self.assertIsNotNone(self.session.path)
        return self.session.path

    def _answer(self, text):
        def answer():
            box = QtWidgets.QApplication.activeModalWidget()
            if isinstance(box, UnsavedChangesDialog):
                for button in box.findChildren(QtWidgets.QPushButton):
                    if button.text() == text:
                        button.click()
                        return
                box.reject()
        QtCore.QTimer.singleShot(0, answer)

    def test_ha_without_base_navigates_to_panorama(self):
        self.session.create("底图导航", self.folder)
        self.controller._refresh()
        self.window._navigate("ha")
        page = self.window._ha
        self.assertFalse(hasattr(page, "change_base_button"))
        self.assertFalse(page.base_label.isVisible())
        self.assertFalse(page.image.isVisible())
        self.assertFalse(page.skip_button.isVisible())
        self.assertFalse(page.adopt_button.isVisible())
        hint = "请先在全景底图页生成底图或导入外部全景 TIFF。"
        for caption, role in ((page.canvas_hint, "muted"), (page.panorama_hint, "caption")):
            self.assertTrue(caption.isVisible())
            self.assertEqual(caption.text(), hint)
            self.assertEqual(caption.property("role"), role)
        for button, role in ((page.go_panorama, "subtle"), (page.panorama_button, "primary")):
            with self.subTest(role=role):
                self.window._navigate("ha")
                self.assertTrue(button.isVisible())
                self.assertEqual(button.text(), "前往全景底图")
                self.assertEqual(button.property("role"), role)
                button.click()
                self.assertEqual(self.window.current_page, "panorama")

    def test_create_save_return_and_reopen(self):
        self.window.grab().save(str(self.cache / "home-1280.png"))
        path = self._create()
        self.assertTrue(path.is_file())
        self.assertEqual(path.suffix, ".mcproj")
        self.assertFalse(path.with_name(path.stem + "_files").exists())
        for page in ("panorama", "meteors", "ha", "export", "settings", "materials"):
            self.window.show_project(self.session.name, str(path), self.session.dirty, page=page)
            self.window.page_requested.emit(page)
            self.app.processEvents()
            self.assertEqual(self.session.last_page, page)
        self.window.page_requested.emit("settings")
        self.assertTrue(self.session.dirty)
        # Entering export now starts a real asynchronous preflight. Saving is
        # deliberately blocked until that worker and its queued callbacks exit.
        deadline = time.monotonic() + 10
        while self.controller.busy or self.controller.exports.pending:
            self.assertLess(time.monotonic(), deadline, "export preflight did not finish")
            loop = QtCore.QEventLoop()
            QtCore.QTimer.singleShot(10, loop.quit)
            loop.exec()
        self.window.save_requested.emit()
        self.assertFalse(self.session.dirty)
        payload = read_project(path)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["meteorcraft_ui"]["last_page"], "settings")
        self.controller.return_home()
        self.assertIsNone(self.session.path)
        self.assertTrue(self.controller.open_project(path))
        self.assertEqual(self.window.current_page, "settings")
        self.window.grab().save(str(self.cache / "workspace-1280.png"))

    def test_default_first_save_then_header_copy(self):
        (self.folder / "Pictures").mkdir()
        with patch.object(Path, "home", return_value=self.folder):
            def submit():
                dialog = QtWidgets.QApplication.activeModalWidget()
                dialog.create_requested.emit(dialog.name_edit.text(), dialog.directory_edit.text())
            QtCore.QTimer.singleShot(0, submit)
            self.controller.new_project()
        destination = self.folder / "自定名称.mcproj"
        with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(destination), "")) as choose:
            self.window.save_requested.emit()
            deadline = time.monotonic() + 5
            while self.controller.recovery.running:
                self.assertLess(time.monotonic(), deadline)
                self.app.processEvents()
            self.window.save_requested.emit()
            choose.assert_called_once()
        self.assertEqual(self.session.path, destination)
        self.assertEqual(read_project(destination)["name"], destination.stem)
        other = self.folder / "另一份.mcproj"
        with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(other), "")):
            self.window.save_as_button.click()
            deadline = time.monotonic() + 5
            while self.controller.recovery.running:
                self.assertLess(time.monotonic(), deadline)
                self.app.processEvents()
        self.assertEqual(self.session.path, other)
        self.assertFalse(self.session.dirty)
        self.session.close()
        self.session.open(other)
        self.assertEqual(self.session.name, other.stem)

    def test_cancel_and_failed_save_keep_project(self):
        path = self._create()
        self.window.page_requested.emit("settings")
        self._answer("取消")
        self.controller.return_home()
        self.assertEqual(self.session.path, path)
        self.assertTrue(self.session.dirty)
        self._answer("保存并继续")
        with patch.object(self.session, "save", side_effect=ProjectError("模拟磁盘写入失败")):
            self.controller.return_home()
        self.assertEqual(self.session.path, path)
        self.assertTrue(self.session.dirty)
        self.assertEqual(read_project(path)["meteorcraft_ui"]["last_page"], "materials")

    def test_invalid_open_preserves_session_and_busy_exit_is_blocked(self):
        path = self._create()
        bad = self.folder / "damaged.mcproj"
        bad.write_text("not a project", encoding="utf-8")
        self.assertFalse(self.controller.open_project(bad))
        self.assertEqual(self.session.path, path)
        self.controller.busy = True
        self.controller.request_close()
        self.assertFalse(self.window.allow_close)
        self.assertEqual(self.session.path, path)

    def test_window_close_releases_session_on_first_request(self):
        self._create()
        self.window.close()
        self.app.processEvents()
        self.assertFalse(self.window.isVisible())
        self.assertIsNone(self.session.path)


if __name__ == "__main__":
    unittest.main()

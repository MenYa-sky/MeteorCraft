"""Exercise task navigation and verified history actions with real Qt widgets."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QEvent, Qt
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow


class TasksUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.window.show_project("任务恢复", "tests-project.mcproj", False, "materials")
        self.window.show()
        self.page = self.window._tasks
        self.app.processEvents()

    def tearDown(self):
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def buttons(self, row, column):
        return {button.text(): button for button in self.page.history.cellWidget(row, column).findChildren(QPushButton)}

    def test_unhandled_native_message_continues_to_platform(self):
        self.assertEqual(self.window.nativeEvent(b"unhandled", None), (False, 0))

    def test_workspace_caption_and_bottom_navigation(self):
        w = self.window
        w.show_project("很长的工程名称" * 50, "tests-project.mcproj", True, source_count=11)
        w._workspace_controls.show()
        settings = w._nav_buttons["settings"]
        home_clicks = QSignalSpy(w.home_requested)
        for width, height in ((1920, 1080), (1280, 800), (900, 600), (720, 550)):
            w.resize(width, height)
            self.app.processEvents()
            with self.subTest(width=width):
                self.assertEqual(w.width(), width)
                self.assertEqual(w._summary.text(), "素材 11 张")
                self.assertEqual(w._material_count.text(), "11")
                self.assertEqual(w._material_count.isVisible(), width >= 940)
                self.assertEqual(w._nav_buttons["materials"].toolTip(), "素材（11 张）")
                self.assertEqual(settings.y() - w._home_button.geometry().bottom() - 1, 3)
                for button in (w._home_button, settings):
                    self.assertEqual(button.height(), 40)
                    self.assertEqual(button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly, width < 940)
                self.assertEqual(w._save_state.x() - w._name.geometry().right() - 1, 10)
                self.assertEqual(w._workspace_controls.x() - w._header_actions[0].geometry().right() - 1, 8)
                for label in (w._name, w._save_state):
                    self.assertEqual(w._frame.hit(label.mapTo(w, label.rect().center()))[0], 2)
        w._home_button.click()
        self.assertEqual(len(home_clicks), 1)
        settings.click()
        self.assertTrue(settings.isChecked())
        self.assertEqual(w.current_page, "settings")
        w.set_materials({"sources": []})
        self.assertEqual(w._summary.text(), "素材 0 张")
        self.assertEqual(w._material_count.text(), "0")

    def test_auxiliary_navigation_preserves_main_page_on_refresh(self):
        requested = QSignalSpy(self.window.tasks_requested)
        pages = QSignalSpy(self.window.page_requested)
        self.assertIn("ha", self.window._nav_buttons)
        self.window.show_tasks()
        self.assertTrue(self.window.tasks_visible)
        self.assertEqual(self.window.current_page, "materials")
        self.assertEqual(list(pages), [])
        self.window.show_project("任务恢复", "tests-project.mcproj", False, "materials")
        self.assertTrue(self.page.isVisible())
        self.page.back_button.click()
        self.assertFalse(self.window.tasks_visible)
        self.assertEqual(list(pages), [["settings"]])
        self.window._settings.sections["about"].click()
        self.window.show_tasks()
        self.assertTrue(self.window.tasks_visible)
        self.assertEqual(len(requested), 2)
        self.window.show_project("另一个工程", "other.mcproj", False, "panorama")
        self.assertFalse(self.window.tasks_visible)
        self.assertEqual(self.window.current_page, "panorama")

    def test_export_progress_starts_at_one_and_finishes_on_publication(self):
        for kind, page in (("export_run", "export"), ("stitch_export", "panorama")):
            self.window._navigate(page)
            self.window.set_tasks({"kind": kind, "state": "running"}, [], busy=True)
            self.window.set_processing_state(True, 0, 0, "自动选缝与多频段融合")
            bar = self.window.progress_overlay.total_progress
            self.assertTrue(bar.isVisible())
            self.assertEqual((bar.value(), bar.maximum()), (1, 100))
            self.assertFalse(bar._complete)
            self.window.set_processing_state(True, 78, 100, "写入文件")
            self.assertEqual((bar.value(), bar.maximum()), (78, 100))
            self.assertRegex(self.window.progress_overlay.elapsed_label.text(), r"^78%\s+\d{2}:\d{2}$")
            self.window.progress_overlay.finish_progress(True, "正式导出已完成")
            self.window.set_processing_state(False)
            self.assertTrue(bar.isVisible())
            self.assertEqual(bar.value(), 100)
            self.assertTrue(bar._complete)
            self.assertFalse(bar._timer.isActive())
            self.assertRegex(self.window.progress_overlay.elapsed_label.text(), r"^100%\s+\d{2}:\d{2}$")

    def test_current_stop_uses_the_existing_cancel_lifecycle(self):
        cancel = QSignalSpy(self.window.cancel_processing_requested)
        self.window.set_processing_state(True, 12, 40, "定位照片")
        self.window.show_tasks()
        self.window.set_tasks({
            "name": "合成底图", "state": "running", "phase": "定位照片",
            "done": 12, "total": 40, "time": "01:24",
        }, [], busy=True)
        self.assertIn("12/40", self.page.current_details.text())
        self.assertEqual(self.page.current_time.text(), "已用 01:24")
        self.assertEqual(self.window.progress_overlay.progress_card.height(), 100)
        self.assertFalse(self.window.findChild(type(self.window._workspace), "taskBar"))
        self.page.stop_button.click()
        self.assertEqual(len(cancel), 1)
        self.window.set_processing_state(True, 0, 0, "当前照片完成后停止", stopping=True)
        self.assertIn("12/40", self.page.current_details.text())
        self.assertEqual((self.window.progress_overlay.total_progress.value(), self.window.progress_overlay.total_progress.maximum()), (12, 40))
        self.assertFalse(self.page.stop_button.isEnabled())
        self.assertFalse(self.window.progress_overlay.stop_button.isEnabled())
        self.window.set_processing_state(False)
        self.assertFalse(self.page.stop_button.isVisible())
        self.assertTrue(self.window.tasks_visible)

    def test_row_buttons_follow_controller_capabilities(self):
        resume = QSignalSpy(self.window.task_resume_requested)
        directory = QSignalSpy(self.window.task_directory_requested)
        reason = QSignalSpy(self.window.task_reason_requested)
        self.window.show_tasks()
        rows = [
            {"id": "recoverable", "name": "采用底图", "phase": "渲染瓦片", "state": "cancelled",
             "status": "已停止 · 可恢复", "time": "10:21", "can_resume": True, "output": "X:/工程"},
            {"id": "failed", "name": "正式输出", "phase": "写入 TIFF", "state": "failed",
             "time": "09:58", "message": "目录不可写", "output": "X:/成品"},
            {"id": "stale", "name": "采用底图", "phase": "渲染瓦片", "state": "stale", "time": "昨天",
             "status": "需重新计算", "recovery_reason": "恢复资料已清理", "can_show_reason": True},
        ]
        self.window.set_tasks(None, rows)
        self.assertFalse(self.page.recover_button.isEnabled())
        self.assertIn("尚无可恢复", self.page.recover_button.toolTip())
        action = self.buttons(0, 4)["继续"]
        action.setFocus()
        self.window.set_tasks(None, [dict(row) for row in rows])
        self.assertIs(action, self.buttons(0, 4)["继续"])
        self.page.back_button.setFocus()
        for _ in range(14):
            focused = self.app.focusWidget()
            if focused is action:
                break
            QTest.keyClick(focused, Qt.Key.Key_Tab)
        self.assertIs(self.app.focusWidget(), action)
        self.assertTrue(action.property("keyboardFocus"))
        QTest.keyClick(action, Qt.Key.Key_Space)
        self.buttons(0, 4)["目录"].click()
        self.buttons(1, 2)["查看原因 ›"].click()
        self.assertEqual(list(resume), [["recoverable"]])
        self.assertEqual(list(directory), [["recoverable"]])
        self.assertEqual(list(reason), [["failed"]])
        self.assertFalse(self.buttons(2, 4))
        badge = self.page.history.cellWidget(2, 2).findChild(QLabel)
        self.assertEqual(badge.toolTip(), "恢复资料已清理")
        self.buttons(2, 2)["查看原因 ›"].click()
        self.assertEqual(list(reason), [["failed"], ["stale"]])
        self.window.set_tasks(None, rows, busy=True)
        self.assertFalse(self.buttons(0, 4)["继续"].isEnabled())

    def test_narrow_layout_and_manual_draft_guard(self):
        self.window.resize(720, 550)
        self.window._navigate("meteors")
        self.window._meteors.manual_draft = [[1, 1]]
        self.window.show_tasks()
        self.assertFalse(self.window.tasks_visible)
        self.window._meteors.discard_manual_draft()
        self.window.show_tasks()
        self.app.processEvents()
        self.assertTrue(self.page.isVisible())
        self.assertFalse(self.window._inspector.isVisible())
        self.assertEqual(self.window.width(), 720)
        button = self.page.back_button
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.assertFalse(self.window.tasks_visible)
        self.window.show_tasks()
        self.page.history.setFocus(Qt.FocusReason.OtherFocusReason)
        button.setFocus(Qt.FocusReason.TabFocusReason)
        self.assertTrue(button.property("keyboardFocus"))

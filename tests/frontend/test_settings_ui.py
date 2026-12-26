"""Verify setting tabs, project isolation, and use of confirmed cleanup plans."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QCoreApplication, QEvent, QObject, Qt
from PyQt5.QtGui import QImage, QPainter
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import QApplication, QDialog, QLabel, QPushButton

from meteorcraft_ui import __version__
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.settings import SettingsController
from meteorcraft_ui.ui.appearance import _ThemeFade, saved_theme
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import BRAND_ASSET
from meteorcraft_ui.ui.window import MainWindow


SETTINGS = {
    "performance_mode": "auto", "max_workers": 4, "effective_workers": 2,
    "cache_mb": 4769, "logs_mb": 200, "cache_dir": "F:/MeteorCraft/.cache/backend",
    "logs_dir": "F:/MeteorCraft/.cache/backend-logs",
}


class SettingsUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.window.show_project("设置", "settings-ui-test.mcproj", False)
        self.window.show()
        self.page = self.window._settings
        self.app.processEvents()

    def tearDown(self):
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_sections_and_dirty_patch_do_not_request_project_save(self):
        opened = QSignalSpy(self.window.settings_requested)
        saved = QSignalSpy(self.window.save_requested)
        preferences = QSignalSpy(self.page.save_requested)
        gear = self.window._nav_buttons["settings"]
        self.assertFalse(self.window._workspace_header.isAncestorOf(gear))
        self.assertTrue(self.window._sidebar.isAncestorOf(gear))
        self.assertFalse(gear.icon().isNull())
        self.assertEqual(gear.text(), "设置与帮助")
        self.window._nav_buttons["settings"].click()
        self.assertEqual(len(opened), 1)
        self.assertEqual([button.text() for button in self.page.sections.values()],
                         ["外观", "性能", "缓存存储", "关于与帮助"])
        self.page.set_settings(SETTINGS)
        self.assertEqual(self.page.storage["cache"].limit.value(), 4769)
        self.page.sections["performance"].click()
        self.assertFalse(self.page.workers.isVisible())
        self.page.modes["custom"].click()
        self.page.workers.setValue(2)
        self.assertTrue(self.page.workers.isVisible())
        self.page.sections["storage"].click()
        self.page.storage["logs"].limit.setValue(160)
        self.window._nav_buttons["materials"].click()
        self.window._nav_buttons["settings"].click()
        self.page.set_settings(SETTINGS, preserve_draft=True)
        self.page.save_button.click()
        self.assertEqual(list(preferences), [[{"performance_mode": "custom", "max_workers": 2, "logs_mb": 160}]])
        self.assertEqual(len(saved), 0)

    def test_appearance_choice_fades_and_persists_without_saving_the_project(self):
        self.window._nav_buttons["settings"].click()
        owner = QObject()
        owner.window = self.window
        SettingsController(owner)
        saved = QSignalSpy(self.window.save_requested)
        host = self.window.centralWidget()
        def sidebar_brightness():
            return host.grab().toImage().pixelColor(5, 100).red()
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"METEOR_CONFIG_HOME": folder}):
            self.assertEqual(saved_theme(), "dark")
            dark = sidebar_brightness()
            QTest.mouseClick(self.page.theme_choices["light"], Qt.LeftButton)
            fade = host.findChild(_ThemeFade)
            self.assertIsNotNone(fade)
            fade.animation.pause()
            fade.animation.setCurrentTime(fade.animation.duration() // 2)
            halfway = sidebar_brightness()
            fade.animation.resume()
            QTest.qWait(fade.animation.duration() + 80)
            self.assertLess(dark, halfway)
            self.assertLess(halfway, sidebar_brightness())
            self.assertEqual(saved_theme(), "light")
            self.assertEqual(self.window.current_page, "settings")
            QTest.mouseClick(self.page.theme_choices["dark"], Qt.LeftButton)
            self.assertEqual(saved_theme(), "dark")
            self.assertEqual(len(saved), 0)

    def test_language_choice_persists_and_asks_for_restart(self):
        from meteor_align.i18n import saved_language
        self.window._nav_buttons["settings"].click()
        owner = QObject()
        owner.window = self.window
        SettingsController(owner)
        saved = QSignalSpy(self.window.save_requested)
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"METEOR_CONFIG_HOME": folder}):
            self.assertIsNone(saved_language(folder))
            self.assertTrue(self.page.language_choices["zh"].isChecked())
            QTest.mouseClick(self.page.language_choices["en"], Qt.LeftButton)
            self.assertEqual(saved_language(folder), "en")
            self.assertEqual(self.page.feedback.text(), "重启 MeteorCraft 后生效。")
            self.assertEqual(len(saved), 0)

    def test_first_run_chooser_in_a_fresh_process_keeps_the_application_alive(self):
        # Regression: the QApplication was dropped after create_application(), so the dialog aborted the process.
        import subprocess
        import sys
        code = ("from PyQt5.QtWidgets import QMessageBox\n"
                "QMessageBox.exec_ = lambda self: 0\n"
                "from meteorcraft_ui.ui.language import first_run_language\n"
                "import tempfile\n"
                "first_run_language(tempfile.mkdtemp())\n")
        with TemporaryDirectory() as folder:
            run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                                 env={**os.environ, "QT_QPA_PLATFORM": "offscreen", "METEOR_CONFIG_HOME": folder})
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_first_run_chooser_saves_choice_and_survives_dismissal(self):
        from PyQt5.QtWidgets import QMessageBox
        from meteor_align.i18n import saved_language
        from meteorcraft_ui.ui.language import choose_language
        with TemporaryDirectory() as folder:
            with patch.object(QMessageBox, "exec_"), \
                    patch.object(QMessageBox, "clickedButton", return_value=None):
                self.assertIsNone(choose_language(folder))
            self.assertIsNone(saved_language(folder))  # dismissed: ask again next launch
            captured = {}
            real_add = QMessageBox.addButton
            def add(box, name, role):
                button = real_add(box, name, role)
                captured[name] = button
                return button
            with patch.object(QMessageBox, "addButton", add), \
                    patch.object(QMessageBox, "exec_"), \
                    patch.object(QMessageBox, "clickedButton", lambda box: captured["English"]):
                self.assertEqual(choose_language(folder), "en")
            self.assertEqual(saved_language(folder), "en")

    def test_about_author_credit_and_brand_icon(self):
        self.window._nav_buttons["settings"].click()
        self.page.sections["about"].click()
        labels = self.page.pages.currentWidget().findChildren(QLabel)
        headings = [item for item in labels if item.text() == "关于 MeteorCraft"]
        self.assertEqual(len(headings), 1)
        card_layout = headings[0].parentWidget().layout()
        author = card_layout.itemAt(1).widget()
        self.assertIsInstance(author, QLabel)
        self.assertTrue(author.isVisible())
        self.assertTrue(author.wordWrap())
        self.assertEqual(author.text(), "作者 门涯 · 愿每一道划过夜空的微光都被妥善留存。")
        self.assertEqual(card_layout.itemAt(2).widget().text(), f"版本 {__version__}")

        renderer = QSvgRenderer(str(BRAND_ASSET))
        self.assertTrue(renderer.isValid())
        image = QImage(60, 60, QImage.Format_ARGB32_Premultiplied)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        try:
            renderer.render(painter)
        finally:
            painter.end()

        # The ivory fireball head sits to the right of the summit on the upper plate.
        head = image.pixelColor(45, 22)
        self.assertEqual(head.alpha(), 255)
        self.assertGreaterEqual(head.red(), 245)
        self.assertGreaterEqual(head.green(), 230)
        self.assertTrue(190 <= head.blue() <= 225)
        trail = [image.pixelColor(x, y) for y in range(18, 21) for x in range(24, 33)]
        self.assertTrue(any(
            pixel.alpha() == 255 and pixel.red() >= 160
            and pixel.red() - pixel.green() >= 15 and pixel.green() - pixel.blue() >= 15
            for pixel in trail
        ), "The main meteor trail should contain opaque amber pixels")

    def test_export_logs_replaces_feedback_and_saves_only_when_requested(self):
        owner = QObject()
        owner.window = self.window
        backend = Mock()
        backend.diagnostic_log.return_value = "MeteorCraft\n后台报错：示例"
        self.window._navigate("settings")
        self.page.select_section("about")
        controller = SettingsController(owner, backend)
        self.assertTrue(self.page.export_logs_button.isVisible())
        buttons = [item.text() for item in self.page.findChildren(QPushButton)]
        self.assertIn("导出日志", buttons)
        self.assertFalse(any("反馈" in item or "任务日志" in item for item in buttons))
        self.assertFalse(any(item.text() in ("温度策略", "电池策略")
                             for item in self.page.findChildren(QLabel)))
        with TemporaryDirectory() as folder, patch("meteorcraft_ui.settings.QtWidgets.QFileDialog.getSaveFileName") as dialog:
            dialog.return_value = ("", "")
            self.page.export_logs_button.click()
            backend.diagnostic_log.assert_not_called()
            destination = Path(folder) / "测试"
            dialog.return_value = (str(destination), "")
            self.page.export_logs_button.click()
            backend.diagnostic_log.assert_called_once_with(destination.with_suffix(".log"))
            self.assertEqual(destination.with_suffix(".log").read_text(encoding="utf-8"),
                             backend.diagnostic_log.return_value)
        self.assertIn("日志已导出", self.page.feedback.text())
        self.assertFalse(self.window.tasks_visible)
        self.assertIsNotNone(controller)

    def test_busy_blocks_writes_and_cleanup_at_720(self):
        self.window.resize(720, 550)
        self.window._nav_buttons["settings"].click()
        self.page.set_settings(SETTINGS)
        self.page.sections["storage"].click()
        card = self.page.storage["cache"]
        self.window.set_processing_state(True)
        self.assertFalse(card.limit.isEnabled())
        self.assertFalse(card.clean.isEnabled())
        self.assertFalse(card.calculate.isEnabled())
        self.assertTrue(card.directory.isReadOnly())
        self.window.set_processing_state(False)
        self.assertTrue(card.calculate.isEnabled())
        self.assertTrue(card.clean.isEnabled())
        self.assertEqual(self.window.width(), 720)
        self.assertFalse(self.window._inspector.isVisible())

    def test_cleanup_confirmation_keeps_original_verified_plan(self):
        owner = QObject()
        owner.busy = False
        owner.window = self.window
        owner.meteors = Mock()
        owner.exports = Mock()
        backend = Mock()
        token = (14, 13, 12, 11, 10)
        plan = {"kind": "cache", "path": "F:/cache", "bytes": 14,
                "items": [{"path": "F:/cache/test.npz", "bytes": 14, "_identity": token}]}
        backend.plan_cleanup.return_value = plan
        backend.apply_cleanup.return_value = {"kind": "cache", "removed_count": 1, "removed_bytes": 14}
        controller = SettingsController(owner, backend)

        def wait():
            for _ in range(100):
                if not controller.running:
                    return
                QTest.qWait(5)
            self.fail("设置工作线程未退出")

        with patch("meteorcraft_ui.settings.CleanupDialog") as dialog:
            dialog.return_value.exec_.return_value = QDialog.Rejected
            controller.cleanup("cache")
            self.assertTrue(owner.busy)
            wait()
            backend.apply_cleanup.assert_not_called()
            dialog.return_value.exec_.return_value = QDialog.Accepted
            controller.cleanup("cache")
            wait()
        backend.apply_cleanup.assert_called_once()
        self.assertIs(backend.apply_cleanup.call_args.args[0], plan)
        self.assertFalse(owner.busy)

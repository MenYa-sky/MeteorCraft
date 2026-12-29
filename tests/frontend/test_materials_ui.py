"""Exercise the materials page with snapshots and a worker-supplied image."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QMimeData, QPointF, QTimer, QUrl, Qt
from PyQt6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent, QImage
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.import_dialog import ImportMaterialsDialog
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow


SOURCES = [
    {"id": "shared", "path": "C:/Photos/Shared.TIF", "usage": "both",
     "content_role": "mixed", "image_size": [6016, 4016], "bit_depth": 16,
     "base_enabled": False, "meteor_enabled": True},
    {"id": "legacy", "path": "C:/Photos/Legacy.tiff", "content_role": "sky"},
    {"id": "base", "path": "C:/Photos/Base.tif", "usage": "base",
     "content_role": "unclassified", "error": "文件已移动"},
]


class MaterialsUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.window.resize(1280, 800)
        self.window.show_project("素材", "sample.mcproj", False)
        self.window.show()
        self.app.processEvents()
        self.page = self.window._materials
        self.model = self.page.model

    def tearDown(self):
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_row_removal_recovers_after_busy_refresh(self):
        self.page.set_busy(True)
        self.set_materials()
        button = self.page.table.indexWidget(self.model.index(0, self.model.REMOVE))
        self.assertFalse(button.isEnabled())
        self.page.set_busy(False)
        self.assertTrue(button.isEnabled())
        requested = QSignalSpy(self.page.remove_requested)
        button.click()
        self.assertEqual(len(requested), 1)
        self.assertEqual(self.page.selected_material_ids(), [self.model.rows[0].source_id])
        self.page.set_busy(True)
        self.assertFalse(button.isEnabled())

    def set_materials(self):
        self.window.set_materials({"sources": SOURCES})

    def test_toolbar_reflows_without_losing_narrow_search(self):
        self.set_materials()
        self.app.processEvents()
        tab = self.page.purpose_buttons["base"]
        self.assertLess(abs(tab.geometry().center().y() - self.page.search.geometry().center().y()), 4)
        self.assertEqual(self.page.table.iconSize().width(), 56)
        self.window.resize(960, 650)
        self.app.processEvents()
        self.assertEqual(self.window._sidebar.width(), 176)
        self.window.resize(720, 610)
        self.app.processEvents()
        self.assertGreater(self.page.search.geometry().top(), tab.geometry().bottom())
        self.assertTrue(self.page.search.isVisible())
        self.window._drawer_button.click()
        self.assertTrue(self.window._inspector.isVisible())

    def test_import_menu_is_shared_by_empty_state_and_toolbar(self):
        imports = QSignalSpy(self.window.import_materials_requested)
        empty = self.page.empty_import_button
        toolbar = self.page.import_button
        self.assertTrue(empty.isVisible())
        self.assertFalse(toolbar.isVisible())
        self.assertFalse(self.page.empty_hint.isVisible())
        self.assertFalse(self.page.inspector.next_hint.isVisible())
        def pick(button, purpose):
            self.assertEqual(button.text(), "导入素材")
            opened = []
            def pick_action():
                dialog = QApplication.activeModalWidget()
                opened.append(type(dialog))
                if purpose is None:
                    QTest.keyClick(dialog, Qt.Key.Key_Escape)
                else:
                    QTest.mouseClick(dialog.choices[purpose], Qt.MouseButton.LeftButton)
            QTimer.singleShot(0, pick_action)
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            self.assertEqual(opened, [ImportMaterialsDialog])

        pick(empty, None)
        self.assertEqual(list(imports), [])
        pick(empty, "meteor")
        self.assertEqual(list(imports), [["meteor"]])
        self.window.set_import_state(True, 0, 1)
        self.assertFalse(empty.isEnabled())
        empty.click()
        self.assertEqual(len(imports), 1)
        self.window.set_import_state(False)

        self.set_materials()
        self.page.purpose_buttons["meteor"].click()
        self.assertFalse(empty.isVisible())
        self.assertTrue(toolbar.isVisible())
        pick(toolbar, "base")
        self.assertEqual(list(imports), [["meteor"], ["base"]])
        self.assertTrue(self.page.purpose_buttons["meteor"].isChecked())

    def drop_folder(self):
        folder = TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def drop_mime(self, *paths):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
        return mime

    def send_drag(self, event_type, target, mime):
        # Deliver through the window so Qt finds the actual drop target under the cursor.
        position = target.mapTo(self.window, target.rect().center())
        if event_type is QDropEvent:
            position = QPointF(position)
        event = event_type(position, Qt.DropAction.CopyAction | Qt.DropAction.MoveAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(self.window.windowHandle(), event)
        return event

    def test_drop_tiff_on_empty_canvas_and_populated_table(self):
        folder = self.drop_folder()
        paths = [folder / "夜空.TIF", folder / "meteor.tiff"]
        for path in paths:
            path.touch()
        mime = self.drop_mime(*paths)
        imports = QSignalSpy(self.window.import_material_files_requested)
        self.addCleanup(apply_theme, self.app)

        for mode, populated, purpose in (("dark", False, "base"), ("light", True, "meteor")):
            with self.subTest(mode=mode):
                apply_theme(self.app, mode)
                if populated:
                    self.set_materials()
                    self.page.purpose_buttons["meteor"].click()
                self.app.processEvents()
                target = self.page.table.viewport() if populated else self.page.empty
                self.assertTrue(target.isVisible())

                enter = self.send_drag(QDragEnterEvent, target, mime)
                self.assertTrue(enter.isAccepted())
                self.assertTrue(self.window._drop_overlay.isVisible())
                self.assertTrue(self.send_drag(QDragMoveEvent, target, mime).isAccepted())
                self.app.sendEvent(self.window.windowHandle(), QDragLeaveEvent())
                self.assertFalse(self.window._drop_overlay.isVisible())

                self.send_drag(QDragEnterEvent, target, mime)
                drop = self.send_drag(QDropEvent, target, mime)
                self.assertTrue(drop.isAccepted())
                self.assertEqual(drop.dropAction(), Qt.DropAction.CopyAction)
                self.assertFalse(self.window._drop_overlay.isVisible())
                dialog = self.app.activeModalWidget()
                self.assertIsInstance(dialog, ImportMaterialsDialog)
                self.assertIs(dialog.initial_card, dialog.choices["base"])
                QTest.mouseClick(dialog.choices[purpose], Qt.MouseButton.LeftButton)
        expected_paths = [str(path) for path in paths]
        self.assertEqual(list(imports), [[expected_paths, "base"], [expected_paths, "meteor"]])

    def test_cancel_dropped_import_keeps_project_unchanged(self):
        photo = self.drop_folder() / "photo.tif"
        photo.touch()
        mime = self.drop_mime(photo)
        imports = QSignalSpy(self.window.import_material_files_requested)
        self.send_drag(QDragEnterEvent, self.page.empty, mime)
        self.send_drag(QDropEvent, self.page.empty, mime)
        dialog = self.app.activeModalWidget()
        self.assertIsInstance(dialog, ImportMaterialsDialog)
        QTest.keyClick(dialog, Qt.Key.Key_Escape)

        self.assertEqual(list(imports), [])
        self.assertEqual(self.model.rowCount(), 0)
        self.assertIsNone(self.app.activeModalWidget())

    def test_drop_folder_collects_supported_files_in_order_once(self):
        folder = self.drop_folder()
        first, second = folder / "a.TIFF", folder / "B.tif"
        for path in (second, folder / "notes.txt", first):
            path.touch()
        (folder / "folder.tif").mkdir()
        mime = self.drop_mime(folder, first, folder)
        imports = QSignalSpy(self.window.import_material_files_requested)

        self.assertTrue(self.send_drag(QDragEnterEvent, self.page.empty, mime).isAccepted())
        self.assertTrue(self.send_drag(QDropEvent, self.page.empty, mime).isAccepted())
        dialog = self.app.activeModalWidget()
        self.assertIsInstance(dialog, ImportMaterialsDialog)
        QTest.mouseClick(dialog.choices["meteor"], Qt.MouseButton.LeftButton)
        self.assertEqual(list(imports), [[[str(first), str(second)], "meteor"]])

    def test_drop_while_busy_is_ignored(self):
        photo = self.drop_folder() / "photo.tif"
        photo.touch()
        mime = self.drop_mime(photo)
        imports = QSignalSpy(self.window.import_material_files_requested)
        self.send_drag(QDragEnterEvent, self.page.empty, mime)
        self.assertTrue(self.window._drop_overlay.isVisible())
        self.window.set_import_state(True, 0, 1)
        self.assertFalse(self.window._drop_overlay.isVisible())
        self.assertFalse(self.send_drag(QDragMoveEvent, self.page.empty, mime).isAccepted())
        self.assertFalse(self.send_drag(QDropEvent, self.page.empty, mime).isAccepted())
        self.assertFalse(self.send_drag(QDragEnterEvent, self.page.empty, mime).isAccepted())
        self.assertEqual(list(imports), [])
        self.assertIsNone(self.app.activeModalWidget())

    def test_unsupported_drop_shows_non_modal_notice(self):
        folder = self.drop_folder()
        paths = [folder / "photo.jpg", folder / "notes.txt"]
        for path in paths:
            path.touch()
        imports = QSignalSpy(self.window.import_material_files_requested)

        for mime, highlight in ((self.drop_mime(*paths), False), (self.drop_mime(folder), True)):
            self.send_drag(QDragEnterEvent, self.page.empty, mime)
            self.assertEqual(self.window._drop_overlay.isVisible(), highlight)
            self.assertFalse(self.send_drag(QDropEvent, self.page.empty, mime).isAccepted())
            self.assertFalse(self.window._drop_overlay.isVisible())
            self.assertIsNone(self.app.activeModalWidget())
            self.assertTrue(self.window._banner.isVisible())
            self.assertEqual(self.window._banner_text.text(), "仅支持导入 .tif / .tiff 照片。")
        self.assertEqual(list(imports), [])
        self.assertEqual(self.model.rowCount(), 0)

    def test_drag_without_local_urls_is_ignored(self):
        text = QMimeData()
        text.setText("photo.tif")
        remote = QMimeData()
        remote.setUrls([QUrl("https://example.com/photo.tif")])
        for mime in (text, remote):
            self.assertFalse(self.send_drag(QDragEnterEvent, self.page.empty, mime).isAccepted())
            self.assertFalse(self.window._drop_overlay.isVisible())

    def test_filters_and_legacy_usage(self):
        self.assertEqual(self.page.empty_title.text(), "还没有素材")
        self.set_materials()
        self.assertEqual(self.page.purpose_buttons["base"].text(), "底图照片 2")
        self.assertEqual(self.page.purpose_buttons["meteor"].text(), "流星照片 1")
        self.assertEqual(self.page.legacy_button.text(), "用途待确认 1")
        self.assertIn("共用", self.model.index(0, self.model.NAME).data())
        self.assertTrue(self.page.table.isColumnHidden(self.model.LOCATION))
        self.assertEqual(self.model.index(1, self.model.PROBLEM).data(), "文件已移动")

        self.page.filter_buttons["disabled"].click()
        self.assertEqual([material.source_id for material in self.model.rows], ["shared"])
        self.page.search.setText("not present")
        self.assertEqual(self.page.empty_title.text(), "没有匹配的照片")
        self.page.search.setText("sHaReD")
        self.assertEqual(self.model.rowCount(), 1)

        self.page.search.clear()
        self.page.filter_buttons["all"].click()
        self.page.legacy_button.click()
        self.assertFalse(self.page.import_button.isVisible())
        self.assertEqual(self.model.index(0, self.model.NAME).data(), "Legacy.tiff")
        self.assertIsNone(self.model.index(0, self.model.PARTICIPATION).data(Qt.ItemDataRole.CheckStateRole))
        self.assertEqual(self.page.inspector.values["用途"].text(), "待确认")
        self.assertFalse(self.page.inspector.apply_usage.isEnabled())

        usages = QSignalSpy(self.window.material_usage_requested)
        inspector = self.page.inspector
        inspector.usage_choice.setCurrentIndex(inspector.usage_choice.findData("both"))
        inspector.apply_usage.click()
        self.assertEqual(list(usages), [["legacy", "both"]])
        self.assertNotIn("usage", SOURCES[1])

    def test_base_guidance_goes_directly_to_type_or_preview(self):
        source = {"id": "shared", "path": "C:/Photos/Shared.tif", "usage": "both",
                  "last_catalog_solve": {"status": "failed", "reason": "星点不足"}}
        inspector = self.page.inspector
        review = QSignalSpy(inspector.review_requested)
        navigation = QSignalSpy(self.window.page_requested)
        self.window.set_materials({"sources": [source]})
        self.assertIn("选择底图类型", inspector.next_action.text())
        self.assertTrue(inspector.classification_card.isHidden())
        self.assertTrue(inspector.classify_button.isHidden())
        self.assertTrue(self.page.table.isColumnHidden(self.model.ROLE))
        inspector.next_action.click()
        self.assertEqual(list(review), [])
        self.assertEqual(list(navigation), [["panorama"]])
        self.window._navigate("materials")

        classified = dict(source, content_role="sky", role_confirmed_by="automatic_intake")
        self.window.set_materials({"sources": [classified], "panorama": {"mode": "local"}})
        self.assertIn("选择底图类型", inspector.next_action.text())
        inspector.next_action.click()
        self.assertEqual(list(navigation)[-1], ["panorama"])

        self.window._navigate("materials")
        for mode in ("local", "surround"):
            with self.subTest(mode=mode):
                self.window.set_materials({"sources": [classified], "panorama": {"mode": mode},
                                           "panorama_mode_confirmed": True})
                self.assertIn("前往底图预览", inspector.next_action.text())
                self.assertTrue(self.page.table.isColumnHidden(self.model.LOCATION))
                self.assertFalse(hasattr(inspector, "solve_button"))
                self.assertEqual(self.model.index(0, self.model.PROBLEM).data(), "")
                self.assertNotIn("星点不足", inspector.values["状态"].text())
                inspector.next_action.click()
                self.assertEqual(list(navigation)[-1], ["panorama"])
                self.window._navigate("materials")

        self.page.purpose_buttons["meteor"].click()
        self.assertFalse(self.page.table.isColumnHidden(self.model.LOCATION))
        self.assertFalse(hasattr(inspector, "solve_button"))
        self.assertEqual(self.model.index(0, self.model.LOCATION).data(), "需处理")
        self.assertIn("星点不足", inspector.values["状态"].text())

    def test_malformed_legacy_metadata_does_not_block_materials(self):
        sources = [
            {"id": "legacy", "path": "C:/Photos/Legacy.tif", "usage": ["base"],
             "content_role": {"value": "sky"}, "astrometry": True,
             "last_catalog_solve": "old entry", "status": ["legacy"], "error": {"old": True}},
            {"id": "base", "path": "C:/Photos/Base.tif", "usage": "base",
             "astrometry": {"report": "old report", "image_signature": "old", "payload": True}},
        ]
        for metadata in ("old metadata", {"material_stale": True}):
            with self.subTest(metadata=metadata):
                self.page.purpose_buttons["base"].click()
                self.window.set_materials({"sources": sources, "meteorcraft_ui": metadata})
                self.assertEqual(self.model.index(0, self.model.LOCATION).data(), "尚未定位")
                self.assertEqual(self.model.index(0, self.model.DEPTH).data(), "—")
                self.assertNotIn("素材已变化", self.page.inspector.next_hint.text())
                self.page.legacy_button.click()
                self.assertEqual(self.model.index(0, self.model.ROLE).data(), "待确认")
                self.assertEqual(self.page.inspector.values["用途"].text(), "待确认")
                self.assertTrue(self.page.inspector.usage_choice.isEnabled())

    def test_participation_and_busy_progress(self):
        self.set_materials()
        imports = QSignalSpy(self.window.import_materials_requested)
        enabled = QSignalSpy(self.window.material_enabled_requested)
        stop = QSignalSpy(self.window.cancel_import_requested)
        self.page.purpose_buttons["meteor"].click()
        QTimer.singleShot(0, lambda: QTest.keyClick(QApplication.activeModalWidget().choices["meteor"], Qt.Key.Key_Return))
        self.page.import_button.click()
        self.assertEqual(list(imports), [["meteor"]])
        index = self.model.index(0, self.model.PARTICIPATION)
        self.assertEqual(index.data(Qt.ItemDataRole.CheckStateRole), Qt.CheckState.Checked)
        self.page.table.setCurrentIndex(index)
        self.page.table.setFocus()
        QTest.keyClick(self.page.table, Qt.Key.Key_Space)
        self.assertEqual(list(enabled), [["shared", "meteor", False]])
        self.assertTrue(SOURCES[0]["meteor_enabled"])

        self.window.set_import_state(True, 1, 3, "正在导入照片")
        self.assertFalse(self.page.import_button.isEnabled())
        self.assertFalse(self.page.inspector.usage_choice.isEnabled())
        self.assertFalse(self.model.flags(index) & Qt.ItemFlag.ItemIsUserCheckable)
        self.assertFalse(self.model.setData(index, Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole))
        self.assertTrue(self.window.progress_overlay.total_progress.isVisible())
        self.assertEqual(self.window.progress_overlay.total_progress.value(), 1)
        self.assertEqual(self.window.progress_overlay.total_progress.maximum(), 3)
        self.window.progress_overlay.stop_button.click()
        self.assertEqual(len(stop), 1)
        self.window.set_import_state(True, 1, 3, stopping=True)
        self.assertFalse(self.window.progress_overlay.stop_button.isEnabled())
        self.window.set_import_state(False, message="导入结束")
        self.assertFalse(self.window.progress_overlay.total_progress.isVisible())
        self.assertTrue(self.page.import_button.isEnabled())
        self.assertTrue(self.page.inspector.next_action.isEnabled())

    def test_selection_survives_refresh_and_preview_is_supplied_externally(self):
        preview = QSignalSpy(self.window.material_preview_requested)
        self.set_materials()
        self.assertEqual(list(preview), [["shared"]])
        self.page.search.setText("base")
        self.assertEqual(list(preview), [["shared"], ["base"]])
        self.window.show_project("素材", "sample.mcproj", True)
        self.set_materials()
        self.assertEqual(self.page.search.text(), "base")
        self.assertEqual(list(preview), [["shared"], ["base"]])
        self.assertEqual(self.page.inspector.path.text(), SOURCES[2]["path"])

        image = QImage(24, 32, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)
        self.window.set_material_preview("shared", image)
        self.assertTrue(self.page.inspector.preview._image.isNull())
        self.window.set_material_preview("base", image)
        self.assertEqual(self.page.inspector.preview._image, image)
        self.assertEqual(self.model.index(0, self.model.THUMBNAIL).data(Qt.ItemDataRole.DecorationRole).height(), 37)

        self.page.search.setText("missing")
        self.assertEqual(list(preview)[-1], [""])
        self.window.show_project("其他工程", "different.mcproj", False)
        self.assertEqual(self.page.search.text(), "")
        self.assertEqual(self.model.rowCount(), 0)

    def test_preview_failure_appears_in_problem_filter_until_successful_retry(self):
        preview = QSignalSpy(self.window.material_preview_requested)
        self.set_materials()
        self.assertEqual(self.page.filter_buttons["problem"].text(), "需处理 1")
        self.window.set_material_preview("shared", None, "无法读取原片")
        self.assertEqual(list(preview), [["shared"]])
        self.assertEqual(self.page.filter_buttons["problem"].text(), "需处理 2")
        self.set_materials()
        self.page.filter_buttons["problem"].click()
        self.assertEqual(self.model.index(0, self.model.PROBLEM).data(), "无法读取原片")
        self.assertIn("无法读取原片", self.page.inspector.values["状态"].text())

        retry = self.page.inspector.retry_preview
        self.assertTrue(retry.isVisible())
        self.window.set_import_state(True, 1, 3)
        retry.click()
        retry.click()
        self.assertEqual(list(preview), [["shared"], ["shared"]])
        self.assertEqual(self.page.filter_buttons["problem"].text(), "需处理 2")
        image = QImage(24, 32, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)
        self.window.set_material_preview("shared", image)
        self.assertEqual(self.page.filter_buttons["problem"].text(), "需处理 1")
        self.assertEqual([material.source_id for material in self.model.rows], ["base"])
        self.assertFalse(retry.isVisible())
        self.window.set_import_state(False)

        self.page.filter_buttons["all"].click()
        self.page.table.setCurrentIndex(self.model.index(0, self.model.NAME))
        self.window.set_material_preview("shared", None, "无法读取原片")
        self.window.reset_materials()
        self.set_materials()
        self.assertEqual(self.page.filter_buttons["problem"].text(), "需处理 1")

    def test_narrow_window_switches_between_table_and_inspector(self):
        self.set_materials()
        self.window.resize(720, 550)
        self.app.processEvents()
        self.assertEqual(self.window.width(), 720)
        self.assertTrue(self.page.table.isVisible())
        self.assertFalse(self.page.inspector.isVisible())
        self.window._drawer_button.click()
        self.assertFalse(self.page.table.isVisible())
        self.assertTrue(self.page.inspector.isVisible())
        self.assertLessEqual(self.page.inspector.width(), 616)

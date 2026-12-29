"""Exercise output checks, clipping navigation and verified deliveries in Qt."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QEvent, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QApplication

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import TOKENS, apply_theme
from meteorcraft_ui.ui.window import MainWindow


class ExportUiTests(unittest.TestCase):
    def test_detail_error_clears_without_replacing_preview(self):
        self.page.set_context(dict(route="B",can_preview=True))
        image = QImage(24,16,QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.gray)
        self.page.set_preview(image,dict(view="base",state="completed"))
        raster = self.page.image._pixmap
        self.page.set_detail_error("没有可用接缝")
        self.page._refresh_canvas()
        self.assertIn("高清不可用",self.page.canvas_tag.text())
        self.page.set_detail_error("")
        self.assertEqual(self.page.canvas_tag.text(),"已采用")
        self.assertEqual(self.page.image.toolTip(),"")
        self.assertFalse(self.page.canvas_tag.isVisible())
        self.assertIs(self.page.image._pixmap,raster)

    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.window.show_project("检查与导出", "export-ui-test.mcproj", False, "export")
        self.window.show()
        self.page = self.window._export
        self.app.processEvents()

    def tearDown(self):
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_formal_export_defaults_and_busy_controls(self):
        settings = QSignalSpy(self.window.export_settings_requested)
        requests = QSignalSpy(self.window.export_run_requested)
        directory = QSignalSpy(self.window.export_choose_directory_requested)
        self.assertFalse(self.page.action.isEnabled())
        self.page.choose_directory.click()
        self.assertEqual(len(directory), 1)
        self.window.set_export_context({"route": "B", "can_export": True, "background": True})
        self.assertTrue(self.page.view_segment.isVisible())
        self.assertTrue(self.page.outputs.isVisible())
        self.assertEqual(self.page.action.text(), "导出正式三项")
        self.page.action.click()
        self.assertEqual(len(requests), 1)
        self.page.background.click()
        self.assertEqual(settings[-1], [{"background": False}])
        self.window.set_processing_state(True)
        self.assertFalse(self.page.choose_directory.isEnabled())
        self.assertFalse(self.page.background.isEnabled())

    def test_preview_and_issue_navigation_use_current_view_and_real_bounds(self):
        previews = QSignalSpy(self.window.export_preview_requested)
        navigation = QSignalSpy(self.window.export_navigation_requested)
        self.window.set_export_context({
            "route": "B", "can_preview": True,
            "inspection": {"enabled_count": 2, "boundary_count": 1, "issues": [{
                "severity": "error", "target": "panorama", "bbox": [.5, .3, 1, .6],
                "message": "选区触及输出边界",
            }]},
        })
        self.app.processEvents()
        self.assertEqual(previews[-1], ["base"])
        self.assertEqual(self.page.enabled_count.text(), "2")
        self.assertEqual(self.page.boundary_count.text(), "1")
        self.page.locate_issue.click()
        self.app.processEvents()
        self.assertEqual(previews[-1], ["range"])
        image = QImage(100, 50, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.gray)
        self.window.set_export_preview(image, {"route": "B", "view": "base", "source_size": [500, 250]})
        self.assertIsNone(self.page.image._pixmap)
        self.window.set_export_preview(image, {"route": "B", "view": "range", "source_size": [500, 250]})
        self.assertEqual(self.page.image._roi.rect().x(), 50)
        # The range is expressed between first and last pixel centres.
        self.assertAlmostEqual(self.page.image._roi.rect().height(), (.6 - .3) * (image.height() - 1))
        self.page.range_nav["panorama"].click()
        self.assertEqual(list(navigation), [["panorama"]])
        self.page.image.setFocus()
        QTest.keyClick(self.page.image, Qt.Key.Key_F)
        self.assertTrue(self.page.expanded)
        QTest.keyClick(self.page.image, Qt.Key.Key_Escape)
        self.assertFalse(self.page.expanded)
        self.window.resize(720, 550)
        self.app.processEvents()
        self.assertLessEqual(self.page.toolbar.sizeHint().width(), self.page.toolbar.width())
        self.window._drawer_button.click()
        self.assertTrue(self.page.inspector.isVisible())
        self.assertFalse(self.page.isVisible())
        self.page.locate_issue.click()
        self.assertTrue(self.page.isVisible())
        self.assertFalse(self.page.inspector.isVisible())

    def test_wide_stitch_preview_shows_transparency_across_the_viewport(self):
        self.window.set_export_context(dict(route="B", stitch_group=True, can_preview=True,
                                            bits=16, percent=100, include_base=False))
        image = QImage(320, 40, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        view = self.page.image
        for mode in ("base", "meteors", "composite"):
            self.page.set_view(mode)
            self.window.set_export_preview(image, {"view": mode, "source_size": [320, 40]})
            view.zoom(0.8)
            self.app.processEvents()
            viewport = view.viewport()
            y = viewport.height() - 40
            self.assertGreater(y, view.mapFromScene(view.sceneRect().bottomRight()).y())
            snapshot = viewport.grab()
            pixels = snapshot.toImage()
            ratio = snapshot.devicePixelRatioF()
            colors = {pixels.pixelColor(int(x * ratio), int(y * ratio)).name()
                      for x in range(32, 64)}
            self.assertEqual(colors, {TOKENS["canvas"], TOKENS["canvas_checker"]})

    def test_group_preview_survives_output_checks_until_content_changes(self):
        context = dict(route="B", stitch_group=True, inspection_key="100%",
                       preview_key="adopted", can_preview=True, bits=16,
                       percent=100, include_base=False)
        self.window.set_export_context(context)
        self.page.set_view("meteors")
        self.app.processEvents()
        image = QImage(100, 50, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        self.window.set_export_preview(image, {"view": "meteors", "source_size": [100, 50]})
        bitmap = self.page.image._pixmap
        cleared = QSignalSpy(self.page.preview_cleared)
        requests = QSignalSpy(self.window.export_preview_requested)
        for ready in (False, True):
            self.window.set_export_context(dict(context, inspection_key="custom", width=800,
                                                include_base=True, can_preview=ready))
            self.app.processEvents()
            self.assertEqual(self.page.view, "meteors")
            self.assertIs(self.page.image._pixmap, bitmap)
        self.assertEqual((len(cleared), len(requests)), (0, 0))
        self.window.set_export_context(dict(context, preview_key="different-base"))
        self.assertEqual(len(cleared), 1)
        self.assertIsNone(self.page.image._pixmap)

    def test_advanced_layer_selection_shows_only_layer_and_gray_mask(self):
        settings = QSignalSpy(self.window.export_settings_requested)
        self.window.set_export_context({"route": "B", "can_export": True})
        self.page.layer_only.click()
        self.assertEqual(settings[-1], [{"meteor_layer_only": True}])
        self.window.set_export_context({"route": "B", "can_export": True, "meteor_layer_only": True})
        self.assertEqual(self.page.action.text(), "导出天球流星层与蒙版")
        self.assertEqual([key for key, row in self.page.output_rows.items() if not row.isHidden()],
                         ["meteors", "mask"])
        self.assertTrue(self.page.views["composite"].isHidden())
        self.assertFalse(self.page.background.isEnabled())

    def test_only_delivered_files_get_their_open_actions(self):
        opened = QSignalSpy(self.window.export_open_directory_requested)
        context = {"route": "B", "can_export": True}
        self.window.set_export_context(context)
        def states():
            return [row.badge.text() for row in self.page.output_rows.values() if not row.isHidden()]

        self.window.set_export_task_result({"kind": "export_run", "state": "running"})
        self.assertEqual(states(), ["处理中"] * 3)
        self.window.set_export_task_result({"kind": "export_run", "state": "cancelled"})
        self.assertEqual(states(), ["已取消"] * 3)
        self.assertFalse(self.page.open_output.isVisible())
        self.window.set_export_task_result({"kind": "export_run", "state": "failed", "message": "写入失败"})
        self.assertEqual(states(), ["导出失败"] * 3)
        self.assertEqual(self.page.hint.text(), "写入失败")
        folder = "F:/成品/MeteorCraft"
        files = [{"key": key, "path": f"{folder}/{key}.tif"} for key, row in self.page.output_rows.items() if not row.isHidden()]
        old_items = [{**file, "state": "completed"} for file in files]
        self.window.set_export_task_result({"kind": "export_run", "state": "completed", "items": old_items})
        self.assertEqual(states(), ["待导出"] * 3)
        self.assertFalse(self.page.open_output.isVisible())
        self.window.set_export_context({
            **context, "delivery": {"delivery_directory": folder, "files": files},
        })
        self.assertEqual(states(), ["已导出"] * 3)
        self.assertFalse(self.window.findChild(type(self.window._workspace), "taskBar"))
        self.page.open_output.click()
        self.assertEqual(list(opened), [[folder]])
        filename = self.page.output_rows["meteors"].filename
        self.assertTrue(filename.isVisible())
        filename.click()
        self.assertEqual(opened[-1], [folder])
        self.window.set_export_context({**context, "delivery": None, "items": old_items})
        self.assertEqual(states(), ["待导出"] * 3)
        self.assertFalse(filename.isVisible())
        self.assertFalse(self.page.open_output.isVisible())
        self.window.set_export_context({
            **context, "delivery": {"delivery_directory": folder, "files": files},
        })
        self.window.set_processing_state(True)
        self.window.set_export_task_result({"kind": "export_run", "state": "running"})
        self.window.set_processing_state(False)
        self.window.set_export_task_result({
            "kind": "export_run", "state": "failed", "message": "重新写入失败", "items": old_items,
        })
        self.assertEqual(states(), ["导出失败"] * 3)
        self.assertFalse(self.window.findChild(type(self.window._workspace), "taskBar"))
        self.assertTrue(self.page.open_output.isVisible())

    def test_inspection_is_queued_once_per_input_and_failed_preview_can_retry(self):
        inspections = QSignalSpy(self.window.export_inspect_requested)
        previews = QSignalSpy(self.window.export_preview_requested)
        context = {"route": "B", "can_inspect": True, "inspection_key": "before"}
        self.window.set_export_context(context)
        self.app.processEvents()
        self.assertEqual(len(inspections), 1)
        self.window.set_export_context(context)
        self.app.processEvents()
        self.assertEqual(len(inspections), 1)
        self.window.set_export_task_result({"kind": "export_inspect", "state": "cancelled", "message": "检查已取消"})
        self.page.inspect_button.click()
        self.assertEqual(len(inspections), 2)
        self.window.set_export_context({**context, "inspection_key": "after"})
        self.app.processEvents()
        self.assertEqual(len(inspections), 3)
        self.assertEqual(len(previews), 0)
        self.window.set_export_context({**context, "can_preview": True, "inspection": {"issues": []}})
        self.app.processEvents()
        self.assertEqual(list(previews), [["base"]])
        self.window.set_export_preview(QImage(), {"route": "B", "view": "base", "state": "loading"})
        self.assertIn("正在读取预览", self.page.canvas_tag.text())
        self.window.set_export_task_result({"kind": "export_preview", "state": "failed", "message": "读取失败"})
        self.assertTrue(self.page.retry_preview.isVisible())
        self.page.retry_preview.click()
        self.app.processEvents()
        self.assertEqual(list(previews), [["base"], ["base"]])

    def test_leaving_an_inflight_preview_allows_reloading_on_return(self):
        previews = QSignalSpy(self.window.export_preview_requested)
        self.window.set_export_context({"route": "B", "can_preview": True})
        self.app.processEvents()
        self.assertEqual(list(previews), [["base"]])
        self.window.set_export_preview(QImage(), {"route": "B", "view": "base", "state": "loading"})
        self.window.set_processing_state(True)

        self.window._nav_buttons["materials"].click()
        self.window.set_processing_state(False)
        self.app.processEvents()
        self.assertEqual(list(previews), [["base"]])
        self.window._nav_buttons["export"].click()
        self.app.processEvents()
        self.assertEqual(list(previews), [["base"], ["base"]])

        image = QImage(100, 50, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.gray)
        self.window.set_export_preview(image, {"route": "B", "view": "base", "source_size": [500, 250]})
        self.window._nav_buttons["materials"].click()
        self.window._nav_buttons["export"].click()
        self.app.processEvents()
        self.assertEqual(list(previews), [["base"], ["base"]])
        self.assertIsNotNone(self.page.image._pixmap)

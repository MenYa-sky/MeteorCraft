"""Exercise manual draft and vertex edit interactions through Qt."""

from copy import deepcopy
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.manual import scene_point
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow


class ManualUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.window.show_project("手工选区", "manual-ui-test.mcproj", False, "meteors")
        self.window.show()
        self.page = self.window._meteors
        self.frame = {"id": "photo", "usage": "meteor", "path": "F:/Images/sky.tif", "polygons": []}
        self.size = [640, 320]
        self.signature = [self.frame["path"], 4000, 1234]
        self.image = QImage(320, 160, QImage.Format.Format_RGB888)
        self.image.fill(Qt.GlobalColor.gray)
        self.set_frame([])
        self.page.manual_begin_requested.connect(
            lambda source_id, modify: self.page.start_manual_edit(self.edit(), modify)
        )

    def tearDown(self):
        self.page.manual_dialog.reject()
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def edit(self):
        return {"source_id": "photo", "source_size": self.size, "signature": self.signature,
                "polygons": deepcopy(self.frame["polygons"])}

    def set_frame(self, polygons):
        self.frame = {**self.frame, "polygons": polygons}
        self.window.set_materials({"sources": [self.frame, {"id": "other", "usage": "meteor",
                                                           "path": "F:/Images/other.tif"}]})
        self.page.set_manual_status("photo", {
            "can_edit": True, "can_align": bool(polygons), "polygons": polygons,
            "parameters": {"expansion_px": 30, "feather_px": 15},
        })
        self.window.set_meteor_preview(self.image, {"source_id": "photo", "candidate_id": self.page.candidate_id,
                                                   "view": "source", "source_size": self.size,
                                                   "signature": self.signature})
        self.app.processEvents()

    @staticmethod
    def cursor(view, point):
        return view.mapFromScene(scene_point(view, point))

    def test_draft_blocks_navigation_and_clears_with_escape(self):
        applied = QSignalSpy(self.page.manual_apply_requested)
        group = self.page.inspector.manual_group
        self.assertFalse(group.isChecked())
        self.assertEqual(self.page.inspector.action.text(), "前往全景底图")
        group.click()
        view = self.page.canvas.image
        points = [[150, 100], [400, 110], [280, 250]]
        for point in points:
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=self.cursor(view, point))
        self.assertTrue(self.page.inspector.manual_close.isEnabled())
        self.window._nav_buttons["materials"].click()
        self.assertEqual(self.window.current_page, "meteors")
        self.page.select("other")
        self.assertEqual(self.page.source_id, "photo")
        self.window.set_processing_state(True)
        self.assertFalse(self.page.inspector.manual_close.isEnabled())
        self.window.set_processing_state(False)
        self.page.inspector.manual_close.click()
        self.assertEqual(len(applied), 1)
        for actual, expected in zip(applied[0][1][0], points):
            self.assertAlmostEqual(actual[0], expected[0], delta=2)
            self.assertAlmostEqual(actual[1], expected[1], delta=2)
        QTest.keyClick(view, Qt.Key.Key_Escape)
        self.assertFalse(self.page.manual_draft)
        self.window._nav_buttons["materials"].click()
        self.assertEqual(self.window.current_page, "materials")

    def test_vertex_drag_is_a_copy_until_explicit_apply(self):
        existing = [[100, 90], [380, 95], [230, 190]]
        self.set_frame([existing])
        self.page.inspector.manual_group.click()
        applied = QSignalSpy(self.page.manual_apply_requested)
        modify = self.page.inspector.manual_modify
        modify.click()
        dialog = self.page.manual_dialog
        self.assertTrue(dialog.isVisible())
        start = self.cursor(dialog.image, existing[0])
        target = start + QPoint(22, 14)
        QTest.mousePress(dialog.image.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(dialog.image.viewport(), target)
        QTest.mouseRelease(dialog.image.viewport(), Qt.MouseButton.LeftButton, pos=target)
        self.assertNotEqual(dialog.polygons[0], existing)
        dialog.cancel_button.click()
        self.assertEqual(len(applied), 0)
        self.assertEqual(self.page.manual_polygons(), [existing])
        modify.click()
        self.assertEqual(dialog.polygons, [existing])
        dialog.apply_button.click()
        self.assertEqual(len(applied), 1)

    def test_manual_row_routes_edge_settings_away_from_automatic(self):
        self.set_frame([[[100, 90], [380, 95], [230, 190]]])
        self.page.set_context({"valid_base": True, "can_detect": True})
        self.page.open_review()
        row = self.page.dialog._tree_items["photo", "manual:0"]
        self.page.dialog.tree.setCurrentItem(row)
        automatic = QSignalSpy(self.page.parameters_requested)
        manual = QSignalSpy(self.page.manual_parameters_requested)
        self.assertNotIn("aligned", self.page.dialog.view_buttons)
        self.assertTrue(self.page.dialog.view_buttons["composite"].isEnabled())
        self.page.dialog.inspector.fields["feather_px"].setValue(20)
        self.assertEqual(len(automatic), 0)
        self.assertEqual(list(manual), [["photo", {"feather_px": 20}]])

    def test_replaced_source_shows_stale_manual_outline_with_recovery_actions(self):
        polygons = [[[100, 90], [380, 95], [230, 190]]]
        self.set_frame(polygons)
        self.page.select("photo", "manual:0")
        self.window.set_meteor_preview(self.image, {"source_id": "photo", "candidate_id": "manual:0",
                                                   "view": "source", "source_size": self.size,
                                                   "signature": self.signature})
        message = "原图已变化，请重新绘制选区。"
        self.page.set_manual_status("photo", {"can_edit": True, "can_align": False, "polygons": polygons,
                                               "reason": message})
        self.page.inspector.manual_group.click()
        self.assertEqual(self.page.inspector.manual_hint.text(), message)
        self.assertEqual(self.page.inspector.badge.property("tone"), "st_err")
        self.assertEqual(self.page.canvas.image._outlines[0].pen().style(), Qt.PenStyle.DashLine)
        self.assertIn("待重绘", self.page.dialog._tree_items["photo", "manual:0"].text(0))
        self.assertTrue(self.page.inspector.manual_modify.isEnabled())
        self.assertTrue(self.page.inspector.manual_undo.isEnabled())

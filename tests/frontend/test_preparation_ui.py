"""Exercise material classification, positioning and busy controls in Qt."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QSignalSpy
from PyQt6.QtWidgets import QApplication

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.dialogs import SolverSettingsDialog
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow


SOURCE = {
    "id": "sky", "path": "C:/Photos/sky.tif", "usage": "both",
    "content_role": "unclassified",
    "classification_suggestion": {"suggested_role": "mixed", "reason": "上部检测到星点"},
}


class PreparationUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.window.show_project("准备底图", "preparation-test.mcproj", False)
        self.window.show()
        self.app.processEvents()
        self.page = self.window._materials

    def tearDown(self):
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def set_project(self, source=SOURCE, **metadata):
        self.window.set_materials(dict(metadata, sources=[source]))

    def test_material_roles_and_processing_requests(self):
        self.set_project()
        self.page._change_purpose("meteor")
        material = self.page.inspector
        classify = QSignalSpy(self.window.classify_materials_requested)
        roles = QSignalSpy(self.window.material_role_requested)
        model = self.page.model
        self.assertIn("建议", model.index(0, model.ROLE).data())
        self.assertIn("上部检测到星点", material.classification_note.text())
        material.role_choice.setCurrentIndex(material.role_choice.findData("mixed"))
        material.apply_role.click()
        material.classify_button.click()
        self.assertEqual(list(roles), [["sky", "mixed"]])
        self.assertEqual(list(classify), [["meteor"]])
        self.set_project(dict(SOURCE, content_role='mixed', role_confirmed_by='user'))
        self.page._change_purpose("meteor")

        self.set_project(dict(SOURCE, last_catalog_solve={"status": "failed", "reason": "星点不足"}))
        self.assertEqual(model.index(0, model.LOCATION).data(), "需处理")
        self.assertEqual(model.index(0, model.PROBLEM).data(), "星点不足")
        self.set_project(dict(SOURCE, last_catalog_solve={"status": "reused"}, content_role="sky",
                              role_confirmed_by="automatic_intake"))
        self.assertEqual(model.index(0, model.LOCATION).data(), "有定位记录")
        self.assertIn("已自动采用", material.classification_note.text())

    def test_navigation_mode_and_busy_protect_changes(self):
        self.assertFalse(self.page.inspector.next_action.isEnabled())
        self.set_project()
        review = QSignalSpy(self.window.review_classifications_requested)
        self.page.inspector.next_action.click()
        self.assertEqual(list(review), [])
        self.assertEqual(self.window.current_page, "panorama")
        self.set_project(dict(SOURCE, content_role="sky", role_confirmed_by="user"))
        self.page.inspector.next_action.click()
        self.assertEqual(self.window.current_page, "panorama")
        processing_stop = QSignalSpy(self.window.cancel_processing_requested)
        import_stop = QSignalSpy(self.window.cancel_import_requested)
        self.window.set_processing_state(True, 1, 3, "正在定位")
        self.window.progress_overlay.stop_button.click()
        self.assertEqual(len(processing_stop), 1)
        self.assertEqual(len(import_stop), 0)
        self.window._nav_buttons["materials"].click()
        self.assertFalse(self.page.import_button.isEnabled())
        self.assertFalse(self.page.inspector.role_choice.isEnabled())
        self.assertFalse(self.page.inspector.usage_choice.isEnabled())
        model = self.page.model
        self.assertFalse(model.flags(model.index(0, model.PARTICIPATION)) & Qt.ItemFlag.ItemIsUserCheckable)
        self.assertTrue(self.page.table.isEnabled())
        self.window.set_processing_state(False)
        self.assertFalse(self.page.inspector.role_choice.isEnabled())
        self.window.set_import_state(True)
        self.window.progress_overlay.stop_button.click()
        self.assertEqual(len(processing_stop), 1)
        self.assertEqual(len(import_stop), 1)

    def test_settings_reuse_existing_values_without_assuming_equipment(self):
        dialog = SolverSettingsDialog({
            "focal_mm": 35, "reuse_existing": True, "hint_search_enabled": False,
            "hint_regions": [{"ra_deg": 35, "dec_deg": 5}],
        }, self.window)
        self.assertEqual(dialog.fields["date"].text(), "")
        self.assertEqual(dialog.fields["sensor_width_mm"].text(), "")
        self.assertEqual(dialog.fields["focal_mm"].text(), "35")
        dialog._confirm()
        self.assertEqual(dialog.result_settings(), {})
        dialog.fields["date"].setText("2026-11-14")
        dialog.fields["sensor_width_mm"].setText("23.5")
        dialog._confirm()
        self.assertEqual(dialog.result_settings()["sensor_width_mm"], 23.5)
        self.assertTrue(dialog.result_settings()["reuse_existing"])
        self.assertTrue(dialog.result_settings()["blind_enabled"])
        self.assertFalse(dialog.result_settings()["hint_search_enabled"])
        self.assertEqual(dialog.result_settings()["hint_regions"], [])

        hint_dialog = SolverSettingsDialog(dict(
            dialog.result_settings(), hint_search_enabled=True,
            hint_regions=[{"ra_deg": 35, "dec_deg": 5}],
        ), self.window)
        hint_dialog.advanced.setChecked(True)
        hint_dialog.fields["ra_deg"].setText("125.5")
        hint_dialog.fields["dec_deg"].setText("15")
        hint_dialog._confirm()
        settings = hint_dialog.result_settings()
        self.assertTrue(settings["hint_search_enabled"])
        self.assertEqual(settings["ra_deg"], 125.5)
        self.assertEqual(settings["hint_regions"], [[125.5, 15.]])

    def test_wide_lens_settings_preserve_fourteen_mm(self):
        dialog = SolverSettingsDialog({"focal_mm": 14, "sensor_width_mm": 36,
                                       "date": "2026-01-01"}, self.window)
        dialog._confirm()
        self.assertEqual(dialog.result_settings()["focal_mm"], 14.)

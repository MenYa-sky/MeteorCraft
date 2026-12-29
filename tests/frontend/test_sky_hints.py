"""Check optional sky hints from the dialog through worker settings without photos."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QDialog

from meteorcraft_ui.backend.preparation import PreparationBackend
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.sky_hints import UNKNOWN_SKY
from meteorcraft_ui.ui.dialogs import SolverSettingsDialog


EQUIPMENT = {"date": "2026-11-14", "focal_mm": 35, "sensor_width_mm": 36}


class SkyHintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])

    def _settings(self, stored, supplied=None):
        backend = PreparationBackend.__new__(PreparationBackend)
        return backend._settings(
            {"sources": [], "catalog_solver_settings": {**EQUIPMENT, **stored}},
            supplied or {}, lambda: False,
        )["settings"]

    def _confirm(self, dialog):
        dialog._confirm()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        return dialog.result_settings()

    def test_automatic_mode_does_not_turn_defaults_into_hint(self):
        old = {"ra_deg": 0, "dec_deg": 0, "hint_search_enabled": True}
        dialog = SolverSettingsDialog(self._settings(old))
        self.assertEqual(dialog.sky_hint.currentText(), UNKNOWN_SKY)
        self.assertTrue(dialog.fields["ra_deg"].isHidden())
        self.assertTrue(dialog.fields["dec_deg"].isHidden())
        result = self._settings(old, self._confirm(dialog))
        self.assertTrue(result["blind_enabled"])
        self.assertFalse(result["hint_search_enabled"])
        self.assertEqual(result["hint_regions"], [])

    def test_legacy_regions_are_retained_until_replaced_or_cleared(self):
        old = {"sky_hint": "旧项目的天区", "hint_regions": [[83, 1], [101, -14]],
               "hint_search_enabled": True, "search_radius_deg": 12}
        initial = self._settings(old)
        dialog = SolverSettingsDialog(initial)
        self.assertIn(old["sky_hint"], dialog.sky_hint.currentText())
        self.assertTrue(dialog.fields["ra_deg"].isHidden())
        result = self._settings(old, self._confirm(dialog))
        for key, value in old.items():
            self.assertEqual(result[key], value)

        dialog = SolverSettingsDialog(initial)
        dialog.sky_hint.setCurrentIndex(dialog.sky_hint.findText("冬季银河"))
        result = self._settings(old, self._confirm(dialog))
        self.assertEqual(result["sky_hint"], "冬季银河")
        self.assertEqual(result["hint_regions"], [[84, 0], [102, -15], [100, 25], [80, 35]])

        dialog = SolverSettingsDialog(initial)
        dialog.sky_hint.setCurrentIndex(dialog.sky_hint.findText(UNKNOWN_SKY))
        result = self._settings(old, self._confirm(dialog))
        self.assertEqual(result["sky_hint"], UNKNOWN_SKY)
        self.assertFalse(result["hint_search_enabled"])
        self.assertEqual(result["hint_regions"], [])

    def test_legacy_numeric_override_wins_over_stale_name(self):
        old = {"sky_hint": "冬季银河", "hint_search_enabled": True, "ra_deg": 30, "dec_deg": 40}
        initial = self._settings(old)
        dialog = SolverSettingsDialog(initial)
        self.assertIn("自定义坐标", dialog.sky_hint.currentText())
        result = self._settings(old, self._confirm(dialog))
        self.assertEqual(result["hint_regions"], [[30, 40]])
        self.assertEqual(result["sky_hint"], old["sky_hint"])

        dialog = SolverSettingsDialog(initial)
        dialog.sky_hint.setCurrentIndex(dialog.sky_hint.findText("冬季银河"))
        result = self._settings(old, self._confirm(dialog))
        self.assertEqual(len(result["hint_regions"]), 4)
        self.assertEqual(result["hint_regions"][0], [84, 0])

    def test_alias_and_unknown_typed_name(self):
        dialog = SolverSettingsDialog(self._settings({}))
        dialog.sky_hint.setEditText("东方")
        dialog._confirm()
        self.assertEqual(dialog.result_settings(), {})
        self.assertFalse(dialog._error.isHidden())
        dialog.sky_hint.setEditText("m31")
        result = self._settings({}, self._confirm(dialog))
        self.assertEqual(result["sky_hint"], "m31")
        self.assertEqual(result["hint_regions"], [[11, 41]])

    def test_explicit_advanced_coordinates_can_use_zero_origin(self):
        dialog = SolverSettingsDialog(self._settings({}))
        dialog.advanced.setChecked(True)
        self.assertFalse(dialog.fields["ra_deg"].isHidden())
        dialog._confirm()
        self.assertEqual(dialog.result_settings(), {})
        dialog.fields["ra_deg"].setText("0")
        dialog.fields["dec_deg"].setText("0")
        result = self._settings({}, self._confirm(dialog))
        self.assertTrue(result["hint_search_enabled"])
        self.assertEqual(result["hint_regions"], [[0, 0]])

"""Output settings and available controls for desktop panorama export."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QColorDialog, QDialog

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.stitch_export_dialog import StitchExportDialog
from meteorcraft_ui.ui.theme import apply_theme


class StitchExportDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.dialog = StitchExportDialog((15576, 4614))
        self.dialog.show()
        self.app.processEvents()

    def tearDown(self):
        self.dialog.close()
        self.dialog.deleteLater()
        self.app.processEvents()

    def test_scale_presets_and_live_custom_width(self):
        dialog = self.dialog
        self.assertEqual(dialog.options()["percent"], 100)
        self.assertEqual(dialog.dimensions.text(), "15576 × 4614 px")
        self.assertTrue(dialog.width_edit.isHidden())

        for percent, expected in [(25, "3894 × 1154 px"), (50, "7788 × 2307 px")]:
            dialog.scale.setCurrentIndex(dialog.scale.findData(percent))
            self.assertEqual(dialog.options()["percent"], percent)
            self.assertEqual(dialog.dimensions.text(), expected)

        dialog.scale.setCurrentIndex(dialog.scale.count() - 1)
        self.assertTrue(dialog.width_edit.isVisible())
        dialog.width_edit.clear()
        self.assertFalse(dialog.next_button.isEnabled())
        QTest.keyClicks(dialog.width_edit, "1000")
        self.assertEqual(dialog.options()["width"], 1000)
        self.assertEqual(dialog.dimensions.text(), "1000 × 296 px")
        self.assertTrue(dialog.next_button.isEnabled())
        QTest.mouseClick(dialog.next_button, Qt.MouseButton.LeftButton)
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_large_workspace_can_follow_destination_or_use_selected_folder(self):
        dialog = self.dialog
        dialog._composition = b"test"
        folder = str(Path.cwd())
        with patch("meteorcraft_ui.ui.stitch_export_dialog.export_requirements",
                   return_value=(11_180_000_000, 2_580_000_000)), patch(
                       "meteorcraft_ui.ui.stitch_export_dialog.QFileDialog.getExistingDirectory",
                       side_effect=[folder, ""]):
            dialog._select_workspace(dialog.work_drive.findData("browse"))
            self.assertEqual(dialog.work_parent, Path(folder))
            self.assertIn("11.18 GB", dialog.capacity_hint.text())
            self.assertTrue(dialog.next_button.isEnabled())
            dialog._select_workspace(dialog.work_drive.findData("browse"))
            self.assertEqual(dialog.work_parent, Path(folder))
            dialog._select_workspace(0)
            self.assertIsNone(dialog.work_parent)

    def test_tiff_png_and_jpeg_settings(self):
        dialog = self.dialog
        self.assertEqual(dialog.options()["format"], "tiff")
        self.assertEqual(dialog.options()["bits"], 16)
        self.assertEqual(dialog.options()["color"], "source")
        self.assertTrue(dialog.quality.isHidden())
        dialog.depth.setCurrentIndex(dialog.depth.findData(8))
        self.assertEqual(dialog.options()["bits"], 8)

        dialog.format.setCurrentIndex(dialog.format.findData("jpeg"))
        self.assertTrue(dialog.depth.isHidden())
        self.assertTrue(dialog.quality.isVisible())
        self.assertTrue(dialog.background_button.isVisible())
        dialog.quality.setValue(86)
        dialog.color.setCurrentIndex(dialog.color.findData("srgb"))
        with patch.object(QColorDialog, "getColor", side_effect=[QColor("#207bad"), QColor()]):
            QTest.mouseClick(dialog.background_button, Qt.MouseButton.LeftButton)
            QTest.mouseClick(dialog.background_button, Qt.MouseButton.LeftButton)
        self.assertEqual(dialog.options()["background"], "#207BAD")
        self.assertEqual(dialog.options()["quality"], 86)
        self.assertEqual(dialog.options()["color"], "srgb")

        dialog.format.setCurrentIndex(dialog.format.findData("png"))
        self.assertEqual(dialog.options()["format"], "png")
        self.assertEqual(dialog.options()["bits"], 8)
        self.assertTrue(dialog.quality.isHidden())
        self.assertTrue(dialog.background_button.isHidden())

        dialog.format.setCurrentIndex(dialog.format.findData("tiff"))
        self.assertTrue(dialog.depth.isVisible())
        self.assertEqual(dialog.options()["bits"], 8)
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
        self.assertFalse(dialog.isVisible())

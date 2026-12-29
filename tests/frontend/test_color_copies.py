"""Exercise explicit conversion and failure without changing project inputs."""
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtCore, QtWidgets
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.color_copies import ColorCopies


class ColorCopiesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.window = QtWidgets.QWidget()
        self.window._materials = SimpleNamespace(table=QtWidgets.QTableView(self.window))
        self.window.show_error = Mock()
        self.window.set_processing_state = Mock()
        self.window.progress_overlay = SimpleNamespace(stop_button=QtWidgets.QPushButton(self.window))
        self.controller = QtCore.QObject(self.window)
        self.controller.window = self.window
        self.controller.busy = False
        self.backend = Mock()
        self.controller.session = SimpleNamespace(path=Path("project.mcproj"), _backend=self.backend)
        self.copies = ColorCopies(self.controller)
        self.addCleanup(self.window.deleteLater)

    def test_explicit_copy_reports_color_loss_without_importing(self):
        def convert(source, destination):
            self.assertTrue(self.controller.busy)
            self.assertEqual((source, destination), ("original.tif", "copy.tif"))
            return {"size": [10, 10], "clipped_pixels": 20}
        self.backend.create_srgb_working_copy.side_effect = convert
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.StandardButton.Ok), \
             patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=("copy.tif", "")), \
             patch.object(QtWidgets.QMessageBox, "information") as information:
            self.copies.create("original.tif")
        self.assertFalse(self.controller.busy)
        self.assertIn("20.00%", information.call_args.args[2])
        self.window.show_error.assert_not_called()

    def test_existing_destination_error_is_reported_and_unlocks(self):
        self.backend.create_srgb_working_copy.side_effect = FileExistsError("拒绝覆盖")
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.StandardButton.Ok), \
             patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=("copy.tif", "")), \
             patch.object(QtWidgets.QMessageBox, "information") as information:
            self.copies.create("original.tif")
        self.assertFalse(self.controller.busy)
        self.assertIn("拒绝覆盖", self.window.show_error.call_args.args[0])
        information.assert_not_called()

    def test_empty_exception_does_not_report_success(self):
        self.backend.create_srgb_working_copy.side_effect = RuntimeError()
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.StandardButton.Ok), \
             patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=("copy.tif", "")), \
             patch.object(QtWidgets.QMessageBox, "information") as information:
            self.copies.create("original.tif")
        self.assertFalse(self.controller.busy)
        self.window.show_error.assert_called_once()
        information.assert_not_called()


if __name__ == "__main__":
    unittest.main()

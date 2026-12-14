"""Regression checks for standalone panorama publication and task transitions."""
import errno
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import os
from unittest.mock import Mock, patch

from meteorcraft_ui.stitch_export import StitchExportWorker, publish_new_file
from meteorcraft_ui.stitching import StitchController


class StitchPublicationTests(unittest.TestCase):
    def test_render_creates_staged_file_in_delivery_directory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            destination = root / "final.png"
            worker = StitchExportWorker([], (), b"", (20, 20), {}, destination, None)

            def render(paths, composition, size, options, work, output, progress, cancelled):
                self.assertEqual(output.parent, destination.parent)
                self.assertNotEqual(output, destination)
                self.assertFalse(destination.exists())
                output.write_bytes(b"rendered")

            with patch("meteor_align.desktop_stitch.render_export", side_effect=render), \
                 patch("meteor_align.desktop_stitch.export_requirements", return_value=(1, 1)), \
                 patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(root / "settings")}):
                worker._render()
            self.assertTrue(worker.published)
            self.assertEqual(destination.read_bytes(), b"rendered")
            self.assertFalse(list(root.glob("*.part")))

    def test_competing_file_survives_publication(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            staged, final = root / "staged.png", root / "final.png"
            staged.write_bytes(b"new")
            final.write_bytes(b"other writer")
            with self.assertRaises(FileExistsError):
                publish_new_file(staged, final)
            self.assertEqual(final.read_bytes(), b"other writer")
            self.assertEqual(staged.read_bytes(), b"new")

    @unittest.skipIf(os.name == "nt", "Windows uses exclusive rename")
    def test_publication_without_hard_links(self):
        with TemporaryDirectory() as temp, patch("os.link", side_effect=OSError(errno.ENOTSUP, "exFAT")):
            root = Path(temp)
            staged, final = root / "staged.tif", root / "final.tif"
            staged.write_bytes(b"new")
            with patch("os.replace", side_effect=OSError(errno.ENOSPC, "full")):
                with self.assertRaises(OSError) as error:
                    publish_new_file(staged, final)
                self.assertEqual(error.exception.errno, errno.ENOSPC)
            self.assertFalse(final.exists())
            publish_new_file(staged, final)
            staged.write_bytes(b"second")
            with self.assertRaises(FileExistsError):
                publish_new_file(staged, final)
            self.assertEqual(final.read_bytes(), b"new")
            self.assertEqual(staged.read_bytes(), b"second")

    def test_finishing_classification_restores_current_panorama_action(self):
        controller = Mock()
        controller.controls = "", "auto", 40
        controller.composition = controller.outcome = None
        controller._display_outcome.side_effect = lambda: StitchController._display_outcome(controller)
        controller.owner.busy = True
        StitchController.busy_changed(controller, True)
        controller.page.update.assert_not_called()
        controller.owner.busy = False
        StitchController.busy_changed(controller, False)
        controller.page.context.setEnabled.assert_called_with(True)
        controller.page.update.assert_called_once_with("", "auto", 40, False, None, can_export=False)

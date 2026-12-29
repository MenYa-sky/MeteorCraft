"""Automatic upgrade, cancellation and reuse in the actual desktop session."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6 import QtCore, QtWidgets

from meteor_align import auto_target_sky, target_sky
from meteor_align.project import signature
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application import reference_actions
from meteorcraft_ui.application.calibration_actions import capture
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.sky_mask_controller import SkyMasks
from meteorcraft_ui.ui.window import MainWindow
from tests.backend.test_cloud_occlusion import _field


class CloudSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_upgrade_cancel_reopen_and_new_composition(self):
        root = Path(__file__).resolve().parents[2]
        with TemporaryDirectory(dir=root) as tmp, patch.dict(os.environ, {
                "METEOR_CONFIG_HOME": str(Path(tmp) / "settings"),
                "METEOR_CACHE_ROOT": str(Path(tmp) / "cache")}):
            session = ProjectSession(root)
            folder = Path(tmp)
            session.create("cloud", folder)
            source = folder / "stars.tif"
            pixels, ground = _field()
            tifffile.imwrite(source, pixels, photometric="rgb")
            session.apply_material_import(session.scan_materials([source]), "base", session.material_token)
            pto = (f'p f0 w512 h256 v60\ni w512 h256 n"{source.as_posix()}"\n'
                   '# meteorcraft-render {"bounds":[[0,0],[511,255]],"layers":[[512,256]],"wrap":false}\n')
            record = reference_actions.generated_image(session, capture(session), source.read_bytes(),
                                                        pto.encode(), [signature(source)])
            session.store_stitch_preview(record)
            reference_actions.apply(session, capture(session), record)
            old = target_sky.automatic_mask(record, ground, np.zeros_like(ground))
            SkyMasks.publish(session._active, old)
            session.set_last_page("meteors")
            session.save()
            path = session.path
            session.close()
            session.open(path)
            window = MainWindow()
            controller = ProjectController(session, window)
            masks = controller.reference_actions.sky_masks
            controller.recovery._timer.stop()
            release = Event()

            def wait(until):
                deadline = time.monotonic()+12
                while not until() and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.005)
                self.assertTrue(until(), window._meteors.sky_status.text())

            def delayed(*args):
                release.wait(5)
                return old

            try:
                with patch.object(auto_target_sky, "meteor_mask", side_effect=delayed):
                    controller._refresh()
                    window.show()
                    window._navigate("meteors")
                    wait(lambda: masks.worker is not None)
                    masks.cancel()
                    release.set()
                    wait(lambda: masks.worker is None)
                self.assertNotIn("clouds", session.project["meteorcraft_ui"]["target_sky_mask"])
                with patch.object(auto_target_sky, "_whole", side_effect=AssertionError("terrain rerun")):
                    masks.request_preview()
                    wait(lambda: masks.ready and masks.worker is None)
                result = target_sky.load_meteor_mask(session.project)
                self.assertLess(result[128, 256], 125)
                self.assertTrue(masks.can_render())
                np.testing.assert_array_equal(target_sky.load_mask(session.project), ground)
                session.save()
                session.close()
                with patch.object(auto_target_sky, "meteor_mask") as estimator:
                    session.open(path)
                    controller._refresh()
                    masks.refresh()
                    self.assertTrue(masks.ready)
                    self.assertIsNone(masks.worker)
                    estimator.assert_not_called()
                    np.testing.assert_array_equal(target_sky.load_meteor_mask(session.project), result)
                new = reference_actions.generated_image(session, capture(session), source.read_bytes(),
                                                       pto.replace("v60", "v62").encode(), [signature(source)])
                self.assertTrue(target_sky.matches(session.project))
                meta = dict(session.project["meteorcraft_ui"], selected_reference=new)
                self.assertFalse(target_sky.matches({"meteorcraft_ui": meta}))
            finally:
                release.set()
                masks.stop()
                controller.recovery._timer.stop()
                window.allow_close = True
                window.close()
                window.deleteLater()
                QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
                session.close()

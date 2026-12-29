"""Exercise the external reference entry with the live catalog job wrapper."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from meteorcraft_ui.application import calibration_actions, reference_actions
from meteorcraft_ui.application.meteors import base_record
from meteorcraft_ui.reference_calibration import solve_reference
from meteorcraft_ui.sky_hints import hint_settings

import test_preparation_session


class ReferenceCalibrationTests(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _open = test_preparation_session.PreparationSessionTest._open
    _photo = test_preparation_session.PreparationSessionTest._photo
    _model = test_preparation_session.PreparationSessionTest._model

    def _fixture(self):
        photo = self._photo("external")
        image = self.directory / photo["path"]
        source_model = self._model(photo, self.directory / "fixture.json")
        model = self.backend.astrometry.bound_model(source_model, image)
        xx, yy = np.meshgrid(np.linspace(2, 57, 8), np.linspace(2, 37, 6))
        pixels = np.column_stack([xx.ravel(), yy.ravel()])
        sky = model.pixel_to_sky_points(pixels)
        pairs = [dict(hip=i, pixel=pixel.tolist(), icrs_deg=world.tolist(), heldout=i % 4 == 0)
                 for i, (pixel, world) in enumerate(zip(pixels, sky), 1)]
        payload = {**source_model["payload"], "source_image": {"path": str(image)}, "fit_pairs": pairs}
        self._open()
        reference_actions.apply(self.session, calibration_actions.capture(self.session),
                                reference_actions.inspect_image(self.session, image))
        settings = {"date": "2025-12-18", "focal_mm": 35., "sensor_width_mm": 36., **hint_settings()}
        return image, payload, settings

    def _run(self, image, payload, settings, *, cancelled=lambda: False, after_solve=lambda: None):
        catalog = self.backend.catalog
        original_job = catalog.run_catalog_job
        parent = self

        class Solver:
            def __init__(self, supplied, progress, stop):
                self.settings, self.stop = supplied, stop
                parent.assertFalse(supplied["independent"])
                parent.assertFalse(supplied["batch_neighbors"])
                parent.assertFalse(supplied["reuse_existing"])
                parent.assertTrue(supplied["blind_enabled"])

            def check_cancel(self):
                if self.stop():
                    raise InterruptedError("stopped")

            def solve(self, path, stem):
                parent.assertEqual(Path(path), image)
                origin = stem.with_suffix(".json")
                parent.backend.project.save_project(origin, payload)
                model = parent.backend.astrometry.inspect_model(origin, image)
                after_solve()
                return model, None

        def job(project, supplied, output, receive, progress, stop):
            parent.assertEqual(project, {"reference": str(image), "sources": []})
            return original_job(project, supplied, output, receive, progress, stop, solver_class=Solver)

        captured = calibration_actions.capture(self.session)
        with patch.object(catalog, "run_catalog_job", side_effect=job):
            return captured, solve_reference(self.session, captured, settings, lambda _: None, cancelled)

    def test_real_job_path_applies_and_reopens_only_verified_reference(self):
        image, payload, settings = self._fixture()
        contents = image.read_bytes()
        captured, (record, model) = self._run(image, payload, settings)
        self.assertEqual(model["validation"]["fit"], 36)
        self.assertEqual(model["validation"]["heldout"], 12)
        self.assertLess(model["validation"]["max_px"], 0.01)
        origin = Path(model["origin"])
        self.assertTrue(origin.parent.name.startswith("reference-solve-"))
        self.assertTrue((origin.parent / "solve-result.json").is_file())
        self.assertTrue(reference_actions.apply(self.session, captured, record, model))
        self.session.save()
        self.session.close()
        self.session.open(self.path)
        restored = base_record(self.session.project, self.session._backend)
        saved_origin = Path(restored["origin"])
        self.assertTrue(saved_origin.is_relative_to(self.session.files_dir))
        self.assertEqual(saved_origin.name, origin.name)
        self.assertTrue(saved_origin.is_file())
        self.assertEqual(restored, {**model, "origin": str(saved_origin)})
        self.assertEqual(image.read_bytes(), contents)

    def test_holdout_failure_cancel_and_changed_input_do_not_apply(self):
        image, payload, settings = self._fixture()
        bad = {**payload, "fit_pairs": [dict(pair) for pair in payload["fit_pairs"]]}
        next(pair for pair in bad["fit_pairs"] if pair["heldout"])["pixel"] = [15., 20.]
        with self.assertRaisesRegex(ValueError, "保留星未通过"):
            self._run(image, bad, settings)
        self.assertFalse(self.session.project.get("reference_astrometry"))
        stopped = False

        def stop():
            nonlocal stopped
            stopped = True

        with self.assertRaises(InterruptedError):
            self._run(image, payload, settings, cancelled=lambda: stopped, after_solve=stop)
        self.assertFalse(self.session.project.get("reference_astrometry"))

        def tamper():
            with image.open("ab") as stream:
                stream.write(b" ")

        with self.assertRaisesRegex(ValueError, "模型、尺寸或投影"):
            self._run(image, payload, settings, after_solve=tamper)
        self.assertFalse(self.session.project.get("reference_astrometry"))

    def test_known_stitched_reference_never_enters_single_frame_solver(self):
        import tifffile

        image, _, settings = self._fixture()
        pixels = tifffile.imread(image)
        tifffile.imwrite(image, pixels, photometric="rgb",
                         metadata={"producer": "meteor_align_local_v1", "color_encoding": "linear_srgb"})
        reference_actions.apply(self.session, calibration_actions.capture(self.session),
                                reference_actions.inspect_image(self.session, image))
        captured = calibration_actions.capture(self.session)
        with patch.object(self.backend.catalog, "run_catalog_job") as solve:
            with self.assertRaisesRegex(ValueError, "全景拼接"):
                solve_reference(self.session, captured, settings, lambda _: None, lambda: False)
            solve.assert_not_called()

    def test_settings_dialog_reserves_controls_until_decision(self):
        from PyQt6 import QtWidgets
        from meteorcraft_ui.app import ProjectController
        from meteorcraft_ui.qt_runtime import prepare_qt
        from meteorcraft_ui.ui.window import MainWindow

        self._fixture()
        prepare_qt()
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        window = MainWindow()
        controller = ProjectController(self.session, window)
        controller._refresh()
        window._navigate("panorama")
        button = window._panorama.calibrate_reference
        self.assertFalse(button.isHidden())
        self.assertTrue(button.isEnabled())

        observations = []

        def cancel(dialog):
            observations.append((controller.busy, controller.reference_actions.reference_dialog is dialog))
            return QtWidgets.QDialog.DialogCode.Rejected

        try:
            with patch("meteorcraft_ui.reference_calibration.SolverSettingsDialog.exec", new=cancel), \
                    patch.object(controller.reference_actions, "_start") as start:
                button.click()
                self.assertEqual(observations, [(True, True)])
                start.assert_not_called()
                self.assertFalse(controller.busy)
        finally:
            window.allow_close = True
            window.close()
            window.deleteLater()
            app.processEvents()

    def test_retired_records_do_not_override_explicit_external_reference(self):
        from copy import deepcopy
        from meteorcraft_ui.reference_calibration import _external

        image, _, _ = self._fixture()
        for field in ("last_panorama", "legacy_scene_candidate"):
            project = deepcopy(self.session.project)
            entry = {"path": str(image).swapcase(), "image_signature": self.backend.project.signature(image)}
            if field == "last_panorama":
                project[field] = entry
            else:
                project["meteorcraft_ui"][field] = entry
            self.assertEqual(_external(project)["image"], str(image))

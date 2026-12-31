"""Regression checks for independent external-base astrometry.

Run with the pinned engine and its src on sys.path. Artifacts stay under .cache/finish82.
"""
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from meteor_align import astrometry, catalog_solver, project
from PyQt6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLineEdit, QPushButton, QWidget

import meteor_icrs
import processing
from processing_worker import describe
import real_source
import sky_solution
import solve_dialog


class SolveTests(unittest.TestCase):
    def setUp(self):
        cache = Path(__file__).resolve().parents[1] / ".cache" / "finish82"
        cache.mkdir(parents=True, exist_ok=True)
        self.root = Path(mkdtemp(prefix="solve-test-", dir=cache))
        self.image = self.root / "sky.tif"
        self.rgb = np.zeros((40, 60, 3), np.uint16)
        tifffile.imwrite(self.image, self.rgb, photometric="rgb")
        self.base = dict(describe(self.image), origin="external")
        self.doc = dict(processing.fresh(), base=self.base)
        self.settings = dict(date="2025-12-18", focal_mm=35., sensor_width_mm=36.)
        self.output = self.root / "runs" / "task"
        self.cancelled = False
        self.ctx = SimpleNamespace(verify=processing.verify, stamp=processing.stamp,
                                   check=self.check, cancelled=lambda: self.cancelled, progress=lambda _: None)
        astrometry.model_class()
        from meteoralign.camera_calibration import CameraCalibrationProfile
        from meteoralign.frame_astrometry import FrameAstrometricModel, FramePose
        profile = CameraCalibrationProfile(60, 40, "rectilinear", 30., 20., 60., 60.,
                                           residual_tps_affine_x=np.zeros(3), residual_tps_affine_y=np.zeros(3))
        model = FrameAstrometricModel(60, 40, FramePose(np.eye(3)), profile)
        xx, yy = np.meshgrid(np.linspace(2, 57, 8), np.linspace(2, 37, 6))
        pixels = np.column_stack((xx.ravel(), yy.ravel()))
        celestial = model.pixel_to_sky_points(pixels)
        pairs = [dict(hip=i, pixel=pixel.tolist(), icrs_deg=sky.tolist(), heldout=i % 4 == 0)
                 for i, (pixel, sky) in enumerate(zip(pixels, celestial), 1)]
        self.payload = model.to_json_payload(source_image={"path": str(self.image)}, fit_pairs=pairs)

    def check(self):
        if self.cancelled:
            raise InterruptedError("cancelled")

    def solve(self, after=None):
        owner = self
        original_job = catalog_solver.run_catalog_job

        class FixtureSolver:
            def __init__(self, settings, progress, cancelled):
                self.check_cancel = owner.check
                owner.assertFalse(settings["independent"])
                owner.assertFalse(settings["batch_neighbors"])
                owner.assertFalse(settings["reuse_existing"])
                owner.assertTrue(settings["blind_enabled"])

            def solve(self, image, stem):
                owner.assertEqual(Path(image), owner.image)
                artifact = stem.with_suffix(".json")
                project.save_project(artifact, owner.payload)
                candidate = astrometry.inspect_model(artifact, image)
                if after:
                    after()
                return candidate, None

        def run(*args):
            return original_job(*args, solver_class=FixtureSolver)

        with patch.object(catalog_solver, "run_catalog_job", side_effect=run):
            return sky_solution.solve_reference(self.doc, self.ctx, self.output, self.settings)

    def test_verified_model_reopens_and_can_be_bound(self):
        image_bytes = self.image.read_bytes()
        candidate = dict(id="candidate", polygon=[[5, 5], [10, 10], [9, 11]], state=1,
                         projection={}, landing=[2, 2], validity={"status": "outside"})
        previous = dict(role="meteor", alignment={"old": True}, problem="old", candidates=[candidate])
        self.doc["photos"] = [previous]
        self.doc.update(export={"old": True}, merge={"old": True}, export_check={"old": True})
        base, model = self.solve()
        self.assertEqual(model["validation"]["heldout"], 12)
        self.assertEqual(model["validation"]["fit"], 36)
        self.assertLess(model["validation"]["max_px"], .001)
        self.assertEqual(base["astrometry"], model)
        self.assertEqual(candidate["state"], 1)
        self.assertEqual(set(candidate), {"id", "polygon", "state"})
        self.assertNotIn("alignment", previous)
        self.assertNotIn("problem", previous)
        self.assertTrue(all(self.doc[k] is None for k in ("export", "merge", "export_check")))
        self.doc["photos"] = []
        with patch.object(processing, "STORE", self.root):
            destination = processing.save(self.doc, path=self.root / "comparison.mcproj")
            restored = processing.restore(destination)
        bound, ref = meteor_icrs.bound(restored["base"], self.ctx)
        self.assertNotEqual(ref["path"], model["path"])
        self.assertEqual(ref["validation"], model["validation"])
        self.assertEqual(ref["solver_settings"], model["solver_settings"])
        pixels = np.array([[30., 20.], [7., 10.]])
        np.testing.assert_allclose(bound.sky_to_pixel_points(bound.pixel_to_sky_points(pixels)), pixels)
        self.assertEqual(self.image.read_bytes(), image_bytes)

    def test_rejected_holdout_never_replaces_previous_model(self):
        previous = {"ref": "keep"}
        self.base["astrometry"] = previous
        next(pair for pair in self.payload["fit_pairs"] if pair["heldout"])["pixel"] = [15., 20.]
        with self.assertRaisesRegex(ValueError, "保留星未通过"):
            self.solve()
        self.assertIs(self.base["astrometry"], previous)

    def test_cancel_and_input_change_do_not_apply(self):
        with self.assertRaises(InterruptedError):
            self.solve(after=lambda: setattr(self, "cancelled", True))
        self.assertNotIn("astrometry", self.base)
        self.cancelled = False
        self.output = self.root / "runs" / "changed"

        def replace():
            with self.image.open("ab") as handle:
                handle.write(b" ")

        with self.assertRaisesRegex(ValueError, "已变化"):
            self.solve(after=replace)
        self.assertNotIn("astrometry", self.base)

    def test_unsupported_base_never_enters_solver(self):
        for label, pixels, kwargs, message in (
            ("alpha", np.zeros((40, 60, 4), np.uint16), {"extrasamples": "unassalpha"}, "三通道"),
            ("stitch", self.rgb, {"metadata": {"producer": "meteor_align_local_v1"}}, "全景拼接"),
            ("stack", np.stack((self.rgb, self.rgb)), {}, "单页"),
        ):
            with self.subTest(label=label):
                path = self.root / f"{label}.tif"
                tifffile.imwrite(path, pixels, photometric="rgb", **kwargs)
                self.doc["base"] = dict(describe(path), origin="external")
                with patch.object(catalog_solver, "run_catalog_job") as catalog:
                    with self.assertRaisesRegex(ValueError, message):
                        sky_solution.solve_reference(self.doc, self.ctx, self.output, self.settings)
                    catalog.assert_not_called()

    def test_dialog_cancel_and_explicit_submit(self):
        app = QApplication.instance() or QApplication([])
        parent = QWidget()
        parent.task = None
        submitted = []
        parent.submit = lambda kind, **args: submitted.append((kind, args))
        part = real_source._external_actions(parent, self.base)
        buttons = part.findChildren(QPushButton)
        self.assertEqual([b.text() for b in buttons], ["导入外部全景 TIFF…", "天球解算…"])
        self.assertTrue(buttons[1].isEnabled())
        with patch.object(QDialog, "exec", return_value=QDialog.DialogCode.Rejected):
            buttons[1].click()
        self.assertFalse(submitted)

        def confirm(dialog):
            entries = {edit.accessibleName(): edit for edit in dialog.findChildren(QLineEdit)}
            entries["拍摄日期"].setText("2025-12-18")
            entries["镜头焦距（mm）"].setText("35")
            entries["传感器宽度（mm）"].setText("36")
            hint = dialog.findChild(solve_dialog.ComboBox)
            self.assertTrue(entries["赤经（°）"].isHidden())
            hint.setCurrentText(solve_dialog._CUSTOM)
            self.assertFalse(entries["赤经（°）"].isHidden())
            entries["赤经（°）"].setText("0")
            entries["赤纬（°）"].setText("0")
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
            return dialog.result()

        with patch.object(QDialog, "exec", new=confirm):
            buttons[1].click()
        [(kind, args)] = submitted
        self.assertEqual(kind, "sphere_solve")
        self.assertEqual(args["settings"]["hint_regions"], [[0., 0.]])
        self.assertEqual(args["settings"]["date"], self.settings["date"])
        part.close()
        parent.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()

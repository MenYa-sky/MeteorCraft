"""Restore calibration entry points with small, deterministic TIFF fixtures."""

import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tests.frontend.package_fixture import read_project, write_project
from meteorcraft_ui.application import calibration_actions as actions
from meteorcraft_ui.application.session import ProjectError
from meteorcraft_ui.qt_runtime import prepare_qt

import test_preparation_session


class CalibrationActionsTests(unittest.TestCase):
    setUp = test_preparation_session.PreparationSessionTest.setUp
    _photo = test_preparation_session.PreparationSessionTest._photo
    _model = test_preparation_session.PreparationSessionTest._model
    _open = test_preparation_session.PreparationSessionTest._open

    def test_region_invalidates_calibration_but_preserves_meteor_polygon_and_photo(self):
        polygon = [[0, 0], [59, 0], [59, 15], [0, 15]]
        manual = [[[12, 12], [14, 12], [12, 14]]]
        source = self._photo("sky", content_role="sky", polygons=manual,
                             last_catalog_solve={"status": "solved"}, error="旧对齐信息")
        photo = self.directory / source["path"]
        fingerprint = hashlib.sha256(photo.read_bytes()).digest()
        source["astrometry"] = self._model(source, self.directory / "fit.json")
        self._open(source)
        captured = actions.capture(self.session)
        signature, size, _, pixels, _ = actions.read_region_editor(self.session, captured, "sky")
        self.assertEqual(pixels.shape, (40, 60, 3))
        with self.assertRaises(ValueError):
            actions.validate_region(self.session, captured, "sky", signature, size, [[0, 0], [1, 0], [0, 1]])
        patches = actions.validate_region(self.session, captured, "sky", signature, size, polygon)
        self.assertTrue(actions.apply_patches(self.session, captured, patches))
        self.session.save()
        raw = read_project(self.path)
        record = raw["sources"][0]
        self.assertNotIn("astrometry", record)
        self.assertNotIn("last_catalog_solve", record)
        self.assertNotIn("error", record)
        self.assertEqual(record["content_role"], "sky")
        self.assertEqual(record["polygons"], manual)
        self.assertEqual(record["calibration_sky_region"]["polygon_px"], polygon)
        self.assertEqual(record["calibration_sky_region"]["source_signature"], signature)
        self.assertEqual(raw["meteorcraft_ui"]["material_stale"], {"base": True, "meteor": True})
        self.assertEqual(hashlib.sha256(photo.read_bytes()).digest(), fingerprint)

    def test_bad_inputs_and_stale_guard_are_rejected(self):
        sky = self._photo("sky", content_role="sky")
        ground = self._photo("ground", content_role="ground")
        self._open(sky, ground)
        captured = actions.capture(self.session)
        with self.assertRaises(ProjectError):
            actions.read_region_editor(self.session, captured, "ground")
        with self.assertRaises(ProjectError):
            actions.read_single_model(self.session, captured, "ground", self.path)
        with self.assertRaises(ValueError):
            actions.read_single_model(self.session, captured, "sky", self.path)
        self.session.close()
        self.session.open(self.path)
        with self.assertRaises(ProjectError):
            actions.apply_patches(self.session, captured, {})

    def test_single_import_persists_without_external_json_and_exports_coverage(self):
        sky = self._photo("sky", content_role="sky")
        model_path = self.directory / "fit.json"
        self._model(sky, model_path)
        self._open(sky)
        captured = actions.capture(self.session)
        model = actions.read_single_model(self.session, captured, "sky", model_path)
        self.assertFalse(self.session.dirty)
        actions.apply_patches(self.session, captured, actions.imported_model_patch("sky", model))
        self.session.save()
        model_path.rename(self.directory / "moved.json")
        self.session.close()
        self.session.open(self.path)
        captured = actions.capture(self.session)
        self.assertIn("绑定有效", actions.details(self.session, captured, "sky"))
        out = self.directory / "coverage.json"
        self.assertIsNone(actions.export_coverage(self.session, captured, out, lambda: True))
        self.assertFalse(out.exists())
        self.assertIn("有效模型 1 张", actions.export_coverage(self.session, captured, out, lambda: False))
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["frame"], "ICRS")
        self.assertTrue(report["frames"][0]["boundary_icrs_deg"])
        with self.assertRaises(ProjectError):
            actions.export_coverage(self.session, captured, self.path, lambda: False)

    def test_reuse_only_adopts_eligible_role_and_rejects_region_mismatch(self):
        sky = self._photo("sky", content_role="unclassified")
        restricted = self._photo("restricted", content_role="sky", role_confirmed_by="user",
                                 sky_edge_exclusion_required=True)
        signature = self.backend.project.signature(self.directory / restricted["path"])
        restricted["calibration_sky_region"] = {
            "source_signature": signature, "polygon_px": [[0, 0], [59, 0], [59, 20], [0, 20]],
        }
        self._open(sky, restricted)
        prior = self.directory / "previous.mcproj"
        previous_sky = {**sky, "id": "previous-sky", "content_role": "sky",
                        "astrometry": self._model(sky, self.directory / "fit1.json")}
        previous_region = {**restricted, "id": "previous-restricted", "content_role": "mixed",
                           "astrometry": self._model(restricted, self.directory / "fit2.json")}
        write_project(prior, {"schema_version": 1, "sources": [previous_sky, previous_region]})
        captured = actions.capture(self.session)
        patches, _ = actions.reuse_models(self.session, captured, prior, False, lambda: False)
        self.assertFalse(patches)
        patches, rows = actions.reuse_models(self.session, captured, prior, True, lambda: False)
        self.assertEqual(set(patches), {"sky"})
        self.assertIn("校准天空区域已变化", dict(rows)["restricted"])
        actions.apply_patches(self.session, captured, patches)
        result = self.session.project["sources"]
        self.assertEqual(result[0]["role_confirmed_by"], "reused_project")
        self.assertEqual(result[0]["astrometry"]["reused_from_project"], str(prior))
        self.assertEqual(result[1]["role_confirmed_by"], "user")
        self.assertEqual(result[1]["content_role"], "sky")

    def test_reuse_preserves_a_verified_matching_region_after_moving_previous_project(self):
        source = self._photo("mixed", content_role="mixed", role_confirmed_by="user",
                             sky_edge_exclusion_required=True)
        signature = self.backend.project.signature(self.directory / source["path"])
        region = {"source_signature": signature, "polygon_px": [[0, 0], [59, 0], [59, 20], [0, 20]]}
        source["calibration_sky_region"] = region
        _, evidence = self.backend.region.make_sky_region(self.directory / source["path"], region)
        files = self.directory / "fixture-assets"
        files.mkdir()
        model_path = files / "regional-fit.json"
        record = self._model(source, model_path, region_input=region, sky_region=evidence)
        previous = self.directory / "previous.mcproj"
        write_project(previous, {"schema_version": 1, "sources": [{**source, "astrometry": record}]}, files)
        self.assertEqual(read_project(previous)["sources"][0]["astrometry"]["origin"], "files/regional-fit.json")
        self._open(source)
        captured = actions.capture(self.session)
        patches, rows = actions.reuse_models(self.session, captured, previous, True, lambda: False)
        self.assertEqual(dict(rows)["mixed"], "已复用定位")
        self.assertTrue(actions.apply_patches(self.session, captured, patches))
        self.session.save()
        previous.rename(self.directory / "moved-project.mcproj")
        model_path.rename(self.directory / "moved-model.json")
        self.session.close()
        self.session.open(self.path)
        restored = self.session.project["sources"][0]
        self.backend._check_model(restored, restored["astrometry"])
        model_file = Path(restored["astrometry"]["origin"])
        self.assertTrue(model_file.is_relative_to(self.session.files_dir))
        self.assertEqual(json.loads(model_file.read_bytes()), restored["astrometry"]["payload"])
        self.assertEqual(restored["role_confirmed_by"], "user")

    def test_material_pages_have_no_calibration_or_sky_hint_entry(self):
        from PyQt6.QtWidgets import QApplication, QPushButton
        from meteorcraft_ui.ui.window import MainWindow
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        for purpose in ("base", "meteor"):
            window._materials._change_purpose(purpose)
            buttons = [button.text() for button in window.findChildren(QPushButton)]
            self.assertNotIn("校准工具", buttons)
            self.assertFalse(any("提供拍摄天区" in text for text in buttons))
        window.deleteLater()

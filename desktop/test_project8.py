"""Headless checks for the 1.3.1 copy adapter on Windows."""

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("PROJECT8_LAB_ROOT", HERE.parent))
ENGINE = Path(os.environ.get("PROJECT8_ENGINE", LAB))
sys.path[:0] = [str(HERE), str(LAB / "desktop"), str(ENGINE / "src"), str(ENGINE)]

import processing
import processing_worker as worker
import project_transfer
from meteorcraft_ui.application import project_package as formal
from meteorcraft_ui.backend.project import ProjectBackend


class Context:
    STORE = processing.STORE
    check = staticmethod(lambda: None)
    stamp = staticmethod(processing.stamp)
    verify = staticmethod(processing.verify)

    def __init__(self, folder, label):
        self.out = folder / label
        self.out.mkdir()

    def space(self, required):
        if required > 150_000_000:
            raise ValueError("超过测试缓存预算")

    def scan(self, doc, api, role, paths, **kwargs):
        with patch.object(worker, "out", self.out), patch.object(worker, "progress"):
            return worker.scan(doc, api, role, paths, **kwargs)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = Path(os.environ["PROJECT8_TEST_ROOT"]) / ("checks-" + uuid4().hex[:10])
        cls.parent.mkdir()
        cls.api = ProjectBackend(ENGINE)

    def setUp(self):
        self.folder = self.parent / self._testMethodName
        self.folder.mkdir()
        self.project = self.folder / "官方 1.3.1.mcproj"
        self.photo = self.folder / "外部 素材.tiff"
        self.rgb = np.arange(32 * 30 * 3, dtype=np.uint16).reshape(32, 30, 3)
        tifffile.imwrite(self.photo, self.rgb, photometric="rgb")
        self.extra = b"alternate metadata\x00\xff"
        self.document = {"schema_version": 1, "name": "正式工程", "reference": "files/panorama.tif",
                         "sources": [{"id": "source", "path": self.photo.name, "usage": "both",
                                      "base_enabled": True, "meteor_enabled": False,
                                      "unknown_source": {"comment": "保持原样"}}],
                         "meteorcraft_ui": {"last_page": "materials",
                                            "ha": {"settings": {"strength": 60, "protection": 70,
                                                                "overlap": "mean", "draft_only": True},
                                                   "layers": []},
                                            "unknown_ui": ["settings", 123]},
                         "unknown_top": {"nested": {"user_note": "files/example.txt"}}}
        self.manifest = dict(project_transfer._MANIFEST, future_flag=True)

    def package(self, *, compression=ZIP_STORED, extra_name="files/unknown.bin", raw=None):
        with ZipFile(self.project, "x", compression=compression) as archive:
            archive.writestr("manifest.json", json.dumps(self.manifest))
            archive.writestr("project.json", raw if raw is not None else json.dumps(self.document))
            archive.writestr("files/panorama.tif", self.photo.read_bytes())
            archive.writestr(extra_name, self.extra)

    def do_import(self, folder="import", path=None):
        doc = dict(processing.fresh(), package=None)
        source = self.project if path is None else path
        context = Context(self.folder, folder)
        rows = project_transfer.import_copy(doc, self.api, context, source)
        for row in rows:
            context.verify(row)
        return doc, context

    def do_export(self, doc, folder="export"):
        context = Context(self.folder, folder)
        rows = project_transfer.export_copy(doc, self.api, context)
        for row in rows:
            context.verify(row)
        target = context.verify(doc["package"]["output"])
        return target, context

    def test_preserve_package_and_round_trip_compatible_changes(self):
        self.package()
        originals = [digest(path) for path in (self.project, self.photo)]
        lab, importer = self.do_import()
        self.assertEqual(lab["package"]["name"], "正式工程")
        self.assertEqual(lab["strength"], 60)
        self.assertEqual(lab["overlap"], "mean")
        self.assertTrue(Path(lab["base"]["path"]).is_relative_to(importer.out))
        self.assertEqual({row["role"]: row["enabled"] for row in lab["photos"]},
                         {"base": True, "pano": True, "meteor": False})
        self.assertEqual(digest(Path(lab["package"]["source"]["path"])), originals[0])
        next(row for row in lab["photos"] if row["role"] == "meteor")["enabled"] = True
        lab["strength"] = 42
        target, context = self.do_export(lab)
        with ZipFile(target) as archive:
            portable = formal.read_document(target)
            self.assertEqual(json.loads(archive.read("manifest.json")), self.manifest)
            self.assertEqual(archive.read("files/unknown.bin"), self.extra)
            self.assertEqual(archive.read("files/panorama.tif"), self.photo.read_bytes())
        self.assertEqual(portable["unknown_top"], self.document["unknown_top"])
        self.assertEqual(portable["sources"][0]["unknown_source"], self.document["sources"][0]["unknown_source"])
        self.assertEqual(portable["meteorcraft_ui"]["unknown_ui"], ["settings", 123])
        self.assertEqual(portable["meteorcraft_ui"]["ha"]["settings"]["draft_only"], True)
        self.assertEqual(portable["meteorcraft_ui"]["ha"]["settings"]["strength"], 42)
        self.assertEqual(portable["sources"][0]["path"], str(self.photo))
        self.assertTrue(portable["sources"][0]["meteor_enabled"])
        self.assertTrue(portable["meteorcraft_ui"]["material_stale"]["meteor"])
        extracted = formal.read_package(target, self.folder / "formal-workspace")
        self.assertTrue(self.api.load_document(copy.deepcopy(extracted), target.parent)["reference"])
        reopened, _ = self.do_import(folder="round-trip", path=target)
        self.assertEqual(reopened["strength"], 42)
        self.assertTrue(next(row for row in reopened["photos"] if row["role"] == "meteor")["enabled"])
        fingerprint = digest(target)
        with self.assertRaises(FileExistsError):
            project_transfer.export_copy(lab, self.api, context)
        self.assertEqual(digest(target), fingerprint)
        self.assertEqual([digest(path) for path in (self.project, self.photo)], originals)

    def test_fresh_export_with_external_base(self):
        lab = dict(processing.fresh(), package=None)
        context = Context(self.folder, "scan")
        context.scan(lab, self.api, "base", [str(self.photo)])
        context.scan(lab, self.api, "meteor", [str(self.photo)])
        target, _ = self.do_export(lab)
        formal_doc = formal.read_document(target)
        self.assertIsNone(lab["package"]["source"])
        self.assertEqual(formal_doc["reference"], str(self.photo))
        self.assertEqual(formal_doc["sources"][0]["usage"], "meteor")
        self.assertEqual(formal_doc["meteorcraft_ui"]["selected_reference"]["image_signature"],
                         processing.stamp(self.photo))
        self.assertEqual(self.api.load_document(formal_doc, target.parent)["reference"], str(self.photo))

    def test_ha_draft_and_historical_fields(self):
        image = self.folder / "窄带.tif"
        tifffile.imwrite(image, self.rgb[..., 0], photometric="minisblack")
        self.document["sources"].append({"id": "narrow", "path": image.name, "usage": "ha",
                                         "ha_enabled": False, "unknown": "keep me"})
        historical = {"saved_legacy_field": [3, 2, 1]}
        state = self.document["meteorcraft_ui"]["ha"]
        state["composite"] = historical
        state["layers"] = [{"path": image.name, "signature": processing.stamp(image)[1:], "mode": "identity",
                            "include": False, "separation": 51, "historical_layer": True}]
        self.package()
        lab, _ = self.do_import()
        narrow = next(row for row in lab["photos"] if row["role"] == "ha")
        self.assertFalse(narrow["enabled"])
        self.assertEqual(narrow["separation"], 51)
        narrow.update(enabled=True, separation=33)
        target, _ = self.do_export(lab)
        document = formal.read_document(target)
        restored = document["meteorcraft_ui"]["ha"]
        self.assertEqual(restored["composite"], historical)
        self.assertTrue(restored["layers"][0]["historical_layer"])
        self.assertTrue(restored["layers"][0]["include"])
        self.assertEqual(restored["layers"][0]["separation"], 33)
        self.assertTrue(document["sources"][1]["ha_enabled"])

    def test_export_refuses_changed_input(self):
        self.package()
        lab, _ = self.do_import()
        tifffile.imwrite(self.photo, self.rgb[:16], photometric="rgb")
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.do_export(lab)
        self.assertFalse(any((self.folder / "export").iterdir()))

    def test_keep_original_formal_reference_after_lab_replacement(self):
        self.package()
        lab, _ = self.do_import()
        context = Context(self.folder, "change")
        context.scan(lab, self.api, "base", [str(self.photo)])
        target, _ = self.do_export(lab)
        self.assertEqual(formal.read_document(target)["reference"], "files/panorama.tif")
        self.assertTrue(any("保留原有共同底图" in message for message in lab["package"]["unsupported"]))

    def test_reject_traversal_and_archive_collision(self):
        for index, name in enumerate(("files/../outside.bin", "files/PANORAMA.TIF", "files/CON.tif")):
            with self.subTest(name=name):
                self.project = self.folder / ("invalid-" + str(index) + ".mcproj")
                self.package(extra_name=name)
                with self.assertRaises(ValueError):
                    self.do_import(folder="reject-" + str(index))
                self.assertFalse(any((self.folder / ("reject-" + str(index))).iterdir()))
        self.assertFalse((self.folder / "outside.bin").exists())

    def test_reject_nonlocal_paths_before_scanning(self):
        for index, path in enumerate((r"\\example.invalid\share\file.tif", "D:relative.tif", "../outside.tif",
                                      "photos/COM1.tif", "photo.tiff:stream")):
            with self.subTest(path=path):
                self.project = self.folder / ("path-" + str(index) + ".mcproj")
                self.document["sources"][0]["path"] = path
                self.package()
                with patch.object(self.api, "scan_materials") as scan:
                    with self.assertRaises(ValueError):
                        self.do_import(folder="attempt-" + str(index))
                    scan.assert_not_called()

    def test_reject_wrong_version(self):
        self.manifest["app_version"] = "9.0.0"
        self.package()
        with self.assertRaisesRegex(ValueError, "1.3.1"):
            self.do_import()

    def test_reject_compression_and_duplicate_fields(self):
        self.package(compression=ZIP_DEFLATED)
        with self.assertRaises(ValueError):
            self.do_import(folder="compressed")
        self.project = self.folder / "duplicate.mcproj"
        self.package(raw='{"schema_version":1,"schema_version":1,"sources":[]}')
        with self.assertRaisesRegex(ValueError, "重复"):
            self.do_import(folder="duplicate")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Verify portable desktop packages with the same preview, seam and mask readers as the UI."""

import json
import os
import stat
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import tifffile

from meteor_align import stitch_meteor, target_sky
from meteor_align.preview_seams import PreviewSeams
from meteor_align.project import signature
from meteorcraft_ui import __version__
from meteorcraft_ui.application import ha, project_package, reference_actions
from meteorcraft_ui.application.calibration_actions import capture
from meteorcraft_ui.application.panorama import signatures_current
from meteorcraft_ui.application.recovery import RecoveryStore
from meteorcraft_ui.application.session import ProjectError, ProjectSession
from meteorcraft_ui.application.tasks import TaskStore
from meteorcraft_ui.sky_mask_controller import SkyMasks


class ProjectPackageTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        cache = root / ".cache" / "package-tests"
        cache.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=cache)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        env = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "settings"),
                                      "METEOR_CACHE_ROOT": str(self.folder / "cache")})
        env.start()
        self.addCleanup(env.stop)
        self.session = ProjectSession(root)
        self.addCleanup(self.session.close)

    def populate(self, *, automatic=True):
        self.session.create("流星", self.folder)
        self.source = self.folder / "原片.tif"
        frame = np.arange(6 * 8 * 3, dtype=np.uint16).reshape((6, 8, 3))
        tifffile.imwrite(self.source, frame, photometric="rgb")
        self.source_stamp = signature(self.source)
        self.session.apply_material_import(self.session.scan_materials([self.source]), "base", self.session.material_token)
        self.composition = (
            f'p f0 w8 h6 v60\ni w8 h6 n"{self.source.as_posix()}"\n'
            '# meteorcraft-render {"bounds":[[0,0],[7,5]],"layers":[[8,6]],"wrap":false}\n'
        ).encode("utf-8")
        preview = BytesIO()
        tifffile.imwrite(preview, frame, photometric="rgb")
        self.pixels = preview.getvalue()
        record = reference_actions.generated_image(self.session, capture(self.session), self.pixels, self.composition,
                                                   [self.source_stamp])
        self.seams = PreviewSeams([self.source])
        self.seams.owners = np.zeros((6, 8), dtype=np.int32)
        self.seams.bind(self.composition)
        reference_actions.save_preview_ownership(self.session, record, self.seams, self.composition, self.pixels)
        self.session.store_stitch_preview(record)
        reference_actions.apply(self.session, capture(self.session), record)
        self.matte = np.arange(48, dtype=np.uint8).reshape(6, 8)
        if automatic:
            mask = target_sky.automatic_mask(record, self.matte, np.zeros_like(self.matte))
        else:
            mask = target_sky.reviewed_mask(record, target_sky.png_bytes(self.matte))
        SkyMasks.publish(self.session._active, mask)
        store = TaskStore(self.session.files_dir)
        self.task = store.begin("export_run")
        job = self.session.files_dir / "outputs" / ("export_run-" + self.task)
        job.mkdir(parents=True)
        (job / "report.json").write_text(json.dumps({"preview": record["image_signature"]}), encoding="utf-8")
        store.finish(self.task, {"state": "completed", "message": "已导出", "output": str(job)})
        (self.session.files_dir / "panoramas" / "obsolete.tif").write_bytes(b"unused")
        self.session.set_last_page("meteors")

    def assert_assets(self):
        project = self.session.project
        base = project["meteorcraft_ui"]["selected_reference"]
        stamps = [base["image_signature"], base["stitch_geometry"]["pto"], base["preview_ownership"]]
        self.assertTrue(signatures_current(stamps, signature))
        self.assertEqual(base["image"], project["reference"])
        self.assertTrue(all(Path(s[0]).is_relative_to(self.session.files_dir) for s in stamps))
        chart, pto, _ = stitch_meteor.geometry(base)
        self.assertEqual(chart["size"], [8, 6])
        self.assertEqual(pto.read_bytes(), self.composition)
        pixels = Path(base["image"]).read_bytes()
        self.assertEqual(pixels, self.pixels)
        seams = PreviewSeams.restore([self.source], self.composition, pixels, Path(stamps[2][0]).read_bytes())
        self.assertTrue(seams.from_project)
        np.testing.assert_array_equal(seams.owners, self.seams.owners)
        np.testing.assert_array_equal(target_sky.load_mask(project), self.matte)
        self.assertEqual(str(self.source), project["sources"][0]["path"])
        self.assertEqual(signature(self.source), self.source_stamp)
        self.assertEqual("meteors", self.session.last_page)
        row = TaskStore(self.session.files_dir).get(self.task)
        self.assertEqual((row["message"], row["state"]), ("已导出", "completed"))
        report = json.loads((Path(row["output"]) / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["preview"], stamps[0])

    def test_open_legacy_ha_only_package_binds_only_the_original_external_tiff(self):
        self.session.create("旧版", self.folder)
        base = self.folder / "外部全景.tif"
        pixels = np.zeros((12, 20, 3), np.uint16)
        tifffile.imwrite(base, pixels, photometric="rgb")
        draft = {"kind": "external", "path": str(base), "signature": signature(base)[1:]}
        self.session.set_ha_state({"base": draft, "layers": [], "settings": {"strength": 37}})
        self.session.save()
        package = self.session.path
        self.session.close()
        self.session.open(package)
        self.assertEqual(self.session.project["meteorcraft_ui"]["selected_reference"]["image"], str(base))
        self.assertEqual(ha.shared_state(self.session.project)["base"], draft)
        self.session.close()
        tifffile.imwrite(base, pixels[:6], photometric="rgb")
        self.session.open(package)
        self.assertFalse(self.session.project.get("reference"))
        self.assertIsNone(ha.shared_state(self.session.project)["base"])

    def test_relink_saved_inputs_in_batches_keeps_panorama_review_and_ha(self):
        from base64 import b64encode
        from hashlib import sha256
        from meteor_align.project import binding
        from meteorcraft_ui.stitching import _signature, _saved_alignment, _SOLVER

        self.populate()
        s = self.session
        meteor, emission = self.folder / "meteor.tif", self.folder / "ha.tif"
        meteor.write_bytes(self.pixels)
        tifffile.imwrite(emission, np.full((6, 8), 30000, np.uint16))
        for path, purpose in ((meteor, "meteor"), (emission, "ha")):
            scan = s.scan_materials([path], allow_ha=purpose == "ha")
            s.apply_material_import(scan, purpose, s.material_token)
        s.store_camera_solution(dict(solver=_SOLVER, sources=[list(_signature([self.source])[0])],
                                     pto=b64encode(self.composition).decode(), sha256=sha256(self.composition).hexdigest()))
        doc = s.project
        base = doc["meteorcraft_ui"]["selected_reference"]
        chart, _, deps = stitch_meteor.geometry(base)
        row = doc["sources"][1]
        row.pop("image_size", None)  # Older projects only retained camera dimensions.
        candidates = [dict(id=str(i), decision=d, source=[[1, 2], [5, 4], [3, 5]])
                      for i, d in enumerate(("accepted", "rejected"))]
        row.update(binding=binding(meteor, base["image"]), stitch_alignment=dict(
            chart=chart, camera={"size": [8, 6]}, base_identity=stitch_meteor.base_identity(base, chart, deps),
            candidates=candidates))
        state = doc["meteorcraft_ui"]["ha"]
        state["base"] = {"kind": "project", "signature": ha.project_signature(base)}
        state["layers"][0].update(status="ready", model={"kind": "identity"}, pairs=[[[1, 2], [1, 2]]])
        project = self.folder / "已采用.mcproj"
        project_package.write_package(project, doc, s.files_dir)
        s.close()
        dest = self.folder / "新位置"
        dest.mkdir()
        old = self.source
        self.source = old.rename(dest / "新底图原片.tif")
        self.source_stamp = signature(self.source)
        self.composition = self.composition.replace(old.as_posix().encode(), self.source.as_posix().encode())
        others = dest / "其他"
        others.mkdir()
        meteor = meteor.rename(others / meteor.name)
        emission = emission.rename(others / emission.name)
        s.open(project)
        self.assertTrue(s.relink_material("原片", self.source))
        self.assertTrue(s.history_step())
        self.assertEqual(s.project["sources"][0]["path"], str(old))
        self.assertTrue(s.history_step(redo=True))
        s.save()
        s.close()
        s.open(project)
        plan = s.plan_material_relink(None, dest)
        self.assertEqual(len(plan.moves), 2)
        self.assertTrue(s.apply_material_relink(plan))
        s.save()
        s.close()
        s.open(project)
        self.assert_assets()
        self.assertEqual(_saved_alignment(s.project, _signature([self.source])), self.composition)
        current = s.project["meteorcraft_ui"]["selected_reference"]
        chart, _, deps = stitch_meteor.geometry(current)
        row = s.project["sources"][1]
        self.assertTrue(stitch_meteor.current_alignment(row, binding(meteor, current["image"]),
                                                        stitch_meteor.base_identity(current, chart, deps)))
        self.assertEqual(row["stitch_alignment"]["candidates"], candidates)
        restored = ha.shared_state(s.project)
        self.assertEqual(restored["base"]["signature"], ha.project_signature(current))
        self.assertEqual(restored["layers"][0], {**state["layers"][0], "path": str(emission)})

    def test_changed_timestamp_is_not_a_verified_panorama_move(self):
        self.populate()
        dest = self.folder / "移动"
        dest.mkdir()
        moved = self.source.rename(dest / self.source.name)
        changed = self.source_stamp[2] + 10**10
        os.utime(moved, ns=(changed, changed))
        plan = self.session.plan_material_relink(None, dest)
        self.assertFalse(plan.matches)
        self.assertEqual(len(plan.issues), 1)
        explicit = self.session.plan_material_relink("原片", moved)
        self.assertFalse(explicit.moves)
        self.assertTrue(self.session.apply_material_relink(explicit))
        self.assertTrue(self.session.project["meteorcraft_ui"]["material_stale"]["base"])

    def test_relink_rejects_mismatched_seam_without_changing_inputs(self):
        self.populate()
        record = self.session._active.original["meteorcraft_ui"]["stitch_preview"]
        wrong = self.seams.serialize(self.composition, b"another preview")
        path = reference_actions._save_preview_asset(self.session.files_dir / "panoramas", wrong, ".npz")
        record["preview_ownership"] = signature(path)
        moved = self.source.rename(self.folder / "新位置.tif")
        with self.assertRaisesRegex(ProjectError, "接缝"):
            self.session.relink_material("原片", moved)
        self.assertEqual(self.session.project["sources"][0]["path"], str(self.source))

    def test_move_rename_and_save_as_preserve_all_adopted_assets(self):
        self.populate()
        original_binding = ha.project_signature(ha.adopted_record(self.session.project))
        self.session.set_ha_state({"base": {"kind": "project", "signature": original_binding}})
        cache = self.session.files_dir / "ha-reference"
        cache.mkdir()
        (cache / "native.tif").write_bytes(b"reproducible render")
        self.session.save()
        original = self.session.path
        workspace = self.session.files_dir
        self.assertFalse(original.with_name(original.stem + "_files").exists())
        with ZipFile(original) as archive:
            self.assertEqual(json.loads(archive.read("manifest.json")),
                             {"format": "meteorcraft-project", "format_version": 1, "app_version": __version__})
            self.assertTrue(all(i.compress_type == ZIP_STORED for i in archive.infolist()))
            self.assertFalse(any(n.endswith("obsolete.tif") or n.endswith(self.source.name) for n in archive.namelist()))
            self.assertFalse(any(n.startswith("files/ha-reference/") for n in archive.namelist()))
            document = json.loads(archive.read("project.json"))
            self.assertNotIn(str(workspace), json.dumps(document, ensure_ascii=False).replace("\\\\", "\\"))
            self.assertTrue(document["reference"].startswith("files/panoramas/"))
            self.assertIn(document["reference"], archive.namelist())
        self.session.close()
        self.assertFalse(workspace.exists())
        moved = self.folder / "另一位置" / "新名称.MCPROJ"
        moved.parent.mkdir()
        original.rename(moved)
        self.session.open(moved)
        self.assert_assets()
        def assert_ha_binding():
            project = self.session.project
            current = ha.project_signature(ha.adopted_record(project))
            self.assertIsNotNone(current)
            self.assertNotEqual(current, original_binding)
            self.assertEqual(project["meteorcraft_ui"]["ha"]["base"]["signature"], current)
        assert_ha_binding()
        destination = moved.parent / "备份"
        self.session.save_as(destination)
        self.assertEqual(self.session.path, destination.with_suffix(".mcproj"))
        assert_ha_binding()
        self.session.close()
        self.session.open(destination.with_suffix(".mcproj"))
        self.assert_assets()
        assert_ha_binding()
        self.assertEqual(list(moved.parent.glob("*_files")), [])

    def test_adopted_ha_gain_moves_with_package_and_originals_stay_external(self):
        from meteor_align.ha_adoption import active_effect, reference_binding
        self.populate()
        native = self.folder / "emission.tif"
        tifffile.imwrite(native, np.full((6, 8), 35000, np.uint16))
        scan = self.session.scan_materials([native], allow_ha=True)
        self.session.apply_material_import(scan, "ha", self.session.material_token)
        folder = self.session.files_dir / "ha-adopted"
        folder.mkdir()
        gain = folder / "gain.tif"
        tifffile.imwrite(gain, np.full((6, 8), 20000, np.uint16))
        from PIL import Image
        preview = folder / "gain.png"
        Image.fromarray(np.full((6, 8, 3), 103, np.uint8)).save(preview)
        target = self.session.project["meteorcraft_ui"]["selected_reference"]
        self.session.set_ha_adoption(dict(reference=reference_binding(target), plane=signature(gain),
                                          preview=signature(preview), grid=[1., [0., 0.]], size=[8, 6], draft="fixture"))
        self.session.save()
        self.session.save_as(self.folder / "复制.mcproj")
        path = self.session.path
        self.session.close()
        dest = self.folder / "移动.mcproj"
        path.rename(dest)
        self.session.open(dest)
        restored = self.session.project
        effect = active_effect(restored)
        self.assertEqual(Path(effect["plane"][0]).parent, self.session.files_dir / "ha-adopted")
        self.assertTrue(np.all(tifffile.imread(effect["plane"][0]) == 20000))
        self.assertEqual(signature(effect["preview"][0]), effect["preview"])
        with Image.open(effect["preview"][0]) as reopened_preview:
            self.assertTrue(np.all(np.asarray(reopened_preview) == 103))
        self.assertEqual(restored["meteorcraft_ui"]["ha"]["layers"][0]["path"], str(native))
        np.testing.assert_array_equal(target_sky.load_mask(restored), self.matte)
        with ZipFile(dest) as archive:
            self.assertIn("files/ha-adopted/gain.tif", archive.namelist())
            self.assertFalse(any(n.endswith(native.name) for n in archive.namelist()))
        self.session.set_ha_adoption(None)
        self.assertIsNone(active_effect(self.session.project))

    def test_stale_ha_registrations_remain_stale_on_reopen(self):
        self.populate()
        layer = self.session.files_dir / "layer.tif"
        layer.write_bytes(b"old")
        self.session.set_ha_state({"base": {"kind": "project", "signature": "older-crop"},
                                   "layers": [{"path": str(layer), "signature": signature(layer)[1:]}]})
        layer.write_bytes(b"changed")
        self.session.save()
        original = self.session.path
        self.session.close()
        self.session.open(original)
        project = self.session.project
        state = project["meteorcraft_ui"]["ha"]
        self.assertEqual(state["base"]["signature"], "older-crop")
        self.assertNotEqual(ha.project_signature(ha.adopted_record(project)), state["base"]["signature"])
        self.assertEqual(state["layers"][0]["signature"], [-1, -1])

    def test_recover_unsaved_assets_after_the_workspace_is_removed(self):
        self.populate(automatic=False)
        store = RecoveryStore(self.session._backend)
        row = store.write(self.session.capture_recovery_snapshot())
        workspace = self.session.files_dir
        self.session.close()
        self.assertFalse(workspace.exists())
        # Model a terminated writer in this process, preserving its real snapshot.
        with patch.object(RecoveryStore, "_owner", return_value="available"):
            snapshot = store.get(row["id"])
            self.session.restore_recovery_snapshot(snapshot, self.folder / "流星-恢复")
        self.assertEqual(self.session.path.name, "流星-恢复.mcproj")
        self.assert_assets()
        self.assertFalse((self.folder / "流星-恢复_files").exists())

    def test_failed_publication_leaves_previous_bytes_and_no_temp_file(self):
        files = self.folder / "files"
        files.mkdir()
        path = self.folder / "保存.mcproj"
        old = {"schema_version": 1, "name": "before", "sources": []}
        project_package.write_package(path, old, files)
        saved = path.read_bytes()
        with patch.object(project_package.os, "replace", side_effect=PermissionError("simulated write failure")):
            with self.assertRaises(PermissionError):
                project_package.write_package(path, {**old, "name": "after"}, files)
        with self.assertRaises(FileNotFoundError):
            project_package.write_package(path, {**old, "reference": str(files / "missing.tif")}, files)
        self.assertEqual(saved, path.read_bytes())
        self.assertEqual(old, project_package.read_document(path))
        self.assertFalse(list(self.folder.glob(".meteorcraft-save-*")))

    def test_rejects_corruption_unknown_manifests_and_unsafe_members_before_extraction(self):
        package = self.folder / "损坏.mcproj"
        manifest = {"format": "meteorcraft-project", "format_version": 1, "app_version": __version__}
        self.session.create("使用中", self.folder)
        self.session.set_last_page("export")
        package.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ProjectError, "工程包"):
            self.session.open(package)
        for unsafe in ("../outside", "/absolute", "files/../../outside", "files/C:/outside",
                       "files/a\\..\\outside", "files/CON.txt", "files/stream:alias"):
            with self.subTest(unsafe=unsafe):
                with ZipFile(package, "w") as archive:
                    archive.writestr("manifest.json", json.dumps(manifest))
                    archive.writestr("project.json", '{"schema_version": 1, "sources":[]}')
                    archive.writestr("files/valid", b"valid")
                    archive.writestr(unsafe, b"unsafe")
                work = self.folder / "extract" / "files"
                with self.assertRaises(ValueError):
                    project_package.read_package(package, work)
                self.assertFalse((work / "valid").exists())
        link = ZipInfo("files/ref")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for members in (("files/Jobs/a", "files/jobs/b"), ("files/x", "files/x/y"), (link,)):
            with self.subTest(members=members):
                with ZipFile(package, "w") as archive:
                    archive.writestr("manifest.json", json.dumps(manifest))
                    archive.writestr("project.json", "{}")
                    for member in members:
                        archive.writestr(member, b"entry")
                with self.assertRaises(ValueError):
                    project_package.read_package(package, work)
                self.assertEqual(list(work.iterdir()), [])
        for invalid in (dict(manifest, format="another-app"), dict(manifest, app_version=None),
                        dict(manifest, app_version=" "), dict(manifest, format_version=True)):
            with self.subTest(manifest=invalid):
                with ZipFile(package, "w") as archive:
                    archive.writestr("manifest.json", json.dumps(invalid))
                    archive.writestr("project.json", "{}")
                with self.assertRaisesRegex(ProjectError, "类型或版本"):
                    self.session.open(package)
        legacy = self.folder / "旧项目.json"
        legacy.write_text('{"schema_version": 1, "sources": []}', encoding="utf-8")
        with self.assertRaisesRegex(ProjectError, "当前版本使用专属 .mcproj 工程文件，不再支持旧版 .json 工程。"):
            self.session.open(legacy)
        self.assertTrue(self.session.dirty)
        self.assertEqual(self.session.name, "使用中")

    def test_stale_workspace_signatures_stay_stale_and_external_stamps_stay_external(self):
        files = self.folder / "assets"
        files.mkdir()
        asset = files / "mask.png"
        asset.write_bytes(b"before")
        old = signature(asset)
        asset.write_bytes(b"changed")
        external = self.folder / "external.tif"
        external.write_bytes(b"source")
        data = {"mask": old, "source": signature(external), "directory": str(files), "image": "files/mask.png",
                "message": "files/deleted-task-input", "user_note": "files/my notes"}
        path = self.folder / "stamps.mcproj"
        project_package.write_package(path, data, files)
        external.write_bytes(b"externally modified")
        fresh = self.folder / "reopened"
        reopened = project_package.read_package(path, fresh)
        self.assertEqual(reopened["mask"], [str(fresh / "mask.png"), -1, -1])
        self.assertEqual(reopened["source"], data["source"])
        self.assertFalse(signatures_current([reopened["source"]], signature))
        self.assertEqual(reopened["message"], data["message"])
        self.assertEqual(reopened["user_note"], data["user_note"])
        self.assertEqual(reopened["directory"], str(fresh))
        self.assertEqual(reopened["image"], str(fresh / "mask.png"))

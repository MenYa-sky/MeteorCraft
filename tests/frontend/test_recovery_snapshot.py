"""Persist unsaved source state and restore an independent project explicitly."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meteorcraft_ui.application.recovery import RecoveryStore
from meteorcraft_ui.application.session import ProjectError, ProjectSession
from tests.frontend.package_fixture import read_project, write_project


class ProjectRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[2]
        quota = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", self.root / ".cache" / "snapshot-data"))
        quota.mkdir(parents=True, exist_ok=True)
        fixture = TemporaryDirectory(prefix="snapshot-", dir=quota)
        self.addCleanup(fixture.cleanup)
        self.folder = Path(fixture.name)
        config = self.folder / "runtime"
        caches = self.folder / "caches"
        env = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(config), "METEOR_CACHE_ROOT": str(caches),
                                      "PYTHONIOENCODING": "utf-8"})
        env.start()
        self.addCleanup(env.stop)
        self.store = RecoveryStore(self.root)
        self.session = ProjectSession(self.root)
        self.addCleanup(self.session.close)

    def test_undo_to_saved_retires_snapshot_and_redo_starts_new_epoch(self):
        self.session.create("undo", self.folder)
        self.session.set_panorama_mode("surround")
        snapshot = self.session.capture_recovery_snapshot()
        self.store.write(snapshot)
        self.assertTrue(self.session.history_step())
        self.assertFalse(self.session.dirty)
        self.assertIsNone(self.store.write(snapshot))
        with patch.object(self.store, "_owner", return_value="available"):
            self.assertEqual(self.store.list_snapshots(), [])
        self.assertTrue(self.session.history_step(redo=True))
        fresh = self.session.capture_recovery_snapshot()
        self.assertNotEqual(snapshot["session_id"], fresh["session_id"])
        self.assertTrue(self.store.write(fresh))

    def _child(self, path):
        code = '''
import os, sys
from pathlib import Path
from meteorcraft_ui.application.recovery import RecoveryStore
from meteorcraft_ui.application.session import ProjectSession
root, path = map(Path, sys.argv[1:])
session = ProjectSession(root)
session.open(path)
session.set_last_page("meteors")
row = RecoveryStore(root).write(session.capture_recovery_snapshot())
print(row["id"], flush=True)
os._exit(0)
'''
        worker = subprocess.run([sys.executable, "-B", "-c", code, str(self.root), str(path)], cwd=self.root,
                                capture_output=True, encoding="utf-8", timeout=20)
        self.assertEqual(worker.returncode, 0, worker.stdout + worker.stderr)
        return worker.stdout.strip()

    def _fixture(self, name="original"):
        photo = self.folder / "sky.tif"
        photo.write_bytes(b"input unchanged")
        model = self.folder / "model.json"
        model.write_text("{}", encoding="utf-8")
        path = self.folder / (name + ".mcproj")
        source = {"id": "sky", "path": photo.name, "original_path": photo.name, "usage": "both",
                  "polygons": [[[0, 0], [1, 0], [0, 2]]], "mystery_path": "leave/relative",
                  "astrometry": {"origin": model.name, "image_signature": [photo.name, 42, 99]}}
        document = {"schema_version": 1, "name": name, "reference": photo.name, "sources": [source],
                    "unknown": {"relative": "keep/as/is"}, "local_projection": {"recipe": "old/recipe.json", "roll": 3},
                    "meteorcraft_ui": {"last_page": "materials", "preparation": {"state": "completed", "output": "old/"},
                                       "panorama_repair_undo": {"preview": {}}, "meteor_review": {
                                           "version": 1, "status": "applied", "binding": "obsolete", "frames": {"sky": {
                                               "status": "candidates", "expansion_px": 20, "feather_px": 12,
                                               "astrometry": source["astrometry"],
                                               "candidates": [{"id": "candidate-1", "status": "accepted", "applied": True,
                                                               "polygon": source["polygons"][0],
                                                               "mapped_polygon": source["polygons"][0]}]
                                           }}
                                       }}}
        write_project(path, document)
        return path, photo

    def test_crash_restore_rebases_known_paths_leaves_source_and_retires_after_publish(self):
        original, photo = self._fixture()
        old_source = original.read_bytes()
        snapshot_id = self._child(original)
        row, = self.store.list_snapshots()
        self.assertEqual(row["id"], snapshot_id)
        self.assertTrue(row["can_restore"])
        snapshot = self.store.get(snapshot_id)
        self.assertNotIn("groups", snapshot["document"])
        self.assertEqual(snapshot["document"]["sources"][0]["path"], str(photo))
        self.assertEqual(snapshot["document"]["meteorcraft_ui"]["last_page"], "meteors")
        target = self.folder / "recovered" / "new.mcproj"
        target.parent.mkdir()
        target.write_text("occupied", encoding="utf-8")
        with self.assertRaises(ProjectError):
            self.session.restore_recovery_snapshot(snapshot, target)
        self.assertEqual(target.read_text(encoding="utf-8"), "occupied")
        self.assertTrue(self.store.list_snapshots()[0]["can_restore"])
        target = target.with_stem("separate")
        self.session.restore_recovery_snapshot(snapshot, target)
        self.assertEqual(self.session.path, target)
        self.assertEqual(self.session.name, target.stem)
        self.assertFalse(self.session.dirty)
        document = read_project(target)
        self.assertEqual(original.read_bytes(), old_source)
        self.assertEqual(photo.read_bytes(), b"input unchanged")
        self.assertEqual(document["reference"], str(photo))
        self.assertEqual(document["unknown"], {"relative": "keep/as/is"})
        source = document["sources"][0]
        self.assertEqual(source["path"], str(photo))
        self.assertEqual(source["original_path"], str(photo))
        self.assertEqual(source["astrometry"]["image_signature"][0], str(photo))
        self.assertEqual(source["mystery_path"], "leave/relative")
        self.assertFalse(self.session.meteor_status["valid_base"])
        review = document["meteorcraft_ui"]["meteor_review"]
        self.assertEqual(review["status"], "stale")
        self.assertEqual(review["frames"]["sky"]["candidates"][0]["status"], "accepted")
        self.assertFalse(review["frames"]["sky"]["candidates"][0]["applied"])
        self.assertFalse(target.with_name(target.stem + "_files").exists())
        self.assertEqual(self.store.list_snapshots(), [])
        self.session.close()
        self.session.open(target)
        self.assertEqual(self.session.last_page, "meteors")
        self.assertEqual(self.session.project["sources"][0]["path"], str(photo))

    def test_save_and_explicit_retirement_refuse_late_captured_revisions(self):
        self.session.create("save", self.folder)
        self.session.set_last_page("panorama")
        old = self.session.capture_recovery_snapshot()
        self.session.set_last_page("meteors")
        self.assertIsNone(self.store.write(old))
        current = self.session.capture_recovery_snapshot()
        self.assertIsNotNone(self.store.write(current))
        self.session.set_last_page("settings")
        pre_save = self.session.capture_recovery_snapshot()
        self.session.save()
        self.assertIsNone(self.store.write(pre_save))
        self.assertIsNone(self.session.recovery_revision)
        with patch.object(self.store, "_alive", return_value=False):
            self.assertEqual(self.store.list_snapshots(), [])
        self.session.set_last_page("materials")
        discarded = self.session.capture_recovery_snapshot()
        self.store.write(discarded)
        self.store.retire(self.session.recovery_retirement())
        self.assertIsNone(self.store.write(discarded))
        with patch.object(self.store, "_alive", return_value=False):
            self.assertEqual(self.store.list_snapshots(), [])

    def test_old_json_project_slots_do_not_block_package_recovery(self):
        self.store.root.mkdir()
        for index in range(3):
            (self.store.root / f"snapshot-slot-{index}.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.store.list_snapshots(), [])
        self.session.create("new", self.folder)
        self.session.set_last_page("settings")
        saved = self.store.write(self.session.capture_recovery_snapshot())
        self.assertTrue((self.store.root / f"snapshot-{saved['id']}.mcproj").is_file())

    def test_published_save_succeeds_when_only_retirement_marker_fails(self):
        self.session.create("save-finalize", self.folder)
        self.session.set_last_page("panorama")
        captured = self.session.capture_recovery_snapshot()
        self.store.write(captured)
        write = RecoveryStore._write_slot

        def fail_retirement(store, path, row):
            if row["retired"]:
                raise OSError("retirement marker unavailable")
            return write(store, path, row)

        with patch.object(RecoveryStore, "_write_slot", fail_retirement):
            self.session.save()
        self.assertFalse(self.session.dirty)
        self.assertEqual(read_project(self.session.path)["meteorcraft_ui"]["last_page"], "panorama")
        self.assertIsNone(self.store.write(captured))
        with patch.object(self.store, "_alive", return_value=False):
            self.assertEqual(self.store.list_snapshots(), [])

    def test_rotation_stays_at_three_and_selected_record_cannot_turn_into_replacement(self):
        paths = [self._fixture(f"source-{i}")[0] for i in range(4)]
        first_id = self._child(paths[0])
        selected = self.store.get(first_id)
        ids = [self._child(path) for path in paths[1:]]
        self.assertEqual({row["id"] for row in self.store.list_snapshots()}, set(ids))
        self.assertEqual(len(list(self.store.root.glob("snapshot-slot-*.json"))), 3)
        self.assertEqual({p.stem for p in self.store.root.glob("snapshot-*.mcproj")},
                         {"snapshot-" + snapshot_id for snapshot_id in ids})
        destination = self.folder / "attempt.mcproj"
        with self.assertRaises(ProjectError):
            self.session.restore_recovery_snapshot(selected, destination)
        self.assertFalse(destination.exists())

    def test_failed_restore_publication_leaves_snapshot_and_finalization_error_keeps_success(self):
        original, _ = self._fixture()
        snapshot_id = self._child(original)
        selected = self.store.get(snapshot_id)
        destination = self.folder / "copy.mcproj"
        with patch("meteorcraft_ui.application.session._publish_new", side_effect=OSError("publication failed")):
            with self.assertRaisesRegex(ProjectError, "publication failed"):
                self.session.restore_recovery_snapshot(selected, destination)
        self.assertFalse(destination.exists())
        self.assertEqual(self.store.list_snapshots()[0]["id"], snapshot_id)
        selected = self.store.get(snapshot_id)
        write = RecoveryStore._write_slot

        def write_until_published(store, path, row):
            if row["retired"]:
                raise OSError("retirement marker unavailable")
            return write(store, path, row)

        with patch.object(RecoveryStore, "_write_slot", write_until_published):
            self.session.restore_recovery_snapshot(selected, destination)
        self.assertEqual(self.session.path, destination)
        self.assertTrue(destination.is_file())
        self.assertEqual(self.store.list_snapshots(), [])

    def test_external_edit_blocks_replacement_snapshot_and_missing_source_is_named(self):
        original, photo = self._fixture()
        snapshot_id = self._child(original)
        self.session.open(original)
        self.session.set_last_page("settings")
        original.write_bytes(original.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "原工程已变化"):
            self.store.write(self.session.capture_recovery_snapshot())
        with self.assertRaisesRegex(ProjectError, "其他程序修改"):
            self.session.save()
        row, = self.store.list_snapshots()
        self.assertEqual(row["id"], snapshot_id)
        self.assertTrue(row["can_restore"])
        self.assertIn("原工程已变化", row["message"])
        photo.rename(photo.with_suffix(".missing"))
        row, = self.store.list_snapshots()
        self.assertFalse(row["can_restore"])
        self.assertIn(str(photo), row["message"])

    @unittest.skipUnless(os.name == "nt", "Windows process creation identity")
    def test_recycled_pid_does_not_hide_a_crashed_session(self):
        original, _ = self._fixture()
        snapshot_id = self._child(original)
        row = self.store.get(snapshot_id)
        self.assertIsInstance(row["owner_created"], int)
        with patch.object(self.store, "_alive", return_value=True), patch(
            "meteorcraft_ui.application.recovery._process_created", return_value=row["owner_created"] + 1,
        ):
            self.assertTrue(self.store.list_snapshots()[0]["can_restore"])
            self.assertEqual(self.store.get(snapshot_id)["id"], snapshot_id)

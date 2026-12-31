"""Stage 8.3. Run with desktop, 1.3.1 and its src on PYTHONPATH.
REAL_METEOR_DOC optionally supplies a read-only DSC05612 worker result.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from meteorcraft_ui.application.manual import validate_polygon
from meteor_guard import checked_polygon, validate_selections
from processing_view import ProcessingView
from workbench import ProcessingWindow
import meteor_edit
import processing_worker as worker
import real_meteor
import sphere_alignment


VALID = [[1, 1], [20, 1], [20, 8], [1, 8]]
INVALID = [
    [[1, 1], [20, 9], [1, 9], [18, 1]],  # self-intersection with non-zero signed area
    [[1, 1], [2, 2], [3, 3]],
    VALID + [[1, 1]],
    [[0, 0], [3, 0], [1, 0], [3, 4]],
    [[0, 0], [1, 0], [1, 1]],
    [[0, 0], [1, 0], [1, float("nan")]],
    [[0, 0], [21, 0], [1, 1]],
    VALID[:2],
]


def photo():
    return dict(id="frame", role="meteor", enabled=True, path="source.tif",
                width=21, height=80, candidates=[])


def host_for(row):
    canvas = SimpleNamespace(points=[], source_valid=lambda: True, file_path=None)
    host = SimpleNamespace(current=row, candidate=0, page=3, canvas=canvas,
                           task=None, doc={"photos": [row]}, tool="manual",
                           checkpoint=Mock(), notice=Mock(), refresh=Mock())
    canvas.host = host
    host.manual = lambda points: ProcessingWindow.manual(host, points)
    host.stop_tools = Mock(side_effect=canvas.points.clear)
    return host


class Selections(unittest.TestCase):
    def test_close_and_edit(self):
        h = host_for(photo())
        for polygon in INVALID:
            with self.subTest(polygon=polygon):
                with self.assertRaises(ValueError):
                    validate_polygon(polygon, (21, 80))
                with self.assertRaises(ValueError):
                    checked_polygon(h.current, polygon)
                h.canvas.points[:] = polygon
                ProcessingView.finish_poly(h.canvas)
                self.assertEqual(h.canvas.points, polygon)
                self.assertFalse(h.current["candidates"])
                self.assertTrue(h.notice.called)
                h.checkpoint.assert_not_called()
        h.canvas.points[:] = VALID
        ProcessingView.finish_poly(h.canvas)
        self.assertFalse(h.canvas.points)
        self.assertEqual(h.current["candidates"][0]["polygon"], validate_polygon(VALID, (21, 80)))
        h.checkpoint.assert_called_once()
        item = h.current["candidates"][0]
        h.tool = "trajectory"
        h.trajectory = meteor_edit.Edit("frame", item["id"], INVALID[0], [0, 0], [], [0, 0])
        meteor_edit.apply(h)
        self.assertEqual(h.trajectory.polygon, INVALID[0])
        self.assertEqual(item["polygon"], VALID)
        h.checkpoint.assert_called_once()

    def test_legacy_document_repair(self):
        row = photo()
        doc = dict(photos=[row])
        item = dict(id="bad", state=1, edited=True, polygon=INVALID[0])
        row["candidates"].append(item)
        with self.assertRaisesRegex(ValueError, "source.tif.*候选 1"):
            validate_selections(doc)
        with self.assertRaisesRegex(ValueError, "候选 1"):
            worker.merge(doc, None)
        item["state"] = 2
        validate_selections(doc)
        item["state"] = 1
        row["enabled"] = False
        validate_selections(doc)
        row["enabled"] = True
        item["polygon"] = VALID
        validate_selections(doc)

    def test_draft_navigation(self):
        h = host_for(photo())
        h.canvas.points[:] = VALID[:3]
        for name, args in [("go", (0,)), ("go", (4,)), ("mode", (2,)), ("choose", (1,)),
                           ("manual_mode", ()), ("submit", ("detect",)), ("undo", ()),
                           ("save_project", ()), ("reset_layout", ()), ("advance", (1,)),
                           ("toggle_blink", ()), ("toggle", ("mask",)), ("confirm_leave", ())]:
            with self.subTest(action=name):
                h.notice.reset_mock()
                getattr(ProcessingWindow, name)(h, *args)
                h.notice.assert_called_once()
                h.stop_tools.assert_not_called()
                self.assertEqual(h.page, 3)
                self.assertEqual(h.canvas.points, VALID[:3])

    def test_automatic_choice(self):
        row = photo()
        row.update(alignment={"method":"sphere","manual":True})
        h = host_for(row)
        h.submit = Mock()
        buttons = real_meteor.QMessageBox.StandardButton
        for choice in (buttons.Yes, buttons.No, buttons.Cancel):
            h.submit.reset_mock()
            with patch.object(real_meteor.QMessageBox, "question", return_value=choice) as question:
                real_meteor._automatic_sphere(h)
            self.assertEqual(question.call_args.args[-1], buttons.No)
            if choice == buttons.Cancel:
                h.submit.assert_not_called()
            else:
                h.submit.assert_called_once_with("sphere", replace_manual=choice == buttons.Yes)

    def test_geometry_precedes_rank(self):
        row = photo()
        other = [[x, y+20] for x, y in VALID]
        shifted = [[x, y+40] for x, y in VALID]
        previous = [[x, y+60] for x, y in VALID]
        hand = dict(id="1", polygon=VALID, state=1, edited=True, original_polygon=previous)
        reviewed = dict(id="2", polygon=other, state=2)
        row["candidates"] = [hand, reviewed]
        found = [dict(id=str(i), polygon=p) for i, p in enumerate(
                 [shifted, other, VALID, previous], 1)]
        result = worker._reconcile_candidates(row, found)
        self.assertEqual(len(result), 3)
        self.assertEqual(len({item["id"] for item in result}), 3)
        self.assertEqual(result[0]["state"], 0)
        self.assertIs(result[-1], hand)
        self.assertIs(result[1], reviewed)
        row["candidates"] = result
        self.assertEqual(result, worker._reconcile_candidates(row, found))
        reordered = [dict(id="1", polygon=other), dict(id="2", polygon=shifted)]
        moved = worker._reconcile_candidates(row, reordered)
        self.assertIs(moved[0], reviewed)
        self.assertIs(moved[1], result[0])

    def test_changed_source_rejected_before_and_after_detection(self):
        row = photo()
        doc = dict(photos=[row])
        with patch.object(worker, "selected", return_value=[row]), patch.object(worker, "progress"), \
             patch("meteor_align.meteor_detect.detect", return_value={"label":"ok", "candidates":[]}) as find:
            with patch.object(worker, "verify", side_effect=ValueError("stale")):
                with self.assertRaisesRegex(ValueError, "stale"):
                    worker.detect(doc, None)
                find.assert_not_called()
            with patch.object(worker, "verify", side_effect=[Path(row["path"]), ValueError("changed")]):
                with self.assertRaisesRegex(ValueError, "changed"):
                    worker.detect(doc, None)
                find.assert_called_once()
            self.assertEqual(row, photo())

    def test_icrs_protection(self):
        row = photo()
        row.update(stamp=["frame"], alignment=dict(source=["frame"], target=["target"],
                   method="icrs", manual=True, reference=["ref"], camera={"id":"manual"}))
        doc = dict(photos=[row], base=dict(stamp=["target"], astrometry={"stamp":["ref"]}), ha=None)
        ctx = SimpleNamespace(verify=lambda r: Path("fixture.tif"), progress=Mock(),
                              selected=lambda doc, role: doc["photos"])
        before = deepcopy(doc)
        with patch("meteor_icrs.bound", return_value=(None, {"stamp":["ref"]})), \
             patch("meteor_icrs.auto", side_effect=ValueError("controlled")) as auto:
            sphere_alignment.align(doc, ctx)
            auto.assert_not_called()
            with self.assertRaisesRegex(ValueError, "保留原手工定位"):
                sphere_alignment.align(doc, ctx, replace_manual=True)
            auto.assert_called_once()
        self.assertEqual(doc, before)


@unittest.skipUnless(os.getenv("REAL_METEOR_DOC"), "set REAL_METEOR_DOC to a real Geminids result")
class Geminids(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(Path(os.environ["REAL_METEOR_DOC"]).read_bytes())
        self.row = next(p for p in self.doc["photos"] if p["role"] == "meteor")
        worker.verify(self.row)
        self.progress = patch.object(worker, "progress")
        self.progress.start()
        self.addCleanup(self.progress.stop)

    def test_redetection(self):
        item = self.row["candidates"][0]
        item.update(manual=True, id="manual", state=1)
        worker.detect(self.doc, None)
        self.assertEqual([(c["id"], c["state"]) for c in self.row["candidates"]], [("manual", 1)])
        self.assertEqual(item["projection"]["canvas_status"], "inside")
        worker.verify(self.row)

    def test_real_pairs_and_rollback(self):
        row = self.row
        points = row["alignment"]["model"]["holdout"]
        row["pairs"] = [dict(source=p["source"], target=p["target"]) for p in points]
        sphere_alignment.manual(self.doc, worker, row["id"])
        self.assertTrue(row["alignment"]["manual"])
        before = deepcopy(self.doc)
        with patch.object(sphere_alignment.external_panorama, "solve", side_effect=ValueError("controlled")) as solve:
            worker.extended("sphere", self.doc, None)
            solve.assert_not_called()
            with self.assertRaisesRegex(ValueError, "保留原手工定位"):
                worker.extended("sphere", self.doc, None, replace_manual=True)
            solve.assert_called_once()
        self.assertEqual(self.doc, before)
        worker.verify(row)


if __name__ == "__main__":
    unittest.main()

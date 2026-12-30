"""Exercise continuous candidate review with real Qt controls and a TIFF crop."""
import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtWidgets as W
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.relative_tools import StitchReviewDialog


class ContinuousReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", ".cache/continuous-review-tests"))
        cache.mkdir(parents=True, exist_ok=True)
        folder = TemporaryDirectory(dir=cache)
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "source.tif"
        pixels = np.zeros((64, 64, 3), np.uint8)
        tifffile.imwrite(path, pixels, photometric="rgb")
        backend = SimpleNamespace(project=SimpleNamespace(
            read_preview=lambda _: (pixels, (64, 64)), display_rgb=lambda image: image))
        self.sources = {}
        for key, names in (("A", ("1", "2")), ("B", ("1",))):
            rows = [dict(id=name, source=[[5, 5], [21, 5], [21, 8], [5, 8]]) for name in names]
            self.sources[key] = dict(id=key, path=str(path), metrics=dict(holdout_stars=12, holdout_p95_px=1),
                                     stitch_alignment=dict(camera=dict(size=[64, 64]), holdout=[], candidates=rows))

        def commit(key, rows):
            self.sources[key]["stitch_alignment"]["candidates"] = deepcopy(rows)

        def state():
            pending = [(k, r["id"]) for k, s in self.sources.items() for r in s["stitch_alignment"]["candidates"]
                       if r.get("decision", "pending") == "pending"]
            return pending, [], [], [], 0

        self.commit = Mock(side_effect=commit)
        self.dialog = StitchReviewDialog(None, backend, path, ("A", "2"), self.sources.__getitem__, self.commit, state)
        self.dialog.show()
        self.addCleanup(self.dialog.close)

    def test_stored_status_follows_the_selected_language(self):
        from PyQt5.QtGui import QImage
        from meteorcraft_ui.ui.relative_tools import _StitchReviewPhoto
        source = deepcopy(self.sources["B"])
        source["stitch_alignment"]["candidates"][0]["local_status"] = "附近有核对星"
        for code, text in (("zh", "附近有核对星"), ("en", "Held-out stars nearby")):
            with self.subTest(code), patch.dict(os.environ, METEOR_LANG=code):
                page = _StitchReviewPhoto(source, "1", QImage(64, 64, QImage.Format_RGB888), (64, 64))
                self.addCleanup(page.close)
                self.assertIn(f"1 · {text}", [item.text() for item in page.findChildren(W.QLabel)])

    def test_visit_order_dirty_back_and_finish(self):
        d = self.dialog
        self.assertFalse(d.previous.isEnabled())
        self.assertEqual(d.primary.text(), "应用并检查下一条")
        d.editor.handles[0].setPos(d.editor.handles[0].x() + 1, d.editor.handles[0].y())
        d.editor.decide("accepted")
        outline = deepcopy(d.editor.rows[1]["outline"])
        d.primary.click()
        self.assertEqual(d.target, ("A", "1"))
        d.editor.decide("rejected")
        for answer in (W.QMessageBox.Cancel, W.QMessageBox.Discard):
            with patch.object(W.QMessageBox, "exec_", return_value=answer):
                d.previous.click()
            if answer == W.QMessageBox.Cancel:
                self.assertEqual(d.target, ("A", "1"))
                self.assertEqual(d.editor.rows[0]["decision"], "rejected")
        self.assertEqual(self.commit.call_count, 1)
        self.assertEqual(d.target, ("A", "2"))
        self.assertEqual(d.editor.rows[1]["decision"], "accepted")
        self.assertEqual(d.editor.rows[1]["outline"], outline)
        self.assertNotIn("decision", d.editor.rows[0])
        d.primary.click()
        d.editor.decide("rejected")
        d.primary.click()
        self.assertEqual(d.target, ("B", "1"))
        self.assertEqual(d.primary.text(), "应用并完成检查")
        d.primary.click()
        self.assertTrue(d.isVisible())
        self.assertIn("仍待确认", d.message.text())
        d.editor.decide("accepted")
        d.primary.click()
        self.assertEqual(d.result(), W.QDialog.Accepted)
        self.assertTrue(d.group_complete)

    def test_failed_commit_stays_on_current_edit_and_can_retry(self):
        d = self.dialog
        persist = self.commit.side_effect
        self.commit.side_effect = ValueError("工程已变化")
        d.editor.decide("accepted")
        d.primary.click()
        self.assertTrue(d.isVisible())
        self.assertEqual(d.target, ("A", "2"))
        self.assertEqual(d.editor.rows[1]["decision"], "accepted")
        self.assertNotIn("decision", self.sources["A"]["stitch_alignment"]["candidates"][1])
        self.assertFalse(d.previous.isEnabled())
        self.assertIn("工程已变化", d.message.text())
        self.commit.side_effect = persist
        d.primary.click()
        self.assertEqual(d.target, ("A", "1"))

    def test_pending_or_edited_candidate_cannot_advance_with_other_work(self):
        d = self.dialog
        d.primary.click()
        self.assertEqual(d.target, ("A", "2"))
        self.assertFalse(d.previous.isEnabled())
        self.assertIn("仍待确认", d.message.text())
        self.commit.assert_not_called()
        d.editor.decide("accepted")
        d.primary.click()
        self.assertEqual(d.target, ("A", "1"))
        d.editor.decide("rejected")
        handle = d.editor.handles[0]
        handle.setPos(handle.x() + 1, handle.y())
        outline = deepcopy(d.editor.rows[0]["outline"])
        d.primary.click()
        self.assertEqual(d.target, ("A", "1"))
        self.assertEqual(d.editor.rows[0]["outline"], outline)
        self.assertEqual(d.editor.rows[0]["decision"], "pending")
        self.assertEqual(self.commit.call_count, 1)
        d.editor.decide("rejected")
        d.primary.click()
        self.assertEqual(d.target, ("B", "1"))

    def test_postcommit_queue_still_contains_current_candidate(self):
        d = self.dialog
        self.commit.side_effect = None
        d.editor.decide("accepted")
        d.primary.click()
        self.commit.assert_called_once()
        self.assertEqual(d.target, ("A", "2"))
        self.assertIn("仍待确认", d.message.text())
        self.assertFalse(d.previous.isEnabled())

    def test_resume_mid_photo_checks_later_then_earlier_pending_before_switch(self):
        d = self.dialog
        rows = self.sources["A"]["stitch_alignment"]["candidates"]
        rows.append(dict(deepcopy(rows[0]), id="3"))
        d._load(("A", "2"))
        for decision, expected in (("accepted", ("A", "3")), ("rejected", ("A", "1")),
                                   ("accepted", ("B", "1"))):
            d.editor.decide(decision)
            d.primary.click()
            self.assertEqual(d.target, expected)
        self.assertEqual([row["decision"] for row in self.sources["A"]["stitch_alignment"]["candidates"]],
                         ["accepted", "accepted", "rejected"])

    def test_rechecks_group_after_commit_and_counts_dropdown_visits(self):
        d = self.dialog
        d.editor.choice.setCurrentText("1")
        self.sources["A"]["stitch_alignment"]["candidates"][0]["decision"] = "rejected"
        self.sources["B"]["stitch_alignment"]["candidates"][0]["decision"] = "rejected"
        d.previous.click()
        self.assertEqual(d.target, ("A", "2"))
        self.assertEqual(d.primary.text(), "应用并完成检查")
        d.editor.decide("accepted")
        persist = self.commit.side_effect

        def add_pending(key, rows):
            persist(key, rows)
            self.sources["B"]["stitch_alignment"]["candidates"][0]["decision"] = "pending"

        self.commit.side_effect = add_pending
        d.primary.click()
        self.assertTrue(d.isVisible())
        self.assertEqual(d.target, ("B", "1"))

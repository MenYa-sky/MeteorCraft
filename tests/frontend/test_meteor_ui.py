"""Exercise the MeteorCraft meteor workflow widgets with real Qt images."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from unittest.mock import patch

from PyQt6.QtCore import QCoreApplication, QEvent, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow


def source(source_id):
    return {"id": source_id, "path": f"F:/Images/{source_id}.tif", "usage": "meteor"}


def candidate(status="pending", applied=False):
    polygon = [[100, 50], [300, 50], [300, 150], [100, 150]]
    return {"id": "c1", "status": status, "applied": applied, "length_px": 200,
            "polygon": polygon, "mapped_polygon": polygon}


class MeteorUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.window = MainWindow()
        self.window.show_project("流星", "meteor-ui-test.mcproj", False, page="meteors")
        self.window.show()
        self.page = self.window._meteors
        self.app.processEvents()

    def tearDown(self):
        self.page.working = False
        self.page.dialog.reject()
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_stepper_boundaries_and_programmatic_navigation_transfer_focus(self):
        window, page = self.window, self.page
        window.set_materials({"sources": [source("a"), source("b")]})
        window.activateWindow()
        for button in (page.stepper.next, page.stepper.previous):
            button.setFocus(Qt.FocusReason.TabFocusReason)
            self.assertTrue(button.hasFocus())
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            self.assertFalse(button.isEnabled())
            self.assertTrue(page.canvas.hasFocus())
            self.assertEqual(page.stepper.filename.text(), f"{page.source_id}.tif")
            self.assertEqual(page.stepper.position.text(), "2 / 2" if page.source_id == "b" else "1 / 2")
        QTest.keyClick(page.canvas, Qt.Key.Key_F)
        self.assertTrue(page.expanded)
        QTest.keyClick(page.canvas, Qt.Key.Key_F)
        self.assertFalse(page.expanded)
        QTest.keyClick(page.canvas, Qt.Key.Key_F)
        QTest.keyClick(page.canvas, Qt.Key.Key_Escape)
        self.assertFalse(page.expanded)
        self.assertTrue(page.inspector.isAncestorOf(page.reference_button))
        for key in ("panorama", "ha", "meteors", "export"):
            previous = window._nav_buttons[window.current_page]
            previous.setFocus(Qt.FocusReason.TabFocusReason)
            self.assertTrue(previous.hasFocus())
            window._navigate(key)
            self.assertFalse(previous.hasFocus())
            self.assertFalse(previous.property("keyboardFocus"))
            self.assertTrue(window._nav_buttons[key].isChecked())

    def test_sky_mask_import_and_retry_without_manual_correction(self):
        from types import SimpleNamespace
        from PyQt6.QtWidgets import QPushButton
        from meteorcraft_ui.sky_mask_controller import SkyMasks
        p = self.page
        masks = SimpleNamespace(page=p)
        SkyMasks.status(masks, "")
        self.assertFalse(p.sky_actions.isVisible())
        self.assertTrue(p.sky_mask_button.isHidden())
        with patch(
            "meteorcraft_ui.ui.meteors.reference_for", return_value="base.tif"
        ):
            p.set_project({"meteorcraft_ui": {"selected_reference": {"flavor": "desktop_stitch"}}})
        self.assertTrue(p.sky_mask_button.isVisible())
        self.assertIsNone(p.sky_mask_button.menu())
        self.assertFalse(any(button.text() == "更多工具" for button in p.findChildren(QPushButton)))
        clicks = QSignalSpy(p.sky_mask_button.clicked)
        p.sky_mask_button.click()
        self.assertEqual(len(clicks), 1)
        SkyMasks.status(masks, "生成失败", failed=True)
        self.assertEqual(p.sky_status.text(), "生成失败")
        self.assertTrue(p.sky_retry_button.isVisible())
        self.assertTrue(p.sky_mask_button.isVisible())
        self.assertFalse(any("修正遮罩" in button.text() for button in p.findChildren(QPushButton)))
        SkyMasks.status(masks, "")
        self.assertFalse(p.sky_actions.isVisible())

    def test_retry_sky_mask_resumes_only_requested_preview(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from meteorcraft_ui.sky_mask_controller import SkyMasks
        for requested in (False, True):
            key = object()
            masks = SimpleNamespace(current_key=lambda: key, failed=key, worker=None,
                                    page=SimpleNamespace(view="source"),
                                    controller=SimpleNamespace(busy=False), requested=None,
                                    failed_preview=key if requested else None, refresh=Mock())
            SkyMasks.retry(masks)
            SkyMasks.retry(masks)
            masks.refresh.assert_called_once_with()
            self.assertIs(masks.requested, key if requested else None)

    def test_matching_mask_resumes_failed_composite_once_and_ignores_stale_or_cancelled(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from meteorcraft_ui.sky_mask_controller import SkyMasks
        a = source("photo")
        a["stitch_alignment"] = {"candidates":[dict(id="trail",decision="accepted")]}
        key = object()
        masks = SimpleNamespace(current_key=lambda:key,ready=True,requested=None,
                                reference=SimpleNamespace(window=self.window),page=self.page)
        with patch("meteorcraft_ui.ui.meteors.reference_for",return_value="base.tif"):
            self.window.set_materials(dict(sources=[a],meteorcraft_ui={"selected_reference":{"flavor":"desktop_stitch"}}))
            self.page.show_composite()
            self.app.processEvents()
            self.page.set_preview(None,dict(source_id="photo",candidate_id="",view="composite",state="failed"))
            requests = QSignalSpy(self.page.preview_requested)
            SkyMasks.resume_preview(masks,key)
            masks.requested = key
            SkyMasks.resume_preview(masks,object())
            self.app.processEvents()
            self.assertEqual(len(requests),0)
            SkyMasks.resume_preview(masks,key)
            SkyMasks.resume_preview(masks,key)
            self.app.processEvents()
            self.assertEqual(list(requests),[["photo","","composite"]])

    def test_responsive_inspectors_leave_room_for_preview(self):
        for width in (1600, 1280, 1100, 960, 880, 720):
            self.window.resize(width, 550 if width == 720 else 800)
            for page in ("panorama", "meteors", "export", "materials"):
                with self.subTest(width=width, page=page):
                    self.window._navigate(page)
                    self.app.processEvents()
                    stage = self.window._stage_pages
                    inspector = self.window._inspector
                    self.assertTrue(stage.isVisible())
                    self.assertGreaterEqual(stage.width(), 360)
                    self.assertEqual(inspector.isVisible(), width >= 880)
                    if width >= 880:
                        self.assertEqual(inspector.width(), min(320, max(216, round(width * .21))))
                    else:
                        self.window._drawer_button.click()
                        self.assertTrue(inspector.isVisible())
                        self.assertFalse(stage.isVisible())

    def test_review_dialog_leaves_room_for_canvas_at_minimum_width(self):
        dialog = self.page.dialog
        dialog.show()
        for width in (1280, 1080, 800, 680):
            dialog.resize(width, 550)
            self.app.processEvents()
            with self.subTest(width=width):
                self.assertEqual(dialog.width(), width)
                self.assertEqual(dialog.list_panel.width(), min(230, max(156, round(width * .19))))
                self.assertEqual(dialog.context.width(), min(264, max(184, round(width * .22))))
                self.assertGreaterEqual(dialog.canvas.width(), 290)

    def test_both_group_canvases_report_missing_adopted_detail(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from PyQt6.QtCore import QObject
        from meteorcraft_ui.meteors import MeteorController
        owner = QObject()
        owner.window = self.window
        owner.session = SimpleNamespace()
        controller = MeteorController(owner)
        with patch("meteor_align.meteor_viewport.MeteorViewportSource", side_effect=ValueError("无匹配接缝")):
            controller._bind_detail({})
        for detail, canvas in ((controller.detail, self.page.canvas),
                               (controller.dialog_detail, self.page.dialog.canvas)):
            self.assertIs(detail.view, canvas.image)
            self.assertIn("缺少匹配接缝", canvas.detail_notice.text())
            self.assertIsNone(detail.snapshot())
            detail.stop()

    def snapshot(self, *, state="ready", base=True, adopt=False, decision="pending", applied=False):
        ids = ("photo", "empty", "read", "locate", "detect")
        self.window.set_materials({
            "sources": [source(source_id) for source_id in ids],
            "meteorcraft_ui": {"meteor_review": {
                "status": state, "valid_base": base, "can_detect": base, "can_adopt": adopt,
                "frames": {
                    "photo": {"status": "candidates", "expansion_px": 20,
                              "candidates": [candidate(decision, applied)]},
                    "empty": {"status": "none"},
                    "read": {"status": "failed", "failure_stage": "read"},
                    "locate": {"status": "candidates", "alignment_error": "定位详情"},
                    "detect": {"status": "failed"},
                } if state else {},
            }},
        })
        self.app.processEvents()

    def show_image(self, view="source", source_id="photo", candidate_id="c1"):
        preview = QImage(200, 100, QImage.Format.Format_RGB888)
        preview.fill(Qt.GlobalColor.gray)
        self.window.set_meteor_preview(preview, {"source_id": source_id, "candidate_id": candidate_id,
                                                "view": view, "source_size": [1000, 500]})
        self.app.processEvents()

    def test_candidate_totals_follow_visible_photo_rows(self):
        first, second = source("first"), source("second")
        first["stitch_alignment"] = {"candidates": [{"decision": "accepted"}]}
        second["stitch_alignment"] = {"candidates": [{"decision": "rejected"}, {}]}
        frames = {"removed": {"candidates": [candidate()]}}
        project = {"sources": [first, second], "meteorcraft_ui": {"meteor_review": {"frames": frames}}}
        self.window.set_materials(project)
        self.assertEqual(self.page.dialog.counts.text(), "2 张 · 候选 3\n保留 1 · 排除 1 · 待定 1")

        frames["second"] = {"status": "candidates", "candidates": [candidate("accepted")]}
        self.window.set_materials(project)
        self.assertEqual(self.page.dialog.counts.text(), "2 张 · 候选 2\n保留 2 · 排除 0 · 待定 0")

    def test_stitch_candidates_show_edited_outline_and_finished_decisions(self):
        from unittest.mock import patch
        import json

        polygon = candidate()["polygon"]
        edited = [[120, 50], [300, 50], [300, 150], [120, 150]]
        first = source("first")
        first["stitch_alignment"] = {"candidates": [
            {"id": "a", "source": polygon, "outline": edited, "decision": "accepted"},
            {"id": "b", "source": polygon, "decision": "pending"},
        ]}
        project = {"sources": [first, source("second")], "meteorcraft_ui": {
            "selected_reference": {"flavor": "desktop_stitch"}}}
        with patch("meteorcraft_ui.ui.meteors.reference_for", return_value="base.tif"):
            self.window.set_materials(project)
            self.page.select("first", "b")
            self.show_image(source_id="first", candidate_id="")
            self.assertEqual(len(self.page.dialog.canvas.image._outlines), 2)
            self.assertEqual(self.page._info["candidates"][0]["polygon"], edited)
            self.assertIn("待确认 1", self.page.dialog._tree_items["first", ""].text(0))
            first["stitch_alignment"]["candidates"][1]["decision"] = "rejected"
            self.page.select("second")
            self.window.set_materials(json.loads(json.dumps(project)))
            self.page.select("first", "b")
            self.assertIn("已检查", self.page.dialog._tree_items["first", ""].text(0))
            self.assertIn("保留 1 · 排除 1 · 待定 0", self.page.dialog.counts.text())
            self.assertEqual(self.page._info["candidates"][0]["polygon"], edited)
            request = QSignalSpy(self.page.stitch_review_requested)
            self.page.review_current_stitch()
            self.assertEqual(list(request[0]), ["first", "b"])
            self.page.view_buttons["composite"].click()
            self.assertEqual(self.page.view, "composite")
            controls = (self.page.stepper.previous, self.page.stepper.position, self.page.stepper.next)
            self.assertTrue(self.page.stepper.isHidden())
            key = self.page._preview_key()
            selected = self.page.source_id
            self.page.step_photo(1)
            self.assertEqual(self.page._preview_key(), key)
            self.assertEqual(self.page.source_id, selected)
            self.page.set_view("source")
            self.assertTrue(all(control.isVisible() for control in controls))
            self.page.stepper.next.click()
            self.assertNotEqual(self.page.source_id, selected)
            self.page.show_composite()
            self.assertTrue(self.page.stepper.isHidden())
            first["stitch_alignment"]["candidates"][0]["decision"] = "rejected"
            self.window.set_materials(json.loads(json.dumps(project)))
            self.assertEqual(self.page.view, "composite")
            self.assertNotEqual(self.page._preview_key(), key)

    def test_generated_group_guidance_requires_latest_successful_preview(self):
        from copy import deepcopy
        from unittest.mock import patch
        a, b = source("first"), source("second")
        for row, decision in ((a, "accepted"), (b, "pending")):
            row["stitch_alignment"] = {"candidates": [dict(id="trail", decision=decision)]}
        project = dict(sources=[a, b], meteorcraft_ui=dict(selected_reference=dict(flavor="desktop_stitch")))
        edit = QSignalSpy(self.page.stitch_review_requested)
        navigation = QSignalSpy(self.page.navigate_requested)
        action = self.page.inspector.action
        with patch("meteorcraft_ui.ui.meteors.reference_for", return_value="base.tif"):
            self.window.set_materials(deepcopy(project))
            self.page.select("first")
            self.assertEqual(action.text(), "检查下一条待确认")
            self.assertIn("整组剩余 1", self.page.inspector.action_hint.text())
            action.click()
            self.assertEqual(list(edit[0]), ["second", "trail"])
            self.assertEqual(self.page.source_id, "second")
            b["stitch_alignment"]["candidates"][0]["decision"] = "rejected"
            b.update(status="待处理",error="落点已失效",stitch_migration_error="落点已失效")
            self.window.set_materials(deepcopy(project))
            self.assertEqual(action.text(), "查看整组合成预览")
            action.click()
            self.assertFalse(action.isEnabled())
            record = dict(source_id="first", candidate_id="", view="composite", state="completed")
            image = QImage(12, 12, QImage.Format.Format_RGB32)
            image.fill(Qt.GlobalColor.gray)
            self.page.set_preview(image, record)
            self.assertEqual(action.text(), "前往检查与导出")
            action.click()
            self.assertEqual(list(navigation[0]), ["export"])
            a["stitch_alignment"]["candidates"][0]["outline"] = [[0,0],[1,0],[1,1]]
            self.window.set_materials(deepcopy(project))
            self.assertNotEqual(action.text(), "前往检查与导出")
            self.page.set_preview(None, dict(record, state="failed", message="读取失败"))
            self.assertEqual(action.text(), "重试整组合成预览")
            self.page.reset()
            self.window.set_materials(deepcopy(project))
            self.assertEqual(action.text(), "查看整组合成预览")
            a["stitch_alignment"]["candidates"][0]["decision"] = "rejected"
            self.window.set_materials(deepcopy(project))
            self.assertEqual(action.text(), "返回检查流星选区")
            project["sources"].append(source("new"))
            self.window.set_materials(deepcopy(project))
            self.assertEqual(action.text(), "对齐星点并检测流星")
            project["sources"][-1].update(status="待处理", error="星点不足")
            self.window.set_materials(deepcopy(project))
            self.assertEqual(action.text(), "重试失败照片")
            self.assertIn("对齐失败 1 张", self.page.inspector.action_hint.text())
            alignment = QSignalSpy(self.page.alignment_requested)
            action.click()
            self.assertEqual(len(alignment), 1)
            project["sources"][-1]["stitch_migration_error"] = "旧定位无法复用"
            self.window.set_materials(deepcopy(project))
            self.assertEqual(action.text(), "需处理旧底图定位")
            self.assertFalse(action.isEnabled())


    def test_partial_composite_does_not_unlock_export_after_last_decision(self):
        from copy import deepcopy
        from unittest.mock import patch
        photo = source("last")
        rows = [dict(id="one", decision="accepted"), dict(id="two", decision="pending")]
        photo["stitch_alignment"] = dict(candidates=rows)
        project = dict(sources=[photo], meteorcraft_ui=dict(selected_reference=dict(flavor="desktop_stitch")))
        image = QImage(4, 4, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.gray)
        record = dict(source_id="last", candidate_id="", view="composite", state="completed")
        with patch("meteorcraft_ui.ui.meteors.reference_for", return_value="base"):
            self.window.set_materials(deepcopy(project))
            self.page.show_composite()
            self.page.set_preview(image, record)
            self.assertEqual(self.page.action_state()[0], "检查下一条待确认")
            rows[1]["decision"] = "rejected"
            self.window.set_materials(deepcopy(project))
            self.assertFalse(self.page.inspector.action.isEnabled())
            self.page.set_preview(image, record)
            self.assertEqual(self.page.action_state()[0], "前往检查与导出")
            project["meteorcraft_ui"]["selected_reference"]["image_signature"] = ["other", 1, 2]
            self.window.set_materials(deepcopy(project))
            self.assertFalse(self.page.inspector.action.isEnabled())

    def test_missing_reference_and_running_cancel_state(self):
        detected = QSignalSpy(self.window.meteor_detect_requested)
        cancelled = QSignalSpy(self.window.cancel_processing_requested)
        self.snapshot(state="", base=False)
        self.assertTrue(self.page.inspector.action.isEnabled())
        self.assertTrue(self.page.reference_button.isHidden())
        self.assertEqual(self.page.inspector.action.text(), "前往全景底图")
        self.snapshot(state="")
        self.page.inspector.action.click()
        self.assertEqual(len(detected), 1)
        dialog = self.page.dialog
        self.assertTrue(dialog.isModal())
        self.assertTrue(dialog.isVisible())
        self.window.set_processing_state(True, 2, 5, "正在处理第 2 张")
        self.assertEqual(self.window.progress_overlay.total_progress.value(), 2)
        self.assertEqual(dialog.status.text(), "正在处理第 2 张")
        dialog.reject()
        self.assertTrue(dialog.isVisible())
        dialog.stop.click()
        self.assertEqual(len(cancelled), 1)
        self.window.set_processing_state(True, 2, 5, "正在停止", stopping=True)
        self.assertFalse(dialog.stop.isEnabled())
        self.window.set_processing_state(False)
        self.window.set_meteor_task_result({"kind": "meteor_detect", "state": "cancelled", "message": "已取消"})
        self.assertEqual(dialog.status.text(), "已取消")
        self.assertTrue(dialog.close_button.isEnabled())

    def test_review_decisions_adoption_and_frame_status_are_distinct(self):
        self.snapshot()
        self.page.open_review()
        dialog = self.page.dialog
        self.assertEqual([dialog.tree.topLevelItem(i).text(0).split(" · ")[1] for i in range(5)],
                         ["候选 1", "未发现候选", "读取失败", "定位失败", "检测失败"])
        self.page.select("photo", "c1")
        self.assertEqual(dialog.inspector.heading.text(), "亮轨迹候选 #1")
        self.assertEqual(dialog.inspector.length.text(), "长度 200 px")
        decided = QSignalSpy(self.window.meteor_decision_requested)
        adopted = QSignalSpy(self.window.meteor_adopt_requested)
        batches = QSignalSpy(self.window.meteor_batch_decision_requested)
        parameters = QSignalSpy(self.window.meteor_parameters_requested)
        dialog.inspector.decisions["accepted"].click()
        dialog.rejected.click()
        dialog.inspector.fields["expansion_px"].setValue(24)
        self.assertEqual(list(decided), [["photo", "c1", "accepted"]])
        self.assertEqual(list(batches), [["", "rejected"]])
        self.assertEqual(list(parameters), [["photo", {"expansion_px": 24}]])
        self.assertFalse(dialog.inspector.action.isEnabled())
        self.assertEqual(len(adopted), 0)
        self.snapshot(adopt=True, decision="accepted")
        dialog.inspector.action.click()
        self.assertEqual(len(adopted), 1)

    def test_workspace_inspector_shows_real_decisions_and_uses_current_view(self):
        inspector = self.page.inspector
        self.snapshot(state="", base=False)
        self.assertFalse(inspector.decision_bar.isVisible())
        self.assertFalse(inspector.view_choice.model().item(1).isEnabled())

        self.snapshot(decision="accepted", adopt=True)
        self.page.select("photo", "c1")
        self.assertTrue(inspector.decision_bar.isVisible())
        self.assertTrue(inspector.decisions["accepted"].isChecked())
        decided = QSignalSpy(self.window.meteor_decision_requested)
        inspector.decisions["rejected"].click()
        self.assertEqual(list(decided), [["photo", "c1", "rejected"]])
        self.assertFalse(self.page.dialog.isVisible())

        for panel in (self.page, self.page.dialog):
            self.assertEqual(list(panel.view_buttons), ["source", "composite"])
            self.assertEqual(panel.inspector.view_choice.findData("aligned"), -1)
        inspector.view_choice.activated[int].emit(inspector.view_choice.findData("composite"))
        self.assertTrue(self.page.view_buttons["composite"].isChecked())
        self.assertEqual(self.page.dialog.inspector.view_choice.currentData(), "composite")
        self.assertEqual(inspector.view_choice.currentData(), "composite")

        edges = inspector.edges
        edges.layout().itemAt(0).widget().setChecked(False)
        QTest.qWait(10)
        self.assertEqual(edges.sizeHint().height(), 40)
        self.assertEqual(edges.height(), 40)
        self.snapshot(state="stale", base=False)
        self.assertFalse(inspector.decisions["rejected"].isEnabled())
        self.assertFalse(inspector.view_choice.model().item(1).isEnabled())
        self.assertEqual(inspector.view_choice.currentData(), "source")

    def test_preview_coordinates_zoom_compare_and_duplicate_refresh(self):
        requests = QSignalSpy(self.window.meteor_preview_requested)
        self.snapshot()
        self.page.open_review()
        self.page.select("photo", "c1")
        self.app.processEvents()
        self.assertEqual(requests[-1], ["photo", "c1", "source"])
        self.show_image()
        canvas = self.page.dialog.canvas
        outline = canvas.image._outlines[0]
        self.assertAlmostEqual(outline.polygon()[0].x(), 20.1)
        self.assertAlmostEqual(outline.polygon()[0].y(), 10.1)
        self.assertEqual(outline.pen().style(), Qt.PenStyle.DashLine)
        canvas.image.original_pixels()
        self.assertEqual(canvas.scale.text(), "100%")
        QTest.keyPress(canvas.image, Qt.Key.Key_Space)
        self.assertFalse(outline.isVisible())
        QTest.keyRelease(canvas.image, Qt.Key.Key_Space)
        self.assertTrue(outline.isVisible())
        count = len(requests)
        self.snapshot(state="applied", decision="accepted", applied=True)
        self.assertEqual(len(requests), count)
        self.assertEqual(canvas.image._outlines[0].pen().style(), Qt.PenStyle.SolidLine)
        self.page.set_view("composite")
        self.app.processEvents()
        self.assertEqual(requests[-1], ["photo", "c1", "composite"])
        self.show_image(view="source")
        self.assertEqual(canvas.stack.currentIndex(), 1)
        self.show_image(view="composite")
        self.assertEqual(canvas.stack.currentIndex(), 0)
        self.assertFalse(canvas.image._outlines)
        self.page.select("locate")
        self.assertEqual(self.page.view, "composite")

    def test_workspace_decision_cannot_mutate_candidate_during_manual_draft(self):
        self.snapshot(decision="accepted")
        self.page.select("photo", "c1")
        self.page.set_manual_status("photo", {"can_edit": True, "polygons": []})
        self.page.inspector.manual_group.setChecked(True)
        preview = QImage(200, 100, QImage.Format.Format_RGB888)
        preview.fill(Qt.GlobalColor.gray)
        record = {"source_id": "photo", "candidate_id": "c1", "view": "source",
                  "source_size": [1000, 500], "signature": ["photo", 1, 2]}
        self.window.set_meteor_preview(preview, record)
        self.page.start_manual_edit({**record, "polygons": []}, False)
        self.page.add_manual_point([100, 100])
        self.assertEqual(len(self.page.manual_draft), 1)
        decided = QSignalSpy(self.window.meteor_decision_requested)
        blocked = QSignalSpy(self.page.manual_draft_blocked)
        self.assertFalse(self.page.inspector.decisions["rejected"].isEnabled())
        self.page.inspector.decisions["rejected"].click()
        self.page.reject_candidate()
        self.page.inspector.view_choice.activated[int].emit(1)
        self.assertEqual(len(decided), 0)
        self.assertEqual(self.page.view, "source")
        self.assertEqual(len(blocked), 2)
        self.page.discard_manual_draft()
        self.page.inspector.decisions["rejected"].click()
        self.assertEqual(list(decided), [["photo", "c1", "rejected"]])

    def test_narrow_missing_base_and_legacy_review(self):
        self.window.resize(720, 550)
        self.window.set_materials({
            "sources": [dict(source(name), content_role="sky") for name in ("photo", "malformed")],
            "meteorcraft_ui": {"meteor_review": {
                "status": "stale", "valid_base": False,
                "frames": {
                    "photo": None, "malformed": {
                        "failure_stage": ["invalid"], "status": "failed", "candidates": [None, "invalid"],
                    },
                },
            }},
        })
        self.app.processEvents()
        self.assertIn("检测失败", self.page.dialog.tree.topLevelItem(1).text(0))
        self.assertTrue(self.page.compact_action.isEnabled())
        self.assertFalse(self.page.base_link.isVisible())
        self.assertFalse(self.page.canvas.go_panorama.isVisible())
        self.assertTrue(self.page.compact_action.isVisible())
        self.assertEqual(self.page.compact_action.text(), "前往全景底图")
        self.assertEqual(self.page.base_link.text(), "前往全景底图")
        self.page.base_link.click()
        self.assertEqual(self.window.current_page, "panorama")
        self.window._navigate("meteors")
        self.page.compact_action.click()
        self.assertEqual(self.window.current_page, "panorama")
        self.window._navigate("materials")
        self.window._materials._change_purpose("meteor")
        inspector = self.window._materials.inspector
        if not inspector.isVisible():
            self.window._drawer_button.click()
        self.assertTrue(inspector.next_action.isEnabled())
        inspector.next_action.click()
        self.assertEqual(self.window.current_page, "meteors")
        self.window._navigate("materials")
        self.window.set_meteor_context({"valid_base": True, "can_detect": True})
        self.assertTrue(inspector.next_action.isEnabled())
        inspector.next_action.click()
        self.assertEqual(self.window.current_page, "meteors")

    def test_failed_preview_retry_uses_current_selection(self):
        self.snapshot()
        self.page.open_review()
        self.page.select("photo", "c1")
        self.app.processEvents()
        canvas = self.page.dialog.canvas
        self.window.set_meteor_task_result({
            "kind": "meteor_preview", "state": "failed", "message": "预览失败",
            "source_id": "photo", "candidate_id": "c1", "view": "source",
        })
        self.assertEqual(canvas.placeholder.text(), "预览失败")
        self.assertTrue(canvas.retry.isVisible())
        requests = QSignalSpy(self.window.meteor_preview_requested)
        canvas.retry.click()
        self.app.processEvents()
        self.assertEqual(list(requests), [["photo", "c1", "source"]])


if __name__ == "__main__":
    unittest.main()

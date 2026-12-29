"""Real TIFF import lifecycle and async task ownership at the GUI boundary."""
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PyQt6 import QtCore, QtGui, QtWidgets

from tests.frontend.package_fixture import read_project
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.import_dialog import ImportMaterialsDialog
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow

ROOT = Path(__file__).resolve().parents[2]


class MaterialControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)
        cls.cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", ROOT / ".cache" / "materials-tests"))
        cls.cache.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="import-gui-", dir=self.cache)
        self.folder = Path(self.temp.name)
        isolation = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "config"),
                                          "METEOR_CACHE_ROOT": str(self.folder / "cache")})
        isolation.start()
        self.addCleanup(isolation.stop)
        self.session = ProjectSession(ROOT)
        self.session.create("素材验证", self.folder)
        self.window = MainWindow()
        self.controller = ProjectController(self.session, self.window)
        self.controller._refresh()
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.controller.cancel_import()
        self.wait_until(lambda: self.controller._import_thread is None
                        and self.controller._preview_thread is None)
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self.session.close()
        self.temp.cleanup()

    def wait_until(self, condition, seconds=15):
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.app.processEvents()
        self.assertTrue(condition(), "background task did not finish")

    def photo(self, name, depth):
        path = self.folder / name
        pixels = np.arange(48 * 72 * 3, dtype=np.uint16).reshape(48, 72, 3)
        tifffile.imwrite(path, pixels.astype(np.uint8 if depth == 8 else np.uint16), photometric="rgb")
        return path

    def test_dialog_and_drop_transparent_tiffs_for_each_material_purpose(self):
        from PIL import ImageCms

        review = patch.object(self.controller.processing.flow, "_review")
        review.start()
        self.addCleanup(review.stop)
        self.window._navigate("materials")
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for purpose in ("base", "ha", "meteor"):
            paths = []
            for channels in ((2, 4) if purpose == "ha" else (4,)):
                for dtype in (np.uint8, np.uint16):
                    maximum = np.iinfo(dtype).max
                    for tag in ("assocalpha", "unassalpha"):
                        path = self.folder / f"{purpose}-{channels}-{dtype.__name__}-{tag}.tiff"
                        raw = np.full((32, 48, channels), maximum, dtype)
                        raw[:, :16, -1] = 0
                        raw[:, 16:32, -1] = maximum // 3
                        if tag == "assocalpha":
                            raw[..., :-1] = raw[..., -1:]
                        tifffile.imwrite(path, raw, photometric="rgb" if channels == 4 else "minisblack",
                                         extrasamples=tag, iccprofile=profile if channels == 4 else None)
                        paths.append(path)

            page = self.window._materials
            target = page.table.viewport() if page.table.isVisible() else page.empty
            position = target.mapTo(self.window, target.rect().center())
            mime = QtCore.QMimeData()
            mime.setUrls([QtCore.QUrl.fromLocalFile(str(path)) for path in paths])
            for event_type in (QtGui.QDragEnterEvent, QtGui.QDropEvent):
                point = QtCore.QPointF(position) if event_type is QtGui.QDropEvent else position
                event = event_type(point, QtCore.Qt.DropAction.CopyAction, mime, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier)
                self.app.sendEvent(self.window.windowHandle(), event)
                self.assertTrue(event.isAccepted())
            dialog = self.app.activeModalWidget()
            self.assertIsInstance(dialog, ImportMaterialsDialog)
            dialog.choices[purpose].click()
            self.wait_until(lambda: not self.controller.busy and self.controller._preview_thread is None)
            imported = {Path(row["path"]) for row in self.session.project["sources"] if row["usage"] == purpose}
            self.assertEqual(imported, set(paths))
            for associated, straight in zip(paths[::2], paths[1::2]):
                preview = self.session.read_material_preview(associated)
                np.testing.assert_array_equal(preview, self.session.read_material_preview(straight))
                np.testing.assert_equal(preview[0, 0], 9)
                np.testing.assert_equal(preview[0, 20], 98)
                np.testing.assert_equal(preview[0, 40], 255)
                if purpose == "ha":
                    from meteorcraft_ui.ui.ha_jobs import file_signature, raw_preview
                    from meteorcraft_ui.ui.ha_thumbnails import _sample_grid
                    layer = dict(path=str(associated), signature=file_signature(associated))
                    raw = raw_preview(layer, lambda: False)
                    np.testing.assert_equal(raw[0, 20], [255, 255, 255, 85])
                    samples, weights, _ = _sample_grid(associated, lambda: False)
                    np.testing.assert_equal(samples[:, :16], 0)
                    self.assertEqual(samples[0, 20], samples[0, 40])
                    self.assertAlmostEqual(weights[0, 20], 1/3)

            picked = []
            for path in paths:
                copy = self.folder / ("dialog-" + path.name)
                copy.write_bytes(path.read_bytes())
                picked.append(str(copy))
            with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=(picked, "")):
                self.window.import_materials_requested.emit(purpose)
            self.wait_until(lambda: not self.controller.busy and self.controller._preview_thread is None)
            imported = {row["path"] for row in self.session.project["sources"] if row["usage"] == purpose}
            self.assertTrue(set(picked) <= imported)

    def test_workspace_drops_ask_for_purpose_before_importing(self):
        window = self.window
        folder = self.folder / "dropped"
        folder.mkdir()
        photo = self.photo("dropped/星云.tif", 16)
        mime = QtCore.QMimeData()
        ha = window._ha
        pano = window._panorama
        meteor_canvas = window._meteors.canvas
        pano.update("surround", "auto", 2, False, None, can_export=True)
        image = QtGui.QImage(72, 48, QtGui.QImage.Format.Format_RGB32)
        image.fill(QtCore.Qt.GlobalColor.black)
        pano.view.set_image(image)
        meteor_canvas.stack.setCurrentWidget(meteor_canvas.image)
        window._export.canvas_stack.setCurrentWidget(window._export.image)
        pages = (
            ("materials", "base", window._materials.empty),
            ("panorama", "base", pano.view.viewport()),
            ("panorama", "base", pano.rotation.lineEdit()),
            ("meteors", "meteor", meteor_canvas.image.viewport()),
            ("export", "base", window._export.image.viewport()),
            ("ha", "ha", ha.empty_canvas),
        )
        for page, default, target in pages:
            with self.subTest(page=page, target=type(target).__name__):
                # Export inspection starts a separate task when the export page opens.
                with patch.object(window._export, "_schedule_preview"):
                    window._navigate(page)
                self.app.processEvents()
                self.assertTrue(target.isVisible())
                path = folder if page == "ha" else photo
                mime.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
                position = target.mapTo(window, target.rect().center())
                enter = QtGui.QDragEnterEvent(position, QtCore.Qt.DropAction.CopyAction, mime,
                                              QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier)
                self.app.sendEvent(window.windowHandle(), enter)
                self.assertTrue(enter.isAccepted())
                self.assertTrue(window._drop_overlay.isVisible())
                drop = QtGui.QDropEvent(QtCore.QPointF(position), QtCore.Qt.DropAction.CopyAction, mime,
                                        QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier)
                self.app.sendEvent(window.windowHandle(), drop)
                self.assertTrue(drop.isAccepted())
                self.assertFalse(window._drop_overlay.isVisible())
                dialog = self.app.activeModalWidget()
                self.assertIsInstance(dialog, ImportMaterialsDialog)
                self.assertEqual(list(dialog.choices), ["base", "ha", "meteor"])
                self.assertIs(dialog.initial_card, dialog.choices[default])
                self.assertIsNone(self.controller._import_thread)
                self.assertFalse(self.session.project["sources"])
                if page == "ha":
                    dialog.choices["ha"].click()
                    self.wait_until(lambda: not self.controller.busy and self.controller._preview_thread is None)
                    self.assertEqual([(row["path"], row["usage"]) for row in self.session.project["sources"]],
                                     [(str(photo), "ha")])
                    self.assertEqual([layer["path"] for layer in ha._state["layers"]], [str(photo)])
                else:
                    dialog.reject()
                self.assertIsNone(self.app.activeModalWidget())

    def test_panorama_adoption_buttons_route_by_enabled_ha(self):
        page = self.window._panorama
        self.window._navigate("panorama")
        ha_path = self.photo("星云.tif", 16)
        scan = self.session.scan_materials([ha_path], allow_ha=True)
        item, = self.session.apply_material_import(scan, "ha", self.session.material_token)["affected_ids"]
        self.controller._refresh()
        # Exercise the same completion callback the asynchronous reference writer invokes.
        with patch.object(
                self.controller.reference_actions, "choose_generated",
                side_effect=lambda **kw: self.controller.reference_actions._after_adopt(kw.get("via_ha", False))):
            page.update("local", "auto", 2, False, None, can_export=True)
            self.assertIn("Hα", page.adopt_button.text())
            page.adopt_button.click()
            self.assertEqual(self.window.current_page, "ha")
            self.window._navigate("panorama")
            page.skip_ha.click()
            self.assertEqual(self.window.current_page, "meteors")
            self.session.set_material_enabled(item, "ha", False)
            self.controller._refresh()
            self.window._navigate("panorama")
            page.update("local", "auto", 2, False, None, can_export=True)
            self.assertTrue(page.skip_ha.isHidden())
            page.adopt_button.click()
            self.assertEqual(self.window.current_page, "meteors")

    def test_panorama_adopts_stitched_preview_for_ha_and_meteors(self):
        photos = [self.photo(name, 16) for name in ("A.tif", "B.tif")]
        self.session.apply_material_import(self.session.scan_materials(photos), "base", self.session.material_token)
        self.session.set_panorama_mode("local")
        self.controller._refresh()
        self.window._navigate("panorama")
        page = self.window._panorama
        self.assertTrue(page.start.isEnabled())
        self.assertFalse(page.calibrate_reference.isVisible())
        external = self.photo("外部底图.tif", 16)
        with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(external), "")), \
                patch.object(self.controller.reference_actions.sky_masks, "refresh"):
            page.external_import.click()
            self.wait_until(lambda: self.controller.reference_actions.worker is None and page._external_job is None)
        self.assertTrue(page.showing_external)
        self.assertEqual(page.switch_canvas.text(), "使用素材拼接底图")
        self.assertTrue(page.switch_canvas.isVisible())
        self.assertEqual(page.adopt_button.text(), "前往流星处理")
        self.assertTrue(page.skip_ha.isHidden())
        self.assertIs(page.switch_canvas.parentWidget(), page.adopt_button.parentWidget())
        body = page.external_import.parentWidget()
        self.assertIs(body, page.calibrate_reference.parentWidget())
        source_toggle, = (button for button in page.context.findChildren(QtWidgets.QToolButton)
                          if button.accessibleName() == "底图来源")
        source_toggle.setChecked(False)
        self.assertFalse(page.external_import.isVisible())
        self.assertTrue(page.switch_canvas.isVisible())
        source_toggle.setChecked(True)
        self.assertTrue(page.external_import.isVisible())
        self.assertFalse(page.toolbar.isAncestorOf(page.switch_canvas))
        for external_view in (False, True, False):
            page.switch_canvas.click()
            self.controller._refresh()
            self.assertEqual(page.showing_external, external_view)
            self.assertEqual(page.switch_canvas.text(), "使用素材拼接底图" if external_view else "查看已采用的外部全景")
            self.assertIs(page.switch_canvas.parentWidget(), page.adoption_actions if external_view else body)
            self.assertEqual(page.start.isVisible(), not external_view)
            self.assertEqual(page.projection.isVisible(), not external_view)
            self.assertEqual(self.session.project["reference"], str(external))
        self.assertTrue(page.start.isEnabled())
        self.assertEqual(page.start.property("role"), "primary")

        # Supply a small rendered preview so the test exercises adoption without running Hugin.
        stitch = self.controller.stitching
        stitch.preview_tiff = photos[0].read_bytes()
        stitch.preview_image = QtGui.QImage(72, 48, QtGui.QImage.Format.Format_RGB32)
        stitch.preview_image.fill(QtCore.Qt.GlobalColor.black)
        images = "".join(f'i w72 h48 n"{row[0]}"\n' for row in stitch.geometry_key[1])
        stitch.composition = (
            'p f0 w72 h48 v60\n' + images + 'c n0 N1 x18 y18 X18 Y18 t0\n'
            '# meteorcraft-render {"bounds":[[0,0],[71,47]],"layers":[[72,48],[72,48]],"wrap":false}\n'
        ).encode("utf-8")
        self.controller._refresh()
        self.assertTrue(page.adopt_button.isEnabled())
        with patch.object(self.controller.reference_actions.sky_masks, "refresh"):
            page.adopt_button.click()
            self.wait_until(lambda: self.controller.reference_actions.worker is None)

        project = self.session.project
        record = project["meteorcraft_ui"]["selected_reference"]
        self.assertEqual(record["flavor"], "desktop_stitch")
        self.assertEqual(project["reference"], record["image"])
        self.assertEqual(self.window.current_page, "meteors")
        self.assertEqual(self.window._ha._target, record)
        self.assertEqual(self.window._ha._state["base"]["kind"], "project")
        self.assertTrue(self.window._ha.panorama_button.isHidden())
        meteor = self.window._meteors
        self.assertEqual(meteor.action_state()[0], "导入流星照片")
        self.assertFalse(meteor.reference_button.isEnabled())
        self.assertTrue(meteor.sky_mask_button.isVisible())

        self.window._navigate("ha")
        ha = self.window._ha
        self.wait_until(lambda: ha._overview is not None and not ha.busy)
        self.assertTrue(ha.empty_canvas.isHidden())
        self.assertTrue(ha.image.isVisible())
        self.assertEqual(ha._overview[1], "base")

    def test_ha_page_import_adopt_restore_and_material_participation(self):
        from meteor_align import target_sky
        from meteor_align.ha_adoption import active_effect
        base = self.photo("全景.tif", 16)
        mask = self.folder / "mask.tif"
        source = self.folder / "ha.tif"
        tifffile.imwrite(source, np.full((48,72), 25000, np.uint16))
        tifffile.imwrite(mask, np.full((48,72), 255, np.uint8))
        self.window._navigate("panorama")
        with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(base), "")):
            self.window._panorama.external_import.click()
        self.wait_until(lambda: self.controller.reference_actions.worker is None)
        record = self.session.project["meteorcraft_ui"]["selected_reference"]
        self.assertEqual(record["image"], str(base))
        self.wait_until(lambda: self.window._panorama.external_view._pixmap is not None)
        # Seed an already reviewed sky matte so changing Hα must leave it intact.
        from meteorcraft_ui.sky_mask_controller import SkyMasks
        matte = target_sky.reviewed_mask(record, target_sky.png_bytes(np.full((48,72),255,np.uint8)))
        SkyMasks.publish(self.session._active, matte)
        self.controller._refresh()
        self.window._navigate("ha")
        page = self.window._ha
        self.assertEqual(page._state["base"]["path"], str(base))
        self.app.processEvents()
        self.wait_until(lambda: not page.busy)
        with patch("meteorcraft_ui.ui.ha.QFileDialog.getOpenFileNames", return_value=([str(source)], "")):
            page.prepare_button.click()
        self.wait_until(lambda: self.controller._import_thread is None)
        self.assertEqual(self.session.project["sources"][0]["usage"], "ha")
        self.assertTrue(self.window._panorama.has_ha)
        page.identity_button.click()
        page.prepare_button.click()
        self.wait_until(lambda: not page.busy)
        page._set_setting("mask_path", str(mask))
        page.preview_modes["emission"].click()
        self.wait_until(lambda: not page.busy)
        page.separation.setValue(0)
        self.controller.history_step()
        self.wait_until(lambda: not page.busy)
        self.assertEqual(page.separation.value(), 50)
        self.controller.history_step(redo=True)
        self.wait_until(lambda: not page.busy)
        self.assertEqual(page.separation.value(), 0)
        self.session.save()
        saved = read_project(self.session.path)
        self.assertEqual(saved["meteorcraft_ui"]["ha"]["layers"][0]["separation"], 0)
        # No meteor selections or chart are needed for these three products.
        page.go_export.click()
        self.assertEqual(self.window.current_page, "export")
        export = self.window._export
        def settled():
            return (not self.controller.busy and not self.controller.exports.pending
                    and bool(self.session.export_status.get("inspection"))
                    and export.image._pixmap is not None)
        self.wait_until(settled)
        for key in ("ha_rgb", "ha_aligned", "ha_merged"):
            export.ha_choices[key].click()
        with patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(self.folder)):
            export.choose_directory.click()
        self.wait_until(lambda: export.action.isEnabled() and not self.controller.busy)
        export.action.click()
        self.wait_until(lambda: bool(export.delivery_directory))
        with tifffile.TiffFile(next(Path(export.delivery_directory).glob("*单通道.tif"))) as tif:
            self.assertEqual((tif.pages[0].shape, tif.pages[0].bitspersample), ((48, 72), 16))
        self.assertEqual(len(list(Path(export.delivery_directory).glob("*.tif"))), 3)
        self.window._navigate("ha")
        self.assertTrue(page.adopt_button.isEnabled())
        page.adopt_button.click()
        self.wait_until(lambda: not page.busy)
        self.assertEqual(self.window.current_page, "meteors", page.activity_hint.text())
        effect = active_effect(self.session.project)
        self.assertTrue(Path(effect["preview"][0]).is_file())
        self.assertIsNotNone(self.window._meteors._ha_thumbnail_image)
        self.assertEqual(self.session.project["meteorcraft_ui"]["target_sky_mask"], matte)
        self.window._navigate("ha")
        self.assertEqual(page.adopt_button.text(), "前往流星处理")
        page.adopt_button.click()
        self.assertEqual(self.window.current_page, "meteors")
        self.assertEqual(effect, active_effect(self.session.project))
        self.window._navigate("ha")
        page.strength.setValue(32)
        self.assertIn("重新采用", page.adoption_hint.text())
        self.assertEqual(effect, active_effect(self.session.project))
        page.restore_button.click()
        self.assertIsNone(active_effect(self.session.project))
        self.assertEqual(self.session.project["reference"], str(base))
        self.assertTrue(self.session.history_step())
        self.assertEqual(active_effect(self.session.project), effect)
        self.assertTrue(Path(effect["preview"][0]).is_file())
        self.assertTrue(self.session.history_step(redo=True))
        self.assertIsNone(active_effect(self.session.project))
        page.include_photo.setChecked(False)
        self.assertFalse(self.session.project["sources"][0]["ha_enabled"])
        self.assertFalse(self.window._panorama.has_ha)
        page.skip_button.click()
        self.assertEqual(self.window.current_page, "meteors")

    def test_import_share_save_reopen_and_originals_unchanged(self):
        photos = [self.photo("八位.tif", 8), self.photo("十六位.tiff", 16)]
        # Classification review has separate coverage in smoke_preparation.
        review = patch.object(self.controller.processing.flow, "_review", return_value=False)
        review.start()
        self.addCleanup(review.stop)
        hashes = [hashlib.sha256(p.read_bytes()).digest() for p in photos]
        bad = self.folder / "坏图.tif"
        bad.write_bytes(b"not a TIFF")
        with patch.object(self.controller, "_show_import_issues") as report:
            self.assertTrue(self.controller.import_materials([*photos, bad], "base"))
            self.assertFalse(self.controller.save())
            self.controller.request_close()
            self.assertFalse(self.window.allow_close)
            self.wait_until(lambda: not self.controller.busy and self.controller._preview_thread is None)
            report.assert_called_once()
        sources = self.session.project["sources"]
        self.assertEqual(2, len(sources))
        self.assertTrue(all(not s.get("classification_suggestion") for s in sources))
        self.assertEqual({8, 16}, {s["bit_depth"] for s in sources})
        self.assertTrue(self.session.dirty)
        self.assertTrue(self.controller.import_materials([photos[0]], "meteor"))
        self.wait_until(lambda: not self.controller.busy and self.controller._preview_thread is None)
        sources = self.session.project["sources"]
        shared = next(s for s in sources if s["usage"] == "both")
        self.controller.set_material_enabled(shared["id"], "base", False)
        self.wait_until(lambda: self.controller._preview_thread is None)
        self.assertTrue(self.controller.save())
        project_path = self.session.path
        payload = read_project(project_path)
        self.assertEqual(2, len(payload["sources"]))
        self.controller.return_home()
        self.assertIsNone(self.session.path)
        self.assertTrue(self.controller.open_project(project_path))
        self.wait_until(lambda: self.controller._preview_thread is None)
        shared = next(s for s in self.session.project["sources"] if s["usage"] == "both")
        self.assertFalse(shared["base_enabled"])
        self.assertTrue(shared["meteor_enabled"])
        self.assertEqual(hashes, [hashlib.sha256(p.read_bytes()).digest() for p in photos])
        self.window.grab().save(str(self.cache / "materials-1280.png"))

    def test_ha_job_reports_progress_and_stops_from_global_overlay(self):
        from PyQt6.QtTest import QSignalSpy
        page = self.window._ha
        self.window._navigate("ha")
        unrelated_stops = QSignalSpy(self.window.cancel_processing_requested)
        released = threading.Event()

        def work(cancelled, report):
            report("配准第 2 张", 1, 3)
            while not cancelled() and not released.wait(.01):
                pass

        try:
            page._start_job("正在配准", work, self.fail)
            overlay = self.window.progress_overlay
            self.wait_until(lambda: overlay.phase_label.text() == "配准第 2 张")
            self.assertTrue(overlay.progress_card.isVisible())
            self.assertEqual((overlay.total_progress.value(), overlay.total_progress.maximum()), (1, 3))
            overlay.stop_button.click()
            self.assertFalse(overlay.stop_button.isEnabled())
            self.assertTrue(page._job.cancel.is_set())
            self.wait_until(lambda: not page.busy)
            self.assertIn("已取消", page.activity_hint.text())
            self.assertFalse(overlay.progress_card.isVisible())
            self.assertFalse(unrelated_stops)
        finally:
            released.set()
            self.wait_until(lambda: not page.busy)

    def test_history_material_ha_checkpoint_and_busy_guard(self):
        source = self.photo("可撤销.tif", 16)
        scan = self.session.scan_materials([source], allow_ha=True)
        item, = self.session.apply_material_import(scan, "ha", self.session.material_token)["affected_ids"]
        self.session.save()
        self.session.set_material_enabled(item, "ha", False)
        self.controller._refresh()
        undo, redo = self.window.undo_button, self.window.redo_button
        self.assertTrue(undo.isEnabled())
        self.assertFalse(redo.isEnabled())
        self.controller.busy = True
        self.assertFalse(undo.isEnabled())
        self.controller.history_step()
        self.controller.busy = False
        self.assertFalse(self.session.project["sources"][0]["ha_enabled"])
        undo.click()
        self.assertTrue(redo.isEnabled())
        self.assertTrue(self.session._backend.enabled(self.session.project["sources"][0], "ha"))
        self.assertFalse(self.session.dirty)
        redo.click()
        self.assertFalse(redo.isEnabled())
        self.assertFalse(self.session.project["sources"][0]["ha_enabled"])
        state = self.session.project["meteorcraft_ui"]["ha"]
        self.session.set_ha_state({**state, "settings": {"strength": 42}})
        self.session.history_step()
        self.assertNotIn("strength", self.session.project["meteorcraft_ui"]["ha"].get("settings", {}))
        self.session.history_step(redo=True)
        self.assertEqual(self.session.project["meteorcraft_ui"]["ha"]["settings"]["strength"], 42)
        self.session.history_step()
        self.session.set_material_enabled(item, "ha", True)
        self.assertFalse(self.session.history_step(redo=True))

        for strength in range(45):
            self.session.set_ha_state({**state, "settings": {"strength": strength}})
        for _ in range(40):
            self.assertTrue(self.session.history_step())
        self.assertFalse(self.session.history_step())
        self.assertEqual(self.session.project["meteorcraft_ui"]["ha"]["settings"]["strength"], 4)

    def test_project_shortcuts_leave_text_edit_undo_to_the_focused_field(self):
        from PyQt6.QtTest import QTest
        source = self.photo("快捷键.tif", 16)
        item, = self.session.apply_material_import(self.session.scan_materials([source]), "base",
                                                   self.session.material_token)["affected_ids"]
        self.controller.set_material_enabled(item, "base", False)
        self.wait_until(lambda: self.controller._preview_thread is None)
        self.window.activateWindow()
        search = self.window._materials.search
        search.setFocus()
        QTest.keyClicks(search, "abc")
        QTest.keyClick(search, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(search.text(), "")
        self.assertFalse(self.session.project["sources"][0]["base_enabled"])
        nav = self.window._nav_buttons["materials"]
        nav.setFocus()
        for key, modifiers, enabled in (
                (QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier, True),
                (QtCore.Qt.Key.Key_Y, QtCore.Qt.KeyboardModifier.ControlModifier, False),
                (QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier, True),
                (QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.ShiftModifier, False)):
            QTest.keyClick(nav, key, modifiers)
            self.app.processEvents()
            self.assertEqual(self.session._backend.enabled(self.session.project["sources"][0], "base"), enabled)

    def test_cancel_waits_for_worker_and_drops_partial_result(self):
        started = threading.Event()
        release = threading.Event()
        original = self.session.project

        def scan(paths, progress, cancelled):
            started.set()
            progress(0, 1, "正在检查")
            release.wait(5)
            return {"items": [], "issues": [], "cancelled": cancelled()}

        with patch.object(self.session, "scan_materials", side_effect=scan):
            self.controller.import_materials(["unused.tif"], "base")
            self.wait_until(started.is_set)
            self.controller.cancel_import()
            self.controller.return_home()
            self.assertIsNotNone(self.session.path)
            self.assertTrue(self.controller.busy)
            release.set()
            self.wait_until(lambda: not self.controller.busy)
        self.assertEqual(original, self.session.project)
        self.assertTrue(self.session.dirty)
        self.assertEqual(self.controller.tasks.store.records()[0]["state"], "cancelled")
        self.assertTrue(self.controller.save())
        self.controller._show_import_issues([{"path": "invalid.tif", "reason": "无法读取"}])
        self.controller.return_home()
        self.assertIsNone(self.controller._import_report)

    def test_preview_only_publishes_latest_selection(self):
        paths = [self.photo("A.tif", 8), self.photo("B.tif", 16)]
        scan = self.session.scan_materials(paths)
        self.session.apply_material_import(scan, "base", self.session.material_token)
        sources = self.session.project["sources"]
        started = threading.Event()
        release = threading.Event()
        calls = []

        def preview(path):
            calls.append(path)
            if len(calls) == 1:
                started.set()
                release.wait(5)
            return np.zeros((8, 12, 3), dtype=np.uint8)

        with patch.object(self.session, "read_material_preview", side_effect=preview), \
                patch.object(self.window, "set_material_preview") as publish:
            self.controller.request_material_preview(sources[0]["id"])
            self.wait_until(started.is_set)
            self.controller.request_material_preview(sources[1]["id"])
            release.set()
            self.wait_until(lambda: self.controller._preview_thread is None)
            publish.assert_called_once()
            self.assertEqual(sources[1]["id"], publish.call_args.args[0])
        self.assertEqual(2, len(calls))


if __name__ == "__main__":
    unittest.main()

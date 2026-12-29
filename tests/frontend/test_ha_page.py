"""Exercise the external fixed-canvas Hα workflow through the desktop page."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PyQt6.QtTest import QTest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QPushButton, QWidget

from meteor_align import ha_image
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import ha_jobs
from meteorcraft_ui.ui.ha import HaPage
from meteorcraft_ui.ui.ha_jobs import file_signature, manual_images, manual_region
from meteorcraft_ui.ui.ha_view import ManualPairsDialog
from meteorcraft_ui.ui.theme import TOKENS, apply_theme


class HaPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        self.page = HaPage()
        self.host = QWidget()
        layout = QHBoxLayout(self.host)
        layout.addWidget(self.page.stage, 1)
        self.page.inspector.setFixedWidth(280)
        layout.addWidget(self.page.inspector)
        self.host.resize(1100, 720)
        self.host.show()

    def test_ha_page_leaves_file_drops_to_the_workspace(self):
        self.assertFalse(self.page.acceptDrops())
        self.assertFalse(self.page.image.viewport().acceptDrops())

    def test_inspector_guides_all_seven_ha_stages_in_both_themes(self):
        from meteor_align.ha_adoption import reference_binding

        page = self.page
        self.addCleanup(apply_theme, self.app, "dark")
        self.addCleanup(page._initial_preview_timer.stop)
        page._initial_preview_timer.stop()
        with TemporaryDirectory() as directory, patch.object(page, "_queue_initial_preview"):
            root = Path(directory)
            base_path, source, extra = (root / name for name in ("base.tif", "signal.tif", "extra.tif"))
            for path in (base_path, source, extra):
                tifffile.imwrite(path, np.zeros((12, 16), np.uint16))
            base_stamp = file_signature(base_path)
            base = dict(kind="external", path=str(base_path), signature=base_stamp)
            target = dict(flavor="external", image=str(base_path), image_signature=[str(base_path), *base_stamp])
            pending = dict(path=str(source), signature=file_signature(source), status="pending")
            failed = dict(pending, status="failed")
            ready = dict(pending, status="ready", model={"kind": "identity"},
                         coverage={"ratio": 1, "bbox": [0, 0, 16, 12], "center": [8, 6]})
            extra_pending = dict(pending, path=str(extra), signature=file_signature(extra))
            bases = {"base": base}

            def load(*layers):
                page.set_context(root / "test.mcproj", dict(bases, layers=list(layers)), None, files_dir=root)

            def check(stage, title, hint, *, enabled=True, skip=False, restore=False, export=False, signal=False):
                self.app.processEvents()
                with self.subTest(stage=stage):
                    primary, = [button for button in page.inspector.findChildren(QPushButton)
                                if button.isVisible() and button.property("role") == "primary"]
                    self.assertEqual(primary.text(), title)
                    self.assertEqual(primary.isEnabled(), enabled)
                    self.assertEqual(primary.height(), TOKENS["action_height"])
                    self.assertEqual(primary.font().pixelSize(), TOKENS["font_md"])
                    self.assertTrue(primary.font().bold())
                    self.assertGreaterEqual(primary.width(), primary.sizeHint().width())
                    self.assertEqual(page.guidance_hint.text(), hint)
                    self.assertEqual(page.guidance_hint.property("role"), "caption")
                    self.assertEqual(page.guidance_hint.font().pixelSize(), TOKENS["font_sm"])
                    self.assertTrue(page.guidance_hint.wordWrap())
                    self.assertEqual(primary.y() - page.guidance_hint.geometry().bottom() - 1, 8)
                    self.assertEqual(page.skip_button.property("role"), "subtle")
                    self.assertEqual(page.skip_button.isVisible(), skip)
                    self.assertEqual(page.restore_button.isVisible(), restore)
                    self.assertEqual(page.go_export.isEnabled(), export)
                    for control in (page.strength, page.strength.slider, page.protection, page.protection.slider,
                                    page.overlap, page.suppress_background, page.mask_button, page.preview_button):
                        self.assertEqual(control.isEnabled(), signal)
                    if not signal:
                        for control in (page.sample_button, page.region_button, page.project_mask):
                            self.assertFalse(control.isEnabled())
                return primary

            adopt_title = "采用 Hα 底图并前往流星处理"
            manual_title = "手工配对星点并重试"
            register_title = "开始配准 Hα 素材"
            for mode in ("dark", "light"):
                with self.subTest(mode=mode):
                    apply_theme(self.app, mode)
                    page.set_adoption_context(None, None)
                    page.set_context(root / "test.mcproj", {}, None, files_dir=root)
                    check(1, "前往全景底图", "请先在全景底图页生成底图或导入外部全景 TIFF。")

                    load()
                    page.set_adoption_context(target, None)
                    check(2, "导入 Hα 照片", "导入需要叠加的 Hα 照片，或跳过此步。", skip=True)
                    load(pending, extra_pending)
                    primary = check(3, register_title, "待配准 2 张 Hα 照片，点击开始自动星点配准。", skip=True)
                    self.assertTrue(page.register_button.isHidden())
                    self.assertTrue(page.manual_button.isVisible())
                    with patch.object(page, "_register") as register:
                        primary.click()
                        self.assertEqual(len(register.call_args.args[0]), 2)
                    before = page.activity_hint.text()
                    with patch.object(page, "_preview") as preview:
                        page._set_setting("strength", 45)
                        preview.assert_not_called()
                    self.assertEqual(page.activity_hint.text(), before)

                    with patch.object(page, "_manual") as manual:
                        load(failed)
                        primary = check(4, manual_title, "自动配准未成功，请为当前照片手工配对星点后重试。", skip=True)
                        primary.click()
                        manual.assert_called_once_with()
                    self.assertTrue(page.register_button.isVisible())
                    self.assertTrue(page.register_button.isEnabled())
                    self.assertEqual(page.register_button.text(), "重新自动配准")
                    with patch.object(page, "_register") as register:
                        page.register_button.click()
                        self.assertEqual(register.call_args.args[0][0]["status"], "failed")

                    excluded = dict(ready, include=False)
                    load(excluded, extra_pending)
                    check("待配准优先", register_title, "待配准 1 张 Hα 照片，点击开始自动星点配准。",
                          skip=True, export=True)
                    load(excluded)
                    check(5, adopt_title, "请勾选至少一张已配准 Hα 照片参与合成。", enabled=False,
                          skip=True, export=True)
                    before = page.activity_hint.text()
                    page._set_setting("protection", 53)
                    self.assertEqual(page.activity_hint.text(), before)

                    load(ready)
                    check(6, adopt_title, "调节星云融合参数，满意后采用并继续。", export=True, signal=True)
                    self.assertTrue(page.register_button.isHidden())
                    adoption = dict(reference=reference_binding(target), draft=page._draft_key())
                    page.set_adoption_context(target, dict(adoption, reference={}))
                    check("底图变更", adopt_title, "流星底图已切换，请重新采用 Hα。",
                          restore=True, export=True, signal=True)
                    load(ready, extra_pending)
                    self.assertTrue(page.register_button.isVisible())
                    page.set_adoption_context(target, adoption)
                    primary = check(7, "前往流星处理", "流星处理与导出已使用当前 Hα 效果。",
                                    restore=True, export=True, signal=True)
                    self.assertTrue(page.register_button.isEnabled())
                    skipped = []
                    on_skip = lambda: skipped.append(True)
                    page.skip_requested.connect(on_skip)
                    try:
                        with patch.object(page, "_base_job") as adopt_job:
                            primary.click()
                            self.assertEqual(skipped, [True])
                            adopt_job.assert_not_called()
                    finally:
                        page.skip_requested.disconnect(on_skip)

                    page.strength.setValue(32)
                    self.assertEqual(page.preview_status.message.text(), "正在更新合成预览…")
                    check("草稿变更", adopt_title, "Hα 设置已更改，重新采用后更新后续底图。",
                          restore=True, export=True, signal=True)

    def test_three_purposes_and_ha_inspector_fit_both_workspace_sizes_and_themes(self):
        from PyQt6.QtWidgets import QScrollArea
        from meteorcraft_ui.ui.window import MainWindow
        from meteorcraft_ui.ui.theme import apply_theme
        from meteorcraft_ui.ui.import_dialog import ImportMaterialsDialog
        window = MainWindow()
        window.allow_close = True
        self.addCleanup(window.close)
        self.addCleanup(apply_theme, self.app, "dark")
        window.show_project("窄窗检查", "example.mcproj", False)
        window.show()
        # Offscreen Qt uses system captions; include the normal Windows caption buttons in the layout check.
        window._workspace_controls.show()
        dialog = ImportMaterialsDialog("ha", window)
        for mode in ("dark", "light"):
            apply_theme(self.app, mode)
            for width, height in ((720,550), (1280,800)):
                window.resize(width, height)
                window._navigate("materials")
                self.app.processEvents()
                self.assertEqual(window.width(), width)
                tabs = window._materials.purpose_buttons
                self.assertEqual(list(tabs), ["base", "ha", "meteor"])
                for tab in tabs.values():
                    self.assertTrue(window._materials.rect().contains(tab.mapTo(window._materials, tab.rect().center())))
                dialog.show()
                self.app.processEvents()
                self.assertLessEqual(dialog.width(), width)
                self.assertEqual(len({tile.width() for tile in dialog.choices.values()}), 1)
                dialog.hide()
                window._navigate("ha")
                self.app.processEvents()
                page = window._ha
                self.assertIs(window._stage_pages.currentWidget(), page.stage)
                self.assertIs(window._inspector_pages.currentWidget(), page.inspector)
                self.assertFalse(page.advanced_card.layout().itemAt(0).widget().isChecked())
                self.assertGreater(page.canvas_stack.width(), 150)
                self.assertEqual(list(page.preview_modes), ["emission", "composite"])
                self.assertFalse(page.stepper.isVisible())
                self.assertTrue(page.inspector.isAncestorOf(page.include_photo))
                self.assertFalse(page.identity_button.isVisible())
                self.assertFalse(page.zoom_bar.isVisible())
                window.activateWindow()
                self.app.processEvents()
                page.go_panorama.setFocus()
                QTest.keyClick(page.go_panorama, Qt.Key.Key_F)
                self.assertTrue(page.expanded)
                self.assertFalse(window._inspector.isVisible())
                self.assertFalse(window._sidebar.isVisible())
                QTest.keyClick(page.go_panorama, Qt.Key.Key_Escape)
                self.assertFalse(page.expanded)
                for stage in ("materials", "panorama", "ha", "meteors", "export"):
                    window._navigate(stage)
                    self.app.processEvents()
                    self.assertEqual(window._inspector.isVisible(), width >= 880)
                    if width < 880:
                        window._drawer_button.click()
                        self.app.processEvents()
                        self.assertFalse(window._stage_pages.isVisible())
                    else:
                        self.assertEqual(window._inspector.width(), round(width * .21))
                    inspector = window._inspector_pages.currentWidget()
                    self.assertTrue(inspector.isVisible())
                    if stage == "ha":
                        self.assertEqual(inspector.findChild(QScrollArea).horizontalScrollBar().maximum(), 0)
                        self.assertTrue(inspector.rect().contains(
                            page.panorama_button.mapTo(inspector, page.panorama_button.rect().topRight())))
                    save, save_as, drawer, undo, redo = window._header_actions
                    self.assertEqual(undo.isVisible(), width >= 820)
                    self.assertEqual(redo.isVisible(), width >= 820)
                    if width >= 820:
                        self.assertLess(undo.geometry().right(), redo.x())
                        self.assertLess(redo.geometry().right(), save_as.x())
                    self.assertLessEqual(save_as.geometry().right(), save.geometry().left())
                    self.assertLessEqual(save.geometry().right(), window._workspace_controls.geometry().left())
                    self.assertGreaterEqual(save_as.width(), save_as.fontMetrics().horizontalAdvance(save_as.text()))
                    if drawer.isVisible():
                        self.assertLess(drawer.geometry().right(), save_as.geometry().left())
                export = window._export
                if not export.inspector.isVisible():
                    window._drawer_button.click()
                    self.app.processEvents()
                export.set_context(dict(stitch_group=True, ha_available=True, ha_only=True, has_meteors=False,
                                        bits=16, percent=100, include_base=False))
                for choice in export.ha_choices.values():
                    self.assertTrue(choice.isVisible())
                    self.assertGreaterEqual(choice.width(), choice.sizeHint().width())
        dialog.close()

    def tearDown(self):
        if self.page.busy:
            self.page.cancel()
            self._wait()
        self.host.close()
        self.host.deleteLater()
        self.app.processEvents()

    def _wait(self):
        timeout = monotonic() + 10
        while self.page.busy and monotonic() < timeout:
            QTest.qWait(10)
        self.assertFalse(self.page.busy, self.page.activity_hint.text())

    def test_fixed_canvas_import_preview_and_exports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "工程.mcproj"
            files = root / "workspace" / "files"
            files.mkdir(parents=True)
            base_path, wrong, source, extra = (root / f"{name}.tif" for name in ("底图", "尺寸不符", "已对齐", "局部覆盖"))
            base = np.full((32, 40, 3), (7000, 8000, 9000), np.uint16)
            signal = np.full((32, 40), 18000, np.uint16)
            tifffile.imwrite(base_path, base, photometric="rgb")
            tifffile.imwrite(wrong, signal[:20])
            tifffile.imwrite(source, signal)
            footprint = np.zeros((32, 40, 2), np.uint16)
            footprint[4:21, 11:31] = (10000, 65535)
            tifffile.imwrite(extra, footprint, photometric="minisblack", extrasamples=["unassalpha"])
            saved = []
            self.page.state_changed.connect(lambda state: saved.append(json.loads(json.dumps(state))))
            self.page.set_context(project, {"layers": 3, "settings": "无效"}, None, files_dir=files)
            self.assertIsNone(self.page._current_layer())

            base_binding = {"kind": "external", "path": str(base_path), "signature": file_signature(base_path)}
            self.page.set_context(project, {"base": base_binding}, None, files_dir=files)
            self.app.processEvents()
            self._wait()
            self.assertTrue(self.page.image.isVisible())
            self.assertTrue(self.page.base_label.isVisible())
            self.assertTrue(self.page.skip_button.isVisible())
            self.assertIn("40 × 32", self.page.base_label.text())

            with patch("meteorcraft_ui.ui.ha.QFileDialog.getOpenFileNames",
                       return_value=([str(wrong), str(source), str(extra)], "")):
                self.page.add_button.click()
            stepper = self.page.stepper
            self.page.preview_modes["emission"].click()
            self._wait()
            for i, path in enumerate((wrong, source, extra)):
                if i:
                    stepper.next.click()
                    self._wait()
                self.assertEqual(self.page._overview[1], "raw")
                self.assertEqual(stepper.filename.text(), path.name)
                self.page.identity_button.click()
                self._wait()
            self.page.prepare_button.click()
            self._wait()
            self.assertEqual(self.page._overview[1], "emission")
            self.assertTrue(stepper.isVisible())
            self.assertTrue(self.page.identity_button.isVisible())
            self.assertAlmostEqual(self.page.zoom_bar.geometry().center().x(),
                                   self.page.canvas_stack.geometry().center().x(), delta=2)
            self.assertEqual([row["status"] for row in self.page._state["layers"]], ["failed", "ready", "ready"])
            self.assertEqual(stepper.status.text(), "已配准")
            self.assertEqual(len(self.page.image._coverage_paths), 1)
            self.assertGreater(self.page.image._coverage_paths[0].boundingRect().left(), 0)
            self.page.include_photo.click()
            self.assertFalse(self.page._current_layer()["include"])
            stepper.previous.click()
            self._wait()
            self.assertIn("100.0%", self.page.detail_label.text())
            self.page.blink_button.click()
            self._wait()
            self.assertTrue(self.page._blink_timer.isActive())
            self.assertEqual(self.page._blink_bbox, (0, 0, 40, 32))
            self.assertFalse(self.page.image._coverage_paths)
            self.page.blink_button.click()
            self.assertFalse(self.page._blink_timer.isActive())
            self.assertEqual(len(self.page.image._coverage_paths), 1)

            self.page.advanced_card.layout().itemAt(0).widget().click()
            self.page.sample_button.click()
            self.page.image.point_selected.emit(.2, .2)
            self.page.image.point_selected.emit(.8, .8)
            self.page.image.point_selected.emit(.8, .8)
            self.assertEqual(saved[-1]["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            self.assertIsNone(saved[-1]["settings"]["region"])
            self.assertEqual(len(self.page.image._background_samples), 2)

            stepper.next.click()
            self._wait()
            self.assertFalse(self.page.image._background_samples)
            self.page.sample_button.click()
            self.page.image.point_selected.emit(.05, .1)
            self.assertIn("覆盖范围内", self.page.activity_hint.text())
            self.page.image.point_selected.emit(.4, .4)
            self.assertEqual(saved[-1]["layers"][2]["background_samples"], [[16, 12]])
            self.page.clear_samples_button.click()
            self.assertEqual(saved[-1]["layers"][2]["background_samples"], [])
            self.assertEqual(saved[-1]["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            stepper.previous.click()
            self._wait()

            self.page.preview_modes["composite"].click()
            self._wait()
            self.page.region_button.click()
            self.page.image.point_selected.emit(0, 0)
            self.page.image.point_selected.emit(.5, .5)
            self.page.suppress_background.setChecked(False)
            with patch.object(ha_image, "preview_views", wraps=ha_image.preview_views) as preview:
                self.page.preview_button.click()
                self._wait()
                preview.assert_called_once()
                self.assertEqual(preview.call_args.kwargs["background_samples"], [[[8, 6], [31, 25]]])
            self.assertEqual(self.page._overview[1], "composite")
            self.assertFalse(self.page.image._coverage_paths)
            self.assertEqual(self.page.detail_label.text(), "当前参与合成：1 / 3 张 Hα 素材")
            self.assertIsNotNone(self.page.image._crop_overlay)
            composite_preview = self.page._overview[0]
            self.page.image.original_pixels()
            self.page.image.zoom(2)
            self.page.image.centerOn(QPointF(26, 20))
            view_center = self.page.image.mapToScene(self.page.image.viewport().rect().center())
            view_transform = self.page.image.transform()

            with (patch.object(ha_image, "preview_views", wraps=ha_image.preview_views) as preview,
                  patch.object(ha_image, "preview_composite", wraps=ha_image.preview_composite) as single):
                self.page.image.setFocus()
                QTest.keyPress(self.page.image, Qt.Key.Key_Space)
                self.assertFalse(self.page.busy)
                self.assertTrue(self.page.preview_modes["composite"].isChecked())
                self.assertTrue(self.page._comparing)
                self.assertEqual(self.page.image._pixmap.pixmap().cacheKey(), self.page._preview_cache["base"][1].cacheKey())
                self.assertIsNone(self.page.image._crop_overlay)
                QTest.keyRelease(self.page.image, Qt.Key.Key_Space)
                self.assertEqual(self.page.image.mapToScene(self.page.image.viewport().rect().center()), view_center)
                self.assertEqual(self.page._overview[1], "composite")
                self.assertEqual(self.page.image._pixmap.pixmap().cacheKey(), composite_preview.cacheKey())
                self.assertIs(self.page._overview[0], composite_preview)
                self.page.preview_modes["emission"].click()
                self.assertFalse(self.page.busy)
                self.assertEqual(self.page._overview[1], "emission")
                cloud = self.page._overview[0].toImage().pixelColor(3, 3)
                self.assertGreater(cloud.red(), cloud.green())
                self.page.preview_button.click()
                self.assertFalse(self.page.busy)
                center = self.page.image.mapToScene(self.page.image.viewport().rect().center())
                self.assertAlmostEqual(center.x(), view_center.x(), delta=.5)
                self.assertAlmostEqual(center.y(), view_center.y(), delta=.5)
                self.assertEqual(self.page.image.transform(), view_transform)
                preview.assert_not_called()
                single.assert_not_called()

            self.page.image.setFocus()
            QTest.keyClick(self.page.image, Qt.Key.Key_1)
            self.assertEqual(self.page.zoom_bar.scale.text(), "100%")
            self.page.zoom_bar.plus.click()
            self.assertEqual(self.page.zoom_bar.scale.text(), "120%")
            QTest.keyClick(self.page.image, Qt.Key.Key_0)
            self.assertTrue(self.page.image._fit)
            self.assertEqual(saved[-1]["settings"]["region"], [0, 0, 21, 17])

            from meteorcraft_ui.backend.ha_output import compose, export_layers
            ready = self.page._ready_layers()
            rows = export_layers(base_path, ready, root, lambda: False, lambda text: None)
            with patch.object(ha_image, "export_composite", wraps=ha_image.export_composite) as export:
                composed = compose(base_path, [row for row in ready if row["include"]],
                                   self.page._state["settings"], lambda: False, root)
                self.assertNotIn("view", export.call_args.kwargs)
                self.assertEqual(export.call_args.kwargs["background_samples"], [[[8, 6], [31, 25]]])
            self.assertEqual(len(list(root.glob("*_Ha_对齐.tif"))), 2)
            aligned = tifffile.imread(rows[0]["output"])
            np.testing.assert_array_equal(aligned[:, :, 0], signal)
            np.testing.assert_array_equal(aligned[:, :, 1:3], 0)
            np.testing.assert_array_equal(aligned[:, :, 3], 65535)
            composite = tifffile.imread(composed)
            self.assertGreater(composite[2, 2, 0], base[2, 2, 0])
            np.testing.assert_array_equal(composite[20:, 25:], base[20:, 25:])
            np.testing.assert_array_equal(tifffile.imread(base_path), base)

            self.page.set_context(None, {}, None)
            saved[-1]["layers"][1]["coverage"].pop("outlines")
            self.page.hide()
            self.page.set_context(project, saved[-1], None, files_dir=files)
            self.app.processEvents()
            self.assertFalse(self.page.busy)
            self.assertIsNone(self.page._overview)
            self.page.show()
            self.app.processEvents()
            self._wait()
            self.assertIsNotNone(self.page._overview)
            self.page.preview_modes["emission"].click()
            self._wait()
            stepper.next.click()
            self._wait()
            self.assertEqual(self.page.image._coverage_paths[0].boundingRect().width(), 1)
            self.assertIn("100.0%", self.page.detail_label.text())
            self.assertFalse(self.page._state["layers"][2]["include"])
            self.assertFalse(self.page.suppress_background.isChecked())
            self.assertEqual(self.page._state["layers"][1]["background_samples"], [[8, 6], [31, 25]])
            self.assertTrue(self.page.go_export.isEnabled())

    def test_preview_cache_invalidates_for_changed_settings_and_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, source, mask = (root / f"{name}.tif" for name in ("base", "source", "mask"))
            signal = np.full((32, 40), 18000, np.uint16)
            rgb = np.full((32, 40, 3), (7000, 8000, 9000), np.uint16)
            tifffile.imwrite(base, rgb, photometric="rgb")
            tifffile.imwrite(source, signal)
            tifffile.imwrite(mask, np.full((32, 40), 255, np.uint8))
            state = {
                "base": {"kind": "external", "path": str(base), "signature": file_signature(base)},
                "layers": [{"path": str(source), "signature": file_signature(source), "mode": "identity",
                            "status": "ready", "model": {"kind": "identity"},
                            "coverage": {"ratio": 1, "bbox": [0, 0, 40, 32], "center": [20, 16]}}],
                "settings": {"suppress_background": False, "mask_path": str(mask)},
            }
            self.page.set_context(root / "test.mcproj", state, None)
            self.app.processEvents()
            self._wait()
            with patch.object(ha_image, "preview_views", wraps=ha_image.preview_views) as preview:
                self.assertTrue(self.page.preview_modes["composite"].isChecked())
                self.assertFalse(self.page.busy)
                preview.assert_not_called()
                self.page.preview_modes["emission"].click()
                self._wait()
                preview.assert_not_called()
                self.page.strength.setValue(50)
                self.page.preview_button.click()
                self._wait()
                self.assertEqual(preview.call_count, 1)
                self.assertEqual(preview.call_args.kwargs["strength"], .5)

                tifffile.imwrite(mask, np.zeros((32, 40), np.uint16))
                self.page.preview_button.click()
                self._wait()
                self.assertEqual(preview.call_count, 2)
                self.assertEqual(self.page._overview[0].toImage().pixelColor(3, 3).red(), 0)

                tifffile.imwrite(source, np.zeros((32, 40), np.uint8))
                self.page.preview_modes["composite"].click()
                self._wait()
                self.assertEqual(self.page._overview[1], "base")
                self.assertTrue(self.page.preview_modes["emission"].isEnabled())
                self.assertNotIn("composite", self.page._preview_cache)
                self.assertEqual(preview.call_count, 2)

                tifffile.imwrite(base, rgb.astype(np.uint8), photometric="rgb")
                self.assertFalse(self.page.preview_button.isEnabled())
                self.page._preview("composite")
                self.assertFalse(self.page._preview_cache)
                self.assertIn("重新选择", self.page.activity_hint.text())

    def test_stepper_shows_raw_photos_without_base_and_removes_only_current_photo(self):
        from meteorcraft_ui.ui.ha_strip import check_rect
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.page.set_context(root / "test.mcproj", {}, None)
            gray, rgb = root / "gray.tif", root / "rgb.tif"
            tifffile.imwrite(gray, np.full((13, 21), 32768, np.uint16))
            tifffile.imwrite(rgb, np.full((9, 15, 3), (90, 60, 30), np.uint8), photometric="rgb")
            stage_height = self.page.canvas_stack.height()
            self.page._import_layers([gray, rgb])
            self.assertEqual(self.page.canvas_stack.height(), stage_height)
            self.assertTrue(self.page.preview_modes["emission"].isEnabled())
            self.page.preview_modes["emission"].click()
            self._wait()
            stepper = self.page.stepper
            self.assertTrue(stepper.isVisible())
            self.assertEqual(stepper.position.text(), "1 / 2")
            strip = self.page.strip
            self.assertTrue(self.page.strip_panel.isVisible())
            self.assertTrue(self.page.separation_row.isVisible())
            self.assertFalse(self.page.separation.isEnabled())
            self.assertEqual(strip.currentRow(), 0)
            self.assertEqual(stepper.status.text(), "待配准")
            image = self.page.image._pixmap.pixmap().toImage()
            self.assertEqual((image.width(), image.height()), (21, 13))
            self.assertEqual(image.pixelColor(3, 2).red(), 128)
            stepper.next.click()
            self._wait()
            self.assertEqual(stepper.filename.text(), rgb.name)
            self.assertEqual(stepper.position.text(), "2 / 2")
            self.assertEqual(strip.currentRow(), 1)
            self.assertFalse(stepper.next.isEnabled())
            image = self.page.image._pixmap.pixmap().toImage()
            self.assertEqual((image.width(), image.height()), (15, 9))
            self.assertGreater(image.pixelColor(3, 2).red(), image.pixelColor(3, 2).blue())
            self.page.include_photo.click()
            self.assertFalse(self.page._current_layer()["include"])
            self.assertEqual(strip.item(1).checkState(), Qt.CheckState.Unchecked)
            rect = strip.visualItemRect(strip.item(1))
            QTest.mouseClick(strip.viewport(), Qt.MouseButton.LeftButton, pos=check_rect(rect).center())
            self.assertTrue(self.page.include_photo.isChecked())
            QTest.mouseClick(strip.viewport(), Qt.MouseButton.LeftButton, pos=strip.visualItemRect(strip.item(0)).center())
            self._wait()
            self.assertEqual(stepper.filename.text(), gray.name)
            self.assertIn(gray.name, self.page.detail_label.text())
            self.assertEqual(self.page._overview[0].width(), 21)
            self.page.toggle_canvas()
            self.assertFalse(self.page.strip_panel.isVisible())
            self.page.toggle_canvas()
            self.assertTrue(self.page.strip_panel.isVisible())
            stepper.next.click()
            self._wait()
            self.page.remove_button.click()
            self._wait()
            self.assertEqual(stepper.filename.text(), gray.name)
            self.assertTrue(self.page.include_photo.isChecked())
            self.page.remove_button.click()
            self.assertFalse(stepper.isVisible())
            self.assertFalse(self.page.strip_panel.isVisible())
            self.assertTrue(self.page.empty_canvas.isVisible())
            self.assertEqual(self.page.canvas_stack.height(), stage_height)

    def test_inactive_thumbnail_preserves_alpha_with_low_luma_and_saturation(self):
        from meteorcraft_ui.ui.ha_thumbnails import _thumbnail_images
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.tif"
            y, x = np.indices((90, 120))
            signal = (8000 + 22000*np.exp(-((x-60)**2 + (y-45)**2)/160)).astype(np.uint16)
            alpha = np.full(signal.shape, 65535, np.uint16)
            alpha[:, :10] = 0
            tifffile.imwrite(path, np.dstack((signal, alpha)), photometric="minisblack", extrasamples="unassalpha")
            active, inactive = _thumbnail_images(path, lambda: False)
            a = np.array(active.pixelColor(60, 45).getRgb()[:3])
            b = np.array(inactive.pixelColor(60, 45).getRgb()[:3])
            self.assertGreater(a[0], 160)
            self.assertGreater(b[0], b[2])
            self.assertLess(np.ptp(b), np.ptp(a) * .04)
            luma = np.array([.2126, .7152, .0722])
            self.assertAlmostEqual((b @ luma)/(a @ luma), .28, delta=.015)
            self.assertEqual(inactive.pixelColor(4, 45).alpha(), 0)

    def _load_live_preview_project(self, root, *, view="composite", reduced_motion=False):
        previous = self.app.property("meteorcraftReducedMotion")
        self.addCleanup(self.app.setProperty, "meteorcraftReducedMotion", previous)
        self.app.setProperty("meteorcraftReducedMotion", reduced_motion)
        base, source = root / "base.tif", root / "cloud.tif"
        tifffile.imwrite(base, np.full((12, 16, 3), 9000, np.uint16), photometric="rgb")
        tifffile.imwrite(source, np.full((12, 16), 18000, np.uint16))
        state = dict(base=dict(kind="external", path=str(base), signature=file_signature(base)),
                     layers=[dict(path=str(source), signature=file_signature(source), mode="identity",
                                  status="ready", model=dict(kind="identity"),
                                  coverage=dict(ratio=1, bbox=[0, 0, 16, 12], center=[8, 6]))])
        self.page.set_context(root / "test.mcproj", state, None)
        self.app.processEvents()
        self._wait()
        self.page.preview_modes[view].click()
        self._wait()
        return self.page

    def _wait_until(self, condition):
        timeout = monotonic() + 5
        while not condition() and monotonic() < timeout:
            QTest.qWait(10)
        self.assertTrue(condition(), self.page.activity_hint.text())

    def _assert_live_loading(self, text):
        page = self.page
        pill = page.preview_status
        self.assertTrue(pill.isVisible())
        self.assertTrue(pill.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertTrue(pill._spinner.isActive())
        self.assertEqual(pill.message.text(), text)
        self.assertFalse(page.busy)

    def _wait_live_done(self, view):
        page = self.page
        self._wait_until(lambda: not page._live_timer.isActive() and page._live_cancel is None)
        pill = page.preview_status
        self.assertTrue(pill.isVisible())
        self.assertFalse(pill._spinner.isActive())
        self.assertTrue(pill._timeout.isActive())
        self.assertEqual(pill.message.text(), "预览已更新")
        preview = page._preview_cache[view][1]
        self.assertEqual(page._overview, (preview, view))
        self.assertEqual(page.image._pixmap.pixmap().cacheKey(), preview.cacheKey())
        return preview.toImage().pixelColor(8, 6).red()

    def test_reduced_motion_shows_first_preview_and_static_loading_status(self):
        with TemporaryDirectory() as directory:
            page = self._load_live_preview_project(Path(directory), reduced_motion=True)
            self.assertTrue(page.empty_exit.seen)
            self.assertFalse(page.empty_exit.isVisible())
            self.assertTrue(page.image.isVisible())
            self.assertTrue(page.zoom_bar.isVisible())
            page.strength.setValue(35)
            pill = page.preview_status
            self.assertTrue(pill.isVisible())
            self.assertEqual(pill.message.text(), "正在更新合成预览…")
            self.assertFalse(pill._spinner.isActive())
            self._wait_live_done("composite")

    def test_separation_refreshes_current_emission_and_resets_on_double_click(self):
        with TemporaryDirectory() as directory:
            page = self._load_live_preview_project(Path(directory), view="emission")
            saved = []
            page.state_changed.connect(saved.append)
            default = page._draft_key()
            self.assertEqual(page.separation.value(), 50)
            self.assertTrue(page.separation.isEnabled())
            page.separation.slider.setSliderDown(True)
            page.separation.slider.setValue(25)
            page.separation.slider.setValue(0)
            self._assert_live_loading("正在更新星云信号预览…")
            self.assertGreater(self._wait_live_done("emission"), 0)
            self.assertTrue(page.separation.slider.isEnabled())
            self.assertFalse(saved)
            page.separation.slider.setSliderDown(False)
            self.assertEqual(saved[-1]["layers"][0]["separation"], 0)
            self.assertNotEqual(page._draft_key(), default)
            page.separation.setValue(100)
            self.assertEqual(self._wait_live_done("emission"), 0)
            page.suppress_background.click()
            self._assert_live_loading("正在更新星云信号预览…")
            self.assertFalse(saved[-1]["settings"]["suppress_background"])
            self.assertGreater(self._wait_live_done("emission"), 0)
            self._wait_until(page.preview_status.isHidden)
            self.assertFalse(page.preview_status._timeout.isActive())
            page.suppress_background.click()
            QTest.mouseDClick(page.separation_label, Qt.MouseButton.LeftButton)
            self.assertEqual(page.separation.slider.value(), 50)
            self.assertEqual(page._draft_key(), default)
            page.preview_modes["composite"].click()
            self._wait()
            self.assertFalse(page.separation_row.isVisible())
            self.assertFalse(page.strip_panel.isVisible())

    def test_composite_live_settings_update_canvas_and_detail_source(self):
        with TemporaryDirectory() as directory:
            page = self._load_live_preview_project(Path(directory))
            saved = []
            page.state_changed.connect(saved.append)
            render = ha_jobs.render_preview
            source = SimpleNamespace(renderer=lambda: None, current=lambda: True, context=None)

            def render_with_detail(*args, **kwargs):
                return (*render(*args, **kwargs), source)

            changes = (
                ("strength", page.strength.slider, 35),
                ("protection", page.protection, 0),
                ("overlap", page.overlap, "mean"),
                ("suppress_background", page.suppress_background, False),
            )
            with patch.object(ha_jobs, "render_preview", side_effect=render_with_detail) as preview:
                page.strength.slider.setSliderDown(True)
                for key, control, value in changes:
                    with self.subTest(setting=key):
                        before = page._overview[0].cacheKey()
                        if control is page.overlap:
                            control.setCurrentIndex(control.findData(value))
                        elif control is page.suppress_background:
                            control.click()
                        else:
                            control.setValue(value)
                        self._assert_live_loading("正在更新合成预览…")
                        self.assertTrue(control.isEnabled())
                        self._wait_live_done("composite")
                        self.assertNotEqual(page._overview[0].cacheKey(), before)
                        self.assertIs(page._detail_source, source)
                        self.assertIs(page.detail.renderer_factory, source.renderer)
                        preview.assert_called_once()
                        self.assertTrue(preview.call_args.kwargs["want_detail"])
                        self.assertEqual(preview.call_args.args[2][key], value)
                        preview.reset_mock()
                        if key == "strength":
                            self.assertFalse(saved)
                            page.strength.slider.setSliderDown(False)
                        self.assertEqual(saved[-1]["settings"][key], value)

    def test_composite_settings_in_emission_only_show_switch_hint(self):
        with TemporaryDirectory() as directory:
            page = self._load_live_preview_project(Path(directory), view="emission")
            before = page._overview
            with patch.object(ha_jobs, "render_preview", wraps=ha_jobs.render_preview) as preview:
                page.strength.setValue(45)
                page.overlap.setCurrentIndex(page.overlap.findData("mean"))
                pill = page.preview_status
                self.assertTrue(pill.isVisible())
                self.assertEqual(pill.message.text(), "参数已保存，切换至「合成预览」查看效果")
                self.assertFalse(pill._spinner.isActive())
                self.assertTrue(pill._timeout.isActive())
                self.assertFalse(page._live_timer.isActive())
                self._wait_until(pill.isHidden)
                preview.assert_not_called()
                self.assertEqual(page._overview, before)
                page.preview_modes["composite"].click()
                self._wait()
                preview.assert_called_once()
                self.assertEqual(preview.call_args.args[2]["strength"], 45)
                self.assertEqual(preview.call_args.args[2]["overlap"], "mean")

                page.preview_modes["emission"].click()
                self._wait()
                preview.reset_mock()
                page.separation.setValue(0)
                page.protection.setValue(20)
                self._assert_live_loading("正在更新星云信号预览…")
                self._wait_live_done("emission")
                self._wait_until(lambda: pill.message.text() == "参数已保存，切换至「合成预览」查看效果")
                preview.assert_called_once()
                self.assertFalse(preview.call_args.kwargs["want_detail"])

    def test_rapid_changes_cancel_running_preview_and_ignore_its_result(self):
        with TemporaryDirectory() as directory:
            page = self._load_live_preview_project(Path(directory))
            before = page._overview
            first_started, release_first, latest_started, release_latest = (Event() for _ in range(4))
            requests = []

            def render(path, layers, settings, cancelled, **kwargs):
                strength = settings["strength"]
                requests.append((strength, cancelled))
                started, release = (first_started, release_first) if strength == 30 else (latest_started, release_latest)
                started.set()
                if not release.wait(5):
                    raise RuntimeError("测试预览未释放。")
                image = np.full((12, 16, 3), strength, np.uint8)
                return {"composite": image}, (16, 12), (), ()

            with patch.object(ha_jobs, "render_preview", side_effect=render):
                try:
                    page.strength.setValue(30)
                    self._wait_until(first_started.is_set)
                    page.strength.setValue(50)
                    page.strength.setValue(75)
                    self.assertTrue(requests[0][1]())
                    release_first.set()
                    self._wait_until(latest_started.is_set)
                    self._assert_live_loading("正在更新合成预览…")
                    self.assertEqual(page._overview, before)
                    release_latest.set()
                    self.assertEqual(self._wait_live_done("composite"), 75)
                    self.assertEqual([value for value, _ in requests], [30, 75])
                finally:
                    release_first.set()
                    release_latest.set()

    def test_live_preview_errors_and_context_changes_stop_status_timers(self):
        with TemporaryDirectory() as directory:
            page = self._load_live_preview_project(Path(directory))
            pill = page.preview_status
            with patch.object(ha_jobs, "render_preview", side_effect=ValueError("预览读取失败。")) as preview:
                page.strength.setValue(30)
                self._wait_until(pill.isHidden)
                self.assertEqual(page.activity_hint.text(), "预览读取失败。")
                self.assertFalse(pill._spinner.isActive())
                page.strength.setValue(65)
                self._assert_live_loading("正在更新合成预览…")
                page.set_context(None, {}, None)
                self.assertTrue(pill.isHidden())
                self.assertFalse(pill._spinner.isActive())
                self.assertFalse(pill._timeout.isActive())
                self.assertFalse(page._live_timer.isActive())
                preview.assert_called_once()

    def test_manual_point_is_taken_from_native_pixel_crop(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, source = root / "base.tif", root / "source.tif"
            signal = np.arange(260 * 310, dtype=np.uint16).reshape(260, 310)
            tifffile.imwrite(base, np.repeat(signal[..., None], 3, axis=2), photometric="rgb")
            tifffile.imwrite(source, signal)
            layer = {"path": str(source), "signature": file_signature(source)}
            path, *images = manual_images(base, layer, lambda: False)

            def read_region(kind, point, cancelled):
                return manual_region(path, layer, kind, point, cancelled)

            dialog = ManualPairsDialog(self.page, *images, [], read_region)
            dialog.show()
            try:
                def choose(view, x, y):
                    view.point_selected.emit(x, y)
                    timeout = monotonic() + 5
                    while dialog._job is not None and monotonic() < timeout:
                        QTest.qWait(10)
                    self.assertIsNotNone(view.region, dialog.instructions.text())
                    view.point_selected.emit(0, 0)

                choose(dialog.source, .9, .8)
                choose(dialog.target, .8, .9)
                self.assertEqual(dialog.pairs, [{"source": [118., 68.], "target": [118., 68.]}])
                self.assertFalse(dialog.apply.isEnabled())
            finally:
                dialog.reject()
                dialog.deleteLater()
                self.app.processEvents()

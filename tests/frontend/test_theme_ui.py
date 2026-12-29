"""Verify rendered control styling and the Windows launcher version resources."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, QPoint, QRect, Qt
from PyQt6.QtGui import QColor, QImage, QPalette
from PyQt6.QtWidgets import QApplication, QComboBox, QFrame, QLabel, QMenu, QPushButton, QStyle, QStyleOptionButton

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.import_dialog import ImportMaterialsDialog
from meteorcraft_ui.ui.meteors import MeteorCanvas
from meteorcraft_ui.ui.theme import TOKENS, apply_theme
from meteorcraft_ui.ui.widgets import CanvasStage
from meteorcraft_ui.ui.window import MainWindow


RECIPE = Path(__file__).resolve().parents[2] / "packaging" / "windows"
SPEC = importlib.util.spec_from_file_location("windows_freeze", RECIPE / "freeze.py")
freeze = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(freeze)


class LauncherVersionTests(unittest.TestCase):
    def test_assembly_file_version(self):
        self.assertEqual(freeze.assembly_file_version("1.1"), "1.1.0.0")
        self.assertEqual(freeze.assembly_file_version("1.1.2"), "1.1.2.0")
        self.assertEqual(freeze.assembly_file_version("1.1.2.3"), "1.1.2.3")
        for invalid in ("1", "1.1.2.3.4", "1..2", "1.-2", "1.2rc1", "1.65535"):
            with self.subTest(version=invalid), self.assertRaises(ValueError):
                freeze.assembly_file_version(invalid)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows version resources")
    def test_compiled_launcher_versions(self):
        windows = Path(os.environ["WINDIR"])
        csc = windows / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        if not csc.is_file():
            self.skipTest("requires the .NET Framework C# compiler")
        powershell = windows / "System32/WindowsPowerShell/v1.0/powershell.exe"
        with TemporaryDirectory() as folder:
            recipe = Path(folder)
            assembly_info = freeze.write_launcher_assembly_info(recipe, freeze.VERSION)
            exe = recipe / "MeteorCraft.exe"
            command = [str(csc), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                       "/reference:System.Windows.Forms.dll", f"/out:{exe}",
                       str(RECIPE / "Launcher.cs"), str(assembly_info)]
            compiled = subprocess.run(command, capture_output=True, text=True, errors="replace")
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            versions = subprocess.check_output(
                [str(powershell), "-NoProfile", "-Command",
                 "$version = [Diagnostics.FileVersionInfo]::GetVersionInfo($env:METEOR_LAUNCHER_EXE); "
                 "$version.FileVersion; $version.ProductVersion"],
                env={**os.environ, "METEOR_LAUNCHER_EXE": str(exe)},
                text=True,
            ).splitlines()
            self.assertEqual(versions, [freeze.assembly_file_version(freeze.VERSION), freeze.VERSION])


class ThemeUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the application alive while Qt drains closed windows between tests.
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        apply_theme(self.app, "dark")
        self.addCleanup(apply_theme, self.app, "dark")

    def _window(self):
        window = MainWindow()
        window.allow_close = True

        def dispose():
            window.close()
            window.deleteLater()
            self.app.sendPostedEvents(window, QEvent.Type.DeferredDelete)

        self.addCleanup(dispose)
        return window

    def test_workspace_geometry_and_type_in_both_themes(self):
        window = self._window()
        window.show_project("画布检查", "example.mcproj", False)
        window.set_materials({"sources": [{"id": "base", "path": "base.tif", "usage": "base",
                                          "content_role": "sky"}]})
        window.show()
        materials, pano, ha, meteors, export = (
            window._materials, window._panorama, window._ha, window._meteors, window._export)
        pages = {
            "panorama": (pano.toolbar, pano.view.empty_state, pano.hint, pano.materials),
            "ha": (ha.toolbar, ha.empty_canvas, ha.guidance_hint, ha.panorama_button),
            "meteors": (meteors.toolbar.parentWidget(), meteors.canvas.stack.widget(1),
                        meteors.inspector.action_hint, meteors.inspector.action),
            "export": (export.toolbar, export.empty_overlay, export.hint, export.action),
        }

        def bounds(widget):
            return QRect(widget.mapTo(window, QPoint()), widget.size())

        for mode in ("dark", "light"):
            apply_theme(self.app, mode)
            for width, height in ((720, 550), (1280, 800)):
                window.resize(width, height)
                frames, overlays, imports, titles = [], [], [], []
                for key in ("materials", *pages):
                    with self.subTest(mode=mode, width=width, page=key):
                        window._navigate(key)
                        self.app.processEvents()
                        if key in pages:
                            toolbar, empty, hint, action = pages[key]
                            stage = window._stage_pages.currentWidget().findChild(CanvasStage)
                            self.assertEqual(toolbar.height(), TOKENS["toolbar_height"])
                            self.assertEqual(bounds(stage).top() - bounds(toolbar).bottom() - 1, 8)
                            frames.append(bounds(stage))
                            self.assertTrue(empty.isVisible())
                            overlays.append(bounds(empty))
                            self.assertEqual(bounds(empty).top(), bounds(stage).top() + stage.body.contentsMargins().top())
                            self.assertFalse(any(b.text() == "展开画布" for b in stage.findChildren(QPushButton)))
                            self.assertTrue(empty.hint.wordWrap())
                            self.assertEqual(empty.hint.property("role"), "muted")
                            self.assertEqual(empty.hint.alignment(), Qt.AlignmentFlag.AlignCenter)
                            self.assertEqual(empty.hint.font().pixelSize(), TOKENS["font_md"])
                            self.assertEqual(empty.icon.height(), 40)
                            self.assertLess(bounds(empty.icon).bottom(), bounds(empty.hint).top())
                            self.assertTrue(bounds(empty).contains(bounds(empty.hint)))
                        if key in ("ha", "meteors"):
                            modes = toolbar.layout().itemAt(0).widget()
                            self.assertLess(modes.width(), toolbar.width() // 2)
                            self.assertEqual(modes.width(), modes.sizeHint().width())
                            button = ha.add_button if key == "ha" else meteors.import_button
                            imports.append(bounds(button))
                            self.assertEqual(imports[-1].right(), bounds(toolbar).right())
                        if key == "ha":
                            self.assertFalse(ha.stepper.isVisible())
                            self.assertFalse(ha.strip_panel.isVisible())
                            self.assertFalse(ha.separation_row.isVisible())
                        if key == "meteors":
                            self.assertFalse(meteors.stepper.isVisible())
                        if window._drawer_button.isVisible():
                            window._drawer_button.click()
                            self.app.processEvents()
                        inspector = window._inspector_pages.currentWidget()
                        title, = [w for w in inspector.findChildren(QLabel) if w.property("role") == "tileTitle"]
                        self.assertTrue(title.isVisible())
                        self.assertEqual(title.font().pixelSize(), TOKENS["font_lg"])
                        self.assertTrue(title.font().bold())
                        titles.append(bounds(title))
                        if key == "materials":
                            self.assertTrue(inspector.preview.isVisible())
                            self.assertTrue(inspector.metadata.isVisible())
                            self.assertTrue(inspector.next_action.isVisible())
                            self.assertEqual(bounds(inspector.next_action).bottom(), bounds(inspector).bottom())
                        if key in pages:
                            self.assertEqual(hint.property("role"), "caption")
                            self.assertTrue(hint.wordWrap())
                            self.assertEqual(hint.font().pixelSize(), TOKENS["font_sm"])
                            self.assertEqual(bounds(hint).top() - bounds(title).bottom() - 1, 8)
                            self.assertEqual(bounds(action).top() - bounds(hint).bottom() - 1, 8)
                            self.assertTrue(bounds(inspector).contains(bounds(action)))
                            self.assertGreaterEqual(action.width(), action.sizeHint().width())
                        if key == "meteors":
                            self.assertFalse(meteors.inspector.badge.isVisible())
                            visible = [b for b in inspector.findChildren(QPushButton) if b.isVisible()]
                            self.assertEqual(visible, [meteors.inspector.action])
                        if window._drawer_button.isVisible():
                            window._drawer_button.click()
                self.assertEqual(frames, [frames[0]] * 4)
                self.assertEqual(overlays, [overlays[0]] * 4)
                self.assertEqual(titles, [titles[0]] * 5)
                self.assertEqual(imports[0].topRight(), imports[1].topRight())
                self.assertEqual(imports[0].height(), imports[1].height())
                self.assertEqual(ha.skip_button.property("role"), "subtle")
                for button in (materials.inspector.next_action, materials.inspector.apply_usage,
                               materials.empty_import_button, pano.materials, pano.start, pano.adopt_button,
                               ha.panorama_button, ha.prepare_button, ha.adopt_button, ha.skip_button, meteors.inspector.action,
                               meteors.compact_action, export.action):
                    button.ensurePolished()
                    self.assertEqual(button.height(), TOKENS["action_height"], button.text())
                    self.assertEqual(button.font().pixelSize(), TOKENS["font_md"], button.text())
                    if button.property("role") == "primary":
                        self.assertTrue(button.font().bold(), button.text())
                pano.update("local", "auto", 2, False, None)
                self.assertTrue(pano.start.font().bold())
                self.assertEqual(pano.start.height(), TOKENS["action_height"])
                pano.update("", "auto", 0, False, None)

    def test_loaded_photo_steppers_keep_stage_bounds_in_both_themes(self):
        import numpy as np
        import tifffile
        from PyQt6.QtTest import QTest
        from meteorcraft_ui.ui.ha_jobs import file_signature

        with TemporaryDirectory() as directory:
            path = Path(directory) / "待配准-01.tif"
            tifffile.imwrite(path, np.full((14, 30), 32000, np.uint16))
            window = self._window()
            window.show_project("翻页", "example.mcproj", False, page="ha")
            window.show()
            ha, meteors = window._ha, window._meteors
            ha.set_context("example.mcproj", {"layers": [{"path": str(path), "signature": file_signature(path)}]}, None)
            window.set_materials({"sources": [{"id": "a", "path": str(path), "usage": "meteor"}]})
            ha.preview_modes["emission"].click()
            for _ in range(200):
                if not ha.busy:
                    break
                QTest.qWait(10)
            self.assertFalse(ha.busy)
            self.assertEqual(ha._overview[1], "raw")
            for theme in ("dark", "light"):
                apply_theme(self.app, theme)
                for size in ((720, 550), (1280, 800)):
                    window.resize(*size)
                    frames = []
                    for key in ("panorama", "ha", "meteors", "export"):
                        window._navigate(key)
                        self.app.processEvents()
                        stage = window._stage_pages.currentWidget().findChild(CanvasStage)
                        frames.append(QRect(stage.mapTo(window, QPoint()), stage.size()))
                        if key == "ha":
                            self.assertTrue(ha.strip_panel.isVisible())
                            strip = QRect(ha.strip_panel.mapTo(window, QPoint()), ha.strip_panel.size())
                            self.assertEqual(strip.top() - frames[-1].bottom() - 1, 8)
                            self.assertEqual(strip.left(), frames[-1].left())
                            self.assertEqual(strip.width(), frames[-1].width())
                            # The sheet and the canvas together fill the shared stage bounds.
                            frames[-1] = frames[-1].united(strip)
                        if key in ("ha", "meteors"):
                            stepper = (ha if key == "ha" else meteors).stepper
                            self.assertTrue(stepper.isVisible())
                            self.assertEqual(stepper.position.text(), "1 / 1")
                            self.assertEqual(stepper.filename.text(), path.name)
                            controls = [stepper.previous, stepper.position, stepper.next, stepper.filename]
                            for left, right in zip(controls, controls[1:]):
                                self.assertLess(left.geometry().right(), right.x())
                                self.assertAlmostEqual(left.geometry().center().y(), right.geometry().center().y(), delta=1)
                    self.assertEqual(frames, [frames[0]] * 4)

    def test_workbench_canvas_checker_and_material_usage_card_in_both_themes(self):
        from meteorcraft_ui.ui.materials import Material
        window = self._window()
        material = Material.from_source({"id": "a", "path": "a.tif"})
        inspector = window._materials.inspector
        image = QImage(24, 12, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        for mode in ("dark", "light"):
            apply_theme(self.app, mode)
            for purpose in ("unknown", "base", "ha", "meteor"):
                inspector.set_material(material, purpose)
                self.assertEqual(inspector.usage_card.isHidden(), purpose != "unknown")
            for view in (window._panorama.view, window._panorama.external_view, window._ha.image,
                         window._meteors.canvas.image, window._meteors.manual_dialog.image, window._export.image):
                view.resize(240, 160)
                view.set_image(image)
                view.original_pixels()
                pixels = view.viewport().grab().toImage()
                self.assertEqual({pixels.pixelColor(x, 6).name() for x in range(4, 36)},
                                 {TOKENS["canvas"], TOKENS["canvas_checker"]})

    def test_material_counter_blends_into_navigation(self):
        window = self._window()
        count = window._material_count
        count.setText("8")
        button = count.parentWidget()
        button.resize(160, 40)
        for mode in ("dark", "light"):
            apply_theme(self.app, mode)
            for checked in (True, False):
                with self.subTest(mode=mode, checked=checked):
                    button.setChecked(checked)
                    button.layout().activate()
                    image = button.grab().toImage()
                    x = count.x()
                    y = count.geometry().center().y()
                    self.assertEqual(image.pixelColor(x, y), image.pixelColor(x - 1, y))

    def test_popup_corners_in_both_themes(self):
        combo = QComboBox()
        combo.addItems(["局部接片", "360° 全景"])
        combo.show()
        self.addCleanup(combo.close)
        menu = QMenu()
        menu.addAction("局部接片")
        self.addCleanup(menu.close)
        for mode in ("dark", "light"):
            apply_theme(self.app, mode)
            for control in (combo, menu):
                with self.subTest(mode=mode, control=type(control).__name__):
                    if control is combo:
                        combo.showPopup()
                        popup = combo.view().window()
                    else:
                        menu.popup(QPoint(20, 20))
                        popup = menu
                    self.app.processEvents()
                    self.assertTrue(popup.isVisible())
                    self.assertTrue(popup.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
                    self.assertTrue(popup.windowFlags() & Qt.WindowType.NoDropShadowWindowHint)
                    image = popup.grab().toImage()
                    self.assertEqual(image.pixelColor(0, 0).alpha(), 0)
                    self.assertEqual(image.pixelColor(image.width() // 2, 2), QColor(TOKENS["surface_1"]))
                    popup.hide()

    def test_switch_themes_and_render_button_border_and_focus(self):
        app = self.app
        button = QPushButton()
        button.resize(96, 32)
        self.addCleanup(button.close)
        button.show()
        button.activateWindow()
        app.processEvents()

        for mode, face in (("dark", "#323232"), ("light", "#ffffff"), ("dark", "#323232")):
            with self.subTest(mode=mode):
                apply_theme(app, mode)
                app.processEvents()
                self.assertEqual(app.property("meteorcraftTheme"), mode)
                self.assertEqual(app.palette().color(QPalette.ColorRole.Button), QColor(face))
                self.assertEqual(app.palette().color(QPalette.ColorRole.Base), QColor(TOKENS["input_bg"]))
                pixels = button.grab().toImage()
                x = pixels.width() // 2
                self.assertEqual(pixels.pixelColor(x, 3), QColor(face))
                if mode == "light":
                    for raised, surrounding in (("button_bg", "recessed"),
                                                 ("segment_active_bg", "recessed"),
                                                 ("nav_active_bg", "bg_nav")):
                        self.assertGreater(QColor(TOKENS[raised]).lightness(),
                                           QColor(TOKENS[surrounding]).lightness())
                    self.assertLess(pixels.pixelColor(x, 0).lightness(), 255)
                    self.assertEqual(pixels.pixelColor(x, 1), QColor(face))
                    button.clearFocus()
                    button.setFocus(Qt.FocusReason.TabFocusReason)
                    app.processEvents()
                    self.assertTrue(button.property("keyboardFocus"))
                    focused = button.grab().toImage()
                    self.assertEqual(focused.pixelColor(x, 1), QColor(TOKENS["accent_outline"]))
                    button.clearFocus()
                else:
                    self.assertGreater(pixels.pixelColor(x, 1).lightness(), QColor(face).lightness())
                    self.assertEqual(pixels.pixelColor(x, 2), QColor(face))

    def test_external_panorama_choices_share_regular_button_styling_in_both_themes(self):
        window = self._window()
        window.show_project("外部全景", "example.mcproj", False, "panorama")
        window.show()
        page = window._panorama
        page._external_key = ("example.mcproj", ("adopted.tiff",))
        page.has_ha = True
        page._toggle_external()
        buttons = (page.adopt_button, page.skip_ha, page.switch_canvas)
        self.assertEqual([button.text() for button in buttons],
                         ["前往 Hα 对齐与叠加", "直接前往流星处理", "使用素材拼接底图"])
        self.assertEqual(page.step.text(), "已采用外部全景")
        self.assertEqual(page.hint.text(), "adopted.tiff")

        for mode in ("dark", "light"):
            with self.subTest(mode=mode):
                apply_theme(self.app, mode)
                self.app.processEvents()
                group = buttons[0].parentWidget()
                self.assertEqual(group.y(), page.hint.y() + page.hint.height() + 8)
                self.assertEqual(group.layout().spacing(), 8)
                self.assertEqual(group.layout().count(), len(buttons))
                for index, button in enumerate(buttons):
                    self.assertIs(group.layout().itemAt(index).widget(), button)
                    self.assertTrue(button.isVisible())
                    self.assertIsNone(button.property("role"))
                    self.assertEqual(button.height(), 36)
                    self.assertEqual(button.font().pixelSize(), 13)
                    self.assertEqual(button.y(), index * (36 + 8))
                    face = button.grab().toImage().pixelColor(button.width() // 2, 3)
                    self.assertEqual(face, QColor(TOKENS["button_bg"]))

    def test_progress_stop_role_and_floating_shadows_follow_theme(self):
        window = self._window()
        dialog = ImportMaterialsDialog("base", window)
        self.addCleanup(dialog.close)
        progress = window.progress_overlay
        self.assertEqual(progress.stop_button.property("role"), "progressStop")
        self.assertEqual(progress.stop_button.styleSheet(), "")
        shadows = (
            progress.progress_card.graphicsEffect(),
            window._banner_shadow,
            window._home_shadow,
            dialog.findChild(QFrame, "importMaterialsPanel").graphicsEffect(),
        )
        dark_color = QColor(TOKENS["float_shadow"])
        for mode in ("dark", "light", "dark"):
            with self.subTest(mode=mode):
                apply_theme(self.app, mode)
                self.app.processEvents()
                expected = QColor(TOKENS["float_shadow"])
                if mode == "light":
                    self.assertNotEqual(expected, dark_color)
                for shadow in shadows:
                    self.assertEqual(shadow.color(), expected)

    def test_meteor_zoom_button_fits_full_text_in_both_themes(self):
        canvas = MeteorCanvas()
        self.addCleanup(canvas.close)
        canvas.resize(480, 320)
        canvas.show()
        button = canvas.pixels
        self.assertEqual(button.parentWidget().objectName(), "meteorZoomBar")
        self.assertEqual(button.text(), "100%")
        for mode in ("dark", "light"):
            with self.subTest(mode=mode):
                apply_theme(self.app, mode)
                self.app.processEvents()
                text_width = button.fontMetrics().horizontalAdvance("100%")
                self.assertGreaterEqual(button.width(), text_width + 10)
                option = QStyleOptionButton()
                button.initStyleOption(option)
                content = button.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, button)
                self.assertGreaterEqual(content.width(), text_width)

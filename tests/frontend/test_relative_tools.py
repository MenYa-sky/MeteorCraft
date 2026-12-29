"""Exercise the relative UI fit, group chain, TIFF outputs and persistence with tiny images."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from PyQt6 import QtCore, QtTest, QtWidgets

from tests.frontend.package_fixture import read_project, write_project
from meteorcraft_ui.application import relative_tools as actions
from meteorcraft_ui.application.session import ProjectError, ProjectSession
from meteorcraft_ui.backend.project import ProjectBackend
from meteorcraft_ui.backend.relative_tools import RelativeBackend
from meteorcraft_ui.ui.manual import scene_point
from meteorcraft_ui.ui.materials import MaterialsPage
from meteorcraft_ui.ui.relative_tools import ExportDialog, StarPairsDialog


class RelativeToolsTest(unittest.TestCase):
    def test_manual_anchor_group_matching_delivery_and_reopen(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.assertIsNotNone(app)
        backend = ProjectBackend(Path(__file__).resolve().parents[2])
        relative = RelativeBackend(backend)
        with TemporaryDirectory(dir=os.environ.get("METEOR_RELATIVE_TEST_ROOT")) as tmp:
            root = Path(tmp)
            self._exercise(root, backend, relative)

    def test_group_change_rejects_solve_result_and_expires_affected_profile_attempts(self):
        backend = ProjectBackend(Path(__file__).resolve().parents[2])
        method = backend._verified_imports(("batch_solver",))["batch_solver"].PROFILE_FALLBACK_METHOD
        with TemporaryDirectory(dir=os.environ.get("METEOR_RELATIVE_TEST_ROOT")) as tmp:
            root = Path(tmp)
            path = root / "project.mcproj"
            groups = [{"id": key, "name": key, "anchor_id": None} for key in ("old", "new", "other")]
            sources = []
            for name, group in (("target", "old"), ("peer", "old"), ("reference", "new"), ("unrelated", "other")):
                tifffile.imwrite(root / f"{name}.tif", np.zeros((40, 60, 3), np.uint16), photometric="rgb")
                sources.append(dict(id=name, path=f"{name}.tif", usage="base", group_id=group, content_role="sky"))
            journal = {row["id"]: dict(id=row["id"], method=method, status="failed") for row in sources}
            journal["target-blind"] = dict(id="target", method="blind", status="failed")
            write_project(path, dict(schema_version=1, groups=groups, sources=sources, auto_attempts_v2=journal))
            session = ProjectSession(backend._root)
            try:
                session.open(path)
                request = session.create_processing_request("solve")
                self.assertEqual(request["snapshot"]["sources"][0]["group_id"], "old")
                actions.move(session, actions.capture(session), ("target",), "new")
                result = {"kind": "solve", "state": "completed", "items": [],
                          "_journal": {"stale": dict(id="target", method=method, status="failed")},
                          "_source_patches": {"target": {"last_catalog_solve": {"status": "failed"}}}}
                self.assertEqual(session.apply_processing_result(request, result)["state"], "stale")
                followup = session.create_processing_request("solve")
                self.assertEqual(followup["snapshot"]["sources"][0]["group_id"], "new")
                self.assertNotIn("last_catalog_solve", followup["snapshot"]["sources"][0])
                self.assertEqual(set(followup["snapshot"]["auto_attempts_v2"]), {"target-blind", "unrelated"})
                session.save()
                persisted = read_project(path)
                self.assertEqual(set(persisted["auto_attempts_v2"]), {"target-blind", "unrelated"})
            finally:
                session.close()

    def test_group_dialog_reserves_task_until_commit_or_cancel(self):
        from meteorcraft_ui.app import ProjectController
        from meteorcraft_ui.relative_tools import install
        from meteorcraft_ui.ui.window import MainWindow

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        backend = ProjectBackend(Path(__file__).resolve().parents[2])
        with TemporaryDirectory(dir=os.environ.get("METEOR_RELATIVE_TEST_ROOT")) as tmp:
            session = ProjectSession(backend._root)
            session.create("group-test", tmp)
            window = MainWindow()
            controller = ProjectController(session, window)
            controller._refresh()
            tools = getattr(controller, "relative_tools", None) or install(controller)
            observations = []

            def edit(dialog):
                loop = QtCore.QEventLoop()

                def dispatch():
                    controller.exports.inspect_pending = True
                    controller.exports.flush()
                    observations.append(("dialog", controller.busy, controller.exports.inspect_pending))
                    loop.quit()

                QtCore.QTimer.singleShot(0, dispatch)
                loop.exec()
                dialog.fields["name"].setText("同镜头")
                return QtWidgets.QDialog.DialogCode.Accepted

            def task_start(kind, **kwargs):
                groups = [row["name"] for row in actions.capture(session)[2]["groups"]]
                observations.append((kind, controller.busy, window._task_kind, groups[-1]))
                return True

            try:
                with patch("meteorcraft_ui.relative_tools.GroupDialog.exec", edit), patch.object(
                    controller.processing, "start", side_effect=task_start,
                ):
                    tools.edit_group(None)
                    app.processEvents()
                self.assertEqual(observations, [("dialog", True, True),
                                                ("export_inspect", False, "", "同镜头")])

                def cancelled_edit(dialog):
                    tools.cancel()
                    dialog.fields["name"].setText("不保存")
                    return QtWidgets.QDialog.DialogCode.Accepted

                with patch("meteorcraft_ui.relative_tools.GroupDialog.exec", cancelled_edit):
                    tools.edit_group(None)
                self.assertEqual([row["name"] for row in actions.capture(session)[2]["groups"]][-1], "同镜头")
                self.assertFalse(controller.busy)
            finally:
                window.allow_close = True
                window.close()
                app.processEvents()
                session.close()

    def test_batch_usage_menu_preserves_existing_participation_and_rejects_invalid_selection(self):
        from meteorcraft_ui.app import ProjectController
        from meteorcraft_ui.relative_tools import install
        from meteorcraft_ui.ui.window import MainWindow

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        backend = ProjectBackend(Path(__file__).resolve().parents[2])
        with TemporaryDirectory(dir=os.environ.get("METEOR_RELATIVE_TEST_ROOT")) as tmp:
            root = Path(tmp)
            photos = {}
            for name in ("disabled", "meteor", "unselected"):
                photos[name] = root / f"{name}.tif"
                tifffile.imwrite(photos[name], np.zeros((40, 60, 3), np.uint16), photometric="rgb")
            path = root / "project.mcproj"
            write_project(path, dict(schema_version=1, sources=[
                dict(id="disabled", path=photos["disabled"].name, usage="base", base_enabled=False,
                     meteor_enabled=False),
                dict(id="meteor", path=photos["meteor"].name, usage="meteor", meteor_enabled=True),
                dict(id="unselected", path=photos["unselected"].name, usage="base"),
            ]))
            hashes = {key: hashlib.sha256(photo.read_bytes()).digest() for key, photo in photos.items()}
            session = ProjectSession(backend._root)
            session.open(path)
            window = MainWindow()
            controller = ProjectController(session, window)
            controller._refresh()
            tools = getattr(controller, "relative_tools", None) or install(controller)
            try:
                captured = actions.capture(session)
                with self.assertRaises(ProjectError):
                    actions.set_material_usages(session, captured, ["disabled", "missing"], "both")
                self.assertFalse(session.dirty)
                pending = session.create_processing_request("solve", "base")
                actions.set_material_usages(session, captured, ["disabled", "meteor"], "both")
                self.assertEqual(session.apply_processing_result(pending, {
                    "kind": "solve", "state": "completed", "items": [],
                })["state"], "stale")
                session.save()
                document = read_project(path)
                disabled, meteor, unselected = document["sources"]
                self.assertEqual((disabled["usage"], disabled["base_enabled"], disabled["meteor_enabled"]),
                                 ("both", False, True))
                self.assertEqual((meteor["usage"], meteor["base_enabled"], meteor["meteor_enabled"]),
                                 ("both", True, True))
                self.assertEqual(unselected["usage"], "base")
                self.assertEqual(document["meteorcraft_ui"]["material_stale"], {"base": True, "meteor": True})
                self.assertEqual(hashes, {key: hashlib.sha256(photo.read_bytes()).digest()
                                          for key, photo in photos.items()})
            finally:
                window.allow_close = True
                window.close()
                app.processEvents()
                session.close()

    def test_classification_and_group_filter(self):
        from meteorcraft_ui.app import ProjectController
        from meteorcraft_ui.relative_tools import install
        from meteorcraft_ui.ui.window import MainWindow

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        backend = ProjectBackend(Path(__file__).resolve().parents[2])
        with TemporaryDirectory(dir=os.environ.get("METEOR_RELATIVE_TEST_ROOT")) as tmp:
            root = Path(tmp)
            path = root / "project.mcproj"
            groups = [{"id": key, "name": name} for key, name in (("east", "东机位"), ("west", "西机位"))]
            sources = []
            for name, group in (("one", "east"), ("two", "east"), ("three", "west")):
                tifffile.imwrite(root / f"{name}.tif", np.zeros((40, 60, 3), np.uint16), photometric="rgb")
                sources.append(dict(id=name, path=f"{name}.tif", usage="both", group_id=group,
                                    content_role="sky", role_confirmed_by="user"))
            write_project(path, dict(schema_version=1, groups=groups, sources=sources))
            session = ProjectSession(backend._root)
            session.open(path)
            window = MainWindow()
            controller = ProjectController(session, window)
            controller._refresh()
            tools = getattr(controller, "relative_tools", None) or install(controller)
            try:
                page = window._materials
                self.assertIsInstance(page, MaterialsPage)
                self.assertEqual(page.model.rowCount(), 3)
                page.group_filter.setCurrentIndex(page.group_filter.findData("east"))
                self.assertEqual([row.source_id for row in page.model.rows], ["one", "two"])
                name_index = page.model.index(0, page.model.NAME)
                self.assertIn("东机位", page.model.data(name_index, QtCore.Qt.ItemDataRole.DisplayRole))
                def menu_entries(point):
                    entries = []
                    def capture(menu, *args):
                        entries.extend(action.text() for action in menu.actions())
                    with patch.object(QtWidgets.QMenu, "exec", new=capture):
                        controller._material_menu(point)
                    return entries
                for purpose in ("base", "meteor"):
                    page._change_purpose(purpose)
                    point = page.table.visualRect(page.model.index(0, 0)).center()
                    page.table.selectRow(0)
                    self.assertEqual(menu_entries(point), [page.remove_materials_action.text()])
                    page.table.selectAll()
                    self.assertEqual(menu_entries(point), [page.remove_materials_action.text()])
                (root / "one.tif").unlink()
                page.table.selectRow(0)
                self.assertEqual(menu_entries(point),
                                 [page.remove_materials_action.text(), page.relink_material_action.text()])
                self.assertEqual(menu_entries(QtCore.QPoint(-1,-1)), ["查看上次导入报告…"])
                session.save()
                document = read_project(path)
                self.assertEqual([row["content_role"] for row in document["sources"]],
                                 ["sky", "sky", "sky"])
            finally:
                window.allow_close = True
                window.close()
                app.processEvents()
                session.close()

    def _exercise(self, root, backend, relative):
        points = self._star_field(root)
        source_names = ("anchor", "member", "outside-group")
        image_paths = [root / f"{name}.tif" for name in (*source_names, "reference")]
        original = [hashlib.sha256(p.read_bytes()).digest() for p in image_paths]
        polygon = [[55, 58], [95, 57], [90, 74], [53, 75]]
        project_path = root / "project.mcproj"
        write_project(project_path, {
            "schema_version": 1, "reference": "reference.tif",
            "sources": [{"id": name, "path": f"{name}.tif", "usage": "meteor",
                         "polygons": [polygon] if name != "outside-group" else [],
                         "feather_px": 2} for name in source_names],
        })
        session = ProjectSession(backend._root)
        try:
            session.open(project_path)
            from meteorcraft_ui.application import reference_actions
            with self.assertRaises(ProjectError):
                actions.reference_for(actions.capture(session)[2])
            record = reference_actions.inspect_image(session, root / "reference.tif")
            reference_actions.apply(session, actions.capture(session), record)
            values = {"name": "D610 35 mm", "camera": "D610", "lens": "35 mm", "position": "北",
                      "anchor_id": None}
            actions.group_edit(session, actions.capture(session), None, values)
            group_id = actions.capture(session)[2]["groups"][-1]["id"]
            actions.move(session, actions.capture(session), source_names[:2], group_id)
            actions.group_edit(session, actions.capture(session), group_id, {**values, "anchor_id": "anchor"})
            captured = actions.capture(session)
            anchor = actions.source_for(captured[2], "anchor")
            payload = relative.images(anchor, captured[2]["reference"], lambda: False)
            dialog = StarPairsDialog(None, relative, anchor, payload)
            dialog.snap.setChecked(False)
            self.assertFalse(dialog.adopt.isEnabled())
            dialog._fit()
            self.assertFalse(dialog.adopt.isEnabled())
            dialog.show()
            QtWidgets.QApplication.processEvents()
            try:
                for p in points[::4]:
                    for view, expected in zip(dialog.views, (p, p + [9, 6])):
                        location = view.mapFromScene(scene_point(view, expected))
                        self.assertTrue(view.viewport().rect().contains(location))
                        QtTest.QTest.mouseClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=location)
                np.testing.assert_allclose(dialog.points[0], points[::4], atol=1)
                np.testing.assert_allclose(dialog.points[1], points[::4] + [9, 6], atol=1)
                dialog._fit()
                self.assertTrue(dialog.adopt.isEnabled(), dialog.status.text())
            finally:
                dialog.hide()
            self.assertEqual(dialog.tabs.currentIndex(), 1)
            dialog.adopt.click()
            self.assertEqual(dialog.result(), dialog.DialogCode.Accepted)
            actions.manual_result(session, captured, "anchor", dialog.binding, dialog.points, dialog.sizes)

            captured = actions.capture(session)
            project, dependencies, outcomes = actions.solve(session, captured, group_id, lambda: False)
            self.assertEqual([row[0] for row in outcomes], list(source_names[:2]))
            self.assertNotIn("matrix", actions.source_for(project, "outside-group"))
            member = actions.source_for(project, "member")
            self.assertEqual(member.get("calibration", {}).get("mode"), "group_anchor", outcomes)
            np.testing.assert_allclose(np.array(member["matrix"])[:2, 2], [4, 8], atol=1)
            actions.apply(session, captured, project, dependencies)
            self.assertTrue(session.dirty)
            session.save()
            session.close()
            session.open(project_path)

            captured = actions.capture(session)
            self.assertEqual(actions.source_for(captured[2], "anchor")["calibration"]["mode"], "manual")
            self.assertEqual(actions.source_for(captured[2], "member")["calibration"]["anchor_id"], "anchor")
            overlay, ids, _ = actions.preview(session, captured, "anchor", "overlay", lambda: False)
            self.assertEqual(ids, ["anchor"])
            selected, ids, _ = actions.preview(session, captured, "anchor", "selection", lambda: False)
            self.assertEqual(ids, ["anchor"])
            composite, ids, _ = actions.preview(session, captured, None, "all", lambda: False)
            self.assertEqual(ids, ["anchor", "member"])
            self.assertEqual(overlay.shape, (246, 320, 3))
            self.assertFalse(np.array_equal(overlay, selected))
            self.assertFalse(np.array_equal(selected, composite))
            np.testing.assert_array_equal(selected[:45], composite[:45])
            self.assertFalse(session.dirty)
            inspected = actions.inspect(session, captured, lambda: False)
            check = ExportDialog(None, inspected)
            check.mode.setCurrentIndex(check.mode.findData("both"))
            self.assertFalse(check.clip.isVisible())
            target = actions.export(session, captured, inspected, root, check.mode.currentData(), False, lambda: False)
            manifest = json.loads((target / "result.json").read_text(encoding="utf-8"))
            self.assertEqual([item["source_id"] for item in manifest["layers"]], list(source_names[:2]))
            for item in [*manifest["layers"], manifest["merged"]]:
                rgba = tifffile.imread(target / item["rgba"])
                mask = tifffile.imread(target / item["mask"])
                self.assertEqual(rgba.shape, (246, 320, 4))
                self.assertEqual(rgba.dtype, np.uint16)
                np.testing.assert_array_equal(rgba[:, :, 3], mask)
                self.assertGreater(np.count_nonzero(mask), 0)
                self.assertEqual(mask[0, 0], 0)
            self.assertEqual(original, [hashlib.sha256(p.read_bytes()).digest() for p in image_paths])

            actions.restore_automatic(session, captured, "anchor")
            captured = actions.capture(session)
            anchor = actions.source_for(captured[2], "anchor")
            self.assertIn("manual_points", anchor)
            self.assertNotIn("matrix", anchor)
            self.assertNotIn("matrix", actions.source_for(captured[2], "member"))
            self.assertEqual(anchor["polygons"], [polygon])
            project, dependencies, outcomes = actions.solve(session, captured, group_id, lambda: False)
            auto = actions.source_for(project, "anchor").get("calibration", {})
            self.assertEqual(auto.get("mode"), "group_anchor", outcomes)
            self.assertIsNone(auto["anchor_manual_revision"])
            actions.apply(session, captured, project, dependencies)

            captured = actions.capture(session)
            member = actions.source_for(captured[2], "member")
            binding = relative.project.binding(member["path"], captured[2]["reference"])
            actions.manual_result(session, captured, "member", binding,
                                  [(points[::4] + [5, -2]).tolist(), (points[::4] + [9, 6]).tolist()],
                                  [(320, 246), (320, 246)])
            missing = root / "anchor-missing.tif"
            image_paths[0].rename(missing)
            try:
                captured = actions.capture(session)
                result, _, outcomes = actions.solve(session, captured, group_id, lambda: False)
                self.assertEqual(actions.source_for(result, "anchor")["status"], "失败", outcomes)
                self.assertEqual(actions.source_for(result, "member")["calibration"]["mode"], "manual")
            finally:
                missing.rename(image_paths[0])
        finally:
            session.close()

    @staticmethod
    def _star_field(root):
        rng = np.random.default_rng(20261117)
        points = np.array([[x, y] for y in range(27, 211, 29) for x in range(25, 284, 32)])
        points += rng.integers(-7, 8, size=points.shape)
        yy, xx = np.mgrid[:246, :320]
        flux = rng.integers(24000, 58500, size=len(points))

        def write(name, shift, alpha=False):
            intensity = np.full(xx.shape, 330.0)
            for (x, y), level in zip(points + shift, flux):
                intensity += level * np.exp(-((xx-x)**2 + (yy-y)**2) / (2 * 2.3**2))
            image = np.repeat(intensity.astype(np.uint16)[:, :, None], 3, axis=2)
            if alpha:
                mask = np.full(xx.shape, 65535, dtype=np.uint16)
                mask[:15] = mask[:, :15] = 0
                image = np.dstack((image, mask))
            tifffile.imwrite(root / f"{name}.tif", image, photometric="rgb",
                             extrasamples="unassalpha" if alpha else None)

        write("anchor", [0, 0])
        write("member", [5, -2])
        write("outside-group", [3, 8])
        write("reference", [9, 6], alpha=True)
        return points

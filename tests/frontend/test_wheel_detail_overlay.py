"""A wheel detail tile replaces overview pixels up to the transparency boundary."""
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from PyQt6 import QtCore, QtGui, QtWidgets

from meteorcraft_ui.ui.preparation import PanoramaPreviewView
from meteorcraft_ui.viewport_detail import _DetailPixmap
from meteorcraft_ui.stitching import StitchController
from meteor_align.project import signature


class WheelOverlayTests(unittest.TestCase):
    def test_group_detail_renders_next_to_each_project_when_cache_scan_is_denied(self):
        import os
        import numpy as np
        from unittest.mock import patch
        from meteor_align import storage
        from meteorcraft_ui.meteors import MeteorController
        from meteorcraft_ui.ui.meteors import MeteorCanvas
        from meteorcraft_ui.viewport_detail import _RenderThread, _Request

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        canvas = MeteorCanvas()
        session = SimpleNamespace(path=None)
        context = (b"geometry", (8, 8), (Path("source.tif"),))
        controller = SimpleNamespace(session=session, _detail_context=lambda: context)
        detail = MeteorController._make_detail(controller, canvas)
        request = _Request(1, context, (0, 0, 8, 8))
        locations = []

        def render(folder, box, *_args, **_options):
            locations.append(folder)
            (folder / "work").write_bytes(b"scratch")
            return box, np.full((8, 8, 4), 255, np.uint8)

        detail.renderer_factory = lambda *_: SimpleNamespace(render=render)
        try:
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                shared = root / "shared"
                error = PermissionError(13, "access denied", str(shared / "another-task"))
                with patch.dict(os.environ, METEOR_CACHE_ROOT=str(shared), METEOR_CONFIG_HOME=str(root / "config")), \
                        patch.object(storage, "_entries", side_effect=error), \
                        patch.object(detail, "snapshot", return_value=request), \
                        patch.object(_RenderThread, "start", _RenderThread.run):
                    for name in ("工程一", "工程二"):
                        home = root / name
                        home.mkdir()
                        session.path = home / "demo.mcproj"
                        detail._request_current()
                        worker, detail.worker = detail.worker, None
                        self.assertFalse(worker.error, worker.error)
                        self.assertEqual(worker.image.pixelColor(3, 3), QtGui.QColor("white"))
                        self.assertTrue(locations[-1].is_relative_to(home))
                        self.assertEqual(list(home.iterdir()), [])
                        worker.deleteLater()
        finally:
            detail.stop()
            canvas.close()

    def test_meteor_detail_uses_first_enlarged_level_in_review_and_workspace(self):
        from unittest.mock import patch
        from meteorcraft_ui.ui.meteors import MeteorCanvas
        from meteorcraft_ui.meteors import MeteorController
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        canvas = MeteorCanvas()
        canvas.resize(550, 420)
        canvas.show()
        context = lambda: (b"pto", (8000, 8000), (Path("source.tif"),))
        detail = MeteorController._make_detail(SimpleNamespace(_detail_context=context), canvas)
        try:
            image = QtGui.QImage(1600, 1600, QtGui.QImage.Format.Format_RGB32)
            image.fill(QtCore.Qt.GlobalColor.black)
            canvas.set_preview(image, (1600, 1600), "整组合成预览")
            app.processEvents()
            canvas.image._fit = False
            with patch("meteorcraft_ui.viewport_detail.detail_to_item", return_value=QtGui.QTransform()):
                detail.armed = True
                canvas.image.setTransform(QtGui.QTransform.fromScale(.95, .95))
                self.assertIsNone(detail.snapshot())
                canvas.image.setTransform(QtGui.QTransform.fromScale(1.24, 1.24))
                self.assertEqual(detail.snapshot().context[1], (3200, 3200))
            detail.detail_error.emit("当前构图尚无可复用的全景接缝")
            self.assertIn("缺少匹配接缝", canvas.detail_notice.text())
            self.assertTrue(canvas.detail_notice.isVisible())
            canvas.set_preview(image, (1600, 1600), "原图")
            self.assertEqual("", canvas.detail_notice.text())
        finally:
            detail.stop()
            canvas.close()

    def test_missing_original_can_only_show_the_saved_overview(self):
        from unittest.mock import patch
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'workspace' / 'files' / 'panoramas'
            folder.mkdir(parents=True)
            source = root / 'missing.tif'
            def signed(data, suffix):
                asset = folder / (sha256(data).hexdigest() + suffix)
                asset.write_bytes(data)
                return signature(asset)
            saved = dict(mode='local', projection='auto', image_signature=signed(b'saved', '.tif'),
                         stitch_geometry=dict(pto=signed(b'geometry', '.pto'), sources=[[str(source), 4, 2]]))
            project = dict(sources=[dict(path=str(source), usage='base')], meteorcraft_ui=dict(stitch_preview=saved))
            session = SimpleNamespace(path=root/'saved.mcproj', files_dir=folder.parent, _backend=SimpleNamespace(signature=signature))
            ctrl = SimpleNamespace(owner=SimpleNamespace(session=session), view_key=(None, 'local', 'auto', 0),
                                   page=SimpleNamespace(view=Mock()), composition=None, native_size=None)
            def display(_source, png, _opts):
                image = QtGui.QImage(10, 10, QtGui.QImage.Format.Format_RGB32)
                image.fill(QtCore.Qt.GlobalColor.red)
                self.assertTrue(image.save(str(png)))
            with patch('meteor_align.panorama_encoding.encode_panorama', side_effect=display):
                StitchController._restore_preview(ctrl, project, (str(source),), 'local', 'auto')
            ctrl.page.view.set_image.assert_called_once()
            self.assertIsNone(ctrl.composition)
            self.assertIsNone(ctrl.native_size)
            self.assertEqual(ctrl.outcome[0], '请检查底图原片')

    def test_transparent_detail_reveals_canvas_and_opaque_detail_replaces_preview(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        view = PanoramaPreviewView()
        view.resize(256, 256)
        view.show()
        try:
            base = QtGui.QImage(120, 120, QtGui.QImage.Format.Format_RGB32)
            base.fill(QtGui.QColor('red'))
            view.set_image(base)
            app.processEvents()
            tile = QtGui.QPixmap(80, 80)
            tile.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(tile)
            painter.fillRect(12, 12, 16, 16, QtGui.QColor('green'))
            painter.end()
            item = _DetailPixmap(tile, view._pixmap, view)
            frame = view.viewport().grab().toImage()

            def sample(x, y):
                local = view.mapFromScene(item.mapToScene(QtCore.QPointF(x, y)))
                ratio = view.viewport().devicePixelRatioF()
                return frame.pixelColor(round(local.x()*ratio), round(local.y()*ratio)).name()

            self.assertEqual(sample(20, 20), QtGui.QColor('green').name())
            self.assertNotEqual(sample(40, 40), QtGui.QColor('red').name())
            self.assertEqual(sample(95, 95), QtGui.QColor('red').name())
        finally:
            view.close()

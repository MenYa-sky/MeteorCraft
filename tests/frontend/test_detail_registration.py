"""Paint an isolated star through the diagnostic viewport at the process's Qt DPR."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from meteor_align.desktop_stitch import _export_canvas
from meteorcraft_ui.ui.preparation import PanoramaPreviewView
from scripts.diagnostics.viewport_detail.experimental_viewport import ExperimentalViewportDetail, _Request


def gaussian(size, center, sigma):
    w, h = size
    y, x = np.ogrid[:h, :w]
    intensity = np.rint(255 * np.exp(-.5 * (((x+.5-center[0])/sigma)**2 + ((y+.5-center[1])/sigma)**2)))
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[..., :3] = intensity[..., None]
    rgba[..., 3] = 255
    return QtGui.QImage(rgba.data, w, h, rgba.strides[0], QtGui.QImage.Format.Format_RGBA8888).copy()


def centroid(view):
    pixmap = view.viewport().grab()
    image = pixmap.toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    data = np.frombuffer(image.constBits().asstring(image.sizeInBytes()), np.uint8)
    plane = data.reshape(image.height(), image.bytesPerLine())[:, :4*image.width():4]
    cy, cx = (np.array(plane.shape)-1)//2
    r = min(43, cy, cx)
    peak = np.maximum(plane[cy-r:cy+r+1, cx-r:cx+r+1].astype(float)-24, 0)
    y, x = np.indices(peak.shape)
    return np.array([(peak*x).sum(), (peak*y).sum()])/peak.sum()


class DetailRegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_sampling_and_switch_use_same_chart(self):
        cases = [
            ((1600, 1600), (0, 1600, 0, 1600), (6400, 6400), (780.5, 677.5)),
            ((321, 197), (23, 270, 17, 172), (821, 516), (195.5, 119.5)),
            ((193, 161), (11, 176, 15, 137), (500, 370), (105.25, 82.75)),
        ]
        for chart, crop, size, star in cases:
            for zoom in (.5, 1., 2.):
                with self.subTest(chart=chart, zoom=zoom):
                    self.check_star(chart, crop, size, np.array(star), zoom)

    def check_star(self, chart, crop, size, star, zoom):
        start = np.array(crop[::2])
        base_size = np.array(crop[1::2]) - start
        line = f'p f0 w{chart[0]} h{chart[1]} v90 S{",".join(map(str,crop))}'.encode()
        composition = line + b'\n# meteorcraft-render {"bounds":[[0,0],[1,1]],"layers":[],"wrap":false}\n'
        full_chart, origin = _export_canvas(line, crop, size)
        ratio = full_chart[0]/chart[0]
        detail_star = (star+start-np.array(chart)/2)*ratio + np.array(full_chart)/2-origin
        context = composition, size, ()
        view = PanoramaPreviewView()
        view.resize(67 if zoom == .5 else 171, 69 if zoom == .5 else 173)
        view.show()
        view.set_image(gaussian(base_size, star, 1.9))
        self.app.processEvents()
        view._pixmap.setPixmap(QtGui.QPixmap.fromImage(view._source_image))
        view._pixmap.setTransform(QtGui.QTransform())
        view._fit = False
        scale = zoom * ratio / view.devicePixelRatioF()
        view.setTransform(QtGui.QTransform.fromScale(scale, scale))
        view.centerOn(QtCore.QPointF(*star))
        self.app.processEvents()
        before = centroid(view)
        adapter = ExperimentalViewportDetail(view, lambda: context, None, None)
        try:
            rect = view._pixmap.mapFromScene(view.mapToScene(view.viewport().rect())).boundingRect()
            offset = (np.array(origin)-np.array(full_chart)/2)/ratio + np.array(chart)/2-start
            lower = np.maximum(0, np.floor(([rect.left(), rect.top()]-offset)*ratio))
            upper = np.minimum(size, np.ceil(([rect.right(), rect.bottom()]-offset)*ratio))
            self.assertEqual(adapter.snapshot().box, tuple([*lower, *upper]))
            left, top = (np.floor(detail_star).astype(int)-61) | 1
            req = _Request(view._source_image.cacheKey(), context, (left, top, left+125, top+123))
            tile = gaussian((125, 123), detail_star-[left, top], 1.9*ratio)
            adapter._display(req, QtGui.QPixmap.fromImage(tile))
            self.assertLess(np.linalg.norm(centroid(view)-before), .65)
        finally:
            adapter.stop()
            view.close()

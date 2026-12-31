"""Bounded TIFF and panorama loupe regressions. Run with a dedicated cache directory."""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import imagecodecs
import numpy as np
import tifffile
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QColorSpace, QImage
from PyQt6.QtWidgets import QApplication, QWidget

from pano_view import PanoramaInteraction, _lens_geometry
from tiles import TileLoader
from tiles import TiffSource, bounded_thumbnail, requires_bounded_thumbnail


SRGB = QColorSpace(QColorSpace.NamedColorSpace.SRgb)
ADOBE_RGB = QColorSpace(QColorSpace.NamedColorSpace.AdobeRgb)
LINEAR = QColorSpace(QColorSpace.NamedColorSpace.SRgbLinear)


def large_sample(path, shape, tiled, profile):
    height, width = shape
    th, tw = (256, 256) if tiled else (16, width)
    block = np.empty((th, tw, 4), np.uint16)
    block[:] = (12345, 45678, 17531, 65535)
    block[:, :3, 3] = 0
    marked = imagecodecs.lzw_encode(block)
    block[:, :3, 3] = 65535
    standard = imagecodecs.lzw_encode(block)

    def encoded():
        for top in range(0, height, th):
            for left in range(0, width, tw):
                if tiled or top + th <= height:
                    yield marked if left == 0 else standard
                else:
                    block[:, :3, 3] = 0
                    yield imagecodecs.lzw_encode(block[:height-top])

    options = dict(tile=(th, tw)) if tiled else dict(rowsperstrip=th)
    tifffile.imwrite(path, encoded(), shape=(height, width, 4), dtype=np.uint16,
                     photometric="rgb", compression="lzw", extrasamples="unassalpha",
                     bigtiff=True, metadata=None, iccprofile=profile.iccProfile().data(),
                     maxworkers=1, **options)


def small_samples(cache):
    for bits, dtype in ((8, np.uint8), (16, np.uint16)):
        maxval = np.iinfo(dtype).max
        gray = np.full((19, 33), maxval // 4, dtype)
        gray[0, 0] = 0
        gray[0, 1] = maxval
        for photometric in ("miniswhite", "minisblack"):
            path = cache / f"{photometric}-{bits}.tif"
            tifffile.imwrite(path, gray, photometric=photometric, byteorder=">")
            source = TiffSource(path)
            expected = (maxval - gray) if photometric == "miniswhite" else gray
            expected = expected.astype(np.uint16) * (257 if bits == 8 else 1)
            np.testing.assert_array_equal(source.raw_region((0, 0, 33, 19)), expected)
            assert source.overview.width() == 33 and len(source.hist) == 1

        for photometric in ("rgb", "miniswhite", "minisblack"):
            gray_page = photometric != "rgb"
            values = np.empty((19, 33, 2 if gray_page else 4), dtype=dtype)
            alpha = maxval // 2
            level = alpha // 2
            values[..., :-1] = level
            values[..., -1] = alpha
            values[0, 0, -1] = 0
            values[0, 1] = maxval
            path = cache / f"associated-{photometric}-{bits}.tif"
            tifffile.imwrite(path, values, photometric=photometric, extrasamples="assocalpha",
                             planarconfig="contig", rowsperstrip=4, compression="lzw")
            source = TiffSource(path)
            a, v = (alpha * 257, level * 257) if bits == 8 else (alpha, level)
            expected = (v * 65535 + a // 2) // a
            if photometric == "miniswhite":
                expected = 65535 - expected
            patch_data = source.raw_region((0, 0, 3, 1))
            assert patch_data[0, 2, 0] == expected and patch_data[0, 2, -1] == a
            assert patch_data[0, 0, -1] == 0 and patch_data[0, 1, -1] == 65535
            assert source.overview.pixelColor(0, 0).rgba64().alpha() == 0

    path = cache / "gray-icc-alpha.tif"
    profile = imagecodecs.cms_profile("gray", gamma=2.2, whitepoint=(.3457, .3585))
    samples = np.full((19, 33, 2), 32768, dtype=np.uint16)
    tifffile.imwrite(path, samples, photometric="minisblack", extrasamples="unassalpha",
                     planarconfig="contig", iccprofile=profile)
    source = TiffSource(path)
    assert source.profile.colorModel() == QColorSpace.ColorModel.Gray
    gray = source.overview.pixelColor(0, 0)
    assert abs(gray.redF() - .5 * .5**2.2) < .0001 and abs(gray.alphaF() - .5) < .0001

    path = cache / "invalid-alpha.tif"
    tifffile.imwrite(path, np.zeros((19, 33, 4), np.uint8), photometric="rgb",
                     extrasamples="unspecified")
    try:
        TiffSource(path)
    except ValueError as error:
        assert "Alpha" in str(error)
    else:
        raise AssertionError("unmarked fourth channel accepted")

    path = cache / "padded-tile.tif"
    patterned = np.arange(39 * 59 * 3, dtype=np.uint16).reshape(39, 59, 3)
    tifffile.imwrite(path, patterned, compression="lzw", tile=(16, 16), photometric="rgb")
    source = TiffSource(path)
    for step in (1, 2, 7, 29):
        np.testing.assert_array_equal(source.raw_region((6, 3, 59, 39), step), patterned[3:39:step, 6:59:step])


def await_gui(app, condition):
    deadline = time.monotonic() + 35
    while not condition():
        app.processEvents()
        if time.monotonic() > deadline:
            raise AssertionError("asynchronous image request did not complete")
        time.sleep(.005)


class SampleGPU:
    dims = 800, 620

    def __init__(self):
        self.layers = []

    def layer(self, key, image, rect, bounds, **options):
        self.layers.append(key)


class Canvas(QWidget):
    def __init__(self, loader):
        super().__init__()
        self.resize(1300, 800)
        self.loader = loader
        self.loaders = {"file": loader}
        self.images = {"file": loader.source.path}
        self.cams = {"file": [1, 0, 0]}
        self.file_path = None
        self.dpr = 1.
        self.host = SimpleNamespace(doc={"pano": None}, page=1, view={1: 0}, task=None,
                                    tool=None, preferences={}, notice=lambda message: None)

    def devicePixelRatioF(self):
        return self.dpr

    def image_point(self, key, point):
        return 19457, 1200

    def geometry_for(self, key):
        return -19000, -900, 1, 0, 0, 0, self.width()


def lens_regression(app, loader):
    c = Canvas(loader)
    interaction = PanoramaInteraction(c)
    for dpr in (1., 1.25, 1.5, 2.):
        c.dpr = dpr
        mouse = QPointF(500, 440)
        rect = _lens_geometry(mouse, c.width(), c.height())
        assert rect.width() == 320 and rect.right() <= c.width()
        assert rect.left() > mouse.x() and rect.bottom() < mouse.y()
        for p in (QPointF(0, 0), QPointF(0, 799), QPointF(1299, 0), QPointF(1299, 799)):
            edged = _lens_geometry(p, c.width(), c.height())
            assert edged.width() == 320 and c.rect().contains(edged.toRect())
        interaction.anchor = mouse
        interaction._hold()
        lens = interaction.lens
        assert lens["rect"].width() == 320 and lens["scale"] * dpr == .5
        await_gui(app, lambda: lens["count"] == 1 or lens["failed"])
        assert not lens["failed"]
        assert lens["image"].width() == round(640 * dpr)
        interaction._release()
        assert interaction.lens is None

    source = loader.source
    pano = dict(path=str(source.path), stamp=source.uid, native=[source.width, source.height],
                width=source.width, height=source.height)
    c.host.doc["pano"] = pano
    interaction.bind(pano)
    for dpr in (1., 1.25, 1.5, 2.):
        c.dpr = dpr
        boxes = []

        def request(kind, purpose, args, version):
            assert kind == "tile" and purpose == "lens"
            assert version == interaction.lens["serial"]
            boxes.append(args["box"])

        interaction._request = request
        interaction.anchor = QPointF(500, 440)
        interaction._hold()
        lens = interaction.lens
        assert lens["total"] == (4 if dpr <= 1.5 else 9)
        while boxes:
            box = boxes.pop(0)
            assert 0 < box[2] - box[0] <= 512 and 0 < box[3] - box[1] <= 512
            image = QImage(box[2]-box[0], box[3]-box[1], QImage.Format.Format_RGBA8888)
            image.fill(QColor("#af6740"))
            interaction._image = lambda payload: image
            interaction._apply((interaction.identity, "lens", lens["serial"], {"kind": "tile", "box": box}), {})
        assert lens["count"] == lens["total"] and not lens["failed"]
        assert lens["image"].pixelColor(lens["image"].width() - 1, lens["image"].height() - 1) == QColor("#af6740")
        interaction._release()

    progress = []
    c.badge = lambda painter, x, y, text, **kwargs: progress.append(text)
    box = (0, 0, 512, 512)
    interaction._paint_detail_progress(None, [box])
    assert progress[-1].endswith("0/1")
    interaction.tiles[box] = QImage()
    interaction._paint_detail_progress(None, [box])
    assert len(progress) == 1
    interaction.tiles.clear()
    interaction._detail_boxes = lambda: [box]
    interaction.pending["tile"] = (interaction.identity, "tile", None, {"box": box})
    assert interaction._drop_preview_requests() and box in interaction.failed
    interaction._paint_detail_progress(None, [box])
    # Failed tiles now produce an actionable warning, never a stuck spinner.
    assert progress[1:] == ["部分高清细节不可用，重新缩放重试"]
    interaction.close()


def main(cache):
    app = QApplication([])
    cache.mkdir(exist_ok=True)
    small_samples(cache)
    fixtures = [
        (cache / "strip-20k.tif", (3400, 20001), False, SRGB),
        (cache / "tiled-30k.tif", (2240, 30001), True, ADOBE_RGB),
    ]
    for path, shape, tiled, profile in fixtures:
        if not path.exists():
            large_sample(path, shape, tiled, profile)

    loader = TileLoader()
    try:
        with patch.object(tifffile.TiffPage, "asarray", side_effect=AssertionError("whole-page TIFF decode")):
            for path, shape, _, profile in fixtures:
                start = time.monotonic()
                with tifffile.TiffFile(path) as tif:
                    assert tif.is_bigtiff and tif.pages[0].nbytes > 512 * 1024**2
                assert requires_bounded_thumbnail(path)
                loader.open(path)
                await_gui(app, lambda: not loader.loading)
                source = loader.source
                assert not loader.problem, loader.problem
                assert source.path == path and source.content == (3, 0, shape[1], shape[0])
                assert source.profile == profile
                read = source.raw_region((249, 12, 523, 409), 7)
                np.testing.assert_array_equal(read[0, 0], [12345, 45678, 17531, 65535])
                assert np.all(source.raw_region((0, 0, 3, 1))[..., 3] == 0)
                color = source.image_region((550, 260, 551, 261)).pixelColor(0, 0)
                dev = QImage(1, 1, QImage.Format.Format_RGBA64)
                dev.fill(QColor.fromRgbF(12345/65535, 45678/65535, 17531/65535, 1))
                dev.setColorSpace(profile)
                expected = dev.convertedToColorSpace(LINEAR).pixelColor(0, 0)
                assert color == expected
                thumbnail = bounded_thumbnail(path, (260, 160))
                assert thumbnail.width() == 260 and not thumbnail.isNull()

                gpu = SampleGPU()
                rect = -19000, -900, source.width, source.height
                loader.paint(gpu, rect)
                assert loader.detail_progress and loader.detail_progress[0] == 0

                def complete():
                    loader.paint(gpu, rect)
                    return loader.detail_progress is None

                await_gui(app, complete)
                assert loader.memory and not loader.problem
                print(path.name, shape, path.stat().st_size, round(time.monotonic()-start, 2), "s")
            lens_regression(app, loader)
    finally:
        loader.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

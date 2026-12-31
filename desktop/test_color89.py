"""Stage 8.3 display, layer delivery and large-strip regressions.

Run from desktop using the pinned engine on PYTHONPATH and a private TEMP.
"""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageCms
from PyQt6.QtGui import QColorSpace
import tifffile as tf

from meteor_align import display_color
from meteor_align.panorama_encoding import needs_bigtiff

import delivery
import export_meteors
import processing_worker as worker
from tiff_reader import TiffRaster
from tiles import TiffSource, bounded_thumbnail


class DeliveryColor(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.source = self.path / "source.tif"
        self.ctx = SimpleNamespace(out=self.path, job=self.path, describe=worker.describe, verify=worker.verify,
                                   check=lambda: None, output_space=lambda _: None, space=lambda _: None)

    def test_transfer(self):
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        srgb = QColorSpace(QColorSpace.NamedColorSpace.SRgb)
        pixels = np.full((256, 256, 3), 32768, np.uint16)
        for metadata, profile in [(display_color.LINEAR_METADATA, None),
                                  ({"processing": display_color._RAW_LINEAR_PROCESSING}, None),
                                  (None, None), (display_color.LINEAR_METADATA, icc)]:
            tf.imwrite(self.source, pixels, metadata=metadata, iccprofile=profile, photometric="rgb")
            row = worker.describe(self.source)
            linear = display_color.tiff_is_linear_srgb(self.source)
            source = TiffSource(self.source)
            self.assertEqual(source.raster.linear_srgb, linear)
            expected = int(display_color.display_pixels(pixels, linear, profile)[0, 0, 0])
            for image in (source.overview.convertedToColorSpace(srgb),
                          source.image_region((0, 0, 10, 10)).convertedToColorSpace(srgb),
                          bounded_thumbnail(self.source, (130, 130))):
                self.assertAlmostEqual(image.pixelColor(0, 0).red(), expected, delta=0 if linear else 1)
            for bits, size in [(16, (256, 256)), (8, (100, 100)), (16, (113, 85))]:
                target = self.path / "out.tif"
                delivery.encode(row, target, bits, size, self.ctx)
                delivery.verify_layer(row, target, worker.describe(target), bits, size, row, linear, self.ctx)
                self.assertEqual(display_color.tiff_is_linear_srgb(target), linear)
                self.assertTrue(np.all(tf.imread(target) == (32768 if bits == 16 else 128)))
            if linear:
                tf.imwrite(target, pixels, metadata=None, photometric="rgb")
                with self.assertRaisesRegex(ValueError, "线性"):
                    delivery.verify_layer(row, target, worker.describe(target), 16, (256, 256), row, True, self.ctx)

    def test_merged_alpha(self):
        tf.imwrite(self.source, np.full((256, 256, 3), 32768, np.uint16), photometric="rgb",
                   metadata=display_color.LINEAR_METADATA)
        row = worker.describe(self.source)
        doc = dict(base=row, ha=None)
        planes = [(self.source, row, dict(canvas_status="ok"), None)]
        inputs = nullcontext((dict(stamp=row["stamp"]), "relative", [], None, planes))
        sample = ((1, 1, 3, 3), np.ones((2, 2, 3), np.float32), np.full((2, 2), .5, np.float32), None, None, None)
        with (patch.object(export_meteors, "_inputs", return_value=inputs),
              patch.object(export_meteors, "_sample", return_value=sample)):
            export_meteors.merge(doc, self.ctx)
        for name, value in [("composite", [49152] * 3), ("layer", [65535] * 3 + [32768]), ("mask", 32768)]:
            rr = doc["merge"] if name == "composite" else doc["merge"][name]
            target = self.path / (name + "-resized.tif")
            delivery.encode(rr, target, 16, (128, 128), self.ctx)
            delivery.verify_layer(rr, target, worker.describe(target), 16, (128, 128), row, True, self.ctx)
            self.assertEqual(display_color.tiff_is_linear_srgb(target), name != "mask")
            np.testing.assert_array_equal(tf.imread(rr["path"])[1, 1], value)
        np.testing.assert_array_equal(tf.imread(self.path / "mask-resized.tif"),
                                      tf.imread(self.path / "layer-resized.tif")[..., 3])

    def test_large_strips(self):
        values = np.zeros((3200, 3000, 4), np.uint16)
        values[4:-7, 5:-3, 3] = np.arange(4, 3193, dtype=np.uint16)[:, None]
        values[::11, 1350:1570, 1] = 31457
        for codec, endian, pred in [("deflate", "<", False), ("deflate", ">", True), ("lzw", "<", True)]:
            tf.imwrite(self.source, values, compression=codec, byteorder=endian, predictor=pred,
                       photometric="rgb", extrasamples="unassalpha", rowsperstrip=3200)
            with patch("tiff_reader._lzw_budget", return_value=128 * 1024**2):
                raster = TiffRaster(self.source)
                got, bounds = raster.read(raster.image_box, 51, content=True)
                np.testing.assert_array_equal(got, values[::51, ::51])
                self.assertEqual(bounds, (5, 4, 2997, 3193))
                got, _ = raster.read((1504, 2111, 2917, 3114), 7)
                np.testing.assert_array_equal(got, values[2111:3114:7, 1504:2917:7])
                self.assertFalse(bounded_thumbnail(self.source, (260, 160)).isNull())
        with patch("tiff_reader._lzw_budget", return_value=0), self.assertRaisesRegex(ValueError, "LZW"):
            raster.read((1, 1, 5, 5))

    def test_big_tiff_boundary(self):
        # RGBA16, 3.2 GB raw: below the old 3.5 GB threshold, unsafe after LZW.
        self.assertTrue(needs_bigtiff((20000, 20000), 16))
        self.assertFalse(needs_bigtiff((20000, 20000), 8))
        tf.imwrite(self.source, np.zeros((8, 8, 3), np.uint16), photometric="rgb")
        with patch("meteor_align.panorama_encoding.needs_bigtiff", return_value=True) as threshold:
            target = self.path / "big.tif"
            delivery.encode(worker.describe(self.source), target, 16, (8, 8), self.ctx)
            threshold.assert_called_once_with((8, 8), 16)
            with tf.TiffFile(target) as tif:
                self.assertTrue(tif.is_bigtiff)


if __name__ == "__main__":
    unittest.main()

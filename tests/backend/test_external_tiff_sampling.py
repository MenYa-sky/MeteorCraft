"""Bounded star extraction and exact native candidate coverage on external TIFFs."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align.external_tiff import visible_outlines
from meteor_align.stitch_stars import external_peaks
from meteor_align.target_sky import clip_signal


class ExternalSamplingTests(unittest.TestCase):
    def setUp(self):
        cache = Path(".cache/external-tiff-meteor")
        cache.mkdir(exist_ok=True, parents=True)
        directory = TemporaryDirectory(dir=cache)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sample.tif"

    def test_associated_rgba_native_region_and_resized_preview(self):
        from meteor_align.detail_cache import read_pixels, read_window
        from meteor_align.external_tiff import prepare_base, preview_rgba
        from meteor_align.image_input import read_image, validate_page

        for dtype in (np.uint8, np.uint16):
            maximum = np.iinfo(dtype).max
            stored = np.full((50, 70, 4), maximum, dtype)
            stored[:, :20] = [7, 8, 9, 0]
            stored[:, 20:40] = [maximum // 3, maximum // 5, 0, maximum // 3]
            stored[:, 40:42] = [1, 0, 1, 1]
            ref = stored.astype(np.uint16) * (65535 // maximum)
            ref[:, :20, :3] = 0
            ref[:, 20:40, :3] = [65535, 39321, 0]
            ref[:, 40:42, :3] = [65535, 0, 65535]
            for options in ({}, {"compression":"packbits","rowsperstrip":5},
                            {"compression":"lzw","tile":(16,16)}):
                with self.subTest(dtype=dtype, storage=options):
                    tifffile.imwrite(self.path, stored, photometric="rgb", extrasamples="assocalpha", **options)
                    np.testing.assert_array_equal(read_image(self.path), ref)
                    np.testing.assert_array_equal(read_pixels(self.path), ref)
                    box = (16, 2, 53, 20)
                    roi = ref[2:20,16:53]
                    np.testing.assert_array_equal(read_window(self.path, box), roi)
                    for channel in (0, 1, 3):
                        np.testing.assert_array_equal(read_window(self.path, box, channel=channel), roi[...,channel])
                    with tifffile.TiffFile(self.path) as tif:
                        with self.assertRaises(ValueError):
                            validate_page(tif.pages[0], allow_alpha=False, allow_associated=True)
                        with patch.object(tifffile.TiffPage, "asarray", side_effect=AssertionError("full decode")):
                            actual = preview_rgba(self.path, tif.pages[0], lambda:False, max_edge=35)
                            from meteor_align.auto_target_sky import _native_masks
                            mask, = _native_masks(self.path, (70, 50), [np.ones((25,35), np.uint8)], lambda: False)
                            np.testing.assert_array_equal(mask, stored[...,3] != 0)
                    straight = self.path.with_name("straight.tif")
                    tifffile.imwrite(straight, ref, photometric="rgb", extrasamples="unassalpha")
                    with tifffile.TiffFile(straight) as tif:
                        expected = preview_rgba(straight, tif.pages[0], lambda:False, max_edge=35)
                    np.testing.assert_array_equal(actual, expected)
                    output = self.path.with_name("small.tif")
                    prepare_base(self.path, output, (35,25), self.path.parent, lambda:False)
                    np.testing.assert_array_equal(tifffile.imread(output), expected)
                    np.testing.assert_array_equal(tifffile.imread(self.path), stored)

    def test_preview_decodes_tall_strip_once_across_filter_windows(self):
        from meteor_align.external_tiff import preview_rgba

        pixels = np.random.default_rng(7).integers(0, 65536, (520, 1024, 3), dtype=np.uint16)
        tifffile.imwrite(self.path, pixels, photometric="rgb")
        with tifffile.TiffFile(self.path) as tif:
            expected = preview_rgba(self.path, tif.pages[0], lambda: False, max_edge=640)
        tifffile.imwrite(self.path, pixels, photometric="rgb", compression="lzw", rowsperstrip=520)
        with tifffile.TiffFile(self.path) as tif:
            page = tif.pages[0]
            with patch.object(page, "decode", wraps=page.decode) as decode:
                actual = preview_rgba(self.path, page, lambda: False, max_edge=640)
                self.assertEqual(decode.call_count, 1)
        np.testing.assert_array_equal(actual, expected)

    def test_detail_windows_follow_resized_overview_grid_at_edges_and_across_blocks(self):
        from meteor_align.external_tiff import preview_rgba, viewport_rgba
        raw = np.random.default_rng(15).integers(0, 65536, (419, 2301, 4), dtype=np.uint16)
        raw[:, 651:661, 3] = 0
        tifffile.imwrite(self.path, raw, photometric="rgb", extrasamples="unassalpha", compression="packbits")
        with tifffile.TiffFile(self.path) as tif:
            overview = preview_rgba(self.path, tif.pages[0], lambda: False, max_edge=1000)
        size = overview.shape[1::-1]
        for box in ((0, 0, 635, 70), (265, 21, 981, 80), (970, size[1]-8, 1000, size[1])):
            x, y, r, b = box
            actual = viewport_rgba(self.path, raw.shape[1::-1], size, box, lambda: False)
            expected = overview[y:b, x:r]
            # Pillow's floating source boxes can differ slightly at a far-away crop origin.
            np.testing.assert_allclose(actual[..., 3], expected[..., 3], rtol=0, atol=3)
            opaque = expected[..., 3] > 6000
            np.testing.assert_allclose(actual[opaque, :3], expected[opaque, :3], rtol=0, atol=4)

    def test_unspecified_fourth_channel_is_not_treated_as_transparency(self):
        from meteor_align.image_input import read_image
        tifffile.imwrite(self.path, np.zeros((8,12,4),np.uint16), photometric="rgb", extrasamples="unspecified")
        with self.assertRaisesRegex(ValueError, "第四通道"):
            read_image(self.path)

    def test_peaks_use_native_centers_and_partial_alpha_without_decoding_full_rgb(self):
        height, width = 307, 4400
        pixels = np.zeros((height,width,4), np.uint8)
        pixels[:, :1800, 3] = 80
        pixels[:, 1800:2800, 3] = 255
        valid_stars = [[303,137],[2332,211]]
        for x,y in [*valid_stars, [3407,110]]:
            yy, xx = np.ogrid[-8:9, -8:9]
            spot = np.rint(245*np.exp(-(xx**2+yy**2)/12)).astype(np.uint8)
            pixels[y-8:y+9, x-8:x+9, :3] = spot[...,None]
        tifffile.imwrite(self.path, pixels, photometric="rgb", extrasamples="unassalpha",
                         compression="lzw", rowsperstrip=14)
        decode = tifffile.TiffPage.asarray
        def bounded(page, **options):
            self.assertIn("out", options)
            return decode(page, **options)
        with patch.object(tifffile.TiffPage, "asarray", bounded):
            centers, size = external_peaks(self.path, lambda: False, limit=2)
        self.assertEqual(size.tolist(), [width,height])
        np.testing.assert_allclose(centers[np.argsort(centers[:,0])], valid_stars, atol=.4)
        calls = iter([False, False, True])
        with self.assertRaises(InterruptedError):
            external_peaks(self.path, lambda: next(calls, True))

    def test_alpha_reads_mapped_stripped_or_tiled_vertices(self):
        pixels = np.ones((53,73,4), np.uint16)
        pixels[38,51,3] = 0
        visible = np.array([[3.,1.],[20.,18.],[50.1,39.2]])
        hidden = np.array([[3.,1.],[20.,18.],[51.7,38.9]])
        for options in ({}, {"compression":"lzw", "rowsperstrip":7}, {"compression":"lzw", "tile":(16,16)}):
            with self.subTest(options=options):
                tifffile.imwrite(self.path, pixels, photometric="rgb", extrasamples="unassalpha", **options)
                with tifffile.TiffFile(self.path) as tif, patch.object(tifffile.TiffPage, "asarray",
                        side_effect=AssertionError("candidate coverage must only read touched pixels or segments")):
                    self.assertEqual(visible_outlines(tif, [visible,hidden,hidden+100], lambda: False),
                                     [True,False,False])
                    with self.assertRaises(InterruptedError):
                        visible_outlines(tif, [visible], lambda: True)

    def test_resized_matte_above_opencv_limit_matches_local_bilinear_sampling(self):
        mask = np.random.default_rng(7).integers(0, 256, (32,34000), dtype=np.uint8)
        area = np.s_[0:18,0:51]
        alpha = np.ones((18,51), np.float32)
        flux = np.repeat(alpha[...,None], 3, axis=2)
        scaled = clip_signal(mask, (.73, [33985.41,-2.12]), area, alpha, flux)
        expected = clip_signal(mask[:,33960:], (.73, [25.41,-2.12]), area, alpha, flux)
        for actual, reference in zip(scaled, expected):
            np.testing.assert_array_equal(actual, reference)

    def test_native_grayscale_mask_can_exceed_pillow_image_limit(self):
        from meteor_align import target_sky
        mask = np.arange(120, dtype=np.uint8).reshape(10, 12)
        data = target_sky.png_bytes(mask)
        with patch.object(target_sky.Image, "MAX_IMAGE_PIXELS", 10):
            np.testing.assert_array_equal(target_sky._decode(data, (12, 10)), mask)
            with self.assertRaisesRegex(ValueError, "同尺寸"):
                target_sky._decode(data, (12, 11))
            rgb = np.repeat(mask[..., None], 3, axis=2)
            with self.assertRaisesRegex(ValueError, "灰度"):
                target_sky._decode(target_sky.png_bytes(rgb), (12, 10))

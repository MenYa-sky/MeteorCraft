"""Transparent source files through detection and the bundled native remapper."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import desktop_stitch
from meteor_align.panorama_faint_stars import FaintStarMatcher
from meteor_align.stitch_stars import peaks
from meteor_align.tiff_luminance import LuminanceReader


class TransparentSourceTests(unittest.TestCase):
    def test_native_luminance_and_stars_ignore_hidden_samples(self):
        with TemporaryDirectory() as tmp:
            for dtype in (np.uint8, np.uint16):
                maximum = np.iinfo(dtype).max
                y, x = np.mgrid[:128, :128]
                star = np.exp(-((x-88)**2 + (y-62)**2) / 5)
                sky = np.random.default_rng(2026).normal(.08, .007, star.shape)
                gray = np.rint((sky + .75 * star) * maximum).astype(dtype)
                gray[12:30, 70:96] = 0
                alpha = np.full(gray.shape, maximum // 3, dtype)
                alpha[:, :45] = 0
                for tag in ('assocalpha', 'unassalpha'):
                    path = Path(tmp) / (tag + '.tiff')
                    stored = gray.copy()
                    if tag == 'assocalpha':
                        stored = np.rint(gray * (alpha / maximum)).astype(dtype)
                    stored[:, :45] = (np.indices((128, 45)).sum(axis=0) % 2) * maximum
                    pixels = np.stack((stored, stored, stored, alpha), axis=-1)
                    options = dict(compression='deflate', tile=(32, 32)) if tag == 'assocalpha' else {}
                    tifffile.imwrite(path, pixels, photometric='rgb', extrasamples=tag, **options)
                    reader = LuminanceReader([path])
                    self.assertFalse(reader.get_proxy(0)[:, :45].any())
                    self.assertTrue(reader.proxy_masks[0][21, 82])
                    plane, coverage = reader.get_full_raw(0, with_coverage=True)
                    np.testing.assert_array_equal(coverage, alpha > 0)
                    self.assertFalse(plane[:, :45].any())
                    np.testing.assert_allclose(plane[:, 45:], gray[:, 45:], atol=2, rtol=0)
                    for points in (FaintStarMatcher(reader)._catalogue(0).xy, peaks(path)[0]):
                        self.assertTrue(np.all(points[:, 0] >= 45))
                        self.assertLess(np.linalg.norm(points - [88, 62], axis=1).min(), 1)

    def test_external_panorama_export_preserves_partial_alpha(self):
        from meteor_align.panorama_encoding import encode_panorama

        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        with TemporaryDirectory() as tmp:
            for dtype in (np.uint8, np.uint16):
                maximum = np.iinfo(dtype).max
                for tag in ('assocalpha', 'unassalpha'):
                    path = Path(tmp) / f'{tag}-{dtype.__name__}.tiff'
                    output = path.with_suffix('.export.tif')
                    rgba = np.full((25, 35, 4), maximum, dtype)
                    rgba[..., 3] = maximum // 3
                    rgba[:, :10, 3] = 0
                    if tag == 'assocalpha':
                        rgba[..., :3] = rgba[..., 3:]
                    tifffile.imwrite(path, rgba, photometric='rgb', extrasamples=tag, iccprofile=profile,
                                     compression='deflate', tile=(16, 16))
                    encode_panorama(path, output, dict(format='tiff', bits=16, color='source'))
                    with tifffile.TiffFile(output) as tif:
                        result = tif.asarray()
                        self.assertEqual(tif.pages[0].extrasamples, (tifffile.EXTRASAMPLE.UNASSALPHA,))
                        self.assertEqual(tif.pages[0].tags[34675].value, profile)
                    np.testing.assert_array_equal(result[..., 3], rgba[..., 3].astype(np.uint16) * (65535 // maximum))
                    np.testing.assert_array_equal(result[:, 10:, :3], 65535)

    def test_detection_excludes_a_hidden_trail(self):
        from unittest.mock import patch
        from meteor_align.meteor_detect import detect

        gray = np.rint(np.random.default_rng(3261).normal(200, 12, (240, 512))).astype(np.uint16)
        gray[100:102, 100:134] += 280
        alpha = np.full(gray.shape, 32768, np.uint16)
        alpha[150:] = 0
        with TemporaryDirectory() as tmp, patch('meteor_align.sky_segment.segment_probability', return_value=None):
            for tag in ('assocalpha', 'unassalpha'):
                path = Path(tmp) / (tag + '.tif')
                stored = gray.copy() if tag == 'unassalpha' else np.rint(gray * (alpha / 65535)).astype(np.uint16)
                stored[180:182, 30:400] = 65535
                tifffile.imwrite(path, np.stack([stored, stored, stored, alpha], axis=-1),
                                 photometric='rgb', extrasamples=tag)
                candidates = detect(path)['candidates']
                self.assertTrue(candidates)
                for candidate in candidates:
                    self.assertLess(np.max(np.asarray(candidate['polygon'])[:, 1]), 150)

    def test_nona_remaps_equal_colors_and_holes_from_both_encodings(self):
        try:
            desktop_stitch.tool('nona')
            desktop_stitch.tool('enblend')
        except ValueError as error:
            self.skipTest(str(error))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            native = desktop_stitch._Native(folder, lambda: False)
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            for tag in ('assocalpha', 'unassalpha'):
                source = folder / (tag + '.tif')
                rgba = np.full((64, 64, 4), 40000, np.uint16)
                rgba[..., 3] = 32768
                rgba[:, :20, 3] = 0
                if tag == 'assocalpha':
                    rgba[..., :3] = np.rint(rgba[..., :3] * (rgba[..., 3:] / 65535))
                tifffile.imwrite(source, rgba, photometric='rgb', extrasamples=tag, iccprofile=profile)
                original = source.read_bytes()
                sizes, icc = desktop_stitch._input_details([source])
                np.testing.assert_equal(sizes, [[64, 64]])
                self.assertEqual(icc, profile)
                pto = folder / 'layout.pto'
                pto.write_text('p f0 w64 h64 v60 E0 R0 n"TIFF_m"\nm g1 i0 f0 m2 p0.00784314\n'
                               f'i w64 h64 f0 v60 r0 p0 y0 Eev0 Er1 Eb1 Rt1 n"{source.name}"\n')
                plan = pto.read_bytes()
                native.run('remap', 'nona', '-r', 'ldr', '-p', 'UINT16', '-m', 'TIFF_m',
                           '-z', 'NONE', '-o', 'remap-', pto)
                with tifffile.TiffFile(folder / 'remap-0000.tif') as tif:
                    result = tif.asarray()
                    self.assertEqual(tif.pages[0].tags[34675].value, profile)
                self.assertEqual(result[32, 10, 3], 0)
                self.assertGreater(result[32, 32, 3], 0)
                np.testing.assert_allclose(result[32, 32, :3], 40000, atol=1)
                solved = folder / 'lines.pto'
                native.run('lines', 'linefind', '-o', solved, pto)
                desktop_stitch._validate_alignment(solved, [source])
                self.assertEqual(pto.read_bytes(), plan)
                self.assertEqual(source.read_bytes(), original)
                self.assertFalse(list(folder.glob('alpha-*')))

            # Blend overlapping sources with a shared hole, then check the saved work estimate.
            with pto.open('a') as project:
                project.write('i w64 h64 f0 v60 r0 p0 y8 Eev0 Er1 Eb1 Rt1 n"assocalpha.tif"\n')
            layout = desktop_stitch._Layout(pto, (0, 64, 0, 64), np.array([0, 0]), np.array([63, 63]))
            output, bounds, sizes = desktop_stitch._blend(native, layout, 2, profile, lambda msg: None)
            result = tifffile.imread(output)
            self.assertEqual(result[32, 8, 3], 0)
            np.testing.assert_allclose(result[32, 40, :3], 40000, rtol=0, atol=6)
            saved = desktop_stitch._saved_composition(layout, bounds, sizes, native.straight_input_bytes)
            required = desktop_stitch.composition_input_bytes(saved)
            self.assertGreaterEqual(required, rgba.nbytes)
            plain = desktop_stitch._saved_composition(layout, bounds, sizes)
            work, _ = desktop_stitch.export_requirements(saved, (64, 64))
            self.assertEqual(work - desktop_stitch.export_requirements(plain, (64, 64))[0], required)

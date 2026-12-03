"""Fixed-canvas TIFF regression checks for the H-alpha workflow."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile
from PIL import ImageCms

from meteor_align import ha_image as ha


class HaImageTests(unittest.TestCase):
    def test_layer_separation_matches_preview_export_and_frozen_recipe(self):
        from contextlib import ExitStack
        from meteor_align import ha_recipe
        from meteor_align.project import signature
        from meteorcraft_ui.application.ha import DEFAULT_SETTINGS
        from meteorcraft_ui.backend.ha_output import _composition_options

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, source = root/'base.tif', root/'ha.tif'
            size = (80, 64)
            rgb = np.full((64, 80, 3), 32, np.uint8)
            y, x = np.indices(rgb.shape[:2])
            mono = (48 + 120*np.exp(-((x-40)**2 + (y-32)**2)/90)).astype(np.uint8)
            tifffile.imwrite(base, rgb, photometric='rgb')
            tifffile.imwrite(source, mono)
            ref = Mock(record=dict(image=str(base), size=size), preview=size, native=size,
                       native_grid=(1, np.zeros(2)))
            row = dict(path=str(source), signature=signature(source)[1:], mode='identity',
                       model={'kind': 'identity'}, background_samples=[])
            settings = dict(DEFAULT_SETTINGS, protection=0)
            previous = None
            with patch('meteor_align.ha_sky.sky_map', return_value=np.ones(mono.shape, np.float32)), \
                 patch('meteor_align.target_sky.coordinates', return_value=ref.native_grid):
                for percent in (0, 25, 50, 75, 100):
                    row['separation'] = percent
                    pairs, options = _composition_options(base, [row], settings, None, None)
                    preview = ha.preview_views(base, pairs, **options)
                    output = ha.export_composite(base, pairs, root/f'{percent}.tif', **options)
                    pixels = tifffile.imread(output)
                    recipe = ha_recipe.make_recipe(ref, [row], settings)
                    self.assertEqual(recipe['layers'][0]['separation'], percent)
                    if percent == 50:
                        del recipe['layers'][0]['separation']  # Legacy frozen recipe
                        default = ha.preview_composite(base, pairs, star_protection=0)
                        np.testing.assert_array_equal(default, preview['composite'])
                    with ExitStack() as stack:
                        sampler = ha_recipe.Sampler(recipe, stack, lambda: False)
                        np.testing.assert_array_equal(sampler.views()['emission'], preview['emission'])
                        np.testing.assert_array_equal(sampler.paint(rgb, (0, 0), (0, 0, *size), None), pixels)
                    if previous is not None:
                        self.assertTrue(np.all(pixels <= previous))
                        self.assertLess(pixels[32, 40, 0], previous[32, 40, 0])
                    previous = pixels
                    if percent == 0:
                        self.assertGreater(pixels[15, 10, 0], rgb[15, 10, 0])
                    if percent == 100:
                        np.testing.assert_array_equal(preview['emission'], 0)
                        np.testing.assert_array_equal(pixels, rgb)
                from meteorcraft_ui.ui.ha_jobs import adopt_effect
                binding = dict(flavor='external', size=list(size), image_signature=signature(base))
                row['separation'] = 25
                frozen = adopt_effect(base, [row], settings, None, binding, root.resolve(), 'draft', lambda: False)
                gain = tifffile.imread(frozen['plane'][0]).astype(np.float64) / 65535
                row['separation'] = 100
                delivered = ha_recipe.write_rgb(base, root/'adopted.tif', frozen, size, None, root, None, lambda: False)
                expected = rgb.copy()
                expected[..., 0] = np.rint(32 + (255-32)*gain)
                np.testing.assert_array_equal(tifffile.imread(delivered), expected)
                # Freezing to a 16-bit gain plane can cross an 8-bit rounding boundary.
                np.testing.assert_allclose(expected, tifffile.imread(root/'25.tif'), atol=1, rtol=0)

    def test_associated_ha_native_preview_and_straight_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'base.tif'
            tifffile.imwrite(base, np.zeros((24, 32, 3), np.uint16), photometric='rgb')
            for dtype in (np.uint8, np.uint16):
                maximum = np.iinfo(dtype).max
                for count in (2, 4):
                    path = root / f'{dtype.__name__}-{count}.tiff'
                    stored = np.full((24, 32, count), maximum // 3, dtype)
                    stored[..., -1] = maximum // 3
                    stored[:, :8, -1] = 0
                    stored[:, 8:16, -1] = maximum
                    tifffile.imwrite(path, stored, photometric='rgb' if count == 4 else 'minisblack',
                                     extrasamples='assocalpha', compression='deflate')
                    original = path.read_bytes()
                    with ha._open(path, 'ha') as (pixels, _):
                        np.testing.assert_equal(pixels[:, :8, 0], 0)
                        np.testing.assert_equal(pixels[:, 8:16, 0], maximum // 3)
                        np.testing.assert_equal(pixels[:, 16:, :-1], maximum)
                    _, blink, _ = ha.preview_blink(base, path, None, size=32)
                    np.testing.assert_equal(blink[:, :8], 0)
                    np.testing.assert_equal(blink[:, 16:], 85)
                    aligned = ha.export_aligned(base, path, None, root / ('out-' + path.name))
                    with tifffile.TiffFile(aligned) as output:
                        self.assertEqual(output.pages[0].extrasamples, (2,))
                        pixels = output.asarray()
                    np.testing.assert_equal(pixels[:, 16:, 0], 65535)
                    np.testing.assert_equal(pixels[:, 16:, 3], 21845)
                    np.testing.assert_equal(pixels[:, :8], 0)
                    self.assertEqual(path.read_bytes(), original)

    def test_large_associated_ha_decodes_into_private_mapping(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'large.tif'
            pixels = np.full((2049, 2048, 4), 21845, np.uint16)
            pixels[:, :8, 3] = 0
            tifffile.imwrite(path, pixels, photometric='rgb', extrasamples='assocalpha',
                             compression='deflate', rowsperstrip=32)
            original = path.read_bytes()
            token = ha.scratch_directory.set(tmp)
            try:
                with ha._open(path, 'ha') as (straight, _):
                    self.assertIsInstance(straight, np.memmap)
                    np.testing.assert_equal(straight[-1, 0], [0, 0, 0, 0])
                    np.testing.assert_equal(straight[-1, -1], [65535, 65535, 65535, 21845])
            finally:
                ha.scratch_directory.reset(token)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_shared_emission_balances_only_overlapping_fields(self):
        base = np.zeros((80, 150, 3), np.uint16)
        layers = []
        for exposure, left, right in [(1., 0, 75), (2., 45, 100), (3., 110, 150)]:
            def measure(x, y, inverse_map, protection, scale=exposure, lo=left, hi=right):
                weight = ((x >= lo) & (x < hi)).astype(np.float32)
                return scale * (.01 + .001*y) * weight, weight
            layers.append(Mock(measure=measure, scale=1.))
        x, y = np.meshgrid(*ha._grid(*base.shape[1::-1], 512))
        ha._balance_layers(layers, x.ravel(), y.ravel(), None, None)
        self.assertAlmostEqual(layers[0].scale, 2 * layers[1].scale)
        self.assertEqual(layers[2].scale, 1.)

    def test_merged_monochrome_uses_only_covered_samples(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, one, two = (root / name for name in ("base.tif", "one.tif", "two.tif"))
            tifffile.imwrite(base, np.zeros((4, 8, 3), np.uint16), photometric="rgb")
            for path, value, columns in ((one, 8000, slice(1, 6)), (two, 24000, slice(3, 7))):
                array = np.zeros((4, 8, 2), np.uint16)
                array[..., 0] = value
                array[:, columns, 1] = 65535
                tifffile.imwrite(path, array, photometric="minisblack", extrasamples=["unassalpha"])
            for mode, middle in (("max", 24000), ("mean", 16000)):
                result = ha.export_merged(base, [(one, None), (two, None)], root / (mode + ".tif"), overlap=mode)
                np.testing.assert_array_equal(tifffile.imread(result)[0],
                                              [0, 8000, 8000, middle, middle, middle, 24000, 0])
            with self.assertRaises(InterruptedError):
                ha.export_merged(base, [(one, None)], root / "cancel.tif", cancelled=lambda: True)
            self.assertFalse((root / "cancel.tif").exists())

    def test_white_is_zero_gray_preserves_source_samples_on_disk(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "white-is-zero.tif"
            raw = np.array([[65535, 0], [254, 793]], dtype=np.uint16)
            tifffile.imwrite(path, raw, photometric="miniswhite")
            np.testing.assert_array_equal(ha.read_ha(path), 65535 - raw)
            np.testing.assert_array_equal(tifffile.imread(path), raw)

    def test_fixed_canvas_and_composite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base_path, ha_path, mask_path = (root / name for name in ('base.tif', 'ha.tif', 'mask.tif'))
            base = np.full((8, 11, 4), [8100, 4890, 3333, 42010], np.uint16)
            base[4, 4, :3] = [47500, 30000, 25000]
            base[3, 5, 3] = 0
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            tifffile.imwrite(base_path, base, photometric='rgb', extrasamples=['unassalpha'],
                             iccprofile=profile, byteorder='>')
            rgb = np.full((5, 5, 4), [128, 207, 14, 255], np.uint8)
            rgb[:, 0, :] = [255, 140, 240, 0]
            tifffile.imwrite(ha_path, rgb, photometric='rgb', extrasamples=['unassalpha'])
            gray = ha.read_ha(ha_path)
            np.testing.assert_array_equal(gray[:, 0], 0)
            np.testing.assert_array_equal(gray[:, 1:], 128 * 257)
            mask = np.full(base.shape[:2], 255, np.uint8)
            mask[:, 6:] = 0
            tifffile.imwrite(mask_path, mask)
            def shift(model, x, y):
                return x - model[0], y - model[1]
            model = (2.5, 2)
            aligned = ha.export_aligned(base_path, ha_path, model, root/'aligned.tif', inverse_map=shift)
            with tifffile.TiffFile(aligned) as image:
                frame = image.asarray()
                self.assertEqual(tuple(image.pages[0].extrasamples), (2,))
                self.assertEqual(int(image.pages[0].photometric), 2)
            self.assertEqual(frame.shape, (8, 11, 4))
            self.assertEqual(frame.dtype, np.uint16)
            self.assertEqual(tuple(frame[4, 3]), (128*257, 0, 0, 32768))
            self.assertEqual(tuple(frame[4, 4]), (128*257, 0, 0, 65535))
            self.assertFalse(frame[..., 1:3].any())
            self.assertEqual(frame[0:2].max(), 0)
            mono = ha.export_aligned(base_path, ha_path, model, root/'mono.tif', inverse_map=shift, monochrome=True)
            with tifffile.TiffFile(mono) as image:
                samples = image.asarray()
                self.assertEqual(image.pages[0].samplesperpixel, 1)
                self.assertEqual(samples.dtype, np.uint16)
                self.assertEqual(samples.shape, frame.shape[:2])
                self.assertEqual(samples[4, 4], 128 * 257)
                self.assertEqual(samples[4, 3], 128 * 257 // 2)
                self.assertFalse(samples[:2].any())
            layers = [(aligned, None)]
            settings = dict(star_protection=1., mask_path=mask_path, region=(3, 2, 9, 6),
                            suppress_background=False)
            final = ha.export_composite(base_path, layers, root/'final.tif', **settings)
            with tifffile.TiffFile(final) as image:
                changed = image.asarray()
                self.assertEqual(image.pages[0].tags[34675].value, profile)
            self.assertTrue(np.all(changed[..., 1:] == base[..., 1:]))
            self.assertTrue(np.all(changed[4, 4] == base[4, 4]))
            np.testing.assert_array_equal(changed[3, 5], base[3, 5])
            self.assertGreater(changed[3, 4, 0], base[3, 4, 0])
            expected = base.copy()
            expected[2:6, 3:6] = changed[2:6, 3:6]
            np.testing.assert_array_equal(changed, expected)
            preview = ha.preview_composite(base_path, layers, **settings)
            np.testing.assert_array_equal(preview, np.rint(changed[..., :3]/257).astype(np.uint8))
            old = root/'aligned-gray.tif'
            tifffile.imwrite(old, frame[..., [0, 3]], photometric='minisblack', extrasamples=['unassalpha'])
            np.testing.assert_array_equal(ha.read_ha(old), ha.read_ha(aligned))
            legacy = ha.preview_views(base_path, [(old, None)], **settings)
            current = ha.preview_views(base_path, layers, **settings)
            for key in ('base', 'emission', 'composite'):
                np.testing.assert_array_equal(legacy[key], current[key])
                np.testing.assert_array_equal(current[key], ha.preview_composite(base_path, layers, view=key, **settings))
            first, second, bbox = ha.preview_blink(base_path, ha_path, model, size=5, center=(4, 4), inverse_map=shift)
            self.assertEqual(bbox, (2, 2, 7, 7))
            self.assertEqual(first.shape, second.shape)
            self.assertEqual(second[2, 2, 0], 128)
            info = ha.coverage_info(base_path, ha_path, model, inverse_map=shift)
            self.assertEqual(info['bbox'], (3, 2, 8, 7))
            self.assertAlmostEqual(info['ratio'], 25/88)
            np.testing.assert_array_equal(tifffile.imread(base_path), base)
            with self.assertRaises(FileExistsError):
                ha.export_composite(base_path, layers, base_path)
            with self.assertRaises(ValueError):
                ha.export_aligned(base_path, ha_path, None, root/'mismatch.tif')
            with self.assertRaises(InterruptedError):
                ha.export_composite(base_path, layers, root/'cancel.tif', cancelled=lambda: True)
            self.assertFalse((root/'cancel.tif').exists())

    def test_gray_and_overlap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = np.arange(3*4*3, dtype=np.uint8).reshape(3, 4, 3)
            tifffile.imwrite(root/'b.tif', base, photometric='rgb', compression='deflate')
            np.testing.assert_array_equal(ha.preview_composite(root/'b.tif', []), base)
            with self.assertRaises(ValueError):
                ha.export_composite(root/'b.tif', [], root/'empty.tif')
            layers = []
            for level in (13577, 45321):
                p = root / f'{level}.tif'
                mono = np.full(base.shape[:2], level, np.uint16)
                tifffile.imwrite(p, mono, byteorder='>')
                np.testing.assert_array_equal(ha.read_ha(p), mono)
                layers.append((p, None))
            maxed = ha.preview_composite(root/'b.tif', layers, star_protection=0, suppress_background=False)
            mean = ha.preview_composite(root/'b.tif', layers, overlap='mean', star_protection=0,
                                        suppress_background=False)
            self.assertTrue(np.all(maxed[..., 0] > mean[..., 0]))
            output = ha.export_composite(root/'b.tif', layers, root/'zero.tif', strength=0)
            np.testing.assert_array_equal(tifffile.imread(output), base)

    def test_independent_sky_floors_and_narrowband_star_wings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = np.full((210, 360, 3), 9000, np.uint16)
            base_path = root/'base.tif'
            tifffile.imwrite(base_path, base, photometric='rgb')
            mask = np.full(base.shape[:2], 255, np.uint8)
            mask[:95] = 0
            tifffile.imwrite(root/'sky.tif', mask)
            layers = []
            for i, (offset, floor) in enumerate(((10, 4000), (130, 12000))):
                path = root/f'ha-{i}.tif'
                frame = np.full((200, 200), floor, np.uint16)
                frame[:90] = 20   # Dark foreground must not determine the sky level.
                frame[110:155, 30:100] += 10000  # Extended emission.
                frame[132, 67] = 65535            # Hα stellar core and wing.
                frame[132, 65] += 18000
                tifffile.imwrite(path, frame)
                layers.append((path, offset))
            def shift(offset, x, y):
                return x - offset, y
            options = dict(mask_path=root/'sky.tif', inverse_map=shift)
            corrected = tifffile.imread(ha.export_composite(base_path, layers, root/'enhanced.tif',
                                                             **options, star_protection=1))
            expected = base.copy()
            for x0 in (40, 160):
                expected[110:155, x0:x0+70] = corrected[110:155, x0:x0+70]
                self.assertGreater(corrected[120, x0+15, 0], base[120, x0+15, 0])
            np.testing.assert_array_equal(corrected, expected)
            np.testing.assert_array_equal(corrected[..., 1:], base[..., 1:])
            bare = ha.preview_composite(base_path, layers, **options, star_protection=0)
            self.assertGreater(bare[132, 75, 0], round(corrected[132, 75, 0]/257))
            full = ha.preview_composite(base_path, layers, **options, suppress_background=False)
            self.assertGreater(full[100, 50, 0], round(corrected[100, 50, 0]/257))
            self.assertLess(full[100, 10, 0], full[100, 14, 0])  # Feather inside the source edge.
            aligned = ha.export_aligned(base_path, *layers[0], root/'aligned.tif', inverse_map=shift)
            self.assertEqual(tuple(tifffile.imread(aligned)[100, 10]), (4000, 0, 0, 65535))

    def test_preview_reuses_native_analysis_and_tracks_its_inputs(self):
        from meteor_align import ha_emission, ha_sky

        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, source = root/'base.tif', root/'source.tif'
            rgb = np.full((15, 40, 3), 42, np.uint8)
            mono = np.full(rgb.shape[:2], 6000, np.uint16)
            mono[5:12, 11:29] = 25000
            tifffile.imwrite(base, rgb, photometric='rgb', compression='deflate')
            tifffile.imwrite(source, mono)
            model = [0, 0]
            layers = [(source, model)]
            def shifted(model, x, y):
                return x - model[0], y - model[1]
            settings = dict(inverse_map=shifted, background_samples=[[(6, 8)]])
            with patch.object(ha_sky, 'sky_map', wraps=ha_sky.sky_map) as sky, \
                 patch.object(ha_emission, 'prepare_emission', wraps=ha_emission.prepare_emission) as emission, \
                 patch.object(ha, '_sample_base', wraps=ha._sample_base) as sampled:
                ha.preview_views(base, layers, max_size=30, **settings)
                views = ha.preview_views(base, layers, max_size=30, strength=.3, star_protection=.4, **settings)
                self.assertEqual((sky.call_count, emission.call_count, sampled.call_count), (2, 1, 1))
                self.assertTrue(views['emission'][..., 0].any())
                settings['background_samples'] = [[(7, 8)]]
                ha.preview_views(base, layers, max_size=29, **settings)
                self.assertEqual((sky.call_count, emission.call_count, sampled.call_count), (2, 2, 2))
                model[0] = 3
                moved = ha.preview_views(base, layers, max_size=29, **settings)
                self.assertEqual((sky.call_count, emission.call_count, sampled.call_count), (2, 3, 2))
                tifffile.imwrite(source, np.full(rgb.shape[:2], 27, np.uint8))
                fresh = ha.preview_views(base, layers, max_size=29, **settings)
                self.assertEqual((sky.call_count, emission.call_count, sampled.call_count), (3, 4, 2))
                self.assertFalse(np.array_equal(moved['composite'], fresh['composite']))
            for key, image in fresh.items():
                reference = ha.preview_composite(base, layers, max_size=29, view=key, **settings)
                np.testing.assert_array_equal(image, reference)


if __name__ == '__main__':
    unittest.main()

"""Full-size exports must preserve samples, cancellation and strip order."""
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import imagecodecs
import numpy as np
import tifffile
from PIL import ImageCms

from meteor_align import panorama_encoding as encoding
from meteor_align.sky_engine import render10


class ExportSchedulingTests(unittest.TestCase):
    def test_drain_then_reassess_memory_without_changing_the_canvas(self):
        from contextlib import nullcontext
        from meteor_align.sky_engine import output22
        stage = np.zeros((3700, 20, 4), np.uint16)
        crop = []
        args = ([], None, 50., 0., 0., 'stereo', 20, 3700, 180.)
        # Three bands: plenty of memory, external pressure, then recovery.
        with patch.object(output22, 'profile', return_value=b'profile'), \
             patch.object(render10, 'Mapper'), \
             patch.object(render10, 'publish', return_value=nullcontext((stage, crop))), \
             patch.object(render10, 'stripe', side_effect=lambda s, y, end: nullcontext(s[y:end])), \
             patch('meteor_align.performance.available_memory', side_effect=[8*1024**3, 1024**3, 8*1024**3]), \
             patch('meteor_align.storage.config', return_value={'performance_mode': 'auto'}), \
             patch('os.cpu_count', return_value=16), patch.dict('os.environ', P9_LANES='4'):
            meta = render10.export('test', 'bands', args, None, np.zeros(stage.shape[:2], np.int32), [],
                                   destination='test.tif', workspace='.', dimensions=(20, 3700))
        self.assertEqual(meta['log']['band_lanes'], [4, 1, 4])
        self.assertEqual(crop, [0, 0, 20, 3700])
        self.assertFalse(stage.any())

    def test_refills_without_waiting_for_first_tile(self):
        third_started = threading.Event()
        stored = []

        def compute(x):
            if x == 0:
                self.assertTrue(third_started.wait(5))
            if x == 2:
                third_started.set()
            return x

        def store(future):
            stored.append(future.result())
            return 1

        with ThreadPoolExecutor(2) as pool:
            elapsed = render10._run_tiles(pool, range(7), 2, compute, store, lambda: False)
        self.assertEqual(elapsed, 7)
        self.assertEqual(sorted(stored), list(range(7)))
        self.assertEqual(stored[0], 1)

    def test_decode_spill_preserves_native_samples_and_closes_on_cancel(self):
        rgb = np.arange(64 * 80 * 3, dtype=np.uint16).reshape(64, 80, 3)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / 'source.tif'
            tifffile.imwrite(source, rgb, photometric='rgb')
            for cancel in (True, False):
                with patch.object(render10, 'available_memory', return_value=0), \
                     patch.object(render10.read13, 'raw', side_effect=lambda p: tifffile.imread(p)):
                    with ExitStack() as stack:
                        if cancel:
                            with self.assertRaises(InterruptedError):
                                render10._open_sources([source] * 2, stack, root, iter([False, True]).__next__)
                        else:
                            mapped, = render10._open_sources([source], stack, root, lambda: False)
                            self.assertIsInstance(mapped, np.memmap)
                            np.testing.assert_array_equal(mapped, rgb)
                            self.assertFalse(mapped.flags.writeable)
                    self.assertEqual(list(root.iterdir()), [source])
                    np.testing.assert_array_equal(tifffile.imread(source), rgb)

    def test_lzw_matches_original_short_last_strip_and_foreign_byte_order(self):
        data = np.random.default_rng(17).integers(0, 65536, (41, 55, 4), dtype=np.uint16)
        expected = [imagecodecs.lzw_encode(data[i:i+6]) for i in range(0, len(data), 6)]
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'source.tif'
            for order in ('<', '>'):
                tifffile.imwrite(path, data, photometric='rgb', extrasamples='unassalpha',
                                 byteorder=order, rowsperstrip=3)
                with tifffile.TiffFile(path) as tf, patch.object(
                        encoding, '_mapped_lzw', wraps=encoding._mapped_lzw) as fast:
                    result = list(encoding._lzw_segments(path, tf.pages[0], 6, None, np.uint16,
                                                         b'icc', b'icc', None, None))
                    self.assertEqual(result, expected)
                    self.assertEqual(fast.called, np.dtype(order + 'u2').isnative)

    def test_cancel_parallel_write_does_not_publish(self):
        with tempfile.TemporaryDirectory() as name:
            source, target = (Path(name) / s for s in ('in.tif', 'out.tif'))
            icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            tifffile.imwrite(source, np.zeros((1025, 1024, 4), np.uint16), photometric='rgb',
                             extrasamples='unassalpha', iccprofile=icc)
            with self.assertRaises(InterruptedError), patch('meteor_align.performance.workers', return_value=3):
                encoding.encode_panorama(source, target, {'format': 'tiff', 'bits': 16, 'color': 'source'},
                                         cancelled=iter([False, False, False, True]).__next__)
            self.assertFalse(target.exists())

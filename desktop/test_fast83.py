"""Targeted safety tests for the isolated panorama export adapters."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tifffile

import export_fast as fast
from meteor_align import panorama_encoding as enc, performance, render_resources, storage
from meteor_align.sky_engine import render10
from meteor_align import desktop_framing as framing


class StripTests(TestCase):
    def setUp(self):
        # Odd height exercises the last partial strip.
        self.image = np.random.default_rng(11).integers(0, 65536, (75, 220, 4), dtype=np.uint16)
        self.buffer = BytesIO()
        tifffile.imwrite(self.buffer, self.image, photometric="rgb", extrasamples="unassalpha", rowsperstrip=7)
        self.buffer.seek(0)
        self.tiff = tifffile.TiffFile(self.buffer)
        self.addCleanup(self.tiff.close)

    def args(self, bits, cancel=None):
        return (None, self.tiff.pages[0], 7, None, bits, b'a', b'b', cancel,
                lambda rgb, *_: 65535 - rgb)

    @patch.object(performance, "workers", return_value=4)
    def test_bytes_and_order(self, _):
        for dtype in (np.uint8, np.uint16):
            stats = {}
            expected = list(enc._lzw_segments(*self.args(dtype)))
            actual = list(fast._parallel(enc, enc._lzw_segments, stats)(*self.args(dtype)))
            self.assertEqual(actual, expected)
            self.assertEqual(stats["strips"], 11)
            self.assertEqual(stats["lzw_threads"], 4)

    @patch.object(performance, "workers", return_value=4)
    def test_cancel_and_codec_failure(self, _):
        stats = {}
        run = fast._parallel(enc, enc._lzw_segments, stats)
        with self.assertRaises(InterruptedError):
            list(run(*self.args(np.uint16, lambda: stats.get('strips', 0) >= 3)))

        def fail(block):
            raise RuntimeError("failed strip")

        with patch.object(enc, "require_codec", return_value=SimpleNamespace(lzw_encode=fail)):
            with self.assertRaisesRegex(RuntimeError, "failed strip"):
                list(run(*self.args(np.uint16)))

    def test_constrained_workers(self):
        for config in (dict(return_value=1), dict(side_effect=OSError)):
            with patch.object(performance, "workers", **config):
                route = fast._parallel(enc, lambda *_: iter([b'fallback']), {})
                self.assertEqual(list(route(*self.args(np.uint8))), [b'fallback'])


class CanvasTests(TestCase):
    @patch.object(storage, "config", return_value={})
    def test_pair_limits(self, _):
        with patch.object(render_resources, "available_memory", return_value=12_000_000_000):
            self.assertTrue(fast._use_ram((15640, 10164)))
            self.assertFalse(fast._use_ram((15640, 10164), (15707, 10169)))

    def test_second_canvas_failure_reverts_both_hooks(self):
        original = framing.write_framed_tiff
        first = fast._Canvas._allocate
        def limited(self, size, icc, framed=False):
            if framed:
                raise MemoryError
            return first(self, size, icc)
        with TemporaryDirectory() as folder, patch.object(fast._Canvas, '_allocate', limited), \
             patch.object(framing, 'unpack', return_value=(b'raw', {'framed':True})), \
             patch.object(framing, 'raw_size', return_value=(640,480)), \
             patch('meteor_align.native29.native', return_value=True), \
             patch.object(fast, '_use_ram', return_value=True), \
             patch.object(framing,'write_framed_tiff',return_value='fallback') as disk:
            path = Path(folder)/'scene16.tif'
            stats = {}
            with fast.accelerate(b'prefix', (300,200),16,stats):
                with render10.publish(path,folder,True,480,640,lambda:False,lambda:None,b'profile') as (a,c):
                    self.assertIsInstance(a, np.memmap)
                    a[:] = 42
                    c[:] = [0,0,640,480]
                self.assertTrue((tifffile.imread(path) == 42).all())
                self.assertEqual(framing.write_framed_tiff(path,None,None,None,None,False,None),'fallback')
                self.assertEqual(stats['ram_bytes'], 0)
            self.assertIs(framing.write_framed_tiff,disk)
        self.assertIs(framing.write_framed_tiff,original)

    @patch.object(performance, 'workers', return_value=4)
    def test_seam_partial_tiles_and_cancel(self, _):
        raw = np.random.default_rng(6).integers(0,65536,(525,1103,4),dtype=np.uint16)
        output = np.empty_like(raw)
        def maps(spec,size,box,source):
            l,t,r,b = box
            y,x = np.mgrid[t:b,l:r].astype(np.float32)
            return x-.25, y+.5
        with patch.object(framing, 'maps', maps):
            for wrap in (True,False):
                checked = []
                fast.sample_frame(raw,output,{},wrap,lambda:False,checked.append)
                self.assertEqual(checked,[0,512])
                padded = np.concatenate([raw[:,-1:] if wrap else np.zeros_like(raw[:,:1]),raw],axis=1)
                x,y = maps(None,None,(0,0,1103,525),None)
                # OpenCV uses different SIMD tails for a single wide remap.
                # Require exact equality to the pinned tiled writer as well.
                np.testing.assert_allclose(output,framing.resample(padded,x+1,y),rtol=0,atol=1)
                serial = np.empty_like(raw)
                with patch.object(performance, 'workers', side_effect=OSError), \
                     patch.object(fast, 'ThreadPoolExecutor', side_effect=AssertionError):
                    self.assertEqual(fast.sample_frame(raw,serial,{},wrap,lambda:False,checked.append),1)
                np.testing.assert_array_equal(output,serial)
            with self.assertRaises(InterruptedError):
                fast.sample_frame(raw,output,{},False,lambda:True,checked.append)
        with patch.object(framing,'maps',side_effect=ValueError("bad map")):
            with self.assertRaisesRegex(ValueError,"bad map"):
                fast.sample_frame(raw,output,{},False,lambda:False,checked.append)

    @patch.object(storage, "config", return_value={})
    def test_limits(self, config):
        with patch.object(render_resources, "available_memory", return_value=32 * 1024**3):
            self.assertTrue(fast._use_ram((15640, 10164)))
            self.assertFalse(fast._use_ram((30000, 16000)))
            config.return_value = {"performance_mode": "eco"}
            self.assertFalse(fast._use_ram((15640, 10164)))
        config.return_value = {}
        with patch.object(render_resources, "available_memory", return_value=4 * 1024**3):
            self.assertFalse(fast._use_ram((15640, 10164)))

    @patch('meteor_align.native29.native', return_value=True)
    @patch.object(fast, '_use_ram', return_value=True)
    def test_revert_hooks(self, *_):
        old = render10.publish, render10.stripe, enc.tifffile, enc._lzw_segments
        with self.assertRaises(InterruptedError):
            with fast.accelerate(b'private', (640, 480), 16, {}):
                self.assertIsNot(enc.tifffile, tifffile)
                raise InterruptedError
        self.assertEqual(old, (render10.publish, render10.stripe, enc.tifffile, enc._lzw_segments))

    def test_allocation_failure_uses_real_mapped_tiff(self):
        original = tifffile.imwrite
        def limited(dest, *args, **kwargs):
            if isinstance(dest, BytesIO):
                raise MemoryError
            return original(dest, *args, **kwargs)

        canvas = fast._Canvas((640, 480), 16, {}, render10)
        with TemporaryDirectory() as folder, patch.object(tifffile, "imwrite", limited):
            path = Path(folder) / 'scene16.tif'
            checks = []
            with canvas.publish(path, folder, True, 480, 640, lambda: False,
                                lambda: checks.append(True), b'profile') as (pixels, crop):
                self.assertIsInstance(pixels, np.memmap)
                pixels[:] = 123
                crop[:] = [0, 0, 640, 480]
            self.assertEqual(checks, [True])
            self.assertTrue((tifffile.imread(path) == 123).all())

"""Regression checks at the native panorama / desktop boundaries."""
import ast
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import geometry_migration as migration, native29, storage
from meteor_align.preview_seams import PreviewSeams
from meteor_align.project import signature
from meteor_align.sky_engine.parallel import bounded, preview_pool


class DesktopBoundaryTests(unittest.TestCase):
    def test_native_library_names_match_python_bindings(self):
        engine = Path(native29.__file__).parent / 'sky_engine'
        manifest = json.loads((engine / 'windows-x64.json').read_bytes())
        self.assertEqual(len(manifest), 22)
        referenced = set()
        for path in engine.glob('*.py'):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                name = node.value
                if name.endswith('.dll') and name != 'OpenCL.dll':
                    self.assertRegex(name, r'^mc_[a-z0-9_]+\.dll$', path.name)
                    referenced.add(name)
        self.assertEqual(referenced, set(manifest))

    def test_orb_fallback_uses_bounded_preview_pool(self):
        from meteor_align.sky_engine import orb_fast
        self.assertIs(orb_fast.preview_pool, preview_pool)

    def test_release_inventory_and_tampered_library(self):
        root = Path(__file__).resolve().parents[2]
        collect = runpy.run_path(str(root / 'packaging/windows/freeze.py'))['application_files']
        files = set(collect(root))
        libs = set((root / 'meteor_align/sky_engine').glob('*.dll'))
        self.assertIn(root / 'meteor_align/sky_engine/mc_image_sampling.dll', libs)
        self.assertEqual({p for p in files if p.suffix == '.dll'}, libs)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'meteor_align/sky_engine'
            folder.mkdir(parents=True)
            (folder / 'windows-x64.json').write_text(json.dumps({'mc_image_sampling.dll': 'bad'}))
            (folder / 'mc_image_sampling.dll').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'mc_image_sampling'):
                list(collect(Path(tmp)))

    def test_preview_limit_never_enlarges_a_pool(self):
        for cap in (1, 2, 8):
            with patch.dict(os.environ, MC_PREVIEW_WORKERS=str(cap)):
                self.assertEqual(bounded(12), cap)
                with preview_pool(4) as pool:
                    self.assertEqual(pool._max_workers, min(cap, 4))
                    self.assertEqual(list(pool.map(abs, [-1, -2])), [1, 2])

    def test_low_space_stops_before_creating_workspace(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            parent = Path(tmp).resolve()
            with patch.object(storage, 'cache_root', return_value=parent/'cache'), \
                    patch.object(storage.shutil, 'disk_usage', return_value=SimpleNamespace(free=256*storage.MIB)):
                with self.assertRaises(storage.CacheSpaceError):
                    storage.project_preview_workspace(stack, parent/'p.mcproj', 1)
                self.assertEqual(list(parent.iterdir()), [])
            with patch.object(storage, 'cache_root', return_value=parent/'cache'), ExitStack() as job:
                work = storage.project_preview_workspace(job, parent/'p.mcproj', 1)
                self.assertEqual(work.parent, parent)
                self.assertTrue(work.is_dir())
            self.assertFalse(work.exists())

    def test_choose_mapper_for_each_side_once(self):
        from unittest.mock import Mock
        def base(name):
            return migration._Base({}, {}, Path(name), [None, ['photo.tif', 1, 1]],
                                   b'', (0, 10, 0, 10), False, (), ())
        old, new = base('a.pto'), base('b.mcs')
        legacy, sky = Mock(), Mock()
        legacy.transform.return_value = np.array([[2., 3.]])
        sky.transform.return_value = np.array([[4., 5.]])
        with patch.object(native29, 'mapping', side_effect=[None, sky]) as factory, \
                patch.object(migration.meteor, 'framed_points', side_effect=lambda xy, chart: xy):
            for side, x in [(old, 2), (new, 4), (new, 4)]:
                self.assertEqual(migration._project(legacy, side, [(0, 1, 2)])[0, 0], x)
            self.assertEqual(factory.call_count, 2)
            legacy.transform.assert_called_once_with(old.pto, [(0, 1, 2)])


@unittest.skipUnless(os.name == "nt", "Windows native panorama libraries")
class NativeRelinkTests(unittest.TestCase):
    def setUp(self):
        from meteor_align.sky_engine.star_verification import key
        from meteorcraft_ui.application.reference_actions import _save_preview_asset
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        paths = [self.root / f'{i}.tif' for i in range(2)]
        for i, path in enumerate(paths):
            tifffile.imwrite(path, np.full((100, 100, 3), i, np.uint8), photometric='rgb')
        self.before = list(map(signature, paths))
        model = dict(args=[paths, np.stack([np.eye(3)]*2), 20., 0., 0., 'equi', 32, 16, 360.],
                     mc=np.zeros((16, 32), np.int32), masks=np.ones((2, 16, 32), bool), zones=None)
        model['verified22'] = dict(sig=key(model), active=[])
        self.raw = native29.encode(model, self.before, b'preview')
        owner_key = PreviewSeams.ownership_key(self.raw, b'preview', self.before)
        archive = PreviewSeams.encode_owners(owner_key, model['mc'])
        def save(data, ext):
            return signature(_save_preview_asset(self.root/'panoramas', data, ext))
        geom = dict(pto=save(self.raw, '.mcs'), sources=self.before)
        record = dict(stitch_geometry=geom, preview_ownership=save(archive, '.npz'),
                      image_signature=save(b'preview', '.tif'))
        self.doc = dict(meteorcraft_ui=dict(stitch_preview=record))
        self.after = [signature(paths[0].rename(self.root/'迁移.tif')), self.before[1]]

    def test_move_keeps_binary_model_preview_and_seam(self):
        from meteorcraft_ui.application.material_relocation import relocate
        result = relocate(self.doc, {self.before[0][0]: self.after[0]}, self.root)
        rec = result['meteorcraft_ui']['stitch_preview']
        geo = rec['stitch_geometry']
        raw = Path(geo['pto'][0]).read_bytes()
        self.assertEqual(raw.split(b'\n', 1)[1], self.raw.split(b'\n', 1)[1])
        self.assertEqual(geo['sources'], self.after)
        m = native29.load(raw, [p[0] for p in self.after], b'preview')
        key = PreviewSeams.ownership_key(raw, b'preview', self.after)
        owners = PreviewSeams.archive_owners(Path(rec['preview_ownership'][0]).read_bytes(), key, raw)
        np.testing.assert_array_equal(m['mc'], owners)
        self.assertEqual(native29.head(self.raw)['sources'], self.before)

    def test_reject_wrong_order_changed_source_and_wrong_preview(self):
        for before, preview in [(self.before[::-1], b'preview'), (self.before, b'wrong')]:
            with self.assertRaises(ValueError):
                native29.rebind_sources(self.raw, before, self.after, preview)
        Path(self.after[0][0]).write_bytes(b'changed')
        with self.assertRaises(ValueError):
            native29.rebind_sources(self.raw, self.before, self.after, b'preview')

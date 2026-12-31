"""Regression coverage for full-frame H-alpha delivery and restart safety."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

import ha_native
import processing
import project_resume as resume
import task_center


class Publication(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=os.environ['PROJECT82_TEST_ROOT'])
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.first = self.task()
        self.second = self.task(self.first)
        self.child = self.task(self.second)
        self.target = self.work/'deliveries'/self.child.name
        self.target.parent.mkdir()

    def task(self, previous=None):
        path = self.work/uuid4().hex
        path.mkdir()
        args = dict(resume=previous.name) if previous else {}
        processing.write_json(path/'request.json', dict(kind='export', args=args))
        return path

    def test_interrupted_rename_and_successful_retry(self):
        root = resume.lineage(self.work, self.child.name)
        self.assertEqual(root, self.first)
        with self.assertRaises(OSError):
            with resume.publication(self.child, self.target):
                raise OSError('rename denied')
        resume.unpublished(root)
        with resume.publication(self.second, self.target):
            self.target.mkdir()
        with self.assertRaisesRegex(ValueError, resume.PUBLISHED):
            with resume.publication(self.child, self.target.parent/'duplicate'):
                self.fail('duplicate publication')

    def test_crash_between_rename_and_receipt(self):
        with self.assertRaises(InterruptedError):
            with resume.publication(self.child, self.target):
                self.target.mkdir()
                raise InterruptedError
        with self.assertRaisesRegex(ValueError, resume.PUBLISHED):
            resume.unpublished(self.first)

    def test_resume_chain_cycle(self):
        processing.write_json(self.first/'request.json', dict(kind='export', args=dict(resume=self.child.name)))
        with self.assertRaises(ValueError):
            resume.lineage(self.work, self.child.name)

    def test_old_ha_receipt_cannot_mix_weighting_models(self):
        import resources
        state = dict(ha={'info':{}}, photos=[], output={'include':['rgbHa']})
        with patch.object(processing, 'adopted_doc', side_effect=lambda doc:doc), \
             patch.object(resume, '_sources', return_value={}):
            self.assertFalse(resume.matches(self.first, state, state, self.work))
            processing.write_json(self.first/resume.RECEIPT, resume.fingerprint(state, self.work))
            self.assertTrue(resume.matches(self.first, state, state, self.work))
            with patch.dict(resources.FILES, {'resources/models/skyseg.onnx':'different'}):
                self.assertFalse(resume.matches(self.first, state, state, self.work))

    def test_process_exit_releases_lock(self):
        import msvcrt
        row = dict(state='运行中', process=os.getpid())
        with patch.object(task_center, 'WORK', self.work):
            with (self.work/'compute.lock').open('a+b') as lock:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                self.assertTrue(task_center.still_running(row))
            self.assertFalse(task_center.still_running(row))


class FrozenHa(unittest.TestCase):
    def setUp(self):
        self.row = dict(id='x', path='source', stamp=['source', 1, 2],
                        separation=45, samples=[[4, 8]])
        self.fit = dict(kind='output_grid', native={'kind':'local_warp'}, grid=[4., [1.5, 1.5]])
        self.ha = dict(inputs=[self.row], info={'x':dict(validation='native', model=self.fit)},
                       settings=dict(strength=65, protect=80, extract=True, overlap='max', region=[1,2,3,5]))
        self.doc = dict(base=dict(width=80, height=60, origin='pano'), ha=self.ha, strength=11)
        self.ref = SimpleNamespace(native=(320,240), map_grid=lambda _: (4., np.array([1.5,1.5])))
        self.ctx = Mock()

    def test_adopted_parameters_not_live_controls(self):
        from meteor_align import ha_recipe
        with patch.object(ha_native, 'reference', return_value=self.ref), \
             patch.object(ha_recipe, 'make_recipe', return_value={'adopted':True}) as make, \
             patch.object(ha_recipe, 'dependencies', return_value=[self.row['stamp']]):
            deps = []
            recipe = ha_native.adopted_recipe(self.doc, self.ctx, None, deps)
        self.assertTrue(recipe['adopted'])
        _, layers, settings = make.call_args.args
        self.assertEqual(layers[0]['model'], self.fit['native'])
        self.assertEqual(layers[0]['background_samples'], [[17.5,33.5]])
        self.assertEqual(settings['region'], [4,8,12,20])
        self.assertEqual(settings['strength'], 65)
        self.assertEqual(settings['protection'], 80)
        self.assertEqual(deps[0]['stamp'], self.row['stamp'])

    def test_stale_grid_and_non_native_mask(self):
        with patch.object(ha_native, 'reference', return_value=self.ref):
            self.assertIsNone(ha_native.adopted_recipe(self.doc, self.ctx, dict(width=80,height=60), []))
            self.fit['grid'][1][0] += 1
            with self.assertRaisesRegex(ValueError, '构图'):
                ha_native.adopted_recipe(self.doc, self.ctx, None, [])

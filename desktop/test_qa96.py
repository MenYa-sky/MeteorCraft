"""Adopted-base identity and conflict-safe sky-mask publication."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from background_sky import binding, diagnostics, SkyPreparation
from processing import fresh


def document():
    rows = [dict(role='pano', id=name, stamp=[name,4,5], enabled=True) for name in ('a','b')]
    pano = dict(sources=['a','b'], stamp=['preview',1,2], native=[1600,1600],
                geometry_stamp=['geometry',2,3], projection='surround')
    base = dict(origin='pano', stamp=['base',3,4], width=1600, height=1600,
                adopted_pano=deepcopy(pano))
    return dict(fresh(), photos=rows, pano=pano, base=base)


class SkyBackground(unittest.TestCase):
    def test_binding_uses_adoption_not_later_draft(self):
        doc = document()
        target = binding(doc)
        doc['pano']['stamp'][2] += 1
        doc['strength'] = 10
        self.assertEqual(binding(doc), target)
        for field in ('stamp', 'geometry_stamp', 'native'):
            updated = deepcopy(doc)
            updated['base']['adopted_pano'][field][-1] += 1
            self.assertNotEqual(binding(updated), target)
        doc['photos'][0]['stamp'][2] += 1
        self.assertNotEqual(binding(doc), target)
        doc['photos'].reverse()
        self.assertIsNone(binding(doc))

    def test_review_only_for_matching_trajectories(self):
        doc = document()
        candidate = dict(id='c', landing=[3,4], state=0, projection=dict(outlines=[[1,2]]))
        row = dict(role='meteor', id='m', enabled=True, stamp=['m',1,2], candidates=[candidate])
        doc['photos'].append(row)
        other = deepcopy(doc)
        source = other['photos'][-1]['candidates'][0]
        source['projection']['sky_warning'] = 'blocked'
        source['validity'] = dict(status='blocked')
        candidate['state'] = 1
        moved = deepcopy(doc)
        moved['photos'][-1]['candidates'][0]['landing'][0] += 1
        before = deepcopy(moved)
        diagnostics(moved, other)
        self.assertEqual(moved, before)
        diagnostics(doc, other)
        self.assertEqual(candidate['state'], 1)
        self.assertEqual(candidate['projection']['sky_warning'], 'blocked')
        self.assertEqual(candidate['validity'], source['validity'])

    @patch('background_sky.Job')
    def test_preference_cancellation_and_existing_mask(self, job):
        h = SimpleNamespace(doc=document(), preferences=dict(auto_sky=False), task=None,
                            closing=False, auto_sky_stamp=None)
        worker = SkyPreparation.__new__(SkyPreparation)
        worker.host, worker.job = h, None
        worker.start()
        h.preferences['auto_sky'] = True
        h.auto_sky_stamp = binding(h.doc)
        worker.start()
        h.auto_sky_stamp = None
        h.doc['sky'] = dict(confirmed=True)
        worker.start()
        job.assert_not_called()

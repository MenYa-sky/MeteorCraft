import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from meteor_align.local_quality import _refinement_rule, refine_ground
from meteor_align.scene_graph import angular_errors, camera_rays
from meteor_align.terrain_ray_refinement import _observations, fit_terrain_rays


class GroundQualitySelectionTests(unittest.TestCase):
    def choice(self, before, candidate, converged=True, shift=.65):
        return _refinement_rule(np.array(before), np.array(candidate), converged, shift)

    def test_accepts_reduced_conflicts_with_small_local_cost(self):
        old = [.14, .099, .67, .46, .25, .23]
        candidate = [.165, .112, .355, .14, .21, .13]
        self.assertEqual(self.choice(old, candidate), 'reduced_conflicts')

    def test_rejects_new_limit_violation_despite_other_improvements(self):
        self.assertIsNone(self.choice([.176, .32, .57, .65], [.181, .13, .14, .24]))

    def test_rejects_large_local_cost_and_increasing_existing_conflicts(self):
        old = [.03, .31, .44, .68]
        self.assertIsNone(self.choice(old, [.062, .11, .13, .37]))
        self.assertIsNone(self.choice(old, [.052, .33, .12, .28]))
        self.assertIsNone(self.choice(old, [.036, .313, .12, .28]))

    def test_preserves_local_tolerance_on_a_clean_baseline(self):
        old = [.04, .10, .15]
        self.assertEqual(self.choice(old, [.049, .06, .10]), 'per_edge')
        self.assertIsNone(self.choice(old, [.055, .06, .10]))

    def test_rejects_invalid_or_unconverged_adjustment(self):
        old = [.1, .25, .4]
        self.assertIsNone(self.choice(old, [.1, .16, np.nan]))
        self.assertIsNone(self.choice(old, [.1, .16, .12], converged=False))
        self.assertIsNone(self.choice(old, [.1, .16, .12], shift=2.01))

    def test_edge_checks_cannot_be_compared_to_a_different_graph(self):
        ground = {'checks': [{'source': 'a', 'target': 'c', 'p95_deg': .07}]}
        graph = {'edges': [{'source_id': 'a', 'target_id': 'b'}]}
        result, report = refine_ground(ground, graph)
        self.assertEqual(result, ground)
        self.assertEqual(report['status'], 'skipped')

    def set_up_edge(self, turn=.75):
        intrinsics = [900., 320., 240.]
        train = np.array([[x, y] for y in range(100, 301, 40) for x in range(100, 481, 40)], float)
        check = train[::5] + [13, 11]
        truth = Rotation.from_euler('y', turn, degrees=True).as_matrix()
        fx, cx, cy = intrinsics

        def project(points, rotation):
            rays = camera_rays(points, intrinsics) @ rotation.T
            return np.c_[cx + fx*rays[:, 0]/rays[:, 2], cy - fx*rays[:, 1]/rays[:, 2]]

        edge = dict(source_id='a', target_id='b', rotation=np.eye(3).tolist(),
                    train_a=train, train_b=project(train, truth),
                    check_a=check, check_b=project(check, truth))
        p95 = float(np.percentile(
            angular_errors(camera_rays(check, intrinsics), camera_rays(edge['check_b'], intrinsics), np.eye(3)), 95))
        ground = dict(anchor_id='a', poses={'a': np.eye(3).tolist(), 'b': np.eye(3).tolist()},
                      checks=[dict(source='a', target='b', p95_deg=p95)])
        return ground, edge, intrinsics

    def test_heldout_endpoints_excluded_across_both_edges(self):
        _, edge, intrinsics = self.set_up_edge()
        edge_b = dict(edge, source_id='b', target_id='c',
                      check_a=edge['train_b'][2:3] + [1., 0.], check_b=edge['check_b'][:1])
        train_a, train_b = edge['train_a'], edge['train_b']
        edge['check_a'] = train_a[0:1]
        edge['check_b'] = train_b[1:2]
        _, observations, counts = _observations([edge, edge_b], ['a', 'b', 'c'], intrinsics)
        self.assertEqual(counts[0]['excluded'], 3)
        self.assertEqual(counts[0]['isolated'], len(train_a) - 3)
        np.testing.assert_allclose(observations[0][:counts[0]['isolated']], camera_rays(train_a[3:], intrinsics))

    def test_training_ray_fit_preserves_anchor_and_rechecks_original_holdout(self):
        ground, edge, intrinsics = self.set_up_edge()
        result, report = refine_ground(ground, dict(edges=[edge], intrinsics=intrinsics))
        ray = report['ray_refinement']
        self.assertEqual(ray['status'], 'accepted')
        self.assertTrue(ray['converged'] and ray['feasible'])
        self.assertEqual(ray['before_over_018'], 1)
        self.assertEqual(ray['published_over_018'], 0)
        self.assertGreater(ray['training_count'], 20)
        np.testing.assert_array_equal(result['poses']['a'], ground['poses']['a'])
        self.assertEqual(len(ray['edge_checks']), len(ground['checks']))
        final_p95 = result['checks'][0]['p95_deg']
        self.assertLess(final_p95, .018)
        self.assertEqual(report['edge_checks'][0]['published_p95_deg'], final_p95)
        self.assertEqual(report['edge_checks'][0]['rotation_published_p95_deg'],
                         ground['checks'][0]['p95_deg'])

    def test_old_graph_or_already_passing_graph_uses_no_training_optimizer(self):
        ground, edge, intrinsics = self.set_up_edge()
        old_edge = {k: v for k, v in edge.items() if not k.startswith('train_')}
        with patch('meteor_align.terrain_ray_refinement.fit_terrain_rays') as fit:
            _, report = refine_ground(ground, dict(edges=[old_edge], intrinsics=intrinsics))
            self.assertEqual(report['ray_refinement']['status'], 'skipped')
            good_edge = dict(edge, check_b=edge['check_a'])
            good = dict(ground, checks=[dict(source='a', target='b', p95_deg=0.)])
            _, report = refine_ground(good, dict(edges=[good_edge], intrinsics=intrinsics))
            self.assertEqual(report['ray_refinement']['status'], 'skipped')
            fit.assert_not_called()

    def test_unconverged_or_infeasible_candidate_never_replaces_baseline(self):
        ground, edge, intrinsics = self.set_up_edge()
        optimal, report = fit_terrain_rays(ground, [edge], intrinsics, .18)
        self.assertTrue(report['converged'] and report['feasible'])
        for converged, feasible in ((False, True), (True, False)):
            with self.subTest(converged=converged, feasible=feasible), patch(
                    'meteor_align.terrain_ray_refinement.fit_terrain_rays',
                    return_value=(optimal, dict(report, converged=converged, feasible=feasible))):
                result, quality = refine_ground(ground, dict(edges=[edge], intrinsics=intrinsics))
                self.assertEqual(quality['ray_refinement']['status'], 'retained_previous')
                self.assertEqual(result['poses'], ground['poses'])
                self.assertEqual(quality['ray_refinement']['published_over_018'], 1)

    def test_public_ground_graph_keeps_checks_and_excludes_private_training(self):
        from meteor_align.local_prepare import _save_ground_graph

        _, edge, intrinsics = self.set_up_edge()
        graph = dict(edges=[edge], intrinsics=intrinsics)
        with patch('meteor_align.local_prepare.save_project') as save:
            _save_ground_graph('ground-graph.json', graph)
        saved = save.call_args.args[1]['edges'][0]
        self.assertIs(saved['check_a'], edge['check_a'])
        self.assertIs(saved['check_b'], edge['check_b'])
        self.assertNotIn('train_a', saved)
        self.assertNotIn('train_b', saved)
        self.assertIn('train_a', edge)

    def test_ground_graph_file_contains_only_public_correspondences(self):
        from meteor_align.local_prepare import _save_ground_graph

        edge = dict(source_id='a', target_id='b', check_a=[[2, 3]], check_b=[[3, 5]],
                    train_a=np.zeros((3, 2)), train_b=np.ones((3, 2)))
        graph = dict(edges=[edge], intrinsics=[400, 300, 200])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'ground.json'
            _save_ground_graph(path, graph)
            published = json.loads(path.read_bytes())
        self.assertEqual(published['intrinsics'], graph['intrinsics'])
        self.assertEqual(published['edges'], [dict(source_id='a', target_id='b',
                                                   check_a=[[2, 3]], check_b=[[3, 5]])])
        self.assertIs(graph['edges'][0], edge)
        self.assertIn('train_b', edge)


    def test_two_individually_allowed_turns_cannot_exceed_original_pose_limit(self):
        ground, edge, intrinsics = self.set_up_edge(2.5)
        first = Rotation.from_euler('y', 1.2, degrees=True).as_matrix()
        second = Rotation.from_euler('y', 2.5, degrees=True).as_matrix()
        first_p95 = float(np.percentile(angular_errors(camera_rays(edge['check_a'], intrinsics),
                                                      camera_rays(edge['check_b'], intrinsics), first), 95))
        baseline = dict(ground, poses={'a': ground['poses']['a'], 'b': first.tolist()},
                        checks=[dict(source='a', target='b', p95_deg=first_p95)])
        report = dict(status='accepted', published_over_018=1,
                      edge_checks=[dict(published_p95_deg=first_p95)])
        candidate = {'a': np.eye(3), 'b': second}
        diagnostics = dict(reason=None, feasible=True, converged=True, max_adjustment_deg=1.3)
        with patch('meteor_align.local_quality._refine_rotations', return_value=(baseline, report)), patch(
                'meteor_align.terrain_ray_refinement.fit_terrain_rays', return_value=(candidate, diagnostics)):
            result, quality = refine_ground(ground, dict(edges=[edge], intrinsics=intrinsics))
        self.assertEqual(result['poses']['b'], first.tolist())
        self.assertEqual(quality['ray_refinement']['status'], 'retained_previous')
        self.assertAlmostEqual(quality['ray_refinement']['max_cumulative_adjustment_deg'], 2.5)
        self.assertEqual(quality['edge_checks'][0]['published_p95_deg'], first_p95)

    def test_solver_margin_does_not_allow_any_exact_training_cap_violation(self):
        ground, edge, intrinsics = self.set_up_edge()
        starting = {}

        def slightly_infeasible(objective, initial, *, constraints, **options):
            starting['margin'] = float(np.min(constraints['fun'](initial)))
            step = Rotation.from_euler('y', -1e-8, degrees=True).as_rotvec()
            return SimpleNamespace(x=step, fun=objective(step)[0], success=True,
                                   status=0, nit=1, nfev=1)

        with patch('meteor_align.terrain_ray_refinement.minimize', side_effect=slightly_infeasible):
            _, report = fit_terrain_rays(ground, [edge], intrinsics, .18)
        self.assertAlmostEqual(starting['margin'], -1e-7, places=12)
        self.assertTrue(report['converged'])
        self.assertFalse(report['feasible'])
        self.assertEqual(report['status'], 'retained_previous')
        self.assertGreater(report['max_constraint_violation_deg'], 0)

    def test_feasible_candidate_without_heldout_improvement_retains_poses(self):
        ground, edge, intrinsics = self.set_up_edge()
        candidate = {'a': np.eye(3), 'b': Rotation.from_euler('y', -.03, degrees=True).as_matrix()}
        diagnostics = dict(reason=None, feasible=True, converged=True, max_adjustment_deg=.03)
        with patch('meteor_align.terrain_ray_refinement.fit_terrain_rays',
                   return_value=(candidate, diagnostics)):
            result, quality = refine_ground(ground, dict(edges=[edge], intrinsics=intrinsics))
        self.assertEqual(result['poses'], ground['poses'])
        self.assertEqual(quality['ray_refinement']['status'], 'retained_previous')
        self.assertEqual(quality['published_over_018'], 1)

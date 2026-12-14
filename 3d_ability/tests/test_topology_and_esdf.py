import unittest

import numpy as np
from scipy.ndimage import distance_transform_edt

from quadric_map import MapConfig, PiecewiseQuadricMap, Relation, SurfaceRole
from quadric_map.esdf import make_esdf
from quadric_map.scenes import synthetic_scenes, xy_grid


class TopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenes = {scene.name: scene for scene in synthetic_scenes()}

    def test_stair_creases_and_reversible_step_edges(self):
        mapping = PiecewiseQuadricMap().build(self.scenes["multi_steps"].points)
        steps = [edge for edge in mapping.portals if edge.relation == Relation.STEP]
        self.assertEqual(len({(edge.src_id, edge.dst_id) for edge in steps}), 3)
        self.assertEqual(sum(p.role == SurfaceRole.WALL for p in mapping.patches), 3)
        cell = mapping.config.portal_cluster_size
        keys = [(e.src_id, e.dst_id, *np.floor((e.src_point[:2]+e.dst_point[:2])/(2*cell)))
                for e in steps]
        self.assertEqual(len(set(keys)), len(steps))
        for edge in steps:
            self.assertLessEqual(edge.gap_width, .18)
            self.assertGreater(abs(edge.delta_z), .025)
            self.assertTrue(any(reverse.dst_id == edge.src_id and reverse.delta_z == -edge.delta_z
                                for reverse in mapping.patches[edge.dst_id].neighbors))
        for x, z in [(-1., 0.), (-.5, .13), (.4, .28), (1.0, .42)]:
            hit, = mapping.supports_at(x, .0)
            self.assertAlmostEqual(hit.point[2], z)

    def test_gap_remains_unknown_and_reports_crest(self):
        mapping = PiecewiseQuadricMap().build(self.scenes["gap_and_rail"].points)
        gaps = [edge for edge in mapping.portals if edge.relation == Relation.GAP]
        self.assertTrue(gaps)
        self.assertTrue(all(.03 <= edge.gap_width <= .32 for edge in gaps))
        self.assertAlmostEqual(max(edge.crest_height for edge in gaps), .12, delta=.015)
        self.assertEqual(mapping.supports_at(0., .5), [])
        self.assertIsNone(mapping.clearance_at(0., .5, 0.))

    def test_internal_short_hole_exposes_crossing_candidates(self):
        xy = xy_grid((-1., 1., -1., 1.), .025)
        mask = ~((np.abs(xy[:, 0]) < .07) & (np.abs(xy[:, 1]) < .16))
        mapping = PiecewiseQuadricMap().build(np.column_stack((xy[mask], np.zeros(mask.sum()))))
        patch, = mapping.patches
        self.assertEqual(len(patch.domain.hole_contours_uv), 1)
        self.assertTrue(any(e.relation == Relation.GAP and e.src_id == e.dst_id for e in mapping.portals))
        self.assertEqual(mapping.supports_at(0., 0.), [])

    def test_small_unobserved_hole_has_no_crossing_candidate(self):
        xy = xy_grid((-1., 1., -1., 1.), .025)
        mask = ~((np.abs(xy[:, 0]) < .07) & (np.abs(xy[:, 1]) < .085))
        mapping = PiecewiseQuadricMap().build(np.column_stack((xy[mask], np.zeros(mask.sum()))))
        patch, = mapping.patches
        self.assertEqual(len(patch.domain.hole_contours_uv), 1)
        self.assertEqual(mapping.supports_at(0., 0.), [])
        self.assertFalse(any(e.relation == Relation.GAP for e in mapping.portals))

    def test_smooth_split_retains_one_layer(self):
        mapping = PiecewiseQuadricMap().build(self.scenes["wavy_terrain"].points)
        supports = [p for p in mapping.patches if p.role == SurfaceRole.SUPPORT]
        self.assertGreater(len(supports), 1)
        self.assertEqual(len({p.layer_id for p in supports}), 1)
        for edge in mapping.portals:
            if edge.relation == Relation.CONTINUOUS:
                self.assertLessEqual(abs(edge.delta_z), .025)


class PoseEnvelopeTests(unittest.TestCase):
    def test_body_height_is_measured_normal_to_empty_slopes(self):
        xy = xy_grid((-1.5, 1.5, -1.5, 1.5), .03)
        mapping = PiecewiseQuadricMap()
        robot = mapping.robot
        for degrees in (0, 20, 30):
            slope = np.deg2rad(degrees)
            points = np.column_stack((xy, xy[:, 0]*np.tan(slope)))
            mapping.build(points)
            expected = np.array([robot.min_body_height, robot.max_body_height])/np.cos(slope)
            for yaw in (0., .7, np.pi/2):
                with self.subTest(slope=degrees, yaw=yaw):
                    pose, = mapping.q_geo(0., 0., yaw)
                    np.testing.assert_allclose(pose.height_interval, expected, atol=.005)
                    self.assertAlmostEqual(pose.nominal_height, robot.nominal_height/np.cos(slope), places=6)
                    if yaw == 0:
                        self.assertAlmostEqual(pose.pitch, -slope, places=6)
                        self.assertAlmostEqual(pose.wheel_hits[0].point[0],
                                               robot.wheel_xy[0][0]*np.cos(slope), places=6)

    def test_unfitted_obstacle_inside_body_splits_height_interval(self):
        xy = xy_grid((-1.5, 1.5, -1.5, 1.5), .03)
        floor = np.column_stack((xy, np.zeros(len(xy))))
        mapping = PiecewiseQuadricMap().build(np.vstack((floor, [0., 0., .40])))
        poses = mapping.q_geo(0., 0., 0.)
        self.assertEqual(len(poses), 2)
        self.assertLessEqual(poses[0].height_interval[1], .31 + 1e-9)
        self.assertGreaterEqual(poses[1].height_interval[0], .49 - 1e-9)
        self.assertTrue(all(pose.obstacle_margin >= mapping.robot.clearance - 1e-9 for pose in poses))


class ESDFTests(unittest.TestCase):
    def test_exact_lattice_transform_and_trilinear_gradient(self):
        bounds = (np.array([-.3, -.3, -.3]), np.array([.3, .3, .3]))
        field = make_esdf(np.array([[.0, .0, .0], [.15, .0, .0]]), *bounds, MapConfig())
        outside = ~field.occupied
        expected = np.where(outside, distance_transform_edt(outside)-.5,
                            .5-distance_transform_edt(~outside))*.04
        np.testing.assert_allclose(field.signed_distance, expected, atol=1e-12)
        point = np.array([.053, .086, .071])
        _, gradient = field.distance_gradient(point)
        dx = np.eye(3)*1e-6
        numerical = (field.distance(point+dx)-field.distance(point-dx))/(2e-6)
        np.testing.assert_allclose(gradient, numerical, atol=1e-8)
        self.assertLess(field.distance(field.origin + np.argwhere(field.occupied)[0]*.04), 0.)
        self.assertEqual(field.distance([2., 2., 2.]), -np.inf)

    def test_unfitted_returns_and_empty_rebuild(self):
        mapping = PiecewiseQuadricMap().build(np.array([[.0, .0, .291], [0., 0., 8.]]))
        self.assertEqual(len(mapping.patches), 0)
        np.testing.assert_allclose(mapping.unfitted_points, [[0., 0., .291]])
        self.assertLess(mapping.esdf.distance([0., 0., .291]), .02)
        mapping.build(np.empty((0, 3)))
        self.assertEqual(len(mapping.unfitted_points), 0)
        self.assertEqual(mapping.esdf.distance([0., 0., 0.]), np.inf)

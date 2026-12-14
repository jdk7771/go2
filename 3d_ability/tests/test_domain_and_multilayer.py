from dataclasses import replace
import unittest

import numpy as np

from quadric_map import MapConfig, PiecewiseQuadricMap, SurfaceModel, SurfaceRole
from quadric_map.scenes import synthetic_scenes, xy_grid


class DomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenes = {scene.name: scene for scene in synthetic_scenes()}
        cls.config = MapConfig()

    def build(self, name, **kwargs):
        return PiecewiseQuadricMap(self.config).build(self.scenes[name].points, **kwargs)

    def test_flat_returns_one_patch_with_translated_window(self):
        center = np.array([14., 21., 5.])
        points = self.scenes["flat_3m"].points + center
        patch, = PiecewiseQuadricMap().build(points, center=center).patches
        self.assertEqual(patch.model, SurfaceModel.PLANE)
        self.assertEqual(patch.role, SurfaceRole.SUPPORT)
        self.assertAlmostEqual(patch.vertical_hits(*center[:2])[0].point[2], 5.)

    def test_l_shape_and_hole(self):
        mapping = self.build("l_shape_with_hole")
        patch, = mapping.patches
        self.assertEqual(len(patch.domain.outer_contours_uv), 1)
        self.assertEqual(len(patch.domain.hole_contours_uv), 1)
        for i, ring in enumerate(patch.domain.contours):
            area = np.sum(np.cross(ring[:-1], ring[1:]))/2
            self.assertGreater(area*(-1)**i, 0.)
        probes = xy_grid((-.59, -.29, -.11, .15), .015)
        uv = patch.local(np.column_stack((probes, np.zeros(len(probes)))))[:, :2]
        mask = np.sum((probes - (-.44, .02))**2, axis=1) <= .16**2
        self.assertFalse(patch.domain.contains(uv[mask]).any())
        self.assertEqual(mapping.supports_at(.8, .8), [])
        self.assertIsNone(mapping.clearance_at(-.44, .02, 0.))
        delta = np.eye(2)*1e-6
        point = np.array([.07, .043])
        _, analytic = patch.domain.distance_gradient(point)
        numerical = (patch.domain.distance_gradient(point+delta)[0] -
                     patch.domain.distance_gradient(point-delta)[0])/(2e-6)
        np.testing.assert_allclose(analytic, numerical, atol=1e-8)

    def test_table_three_levels_and_clearance(self):
        mapping = self.build("table_multilayer")
        hits = sorted((round(hit.point[2], 6), p.role, round(hit.normal[2], 6))
                      for p in mapping.patches for hit in p.vertical_hits(0., 0.))
        self.assertEqual(hits, [(0., SurfaceRole.SUPPORT, 1.), (1.1, SurfaceRole.CEILING, -1.),
                                (1.2, SurfaceRole.SUPPORT, 1.)])
        self.assertAlmostEqual(mapping.clearance_at(0., 0., 0.), 1.1)
        self.assertEqual(len({hit.layer_id for hit in mapping.supports_at(0, 0)}), 2)
        self.assertEqual(mapping.supports_at(1.51, 0), [])
        self.assertTrue(np.isinf(mapping.clearance_at(1.2, 0., 0.)))

    def test_beam_and_sloped_ceiling(self):
        beam = self.build("low_beam_042")
        self.assertAlmostEqual(beam.clearance_at(0., 0., 0.), .42, delta=.015)
        low_layer, high_layer = beam.q_geo(0., 0., 0.)
        self.assertGreater(high_layer.height_interval[0], .53)
        pose = low_layer
        np.testing.assert_allclose(pose.height_interval, [.22, .33], atol=.005)
        self.assertTrue(all(margin > 0. for margin in pose.wheel_margins))
        channel = self.build("tilted_channel_30deg")
        for y in (-.3, 0, .3):
            self.assertAlmostEqual(channel.clearance_at(0., y, 0.), .76+y/np.sqrt(3), delta=.015)
        self.assertEqual(channel.q_geo(2., 0., 0.), [])

    def test_sensor_viewpoint_orients_single_panel(self):
        points = self.scenes["flat_3m"].points + (0., 0., .4)
        mapping = PiecewiseQuadricMap().build(points, viewpoints=(0., 0., .15))
        patch, = mapping.patches
        self.assertEqual(patch.role, SurfaceRole.CEILING)
        self.assertLess(patch.frame[2, 2], 0.)

    def test_wall_switch_preserves_raw_obstacles(self):
        config = replace(self.config, fit_vertical_walls=False)
        mapping = PiecewiseQuadricMap(config).build(self.scenes["multi_steps"].points)
        self.assertFalse(any(p.role == SurfaceRole.WALL for p in mapping.patches))
        self.assertGreater(len(mapping.unfitted_points), 0)
        self.assertLess(mapping.esdf.distance([-.76, .0, .064]), .02)

    def test_occlusion_remains_unknown(self):
        scene = self.scenes["lidar_occluded_noisy"]
        mapping = self.build(scene.name)
        self.assertTrue(scene.voids(np.array([[.38, 0.]]))[0])
        self.assertEqual(mapping.supports_at(.38, 0.), [])

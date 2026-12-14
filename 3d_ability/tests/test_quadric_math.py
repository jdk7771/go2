import unittest

import numpy as np

from quadric_map import ImplicitQuadric, MapConfig
from quadric_map.fitting import build_patches, fit_python
from quadric_map.scenes import xy_grid
from quadric_map.types import design


class QuadricMathTests(unittest.TestCase):
    def setUp(self):
        angle = .37
        self.frame = np.array([[np.cos(angle), 0., np.sin(angle)],
                               [0., 1., 0.], [-np.sin(angle), 0., np.cos(angle)]])
        self.origin = np.array([1., -.6, .5])
        self.a = np.array([.03, .25, -.14, .31, .13, -.08])
        self.quadric = ImplicitQuadric.from_local(self.origin, self.frame, self.a)

    def test_local_equivalence_and_taubin_gradient(self):
        local = np.random.default_rng(3).uniform(-1, 1, (512, 3))
        points = self.origin + local @ self.frame.T
        residual = local[:, 2] - design(local[:, :2]) @ self.a
        self.assertLess(np.max(np.abs(self.quadric.value(points)-residual)), 1e-12)
        _, analytic = self.quadric.distance_gradient(points)
        step = np.eye(3)*1e-6
        numerical = np.column_stack([
            (self.quadric.distance_gradient(points+delta)[0] -
             self.quadric.distance_gradient(points-delta)[0])/(2e-6) for delta in step
        ])
        self.assertLess(np.max(np.abs(analytic-numerical)), 1e-7)

    def test_tilted_vertical_root_and_tangent_root(self):
        uv = np.array([.3, -.45])
        point = self.origin + self.frame @ np.r_[uv, design(uv) @ self.a]
        roots = self.quadric.vertical_roots(*point[:2], self.origin[2])
        self.assertEqual(len(roots), 2)
        self.assertLess(min(abs(root-point[2]) for root in roots), 1e-12)
        cylinder = ImplicitQuadric(np.diag([0., 0., 1.]), np.array([-0.5, 0., 0.]), 0.)
        self.assertEqual(cylinder.vertical_roots(0, 0), (0.,))
        self.assertEqual(cylinder.vertical_roots(-1, 0), ())
        self.assertEqual(cylinder.vertical_roots(1, 0), (-1., 1.))

    def test_plane_normalization_and_curvatures(self):
        plane = ImplicitQuadric.from_local(self.origin, self.frame, np.zeros(6))
        distance, gradient = plane.distance_gradient(self.origin + .13*self.frame[:, 2])
        self.assertAlmostEqual(distance, .13)
        np.testing.assert_allclose(gradient, self.frame[:, 2], atol=1e-12)
        xy = xy_grid((-1.2, 1.2, -1., 1.), .04)
        points = np.column_stack((xy, .2*xy[:, 0]**2 + .12*xy[:, 1]**2))
        config = MapConfig()
        fit = fit_python(points, config)
        patch, = build_patches(points, [(np.arange(len(points)), fit)], config)
        np.testing.assert_allclose(patch.curvatures([0., 0.]), [.24, .4, .096, .32], atol=1e-7)
        self.assertGreaterEqual(patch.prediction_std([.2, .1]), 0.)
        self.assertEqual(len(patch.vertical_hits(.3, .2)), 1)

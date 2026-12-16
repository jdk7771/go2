"""Regression tests for opt-in terrain handling. All lengths are in metres."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from m20.plane_contact import cylinder_offset
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner
from quadric_map.scenes import xy_grid


class ContactGeometryTest(unittest.TestCase):
    def test_cylinder_contact_distance_and_axis_sign(self):
        wheel = SimpleNamespace(radius=np.full(4, .09), half_width=np.full(4, .027))
        axes = np.tile([0., 1., 0.], (3, 4, 1))
        for normal in ([0., 0., 1.], [.6, 0., .8], [0., .6, .8]):
            n = np.asarray(normal)
            r = cylinder_offset(wheel, axes, n)
            np.testing.assert_allclose(r, cylinder_offset(wheel, -axes, n))
            expected = .09*np.sqrt(1-n[1]**2) + .027*abs(n[1])
            np.testing.assert_allclose(r @ n, -expected)
        with self.assertRaises(ValueError):
            cylinder_offset(wheel, axes, np.array([0., 1., 0.]))

    def test_paired_obstacles_require_sequential_transfer(self):
        floor = xy_grid((-1.5, 1.5, -1.5, 1.5), .03)
        obstacle = xy_grid((-.02, .02, .2, .25), .01)
        cloud = np.vstack([np.c_[floor, np.zeros(len(floor))],
                           np.c_[obstacle, np.full(len(obstacle), .09)],
                           np.c_[-obstacle, np.full(len(obstacle), .09)]])
        mapping = PiecewiseQuadricMap().build(cloud)
        endpoints = (-.85, 0., 0.), (.85, 0., 0.)
        with self.assertRaisesRegex(ValueError, "no route"):
            Planner(mapping, allow_pivot=False).plan(*endpoints, smooth=False)
        planner = Planner(mapping, allow_pivot=False, paired_obstacles=True)
        route = planner.plan(*endpoints, smooth=False)
        self.assertEqual([sorted(e["order"]) for e in route["transfers"]], [[0, 1], [2, 3]])
        mask = np.array([s["contact"] for s in route["samples"]])
        self.assertEqual(mask.sum(axis=1).min(), 3)
        self.assertTrue(mask[[0, -1]].all())
        self.assertTrue(np.all(np.sum(np.diff(mask, axis=0) == -1, axis=0) == 1))

    def test_missing_support_does_not_create_a_protrusion(self):
        # 90 mm gap under the 100 mm region-growing radius. No inter-patch portal.
        xy = np.vstack([xy_grid((.045, 1.5, -1.5, 1.5), .03),
                        xy_grid((-1.5, -.045, -1.5, 1.5), .03)])
        far = xy_grid((-.02, .02, .8, .85), .01)
        cloud = np.vstack([np.c_[xy, np.zeros(len(xy))], np.c_[far, np.full(len(far), .1)]])
        mapping = PiecewiseQuadricMap().build(cloud)
        planner = Planner(mapping, allow_pivot=False, paired_obstacles=True, occluded_swing=True)
        self.assertGreater(planner.atlas.obstacles.n, 0)
        with self.assertRaisesRegex(ValueError, "no route"):
            planner.plan((-.85, 0., 0.), (.85, 0., 0.), smooth=False)

    def test_observed_sill_can_occlude_ground_between_landings(self):
        floor = xy_grid((-1.5, 1.5, -1.5, 1.5), .03)
        floor = floor[abs(floor[:, 0]-.08) > .02]
        top = xy_grid((.06, .10, -1.5, 1.5), .01)
        points = np.vstack([np.c_[floor, np.zeros(len(floor))], np.c_[top, np.full(len(top), .11)]])
        mapping = PiecewiseQuadricMap().build(points)
        endpoints = (-.85, 0., 0.), (.85, 0., 0.)
        with self.assertRaisesRegex(ValueError, "no route"):
            Planner(mapping, allow_pivot=False, paired_obstacles=True).plan(*endpoints, smooth=False)
        planner = Planner(mapping, allow_pivot=False, paired_obstacles=True, occluded_swing=True)
        route = planner.plan(*endpoints, smooth=False)
        self.assertEqual([sorted(e["order"]) for e in route["transfers"]], [[0, 1], [2, 3]])
        self.assertTrue(all(sum(s["contact"]) >= 3 for s in route["samples"]))


@unittest.skipUnless(os.environ.get("M20_MJCF") and importlib.util.find_spec("mujoco"),
                     "set M20_MJCF and install MuJoCo")
class ReferenceTest(unittest.TestCase):
    def test_trench_has_two_slabs_and_no_floor(self):
        import mujoco as mj
        from m20.model import load_model
        from m20.scenes import trench

        world = trench(.14)
        model = load_model(Path(os.environ["M20_MJCF"]), world.boxes, remove_floor=True)
        self.assertFalse(np.any(model.geom_type == mj.mjtGeom.mjGEOM_PLANE))
        left, right = (model.geom(f"terrain_{i}") for i in range(2))
        self.assertAlmostEqual(left.pos[0] + left.size[0], -.07)
        self.assertAlmostEqual(right.pos[0] - right.size[0], .07)

    def test_pcd_slope_replaces_floor(self):
        import mujoco as mj
        from m20.model import load_pcd_hfield_model

        xy = xy_grid((-.5, .5, -.5, .5), .1)
        points = np.c_[xy, .1 * xy[:, 0]]
        model = load_pcd_hfield_model(Path(os.environ["M20_MJCF"]), points,
                                     (0., 0., 0.), half_xy=.4, res=.1)
        self.assertFalse(np.any(model.geom_type == mj.mjtGeom.mjGEOM_PLANE))
        self.assertEqual(model.nhfield, 1)
        np.testing.assert_allclose(model.hfield_data.reshape(9, 9)[4],
                                   np.linspace(0., 1., 9), atol=1e-6)

    def test_smoothing_is_bounded(self):
        from m20.simulation import smooth_rolling_z

        z = np.zeros((100, 4))
        z[50:, 0] = .005
        v = smooth_rolling_z(z, .002, .004)
        np.testing.assert_array_equal(z[[0, -1]], v[[0, -1]])
        np.testing.assert_array_equal(v[:, 1:], z[:, 1:])
        self.assertLess(np.max(abs(z-v)), .001)
        self.assertLess(np.max(abs(np.diff(v, axis=0))), .005)

    def test_plane_rim_support_and_rejection(self):
        from m20.map_plan import plan_screen
        from m20.model import M20, load_model
        from m20.plane_contact import plane_rim, support_normal
        from m20.simulation import timed_reference
        from m20.spline import optimize

        robot = M20(load_model(Path(os.environ["M20_MJCF"])))
        xy = xy_grid((-1.5, 1.5, -1.5, 1.5), .03)
        plane = np.c_[xy, .16*xy[:, 1]]
        planner = Planner(PiecewiseQuadricMap().build(plane), allow_pivot=False)
        guide = planner.plan((-.65, 0., 0.), (.65, 0., 0.), smooth=False)
        spline = optimize(robot, guide, atlas=planner.atlas)
        ref = timed_reference(robot, spline, rolling_atlas=planner.atlas, plane_contact=True)
        plan_screen(robot, planner.atlas, ref, plane_contact=True)
        normal = support_normal(planner.atlas)
        rim = plane_rim(robot, ref.pose, ref.feet, normal)
        np.testing.assert_allclose(rim @ normal, 0., atol=1e-7)
        ref.feet[0, 0, 2] += .002
        with self.assertRaisesRegex(ValueError, "support_height"):
            plan_screen(robot, planner.atlas, ref, plane_contact=True)

    def test_height_recovery_without_collision_oracle(self):
        from unittest.mock import patch
        from m20.link_clearance import leg_clearance, shift_height
        from m20.model import M20, load_model
        from m20.simulation import timed_reference
        from m20.spline import optimize

        floor = xy_grid((-1.5, 1.5, -1.5, 1.5), .03)
        floor = floor[abs(floor[:, 0]) > .02]
        top = xy_grid((-.02, .02, -1.5, 1.5), .01)
        points = np.vstack([np.c_[floor, np.zeros(len(floor))], np.c_[top, np.full(len(top), .13)]])
        robot = M20(load_model(Path(os.environ["M20_MJCF"])))
        planner = Planner(PiecewiseQuadricMap().build(points), allow_pivot=False, paired_obstacles=True)
        guide = planner.plan((-.85, 0., 0.), (.85, 0., 0.), smooth=False)
        spline = optimize(robot, guide, atlas=planner.atlas)
        base = timed_reference(robot, spline)
        raised = timed_reference(robot, shift_height(spline, .04))
        for field in ("time", "feet", "contact"):
            np.testing.assert_array_equal(getattr(base, field), getattr(raised, field))
        np.testing.assert_array_equal(base.q[[0, -1]], raised.q[[0, -1]])
        with patch("mujoco.mj_forward", side_effect=AssertionError("unexpected collision oracle")):
            self.assertLess(leg_clearance(robot, planner.atlas, base), 0.)
            self.assertGreaterEqual(leg_clearance(robot, planner.atlas, raised), .005)

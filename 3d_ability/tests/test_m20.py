"""The spline math is standalone. Set M20_MJCF to enable the MuJoCo checks."""

import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np

from m20.spline import _cost, optimize, read_guide
from m20.scenes import scene


class TreadTest(unittest.TestCase):
    def test_cloud_and_boxes_share_risers(self):
        baseline = scene("stairs")
        np.testing.assert_array_equal(baseline.points, scene("stairs", tread_m=.74).points)
        for name in ("stairs", "down"):
            world = scene(name, tread_m=.45)
            np.testing.assert_array_equal(world.start, scene(name).start)
            for (center, half), x in zip(world.boxes, (-.225, .225)):
                self.assertAlmostEqual(center[0]-half[0], x)
                z = world.points[np.isclose(world.points[:, 0], x), 2]
                self.assertAlmostEqual(np.ptp(z), .13)

    def test_invalid_tread(self):
        for value in (0., 3., np.nan):
            with self.assertRaises(ValueError):
                scene("stairs", tread_m=value)
        with self.assertRaises(ValueError):
            scene("flat", tread_m=.45)

    def test_staggered_steps_geometry(self):
        world = scene("staggered_steps")
        self.assertEqual(len(world.boxes), 4)
        left_x = sorted(c[0] - h[0] for c, h in world.boxes if c[1] > 0)
        right_x = sorted(c[0] - h[0] for c, h in world.boxes if c[1] < 0)
        np.testing.assert_allclose(left_x, [-.35, .15])
        np.testing.assert_allclose(right_x, [-.20, .30])

    def test_continuous_seam_merge_zero_false_accept(self):
        from dataclasses import replace
        from quadric_map import PiecewiseQuadricMap
        from quadric_map.scenes import xy_grid
        from quadric_map.stance import Atlas
        from quadric_map.topology import XYIndex, build_topology

        xy = xy_grid((-1.2, 1.2, -1.0, 1.0), 0.025)
        pts = np.column_stack((xy, np.zeros(len(xy))))
        m_seam = PiecewiseQuadricMap().build(pts)
        m_left = PiecewiseQuadricMap().build(pts[pts[:, 0] <= 0.015])
        m_right = PiecewiseQuadricMap().build(pts[pts[:, 0] >= -0.015])
        patches = [replace(m_left.patches[0], id=0, neighbors=[]),
                   replace(m_right.patches[0], id=1, neighbors=[])]
        index = XYIndex(patches, m_seam.config.xy_index_size, m_seam.config.min_support_confidence)
        build_topology(patches, index, m_seam.points, m_seam.config)
        m_seam.patches = tuple(patches)
        m_seam.index = index
        # Positive case: continuous seam along x=0 must not be rejected
        probe_seam = np.column_stack((np.zeros(21), np.linspace(-0.5, 0.5, 21)))
        atlas_raw = Atlas(m_seam, merge_continuous_seams=False)
        atlas_merged = Atlas(m_seam, merge_continuous_seams=True)
        self.assertGreater(int(np.count_nonzero(atlas_raw.contacts(probe_seam).patch < 0)), 0)
        self.assertEqual(int(np.count_nonzero(atlas_merged.contacts(probe_seam).patch < 0)), 0)
        # Negative case: real 8 cm missing strip must still be rejected
        m_strip = PiecewiseQuadricMap().build(pts[np.abs(pts[:, 0]) >= 0.04])
        atlas_strip = Atlas(m_strip, merge_continuous_seams=True)
        self.assertEqual(int(np.count_nonzero(atlas_strip.contacts(probe_seam).patch >= 0)), 0)


class SplineTest(unittest.TestCase):
    def test_cost_gradient(self):
        rng = np.random.default_rng(20)
        reference, shift, x = rng.normal(size=(3, 6, 8)) * .01
        values = rng.normal(size=(6, 21)) * .01
        jac = rng.normal(size=(6, 21, 8))
        args = reference, shift, values, jac
        _, grad = _cost(x, *args)
        h = 1e-6
        central = [(_cost(x.ravel()+step, *args)[0]-_cost(x.ravel()-step, *args)[0])/(2*h)
                   for step in h*np.eye(x.size)]
        np.testing.assert_allclose(grad, central, atol=1e-7, rtol=1e-7)

    def test_invalid_guide(self):
        grounded = dict(body=[0.]*4, feet=[[0.]*3]*4, contact=[1]*4)
        pair = dict(grounded, contact=[1, 0, 0, 1])
        with self.assertRaises(ValueError):
            read_guide(dict(samples=[grounded, pair, grounded]))
        with self.assertRaises(ValueError):
            read_guide(dict(samples=[grounded]*2, units="mm,deg"))


@unittest.skipUnless(os.getenv("M20_MJCF") and importlib.util.find_spec("mujoco"),
                     "set M20_MJCF and install MuJoCo for model tests")
class M20Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from m20.model import M20, load_model
        from quadric_map import PiecewiseQuadricMap
        from quadric_map.route import Planner

        world = scene("stairs")
        cls.robot = M20(load_model(Path(os.environ["M20_MJCF"]), world.boxes))
        mapping = PiecewiseQuadricMap().build(world.points)
        cls.guide = Planner(mapping).plan(world.start, world.goal, smooth=False)

    def test_fk_and_com(self):
        pose, feet, _ = read_guide(self.guide)
        pose[:, 3:5] = [.025, -.04]
        q, target, _, slack = self.robot.positions(pose, feet)
        self.assertGreater(slack.min(), 0.)
        centers, com = self.robot.forward(q)
        np.testing.assert_allclose(centers, target, atol=1e-7)
        legs = q[:, 7:].reshape(-1, 4, 4)[:, :, :3]
        np.testing.assert_allclose(self.robot.projected_com(pose, legs), com, atol=1e-6)
        feet[:, 0, 0] += 2.
        self.assertTrue(np.all(self.robot.ik(pose, feet)[3][:, 0] < 0))

    def test_two_risers(self):
        from m20.simulation import kinematic_audit, timed_reference, track, tracking_metrics

        raw = kinematic_audit(self.robot, *read_guide(self.guide))
        plan = optimize(self.robot, self.guide)
        ref = timed_reference(self.robot, plan)
        np.testing.assert_array_equal(np.sum(np.diff(ref.contact.astype(int), axis=0) == -1,
                                             axis=0), [2]*4)
        self.assertEqual(ref.contact.sum(axis=1).min(), 3)
        check = kinematic_audit(self.robot, ref.pose, ref.feet, ref.contact)
        self.assertGreater(check["min_rim_com_margin_m"], .015)
        self.assertGreater(check["min_rim_com_margin_m"], raw["min_rim_com_margin_m"])
        self.assertGreater(check["min_joint_limit_rad"], 0.)
        self.assertLess(check["max_fk_error_m"], 1e-5)
        self.assertEqual(check["unwanted_samples"]+check["swing_touch_samples"], 0)
        result = track(self.robot, ref)
        metrics = tracking_metrics(self.robot, ref, result)
        self.assertTrue(metrics["completed"])
        self.assertLess(metrics["max_position_m"], .01)
        self.assertLess(metrics["max_wheel_error_m"], .04)
        self.assertGreater(metrics["loaded_agreement"], .99)
        self.assertEqual(metrics["under_three_loaded_s"], 0.)
        self.assertEqual(metrics["unwanted_samples"]+metrics["saturation_samples"], 0)

    def test_adaptive_wheel_bounds_tight_tread(self):
        from m20.model import M20, load_model
        from m20.simulation import timed_reference
        from quadric_map import PiecewiseQuadricMap
        from quadric_map.route import Planner

        world = scene("stairs", tread_m=0.45)
        robot = M20(load_model(Path(os.environ["M20_MJCF"]), world.boxes))
        mapping = PiecewiseQuadricMap().build(world.points)
        pl = Planner(mapping)
        guide = pl.plan(world.start, world.goal, smooth=False)
        plan = optimize(robot, guide, atlas=pl.atlas)
        ref = timed_reference(robot, plan)
        standing = ref.feet[ref.contact]
        sup = pl.atlas.contacts(standing[:, :2])
        self.assertTrue(np.all((sup.patch >= 0) & (np.abs(sup.z - standing[:, 2]) <= 1e-3)))
        self.assertTrue(np.all(pl.atlas.wheel_ok(ref.feet)))


if __name__ == "__main__":
    unittest.main()

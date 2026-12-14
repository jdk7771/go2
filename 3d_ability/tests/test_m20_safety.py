"""Regression checks for experiment screening and failure accounting."""

import contextlib
from dataclasses import replace
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from m20.experiment import run_options
from m20.safety import LIMITS, Monitor, assess_tracking, reference_flags


class ScreeningTest(unittest.TestCase):
    def test_fresh_outputs_only(self):
        with tempfile.TemporaryDirectory() as existing:
            with patch("sys.argv", ["probe", "--output", existing]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_options("test", model=False)

    def test_support_timer_resets(self):
        monitor = Monitor()
        light = np.array([100., 100., 1., 0.])
        for _ in range(24):
            self.assertFalse(monitor.observe(light, False, .002))
        self.assertFalse(monitor.observe(np.full(4, 10.), False, .002))
        for _ in range(24):
            self.assertFalse(monitor.observe(light, False, .002))
        self.assertEqual(monitor.observe(light, False, .002), "support_loss")

    def test_saturation_and_invalid_force(self):
        monitor = Monitor()
        for _ in range(24):
            self.assertFalse(monitor.observe(np.full(4, 10.), True, .002))
        self.assertEqual(monitor.observe(np.full(4, 10.), True, .002), "sustained_saturation")
        self.assertEqual(monitor.observe(np.full(4, np.nan), False, .002), "nonfinite_load")

    def test_bad_reference_is_rejected(self):
        audit = dict(unsupported_points=0, wheel_clearance_violations=0, max_fk_error_m=0.,
                     min_reach_margin_m=.02, min_joint_limit_rad=.2, max_penetration_m=0.,
                     unwanted_samples=0, swing_touch_samples=0, min_rim_com_margin_m=.03)
        self.assertEqual(reference_flags(audit), [])
        for field, value, reason in [
            ("min_joint_limit_rad", .0134, "joint_reserve"),
            ("min_rim_com_margin_m", .00143, "rim_reserve"),
            ("min_rim_com_margin_m", np.nan, "nonfinite_audit"),
            ("max_penetration_m", .03914, "collision"),
            ("swing_touch_samples", 1, "collision"),
            ("unsupported_points", 1, "support_or_clearance"),
        ]:
            with self.subTest(field=field):
                self.assertIn(reason, reference_flags({**audit, field: value}, is_pcd=True))

    def test_completion_does_not_override_failure(self):
        metrics = dict(completed=True, stop_reason="", min_joint_limit_rad=.1,
                       max_position_m=0., max_wheel_error_m=.01, max_penetration_m=0.,
                       unwanted_samples=0, saturation_samples=0, longest_under_three_s=.002)
        self.assertEqual(assess_tracking(metrics), [])
        for field, value, reason in [
            ("max_wheel_error_m", .153, "wheel_error"),
            ("max_position_m", np.nan, "nonfinite_max_position_m"),
            ("min_joint_limit_rad", -.03, "joint_reserve"),
            ("unwanted_samples", 1, "unexpected_contact"),
            ("saturation_samples", 1, "saturation"),
            ("longest_under_three_s", LIMITS.support_loss_s, "support_loss"),
        ]:
            with self.subTest(field=field):
                self.assertIn(reason, assess_tracking({**metrics, field: value}))


@unittest.skipUnless(os.getenv("M20_MJCF") and importlib.util.find_spec("mujoco"),
                     "set M20_MJCF and install MuJoCo for model tests")
class SimulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from m20.model import M20, load_model
        from m20.scenes import scene
        from m20.simulation import timed_reference
        from m20.spline import optimize
        from quadric_map import PiecewiseQuadricMap
        from quadric_map.route import Planner

        world = scene("flat")
        cls.robot = M20(load_model(Path(os.environ["M20_MJCF"])))
        planner = Planner(PiecewiseQuadricMap().build(world.points))
        cls.atlas = planner.atlas
        guide = planner.plan(world.start, world.goal, smooth=False)
        cls.ref = timed_reference(cls.robot, optimize(cls.robot, guide))

    def test_corrupt_inputs_never_step(self):
        from m20.simulation import audit_reference, track
        for field in ("time", "dq", "ddq", "q", "feet", "pose", "contact"):
            data = getattr(self.ref, field).copy()
            if field == "contact":
                data[1, :2] = False
            elif field == "time":
                data[1] = 0
            else:
                data.flat[-1] = np.nan
            bad = replace(self.ref, **{field: data})
            with self.subTest(field=field), patch("mujoco.mj_step1") as step:
                flags, _ = audit_reference(self.robot, self.atlas, bad)
                self.assertTrue(flags)
                with self.assertRaises(ValueError):
                    track(self.robot, bad)
                step.assert_not_called()

    def test_changed_state_cannot_reuse_audited_pose(self):
        from m20.simulation import audit_reference
        q = self.ref.q.copy()
        q[5, 0] += .1
        flags, _ = audit_reference(self.robot, self.atlas, replace(self.ref, q=q))
        self.assertIn("state_mismatch", flags)

    def test_integrator_reset_rejected(self):
        from m20.simulation import track
        with patch("mujoco.mj_step2"), self.assertRaises(FloatingPointError):
            track(self.robot, self.ref)

    def test_stop_on_final_sample_counts_as_abort(self):
        from m20.simulation import track, tracking_metrics
        ref = replace(self.ref, **{k: v[:5] for k, v in vars(self.ref).items()})
        with patch("m20.simulation.Monitor.observe", side_effect=[""]*4 + ["support_loss"]):
            out = track(self.robot, ref)
        metrics = tracking_metrics(self.robot, ref, out)
        self.assertEqual(len(out["q"]), len(ref.q))
        self.assertFalse(metrics["completed"])
        self.assertFalse(metrics["passed"])
        self.assertIn("support_loss", metrics["tracking_flags"])

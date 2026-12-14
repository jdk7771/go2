"""Regression checks for the map-only M20 trajectory experiment."""

import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from m20.scenes import scene
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner


class HeadingTest(unittest.TestCase):
    def test_pivot_ablation(self):
        s = scene("turn")
        mapping = PiecewiseQuadricMap().build(s.points)
        self.assertTrue(Planner(mapping).plan(s.start, s.goal)["samples"])
        planner = Planner(mapping, allow_pivot=False)
        with self.assertRaisesRegex(ValueError, "no route"):
            planner.plan(s.start, s.goal)
        self.assertTrue(planner.plan((-.5, 0., 0.), (.5, 0., 0.))["samples"])


@unittest.skipUnless(os.environ.get("M20_MJCF") and importlib.util.find_spec("mujoco"),
                     "requires M20_MJCF and MuJoCo")
class MapPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from m20.model import M20, load_model
        cls.robot = M20(load_model(Path(os.environ["M20_MJCF"])))

    def test_map_only_selection(self):
        from m20.map_plan import plan, plan_screen
        s = scene("flat")
        mapping = PiecewiseQuadricMap().build(s.points)
        with patch("mujoco.mj_forward", side_effect=AssertionError("collision oracle")):
            choices, refs, log, atlas, _ = plan(
                self.robot, mapping, s.start, s.goal, validation=True)
        self.assertEqual(len(log), 29)
        self.assertTrue(refs[choices["hybrid"]].contact.all())
        ref = refs["short_0.0_0.4"]
        np.testing.assert_allclose(ref.feet[[0, -1]], refs["nominal_0.0_0.4"].feet[[0, -1]])
        ref.feet[-1, 0, 2] += .002
        with self.assertRaisesRegex(ValueError, "support_height"):
            plan_screen(self.robot, atlas, ref)

    def test_step_requires_transfer_in_library(self):
        from m20.map_plan import plan
        s = scene("staggered_steps")
        choices, refs, _, _, _ = plan(self.robot, PiecewiseQuadricMap().build(s.points),
                                      s.start, s.goal, validation=True)
        self.assertIsNone(choices["rolling"])
        self.assertIsNone(choices["dense"])
        self.assertFalse(refs[choices["hybrid"]].contact.all())

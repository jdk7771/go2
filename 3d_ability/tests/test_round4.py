"""Regression checks for the offline M20 two-obstacle comparison."""

import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires MuJoCo")
class HorizonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from round4 import exp4b_horizon
            import probe_route_choice
        cls.experiment = exp4b_horizon
        cls.routes = probe_route_choice

    def test_return_interval(self):
        x = np.array([-.8, -.16, .4, 1.2, 1.8, 2.])
        y, yaw = self.routes.shape(x, -.8, .16, .15, goal_x=2., return_interval=(1.2, 1.8))
        np.testing.assert_allclose(y, [0., -.15, -.15, -.15, 0., 0.])
        np.testing.assert_allclose(yaw, 0.)
        with self.assertRaises(ValueError):
            self.routes.shape(x, -.8, .16, .15, return_interval=(.8, .4))

    def test_join_preserves_spin_and_rejects_velocity_jump(self):
        def stopped():
            return self.experiment.Reference(
                np.array([0., .002]), np.zeros((2, 6)), np.zeros((2, 4, 3)),
                np.ones((2, 4), bool), np.zeros((2, 23)), np.zeros((2, 22)),
                np.zeros((2, 22)))

        a, b = stopped(), stopped()
        a.q[-1, 10::4] = 3.
        b.q[-1, 10::4] = 1.
        joined = self.experiment.join(a, b)
        np.testing.assert_allclose(joined.time, [0., .002, .004])
        np.testing.assert_allclose(joined.q[-1, 10::4], 4.)
        np.testing.assert_allclose(b.q[0, 10::4], 0.)
        b.dq[0, 0] = .1
        with self.assertRaisesRegex(ValueError, "dq"):
            self.experiment.join(a, b)

    def test_validation_pairs(self):
        cases = self.experiment.cases(42017, validation=True)
        self.assertEqual(len(cases), 48)
        for i in range(0, len(cases), 8):
            block = cases[i:i+8]
            self.assertEqual(len({(c["gap_m"], c["start_m"]) for c in block}), 1)
            self.assertEqual(len({(c["mu"], c["mirror"], c["second_y_m"])
                                  for c in block}), 8)

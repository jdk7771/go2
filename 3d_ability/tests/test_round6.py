"""Exact rolling reachability in the level, symmetric M20 model."""

import unittest

import numpy as np

from m20.viability import backward, recover


class ViabilityTest(unittest.TestCase):
    def test_gap_is_not_a_reachable_state(self):
        angles = [.2, -.2]
        domains = [[(.3, .3)], [(.2, .25), (.35, .4)]]
        exact = backward(angles, domains, .12)
        relaxed = backward(angles, domains, .12, hull=True)
        self.assertEqual(len(exact[0]), 2)
        self.assertTrue(all(a > 0 or b < 0 for a, b in exact[0]))
        self.assertTrue(relaxed[0][0][0] < 0 < relaxed[0][0][1])
        self.assertIsNone(recover(angles, domains, exact, .3))
        self.assertIsNone(recover(angles, domains, relaxed, .3))

    def test_avoid_greedy_dead_end(self):
        angles = [.2, 0., -.2]
        domains = [[(.2, .25), (.32, .36)], [(.2, .4)], [(.21, .24)]]
        sets = backward(angles, domains, .12)
        np.testing.assert_allclose(recover(angles, domains, sets, .3141),
                                   [.24, .3141, .24])
        local = [[(-.12, .12)]]*3 + [[(0., 0.)]]
        self.assertIsNone(recover(angles, domains, local, .3141))

    def test_bound_and_sign(self):
        for sign in (1, -1):
            angles = [sign*.4, -sign*.4]
            domains = [[(.3, .4)]]*2
            sets = backward(angles, domains, .12)
            np.testing.assert_allclose(recover(angles, domains, sets, .4), [.3, .3])
            self.assertIsNone(recover(angles, domains, backward(angles, domains, .11), .4))

    def test_empty_and_invalid(self):
        self.assertEqual(backward([.1], [[]], .12)[0], [])
        self.assertEqual(recover([], [], backward([], [], .12), .3), [])
        for windows in ([], [[(.4, .3)]], [[(.2, float("inf"))]]):
            with self.assertRaises(ValueError):
                backward([.1], windows, .12)

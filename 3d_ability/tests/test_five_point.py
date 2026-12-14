"""Joint support masks, sampled transfers and conservative failures."""

import json
import unittest

import numpy as np

from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Limits, Planner
from quadric_map.scenes import synthetic_scenes, xy_grid
from quadric_map.trajectory import InvalidEdge, _heights


class FivePointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenes = {s.name: s for s in synthetic_scenes()}

    def planner(self, scene, *args, **kwargs):
        s = self.scenes[scene]
        return Planner(PiecewiseQuadricMap().build(s.points, center=s.center), *args, **kwargs)

    def test_flat_cache_and_endpoints(self):
        p = self.planner("flat_3m")
        a, b = (-.97, .03, 0.), (.79, .02, 0.)
        plan = p.plan(a, b)
        json.dumps(plan, allow_nan=False)
        self.assertEqual(plan["status"], "GEOMETRIC_CANDIDATE")
        self.assertFalse(plan["contact_nodes"])
        self.assertEqual(p.plan(a, b)["samples"], plan["samples"])
        self.assertTrue(np.all(~p.valid | p.wheel_masks.all(axis=3)))
        self.assertTrue(all(s["mode"] == 1 and sum(s["contact"]) == 4 for s in plan["samples"]))
        for s, ref in zip((plan["samples"][0], plan["samples"][-1]), (a, b)):
            np.testing.assert_allclose(s["body"], [*ref[:2], .4, ref[2]], atol=1e-8)
        p.atlas.mapping.build(self.scenes["multi_steps"].points)
        with self.assertRaisesRegex(ValueError, "stale"):
            p.plan(a, b)

    def test_unknown_and_missing_support(self):
        with self.assertRaisesRegex(ValueError, "no eligible"):
            self.planner("flat_3m", strict=True)
        p = self.planner("l_shape_with_hole")
        with self.assertRaisesRegex(ValueError, "invalid start"):
            p.plan((-.9, .02, np.pi/4), (1., 0., 0.))
        with self.assertRaises(ValueError):
            p.plan((0., 0., 0.), (1.7, 0., 0.))

    def test_hole_rechecks_edges_and_wheel_tracks(self):
        p = self.planner("l_shape_with_hole")
        result = p.plan((-1., -.23, 0.), (1., -.23, 0.))
        self.assertFalse(result["transfers"])
        self.assertGreater(result["rejected_edges"], 0)
        feet = np.asarray([s["feet"] for s in result["samples"]])
        self.assertTrue((np.linalg.norm(feet[:, :, :2]-[-.44, .02], axis=2) > .22).all())
        self.assertTrue(all(s["margin_m"] >= p.lim.margin for s in result["samples"]))

    def test_beam_and_height_disconnect(self):
        p = self.planner("low_beam_042")
        samples = p.plan((-1., 0., 0.), (1., 0., 0.))["samples"]
        self.assertTrue(all(s["body"][2]+.07+.02 < .42 for s in samples))
        self.assertTrue(all(s["layer"] == [0]*4 for s in samples))
        with self.assertRaises(InvalidEdge):
            _heights(p.atlas, np.eye(3, dtype=bool)[[0, 2]], np.zeros(2), [0, 1])

    def test_stair_transfer_up_and_down(self):
        p = self.planner("multi_steps")
        for direction in (1., -1.):
            data = p.plan((-.85*direction, 0., 0.), (.85*direction, 0., 0.))
            samples = data["samples"]
            self.assertEqual(len(data["transfers"]), 2)
            self.check_contact_nodes(data)
            self.assertEqual({s["mode"] for s in samples}, {0, 1})
            feet = np.array([s["feet"] for s in samples])
            stance = np.array([s["contact"] for s in samples], dtype=bool)
            layer = np.array([s["layer"] for s in samples])
            self.assertEqual(stance.sum(axis=1).min(), 3)
            self.assertTrue(stance[[0, -1]].all())
            np.testing.assert_array_equal(layer == -1, ~stance)
            self.assertTrue((np.max(np.abs(np.diff(feet, axis=0))) < .025))
            cuts = [-.76, -.02, .72]
            truth = np.array([0., .13, .28, .42])[np.searchsorted(cuts, feet[:, :, 0])]
            np.testing.assert_allclose(feet[:, :, 2][stance], truth[stance], atol=.002)
            self.assertTrue(np.all(feet[:, :, 2] >= truth-.002))
            self.assertFalse(np.any((np.diff(layer, axis=0) != 0) & stance[1:] & stance[:-1]))

    def check_contact_nodes(self, plan):
        samples = plan["samples"]
        contact = np.asarray([s["contact"] for s in samples])
        available = np.asarray([s["available"] for s in samples])
        self.assertTrue((contact <= available).all())
        self.assertTrue((contact.sum(axis=1) >= 3).all())
        self.assertTrue(((contact == 0) & (available == 1)).any())
        for edge in plan["transfers"]:
            nodes = [n for n in plan["contact_nodes"] if n["edge"] == edge["edge"]]
            self.assertEqual((nodes[0]["swing"], nodes[-1]["swing"]), (-1, -1))
            sequence = []
            prev = -1
            for n in nodes:
                row = samples[n["sample"]]
                self.assertEqual(n["contact"], row["contact"])
                self.assertEqual(n["available"], row["available"])
                self.assertEqual(n["contact"], [int(i != n["swing"]) for i in range(4)])
                if n["swing"] != prev:
                    self.assertIn(-1, (prev, n["swing"]))
                    if prev == -1:
                        sequence.append(n["swing"])
                prev = n["swing"]
            self.assertEqual(sequence, edge["order"])
            self.assertTrue(np.isin(np.diff([n["station"] for n in nodes]), [0, 1]).all())

    def test_single_wheel_swing_persists_across_blocked_cells(self):
        floor = self.scenes["flat_3m"].points
        ridge = xy_grid((-.02, .02, .20, .25), .01)
        points = np.vstack((floor, np.column_stack((ridge, np.full(len(ridge), .09)))))
        m = PiecewiseQuadricMap().build(points)
        a, b = (-.65, 0., 0.), (-.05, 0., 0.)
        p = Planner(m)
        self.assertFalse(p.atlas.links)
        data = p.plan(a, b)
        self.check_contact_nodes(data)
        self.assertEqual([e["order"] for e in data["transfers"]], [[0]])
        active = [n for n in data["contact_nodes"] if n["swing"] == 0]
        self.assertGreaterEqual(sum(not n["available"][0] for n in active), 3)
        self.assertTrue(active[-1]["available"][0])
        first, last = active[0]["sample"], active[-1]["sample"]
        rows = data["samples"][first:last+1]
        self.assertGreater(rows[-1]["body"][0]-rows[0]["body"][0], .10)
        self.assertTrue(all(r["contact"] == [0, 1, 1, 1] for r in rows))
        self.assertTrue(all(r["feet"][0][2] >= .09+p.lim.swing_clearance-1e-8 for r in rows))
        self.assertFalse(Planner(m, roll_only=True).plan(a, b)["transfers"])

    def test_contact_search_rejects_insufficient_triangle_margin(self):
        p = self.planner("multi_steps", Limits(tripod_margin=.5))
        with self.assertRaisesRegex(ValueError, "no route|no validated"):
            p.plan((-.85, 0., 0.), (.85, 0., 0.))

    def test_gap_requires_portal(self):
        a, b = (-1., 0., 0.), (1., 0., 0.)
        p = self.planner("gap_and_rail")
        result = p.plan(a, b)
        self.assertTrue(result["transfers"])
        for s in result["samples"]:
            for contact, pos in zip(s["contact"], s["feet"]):
                if contact:
                    self.assertGreaterEqual(abs(pos[0]), .08)
        for planner in (self.planner("gap_and_rail", roll_only=True),
                        self.planner("gap_and_rail", Limits(gap=.08))):
            with self.assertRaises(ValueError):
                planner.plan(a, b)

    def test_policy_can_only_score_possible_edges(self):
        p = self.planner("flat_3m", success_probability=lambda **kw: 1.)
        result = p.plan((-.3, 0., 0.), (.3, 0., 0.))
        self.assertTrue(result["policy_scored"])
        p.success_probability = lambda **kw: float("nan")
        with self.assertRaisesRegex(ValueError, "probability"):
            p.plan((-.3, 0., 0.), (.3, 0., 0.))
        with self.assertRaisesRegex(ValueError, "invalid start"):
            p.plan((-2., 0., 0.), (.3, 0., 0.))

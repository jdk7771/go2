"""Unit and kinematics regression tests for the M20 CASSR footstep planner."""

from __future__ import annotations

import unittest

import numpy as np
from cassr_m20 import (
    M20_EFFECTORS,
    M20_LEG_SPECS,
    CASSRConfig,
    CASSRPlanner,
    ContactSurface,
    QuadrupedCASSRConfig,
    QuadrupedCASSRPlanner,
    Reachability,
    calibrate_m20_all_workspaces,
    solve_leg_fk,
    solve_leg_ik,
)


class TestM20Cassr(unittest.TestCase):
    def test_planner_keeps_contact_positions_continuous(self) -> None:
        surfaces = [ContactSurface.rectangle(index, (0.3 * index, 0.0, 0.0), (0.24, 0.24)) for index in range(6)]
        planner = CASSRPlanner(
            surfaces,
            Reachability.rectangle((-0.52, 0.52), (-0.38, 0.38), (-0.1, 0.1)),
            CASSRConfig(timeout_s=1.0, max_steps=12, heuristic_weight=2.0, yaw_deltas=(0.0,)),
        )
        result = planner.plan((0.0, 0.0, 0.0), (1.5, 0.0, 0.0), start_effector="fl", start_surface_id=0)
        self.assertTrue(result.success)
        self.assertGreater(result.steps, 0)
        self.assertEqual(result.positions.shape, (result.steps, 3))
        self.assertTrue(np.isclose(result.positions[-1, 0], 1.5, atol=0.12))
        self.assertTrue(set(result.effectors).issubset({"fl", "fr", "hl", "hr"}))

    def test_vertical_reachability_rejects_unreachable_surface(self) -> None:
        surfaces = [
            ContactSurface.rectangle("start", (0.0, 0.0, 0.0), (0.3, 0.3)),
            ContactSurface.rectangle("high", (0.25, 0.0, 0.5), (0.3, 0.3)),
        ]
        planner = CASSRPlanner(
            surfaces,
            Reachability.rectangle((-0.5, 0.5), (-0.4, 0.4), (-0.1, 0.1)),
            CASSRConfig(timeout_s=0.2, max_steps=4, yaw_deltas=(0.0,)),
        )
        result = planner.plan((0.0, 0.0, 0.0), (0.25, 0.0, 0.5), start_effector="fl", start_surface_id="start")
        self.assertFalse(result.success)
        self.assertEqual(result.reason, "queue_exhausted")

    def test_m20_analytical_ik_matches_fk(self) -> None:
        rng = np.random.default_rng(7)
        for eff in M20_EFFECTORS:
            spec = M20_LEG_SPECS[eff]
            for _ in range(40):
                q0 = float(rng.uniform(spec.hipx_limits[0] * 0.7, spec.hipx_limits[1] * 0.7))
                q1 = float(rng.uniform(-0.7, 0.7))
                q2 = float(spec.knee_sign * rng.uniform(0.35, 1.6))
                p = solve_leg_fk(eff, q0, q1, q2)
                if p[2] > -0.22:
                    continue
                q_sol, ok = solve_leg_ik(eff, p, clamp_to_workspace=False, max_reach_ratio=0.999)
                self.assertTrue(ok)
                self.assertLess(float(np.linalg.norm(solve_leg_fk(eff, *q_sol) - p)), 1.0e-12)

    def test_m20_calibrated_workspaces_are_ik_feasible(self) -> None:
        workspaces = calibrate_m20_all_workspaces()
        for eff, poly in workspaces.items():
            self.assertGreaterEqual(len(poly), 6)
            for v in poly:
                _, ok = solve_leg_ik(eff, np.asarray((v[0], v[1], -0.39)), clamp_to_workspace=False)
                self.assertTrue(ok)

    def test_quadruped_cassr_stairs_and_ik_accuracy(self) -> None:
        surfaces = [ContactSurface.rectangle(0, (0.0, 0.0, 0.0), (1.05, 1.05))]
        for i in range(1, 5):
            surfaces.append(ContactSurface.rectangle(i, (0.525 + 0.36 * (i - 0.5), 0.0, 0.11 * i), (0.34, 1.05)))
        surfaces.append(ContactSurface.rectangle(5, (0.525 + 0.36 * 4 + 0.525, 0.0, 0.44), (1.05, 1.05)))

        planner = QuadrupedCASSRPlanner(
            surfaces, config=QuadrupedCASSRConfig(yaw_deltas=(0.0,), max_steps=50, timeout_s=3.0)
        )
        plan = planner.plan((0.0, 0.0), (2.40, 0.0, 0.44))

        self.assertTrue(plan.success)
        self.assertGreater(plan.steps, 0)
        self.assertEqual(plan.wheel_contacts.shape, (plan.steps + 1, 4, 3))
        self.assertEqual(plan.body_positions.shape, (plan.steps + 1, 3))
        self.assertLess(plan.max_ik_error, 1.0e-4)
        self.assertGreaterEqual(float(plan.safety_margins.min()), 0.02)

    def test_quadruped_cassr_detour_escapes_local_minima_with_yaw(self) -> None:
        surfaces = (
            ContactSurface.rectangle(0, (0.0, 0.0, 0.0), (1.05, 0.95)),
            ContactSurface.rectangle(1, (0.95, 0.0, 0.0), (0.65, 0.75)),  # dead-end
            ContactSurface.rectangle(2, (0.25, 0.85, 0.0), (0.90, 0.75)),
            ContactSurface.rectangle(3, (1.15, 1.35, 0.05), (0.95, 0.75)),
            ContactSurface.rectangle(4, (2.05, 1.15, 0.05), (0.95, 0.75)),
            ContactSurface.rectangle(5, (2.55, 0.35, 0.0), (0.90, 0.75)),
            ContactSurface.rectangle(6, (2.75, -0.35, 0.0), (1.05, 0.95)),
        )
        planner = QuadrupedCASSRPlanner(
            surfaces,
            config=QuadrupedCASSRConfig(
                yaw_deltas=tuple(np.deg2rad((-12.0, 0.0, 12.0)).tolist()),
                max_steps=80,
                timeout_s=4.0,
                heuristic_weight=2.2,
                duplicate_pos_tol=0.08,
                duplicate_area_tol=0.04,
            ),
        )
        plan = planner.plan((0.0, 0.0), (2.75, -0.35, 0.0))

        self.assertTrue(plan.success)
        self.assertNotIn(1, plan.swing_surface_ids)
        self.assertGreater(float(np.ptp(plan.body_rpy[:, 2])), float(np.deg2rad(30.0)))
        self.assertLess(plan.max_ik_error, 1.0e-4)

    def test_quadruped_lands_on_inclined_planes(self) -> None:
        surfaces = [ContactSurface.rectangle(0, (0., 0., 0.), (1.05, 1.05))]
        for i in range(1, 5):
            x = .525 + .36*(i-.5)
            top = ContactSurface.rectangle(i, (x, 0., .11*i), (.34, 1.05))
            vertices = top.vertices.copy()
            vertices[:, 2] += .15 * (vertices[:, 0]-x)
            surfaces.append(ContactSurface(i, vertices))
        surfaces.append(ContactSurface.rectangle(5, (2.49, 0., .44), (1.05, 1.05)))
        planner = QuadrupedCASSRPlanner(
            surfaces, config=QuadrupedCASSRConfig(yaw_deltas=(0.,), max_steps=50, timeout_s=3.))
        plan = planner.plan((0., 0.), (2.40, 0., .44))
        self.assertTrue(plan.success)
        inclined_landings = 0
        for k, (effector, sid) in enumerate(zip(plan.swing_effectors, plan.swing_surface_ids), 1):
            if 0 < sid < 5:
                point = plan.wheel_contacts[k, M20_EFFECTORS.index(effector)]
                center_x = .525 + .36*(sid-.5)
                self.assertAlmostEqual(point[2], .11*sid + .15*(point[0]-center_x), places=10)
                inclined_landings += 1
        self.assertGreater(inclined_landings, 0)


if __name__ == "__main__":
    unittest.main()

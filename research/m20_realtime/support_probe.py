"""M20 ridge ablation. Freeze selected wheel offsets, keeping base optimization.

Only for single-process offline experiments. Uses the existing private spline
solver within a scoped patch. A frozen offset still follows the rolling guide.
"""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from m20 import spline
from m20.model import M20, load_model
from m20.scenes import scene
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.safety import LIMITS
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner

from profile_m20 import emit

WHEELS = ('FL', 'FR', 'RL', 'RR')


def optimize_subset(robot, guide, cfg, active):
    """Use the original objective with zero bounds on inactive offsets."""
    solve = spline._solve_spline

    def restricted(robot, ref, air, required, reference, lb, ub, cfg):
        low, high = lb.copy(), ub.copy()
        for i, wheel in enumerate(WHEELS):
            if wheel not in active:
                low[:, 4+i] = high[:, 4+i] = 0.
        return solve(robot, ref, air, required, reference, low, high, cfg)

    with patch.object(spline, '_solve_spline', restricted):
        return spline.optimize(robot, guide, cfg)


def run(robot, planner, guide, bound_mm, rates):
    """Only FL swings. All active support offsets are free before and after swing too."""
    if [t['order'] for t in guide['transfers']] != [[0]]:
        raise ValueError('Expected one FL swing')
    cfg = spline.Settings(wheel_adjust=bound_mm/1000)
    nominal = spline.optimize(robot, guide, replace(cfg, wheel_adjust=0.))
    for active in [(), ('FR',), ('RL',), ('RR',), WHEELS[1:], WHEELS]:
        plan = optimize_subset(robot, guide, cfg, active)
        shift = (plan.controls[:, 6:]-nominal.controls[:, 6:]).reshape(-1, 4, 3)
        max_mm = 1000*np.linalg.norm(shift, axis=2).max(axis=0)
        assert all(max_mm[i] < 1e-6 for i, w in enumerate(WHEELS) if w not in active)
        if not active:
            np.testing.assert_allclose(plan.controls, nominal.controls, atol=1e-8)
        if active == WHEELS:
            np.testing.assert_allclose(plan.controls, spline.optimize(
                robot, guide, cfg).controls, atol=1e-8)
        for rate in rates:
            candidate = replace(plan, config=replace(cfg, knot_dt=cfg.knot_dt/rate))
            ref = timed_reference(robot, candidate)
            flags, audit = audit_reference(robot, planner.atlas, ref)
            air = ref.time[~ref.contact[:, 0]]
            row = dict(active=active, rate=rate, bound_mm=bound_mm,
                       max_knot_change_mm=max_mm.tolist(),
                       swing_s=[air[0], air[-1]], flags=flags,
                       rim_mm=1000*audit['min_rim_com_margin_m'])
            if not flags:
                output = track(robot, ref)
                m = tracking_metrics(robot, ref, output)
                loaded = output['normal_load'] > LIMITS.load_n
                mask = loaded.sum(axis=1) < 3
                row.update(passed=m['passed'], tracking_flags=m['tracking_flags'],
                           time_s=m['time_s'], under_three_ms=1000*m['longest_under_three_s'],
                           wheel_error_mm=1000*m['max_wheel_error_m'],
                           end_loaded=loaded[-1].astype(int).tolist(),
                           low_load_samples=int(mask.sum()))
            emit(**row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--bound-mm', type=float, default=4.)
    parser.add_argument('--rates', type=float, nargs='+',
                        default=[1., 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.])
    args = parser.parse_args()
    if (not np.isfinite(args.bound_mm) or args.bound_mm < 0 or
            any(not np.isfinite(r) or r <= 0 for r in args.rates)):
        parser.error('invalid bound or rate')
    world = scene('ridge')
    robot = M20(load_model(args.model, world.boxes))
    planner = Planner(PiecewiseQuadricMap().build(world.points))
    guide = planner.plan(world.start, world.goal, smooth=False)
    run(robot, planner, guide, args.bound_mm, args.rates)


if __name__ == '__main__':
    main()

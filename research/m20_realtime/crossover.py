"""Separate body and stance-control changes in two ridge solutions, without refitting."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from m20.model import M20, load_model
from m20.scenes import scene
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import Settings
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner

from profile_m20 import emit
from support_probe import WHEELS, optimize_subset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--rates', type=float, nargs='+', default=[1.4, 1.5, 1.6, 1.7, 1.8])
    parser.add_argument('--frequency', type=float, default=42., help='feedback frequency in rad/s')
    args = parser.parse_args()
    if any(not np.isfinite(r) or r <= 0 for r in args.rates):
        parser.error('rates must be positive and finite')
    world = scene('ridge')
    robot = M20(load_model(args.model, world.boxes))
    planner = Planner(PiecewiseQuadricMap().build(world.points))
    guide = planner.plan(world.start, world.goal, smooth=False)
    cfg = Settings()
    plans = [optimize_subset(robot, guide, cfg, group) for group in [(), WHEELS[1:]]]
    np.testing.assert_array_equal(plans[0].air, plans[1].air)
    np.testing.assert_array_equal(plans[0].controls[:, 6:9], plans[1].controls[:, 6:9])
    for b, body in enumerate(plans):
        for w, wheels in enumerate(plans):
            controls = np.c_[body.controls[:, :6], wheels.controls[:, 6:]]
            for rate in args.rates:
                candidate = replace(body, controls=controls,
                                    config=replace(cfg, knot_dt=cfg.knot_dt/rate))
                ref = timed_reference(robot, candidate)
                flags, audit = audit_reference(robot, planner.atlas, ref)
                row = dict(body=b, wheels=w, rate=rate, frequency=args.frequency,
                           flags=flags, rim_mm=1000*audit['min_rim_com_margin_m'])
                if not flags:
                    result = track(robot, ref, frequency=args.frequency)
                    metrics = tracking_metrics(robot, ref, result)
                    row.update(passed=metrics['passed'], tracking_flags=metrics['tracking_flags'],
                               under_three_ms=1000*metrics['longest_under_three_s'])
                emit(**row)


if __name__ == '__main__':
    main()

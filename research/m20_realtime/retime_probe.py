"""Compare uniform and nonuniform timing of the same M20 ridge motion.

This is a small offline parameter sweep, not an online planner. Extra time
near the weakest nominal tripod load is paid for by speeding up elsewhere.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from m20.model import M20, load_model
from m20.scenes import scene
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import Settings
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner
from quadric_map.scenes import xy_grid

from load_probe import normal_coefficients
from profile_m20 import emit
from support_probe import WHEELS, optimize_subset


class Warped:
    """Map execution time back to nominal spline seconds by smooth interpolation."""

    def __init__(self, plan, rate, center_s, sigma_s, amplitude):
        self.plan = plan
        self.duration = plan.duration/rate
        original = np.linspace(0., plan.duration, 4001)
        density = 1.+amplitude*np.exp(-.5*((original-center_s)/sigma_s)**2)
        clock = cumulative_trapezoid(density, original, initial=0.)
        self.clock = CubicSpline(clock*(self.duration/clock[-1]), original)
        assert np.all(self.clock(np.linspace(0., self.duration, 4001), 1) > 0.)

    def sample(self, times):
        return self.plan.sample(np.clip(self.clock(times), 0., self.plan.duration))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--rates', type=float, nargs='+', default=[1.5, 1.7, 1.8, 2.])
    parser.add_argument('--variants', action='store_true',
                        help='vary one obstacle dimension with a fixed timing profile')
    args = parser.parse_args()
    if any(not np.isfinite(r) or r <= 0 for r in args.rates):
        parser.error('rates must be positive and finite')
    if not args.variants:
        run(args, scene('ridge'), 'ridge', [(.18, 0.), (.18, .2), (.18, .4),
                                            (.32, .2), (.32, .4)])
        return
    # All dimensions in metres. Fixed width in Y, constant start and goal.
    for h, length in [(.06, .04), (.12, .04), (.09, .08), (.09, .12)]:
        world = scene('ridge')
        floor = scene('flat').points
        xy = xy_grid((-length/2, length/2, .20, .25), .01)
        world.points = np.vstack((floor, np.c_[xy, np.full(len(xy), h)]))
        world.boxes = [([0., .225, h/2], [length/2, .025, h/2])]
        case = f'h{h:.2f}_l{length:.2f}'
        try:
            run(args, world, case, [(.18, 0.), (.18, .4)])
        except ValueError as exc:
            emit(case=case, error=str(exc))


def run(args, world, case, profiles):
    robot = M20(load_model(args.model, world.boxes))
    planner = Planner(PiecewiseQuadricMap().build(world.points))
    guide = planner.plan(world.start, world.goal, smooth=False)
    if [t['order'] for t in guide['transfers']] != [[0]]:
        raise ValueError('expected one FL swing')
    hold_s = .4
    for active in [(), WHEELS[1:]]:
        plan = optimize_subset(robot, guide, Settings(), active)
        nominal = timed_reference(robot, plan, hold=hold_s)
        times, static, dynamic, _ = normal_coefficients(robot, nominal, 1)
        for rate in args.rates:
            weakest = (static+rate**2*dynamic).min(axis=1).argmin()
            center = times[weakest]-hold_s
            for sigma, amplitude in profiles:
                motion = Warped(plan, rate, center, sigma, amplitude)
                ref = timed_reference(robot, motion, hold=hold_s)
                flags, audit = audit_reference(robot, planner.atlas, ref)
                row = dict(case=case, active=active, rate=rate, duration_s=motion.duration,
                           center_s=center, sigma_s=sigma, amplitude=amplitude,
                           peak_ref_vx_m_s=abs(ref.dq[:, 0]).max(), flags=flags)
                if not flags:
                    m = tracking_metrics(robot, ref, track(robot, ref))
                    row.update(passed=m['passed'], tracking_flags=m['tracking_flags'],
                               under_three_ms=1000*m['longest_under_three_s'],
                               wheel_error_mm=1000*m['max_wheel_error_m'])
                emit(**row)


if __name__ == '__main__':
    main()

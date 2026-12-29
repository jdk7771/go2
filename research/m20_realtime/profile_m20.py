"""Profile the existing M20 pipeline and replay a fixed spline at different rates.

From repo root set PYTHONPATH=3d_ability/src. No rendering or file writes.
One JSON object per line. All times ending in ms are wall-clock times.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import scipy

from m20.model import M20, load_model
from m20.scenes import scene
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import Settings, optimize
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner


def emit(**fields):
    print(json.dumps(fields, allow_nan=False, default=lambda v: v.item()), flush=True)


def profile(robot: M20, world, name: str, repeats: int):
    """Fresh map, planner and optimizer per trial. Reuse the loaded MJCF."""
    for run in range(repeats):
        times = [perf_counter()]
        mapping = PiecewiseQuadricMap().build(world.points)
        times.append(perf_counter())
        planner = Planner(mapping)
        times.append(perf_counter())
        guide = planner.plan(world.start, world.goal, smooth=False)
        times.append(perf_counter())
        plan = optimize(robot, guide, Settings())
        times.append(perf_counter())
        ref = timed_reference(robot, plan)
        times.append(perf_counter())
        flags, _ = audit_reference(robot, planner.atlas, ref)
        times.append(perf_counter())
        keys = ['map', 'lattice', 'search', 'spline', 'sample', 'audit']
        emit(scene=name, trial=run, flags=flags, knots=len(plan.controls),
             samples=len(ref.time), transfers=guide['transfers'],
             ms=dict(zip(keys, 1000*np.diff(times))),
             full_ms=1000*(times[-1]-times[0]),
             cached_map_ms=1000*(times[-1]-times[2]))
    return planner, guide, plan


def replay(robot: M20, planner: Planner, plan, rate: float, bound: float, name: str):
    """Change only the knot clock. Preserve both endpoint holds and the controller."""
    faster = replace(plan, config=replace(plan.config, knot_dt=plan.config.knot_dt/rate))
    ref = timed_reference(robot, faster)
    flags, audit = audit_reference(robot, planner.atlas, ref)
    row = dict(scene=name, rate=rate, wheel_bound_mm=bound, duration_s=faster.duration,
               reference_flags=flags, rim_min_mm=1000*audit['min_rim_com_margin_m'],
               peak_ref_vx_m_s=abs(ref.dq[:, 0]).max(),
               peak_ref_ax_m_s2=abs(ref.ddq[:, 0]).max())
    if not flags:
        result = track(robot, ref)
        metrics = tracking_metrics(robot, ref, result)
        row.update(passed=metrics['passed'], tracking_flags=metrics['tracking_flags'],
                   wheel_error_mm=1000*metrics['max_wheel_error_m'],
                   time_s=metrics['time_s'], peak_leg_Nm=metrics['peak_leg_torque_nm'],
                   peak_wheel_Nm=metrics['peak_wheel_torque_nm'],
                   under_three_ms=1000*metrics['longest_under_three_s'],
                   lateral_mm=1000*max(metrics['lateral_travel_m']))
    emit(**row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--scenes', nargs='+', default=['flat', 'ridge', 'stairs'])
    parser.add_argument('--runs', type=int, default=30)
    parser.add_argument('--rates', type=float, nargs='+', default=[1., 1.5, 2., 2.5, 3.])
    parser.add_argument('--ridge-bounds-mm', type=float, nargs='+', default=[0., 4., 20.])
    args = parser.parse_args()
    if args.runs < 1 or any(not np.isfinite(r) or r <= 0 for r in args.rates):
        parser.error('runs and rates must be positive and finite')
    if any(not np.isfinite(b) or b < 0 for b in args.ridge_bounds_mm):
        parser.error('wheel bounds must be nonnegative and finite')
    for name in args.scenes:
        world = scene(name)
        robot = M20(load_model(args.model, world.boxes))
        emit(scene=name, numpy=np.__version__, scipy=scipy.__version__,
             mujoco=mujoco.__version__, timestep_s=robot.model.opt.timestep,
             mass_kg=robot.model.body_mass.sum(), points=len(world.points))
        planner, guide, plan = profile(robot, world, name, args.runs)
        bounds = args.ridge_bounds_mm if name == 'ridge' else [1000*Settings().wheel_adjust]
        for bound in bounds:
            candidate = plan if bound == 1000*Settings().wheel_adjust else optimize(
                robot, guide, Settings(wheel_adjust=bound/1000))
            for rate in args.rates:
                replay(robot, planner, candidate, rate, bound, name)


if __name__ == '__main__':
    main()

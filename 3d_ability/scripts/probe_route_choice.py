"""Compare rolling bypasses with two single-wheel transfers on the same M20 map.

This is a finite motion library for a flat approach to the existing ridge box.
Metres, radians and seconds. A rejected library never proves physical impossibility.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

from m20.model import M20, load_model
from m20.scenes import scene
from m20.safety import LIMITS, joint_margin
from m20.simulation import timed_reference
from m20.spline import Settings, optimize
from probe_contact_state import evaluate
from probe_rolling_turn import check_rim, rolling_reference
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner


GOAL_X = 1.
COMPRESSION = .06  # m per axle, experiment setting
PREPARE = .6  # seconds to roll both axles inwards before starting the turn
GATES = (.15, .20, .25, .30, .35, .40)  # half lengths of the flat bypass plateau
OFFSETS = (.14, .15, .16)  # m to the right, sampled around the left wheel obstacle


def smooth(u):
    return u**3 * (10 - 15*u + 6*u**2)


def shape(x, start, gate, offset, *, goal_x=GOAL_X, return_interval=None):
    """Two lane changes with zero first through third derivatives at joins."""
    begin, end = (gate, goal_x) if return_interval is None else return_interval
    if not start < -gate < 0 < begin < end <= goal_x:
        raise ValueError("invalid lane change intervals")
    span = np.where(x < 0., -gate-start, end-begin)
    u = np.clip(np.where(x < 0., -x-gate, x-begin)/span, 0., 1.)
    y = offset*(u**4*(35+u*(-84+u*(70-20*u)))-1)
    slope = offset*140*u**3*(1-u)**3*np.sign(x)/span
    return y, np.arctan(slope)


def bypass(robot, start, gate, offset, initial, approach, *, goal_x=GOAL_X, hold_s=.4,
           return_interval=None):
    """With an explicit return interval keep both bends at the same wheelbase."""
    dt = robot.model.opt.timestep
    grid = np.linspace(start, goal_x, 5001)
    _, yaw = shape(grid, start, gate, offset, goal_x=goal_x, return_interval=return_interval)
    cfg = Settings()
    pace = np.hypot(1/(cfg.roll_speed*np.cos(yaw)), np.gradient(yaw, grid)/cfg.yaw_rate)
    schedule = cumulative_trapezoid(pace, x=grid, initial=0.)
    ramp = .45  # seconds of acceleration and deceleration
    t = np.arange(round((schedule[-1]+ramp)/dt)+1)*dt
    s = np.minimum(t, t[-1]-t)
    u = np.clip(s/ramp, 0., 1.)
    clock = np.where(s >= ramp, s-.5*ramp, ramp*u**3*(1.-.5*u))
    clock = np.where(t > t[-1]/2, t[-1]-ramp-clock, clock)
    x = np.interp(clock*schedule[-1]/(t[-1]-ramp), schedule, grid)
    nominal = robot.hips[0, 0]
    half = nominal + approach*(1-smooth(np.clip((x+gate)/(2*gate), 0., 1.)))
    if return_interval is not None and approach:
        recovery = np.linspace(0., 1., round(PREPARE/dt)+1)[1:]
        half = np.r_[np.full_like(x, nominal+approach), nominal+approach*(1-smooth(recovery))]
        x = np.r_[x, np.full_like(recovery, goal_x)]
    if initial != approach:
        prep = np.linspace(0., 1., round(PREPARE/dt), endpoint=False)
        half = np.r_[nominal+initial+(approach-initial)*smooth(prep), half]
        x = np.r_[np.full_like(prep, start), x]
    hold = round(hold_s/dt)
    x, half = (np.pad(v, hold, mode="edge") for v in (x, half))
    y, yaw = shape(x, start, gate, offset, goal_x=goal_x, return_interval=return_interval)
    travel = cumulative_trapezoid(1/np.cos(yaw), x=x, initial=0.)
    ref = rolling_reference(robot, half, yaw, xy=np.c_[x, y], travel=travel)
    # Wheel phase is arbitrary. Match the leg IK convention used at lift onset.
    ref.q[:, 10::4] += (initial*np.sign(robot.hips[:, 0])/robot.radius)
    return ref


def crossings(robot, planner, start, initial):
    """Use the existing contact planner, including recovery to nominal if needed."""
    guide = planner.plan((start, 0., 0.), (GOAL_X, 0., 0.), smooth=False)
    if initial:
        first = guide["samples"][0]
        pre = []
        for delta in np.linspace(initial, 0., 7)[:-1]:
            feet = np.array(first["feet"])
            feet[:, 0] += delta*np.sign(robot.hips[:, 0])
            pre.append(dict(first, feet=feet.tolist()))
        guide["samples"] = pre + guide["samples"]
    return timed_reference(robot, optimize(robot, guide, atlas=planner.atlas))


def select_bypass(robot, atlas, start, initial, approach):
    """Pick the fastest sampled bypass passing leg and map gates before simulation."""
    rejected = Counter()
    candidates = []
    for gate in GATES:
        for offset in OFFSETS:
            try:
                ref = bypass(robot, start, gate, offset, initial, approach)
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            if joint_margin(robot, ref.q) < LIMITS.joint_reserve_rad:
                rejected["joint_reserve"] += 1
                continue
            if not atlas.wheel_ok(ref.feet).all():
                rejected["wheel_clearance"] += 1
                continue
            candidates.append((ref.time[-1], gate, offset, ref))
    for _, gate, offset, ref in sorted(candidates):
        support = atlas.contacts(ref.feet[:, :, :2])
        if np.any(support.patch < 0) or np.max(abs(support.z)) > .001:
            rejected["support"] += 1
            continue
        try:
            peak = check_rim(robot, ref)
        except ValueError as exc:
            rejected[str(exc)] += 1
            continue
        return ref, dict(gate_m=gate, offset_m=offset, rejected=dict(rejected),
                         peak_reference_rim_speed_m_s=peak)
    return None, dict(rejected=dict(rejected))


def render_trial(robot, ref, directory, name):
    """Keep the ridge camera and label the manoeuvre being replayed."""
    from m20.render import TITLES, video

    titles = dict(lift="Two wheel lifts", detour="Rolling bypass",
                  prepare_detour="Prepare + bypass")
    previous = TITLES["ridge"]
    try:
        TITLES["ridge"] = titles[name]
        with np.load(directory / "trajectory.npz") as data:
            video(robot, "ridge", ref, dict(data), directory)
    finally:
        TITLES["ridge"] = previous


def trial(robot, planner, start, initial, output, video):
    lift = crossings(robot, planner, start, initial)
    trials = {"lift": (lift, {})}
    for name, approach in [("detour", initial), ("prepare_detour", -COMPRESSION)]:
        if name == "prepare_detour" and initial == approach:
            continue
        trials[name] = select_bypass(robot, planner.atlas, start, initial, approach)
    rows = {}
    for name, (ref, row) in trials.items():
        rows[name] = row
        if ref is None:
            row["status"] = "no_candidate"
            continue
        np.testing.assert_allclose(ref.q[0], lift.q[0], atol=1e-8, rtol=0)
        np.testing.assert_allclose(ref.pose[-1], lift.pose[-1], atol=1e-8, rtol=0)
        np.testing.assert_allclose(ref.q[-1, 7:].reshape(4, 4)[:, :3],
                                   lift.q[-1, 7:].reshape(4, 4)[:, :3], atol=1e-8, rtol=0)
        directory = output / name
        directory.mkdir()
        row.update(evaluate(robot, planner.atlas, ref, directory))
        if video and "sim" in row:
            render_trial(robot, ref, directory, name)
        row["swing_count"] = int(np.sum(np.diff(ref.contact.astype(int), axis=0) == -1))
        print(start, initial, name, row["duration_s"], row["reference_flags"],
              row.get("sim", {}).get("max_wheel_error_m"), flush=True)
    accepted = [name for name, row in rows.items() if row.get("reference_flags") == []]
    # Reference time only, never peek at the outcome of dynamics for selection.
    choice = min(accepted, key=lambda name: rows[name]["duration_s"], default=None)
    return dict(start_x_m=start, initial_half_wheelbase_m=robot.hips[0, 0]+initial,
                goal_x_m=GOAL_X, selected_by_time=choice, screening=LIMITS.report(),
                selected_passed=choice is not None and rows[choice]["status"] == "passed",
                trials=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--start-cm", type=int, nargs="+", default=[100, 75, 70, 65, 55],
                        choices=range(50, 106))
    args = parser.parse_args()
    world = scene("ridge")
    robot = M20(load_model(args.model, world.boxes))
    planner = Planner(PiecewiseQuadricMap().build(world.points))
    args.output.mkdir(parents=True, exist_ok=False)
    for distance in args.start_cm:
        for initial in ([0., -COMPRESSION] if distance == 70 else [0.]):
            folder = args.output / f"{distance}_{'compact' if initial else 'nominal'}"
            folder.mkdir()
            row = trial(robot, planner, -distance/100, initial, folder, args.video)
            (folder / "result.json").write_text(json.dumps(row, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

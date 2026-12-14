"""Flat M20 yaw experiment with matched duration, endpoints and feedback.

Use --mode direct for a monotone pivot, replay for the same yaw reversals
without reconfiguration, cycle for two rolling wheelbase cycles, or
balanced to reorder the same turns within the requested yaw range.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from m20.model import M20, load_model
from m20.rolling import rolling_reference
from m20.simulation import track, tracking_metrics


def yaw_profile(mode, nominal, dt):
    """Return half wheelbase (m) and yaw (rad), with 0.4 s endpoint holds."""
    short, long = .20, .46  # exploratory half wheelbases, m
    net = np.deg2rad(22.5)
    forward = net * long / (long - short)
    # Shorten, turn, lengthen, turn back. Repeat twice and restore.
    stages = [(short, 0.), (short, forward), (long, 0.), (long, net - forward)]
    if mode == "balanced":
        # Two successive reverse strokes cross zero tilt at rest. End with
        # the second forward stroke so the reference stays inside [0, 45 deg].
        stages = stages + [stages[-1]] + stages[:2]
    else:
        stages = stages * 2
    knots = np.array([(nominal, 0.)] + stages + [(nominal, 0.)])
    knots[:, 1] = np.cumsum(knots[:, 1])
    duration = 9.  # seconds, matched across all modes
    if mode == "direct":
        knots = knots[[0, -1]]
    elif mode == "replay":
        knots[:, 0] = nominal
    # Round stage boundaries rather than durations so every trial lasts 9.8 s.
    boundaries = np.rint(np.linspace(0., duration / dt, len(knots))).astype(int)
    segments = []
    for start, end, steps in zip(knots, knots[1:], np.diff(boundaries)):
        u = np.linspace(0., 1., steps + 1)[:-1, None]
        blend = u**3 * (10 - 15*u + 6*u**2)
        segments.append(start + (end - start) * blend)
    hold = round(.4 / dt)
    path = np.vstack([*segments, knots[-1]])
    return np.pad(path, ((hold, hold), (0, 0)), mode="edge").T


def make_reference(robot, mode):
    """Level base, horizontal ground and the lowest rim point of each cylinder."""
    half, yaw = yaw_profile(mode, robot.hips[0, 0], robot.model.opt.timestep)
    return rolling_reference(robot, half, yaw, compensate=mode in ("cycle", "balanced"))


def check_rim(robot, ref):
    """Verify nominal rim speeds (m/s) against the MJCF point Jacobians."""
    m = robot.model
    data = mj.MjData(m)
    jac = np.empty((3, m.nv))
    peak = 0.
    for q, v, foot in zip(ref.q, ref.dq, ref.feet):
        data.qpos[:] = q
        mj.mj_forward(m, data)
        if any(0 not in m.geom_bodyid[ct.geom] or
               sum(m.geom_bodyid[ct.geom]) not in robot.wheels for ct in data.contact):
            raise ValueError("unexpected reference contact")
        axes = data.geom_xmat[robot.geom].reshape(4, 3, 3)[:, :, 2]
        radial = axes*axes[:, 2:3] - [0., 0., 1.]
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        sign = np.where(abs(axes[:, 2]) < 1e-10, 0., np.sign(axes[:, 2]))
        points = data.xpos[robot.wheels] + robot.radius[:, None]*radial
        points -= (robot.half_width*sign)[:, None]*axes
        if (np.max(abs(points[:, 2])) > 1e-7 or
                np.max(abs(data.xpos[robot.wheels, :2] - foot[:, :2])) > 1e-7):
            raise ValueError("wheel FK or ground height mismatch")
        for point, body in zip(points, robot.wheels):
            mj.mj_jac(m, data, jac, None, point, body)
            peak = max(peak, np.linalg.norm(jac @ v))
    return float(peak)


def tangential_travel(robot, out):
    """Re-evaluate load-weighted slip along the roll direction and in the plane."""
    m = robot.model
    data = mj.MjData(m)
    wheel_id = {bid: i for i, bid in enumerate(robot.wheels)}
    jac = np.empty((3, m.nv))
    force = np.empty(6)
    travel = np.zeros((4, 2))
    for q, v, ctrl, load in zip(out["q"], out["dq"], out["motors"], out["normal_load"]):
        data.qpos[:], data.qvel[:], data.ctrl[:] = q, v, ctrl
        mj.mj_forward(m, data)
        forces = np.zeros(4)
        for k, contact in enumerate(data.contact):
            pair = m.geom_bodyid[contact.geom]
            if 0 not in pair or sum(pair) not in wheel_id:
                continue
            body = sum(pair)
            w = wheel_id[body]
            mj.mj_contactForce(m, data, k, force)
            forces[w] += force[0]
            if load[w] <= 1.:  # N, same threshold as tracking_metrics
                continue
            mj.mj_jac(m, data, jac, None, contact.pos, body)
            normal = contact.frame[:3]
            axis = data.geom_xmat[robot.geom[w]].reshape(3, 3)[:, 2]
            forward = np.cross(normal, axis)
            forward /= max(1e-9, np.linalg.norm(forward))
            vel = jac @ v
            speed = np.linalg.norm(vel - (vel @ normal)*normal)
            travel[w] += (m.opt.timestep * force[0] / load[w]
                          * np.array([abs(vel @ forward), speed]))
        if not np.allclose(forces, load, atol=1e-6):
            raise ValueError("replay contact loads differ from rollout")
    return dict(longitudinal_m=travel[:, 0].tolist(), tangential_m=travel[:, 1].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mode", choices=["direct", "replay", "cycle", "balanced"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    robot = M20(load_model(args.model))
    ref = make_reference(robot, args.mode)
    peak = check_rim(robot, ref)
    out = track(robot, ref)
    metrics = tracking_metrics(robot, ref, out)
    end = out["q"][-1]
    delta = (end[7:] - ref.q[0, 7:]).reshape(4, 4)[:, :3]
    metrics.update(mode=args.mode, mujoco=mj.__version__, peak_reference_rim_speed_m_s=peak,
                   end_yaw_deg=float(Rotation.from_quat(end[[4, 5, 6, 3]]).as_euler("xyz", degrees=True)[2]),
                   end_leg_error_rad=float(np.max(abs(delta))),
                   absolute_motor_work_j=float(np.abs(out["motors"]*out["dq"][:, 6:]).sum()
                                               * robot.model.opt.timestep))
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (args.output/"report.json").write_text(report, encoding="utf-8")
    (args.output/"slip.json").write_text(
        json.dumps(tangential_travel(robot, out), indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(args.output/"trajectory.npz", time=ref.time, reference=ref.q,
                        pose=ref.pose, feet=ref.feet, contact=ref.contact, **out)
    print(report, flush=True)
    if not metrics["passed"]:
        raise SystemExit(f"tracking failed screening {metrics['tracking_flags']}")
    if args.video:
        from m20.render import video
        video(robot, "turn", ref, out, args.output)


if __name__ == "__main__":
    main()

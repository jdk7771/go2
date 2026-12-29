"""Compare M20 route selection, reference screening and simulated tracking."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from m20.model import M20, load_model
from m20.plane_contact import cylinder_offset
from m20.scenes import scene
from m20.simulation import (
    Reference, audit_reference, timed_reference, track, tracking_metrics,
)
from m20.spline import Settings, optimize
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Limits, Planner
from quadric_map.stance import Atlas


def lateral_peak(robot: M20, ref: Reference) -> float:
    """Peak planned lateral material velocity (m/s) on horizontal support."""
    model = robot.model
    data = mj.MjData(model)
    normal = np.array([0., 0., 1.])  # Both trials only schedule flat floor contacts.
    jac = np.empty((3, model.nv))
    peak = 0.
    for q, dq, contact in zip(ref.q, ref.dq, ref.contact):
        data.qpos[:] = q
        mj.mj_fwdPosition(model, data)
        axes = data.geom_xmat[robot.geom].reshape(4, 3, 3)[:, :, 2]
        # World coordinates, lowest rim point (midpoint for line contact).
        points = data.xpos[robot.wheels] + cylinder_offset(robot, axes, normal)
        for w in np.flatnonzero(contact):
            tangent = axes[w] - (axes[w] @ normal) * normal
            mj.mj_jac(model, data, jac, None, points[w], robot.wheels[w])
            speed = (tangent @ jac @ dq) / np.linalg.norm(tangent)
            if not np.isfinite(speed):
                raise ValueError("invalid reference velocity")
            peak = max(peak, abs(speed))
    return float(peak)


def evaluate(robot: M20, atlas: Atlas, ref: Reference) -> None:
    """Run the same screening and torque tracking stages as plan_m20."""
    flags, audit = audit_reference(robot, atlas, ref)
    if flags:
        print("reference rejected", flags)
        return
    print(f"planned lateral peak {lateral_peak(robot, ref):.5f} m/s")
    result = tracking_metrics(robot, ref, track(robot, ref))
    print(
        f"reference OK, min joint margin {audit['min_joint_limit_rad']:.4f} rad,"
        f" tracked {result['time_s']:.3f} s, max wheel error"
        f" {result['max_wheel_error_m']:.4f} m, passed={result['passed']},"
        f" flags={result['tracking_flags']}"
    )


def main() -> None:
    """Vary the lift penalty and heading choices on one immutable map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="M20 MJCF")
    args = parser.parse_args()
    ridge = scene("ridge")
    mapping = PiecewiseQuadricMap().build(ridge.points)
    robot = M20(load_model(args.model, ridge.boxes))
    for penalty, pivot in [(Limits().lift_cost, True), (2.0, True), (2.0, False)]:
        planner = Planner(mapping, Limits(lift_cost=penalty), allow_pivot=pivot)
        guide = planner.plan(ridge.start, ridge.goal, smooth=False)
        guide.update(format="five_point_v1", frame="world", units="m,rad",
                     wheels=["FL", "FR", "RL", "RR"])
        xy = np.array([node["xyyaw"][:2] for node in guide["nodes"]])
        length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        orders = [transfer["order"] for transfer in guide["transfers"]]
        print(
            f"lift_cost={penalty}, pivot={pivot}, XY polyline={length:.4f} m,"
            f" contact solves={len(planner.contact_cache)}, orders={orders}"
        )
        ref = timed_reference(robot, optimize(robot, guide, Settings()))
        evaluate(robot, Atlas(mapping), ref)
        if ref.contact.all():
            # Replay exactly the same reference on the same floor with the box removed.
            print("Control without the ridge, no replanning")
            floor = scene("flat")
            evaluate(M20(load_model(args.model, floor.boxes)),
                     Atlas(PiecewiseQuadricMap().build(floor.points)), ref)


if __name__ == "__main__":
    main()

"""From a point cloud or matched coarse guide to a torque-controlled M20 rollout."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from m20.model import M20, load_model
from m20.scenes import scene
from m20.safety import LIMITS
from m20.simulation import audit_reference, kinematic_audit, timed_reference, track, tracking_metrics
from m20.spline import Settings, optimize, read_guide
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner
from quadric_map.stance import Atlas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="M20 MJCF with sibling meshes")
    parser.add_argument("--scene", choices=("flat", "stairs", "down", "multi_steps", "staggered_steps", "ridge", "turn"),
                        default="stairs")
    parser.add_argument("--route", type=Path, help="optional five_point_v1 guide matching --scene")
    parser.add_argument("--tread-m", type=float, help="middle tread length for stairs/down (default 0.74 m)")
    parser.add_argument("--wheel-adjust-mm", type=float, default=1000 * Settings().wheel_adjust,
                        help="longitudinal wheel offset bound in mm (0 freezes wheel adjustments)")
    parser.add_argument("--adaptive-wheel-bounds", action="store_true",
                        help="adapt per-knot wheel shift bounds to local support and clearance")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--video", action="store_true", help="offscreen render with ffmpeg")
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error("choose a fresh output directory")
    if not np.isfinite(args.wheel_adjust_mm) or args.wheel_adjust_mm < 0:
        parser.error("--wheel-adjust-mm must be finite and nonnegative")
    try:
        world = scene(args.scene, tread_m=args.tread_m)
    except ValueError as exc:
        parser.error(str(exc))
    robot = M20(load_model(args.model, world.boxes))
    start = perf_counter()
    mapping = PiecewiseQuadricMap().build(world.points)
    mapped = perf_counter()
    if args.route:
        guide = json.loads(args.route.read_text())
    else:
        guide = Planner(mapping).plan(world.start, world.goal, smooth=False)
        guide.update(format="five_point_v1", frame="world", units="m,rad",
                     wheels=["FL", "FR", "RL", "RR"])
    coarse = perf_counter()
    atlas = Atlas(mapping)
    pose, feet, contact = read_guide(guide)
    plan = optimize(robot, guide, Settings(wheel_adjust=args.wheel_adjust_mm / 1000),
                    atlas=atlas if args.adaptive_wheel_bounds else None)
    solved = perf_counter()
    ref = timed_reference(robot, plan)
    raw = kinematic_audit(robot, pose, feet, contact)
    reasons, audit = audit_reference(robot, atlas, ref)
    report = dict(scene=args.scene, mujoco=mj.__version__, model_mass_kg=robot.model.body_mass.sum(),
                  map_ms=1.e3*(mapped-start), coarse_ms=1.e3*(coarse-mapped),
                  optimize_ms=1.e3*(solved-coarse), controls=len(plan.controls), settings=asdict(plan.config),
                  iterations=plan.iterations, guide=raw, spline=audit, reference_flags=reasons,
                  timestep_s=robot.model.opt.timestep, simulation=None, screening=LIMITS.report(), passed=False)
    if args.tread_m is not None:
        report["tread_m"] = args.tread_m
    out.mkdir(parents=True, exist_ok=False)
    (out/"guide.json").write_text(json.dumps(guide, allow_nan=False), encoding="utf-8")
    result = {}
    if not reasons:
        try:
            result = track(robot, ref)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            report["error"] = str(exc)
            (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            raise SystemExit(str(exc)) from exc
        report["simulation"] = tracking_metrics(robot, ref, result)
        report["passed"] = report["simulation"]["passed"]
    np.savez_compressed(out/"trajectory.npz", time=ref.time, reference=ref.q, pose=ref.pose,
                        feet=ref.feet, contact=ref.contact, controls=plan.controls, air=plan.air,
                        **result)
    text = json.dumps(report, indent=2, allow_nan=False)
    (out/"report.json").write_text(text, encoding="utf-8")
    print(text, flush=True)
    if reasons:
        raise SystemExit("reference checks failed; no dynamics run")
    if not report["passed"]:
        raise SystemExit(f"tracking failed screening {report['simulation']['tracking_flags']}")
    if args.video:
        from m20.render import video
        video(robot, args.scene, ref, result, out)


if __name__ == "__main__":
    main()

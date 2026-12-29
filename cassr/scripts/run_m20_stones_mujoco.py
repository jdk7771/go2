#!/usr/bin/env python3
"""Track the four-wheel CASSR stepping-stone plan in free-base MuJoCo."""

from argparse import ArgumentParser
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from cassr_m20 import ContactSurface, M20_EFFECTORS, QuadrupedCASSRPlanner, QuadrupedFootstepPlan
from cassr_m20_demo import quad_stepping_stones_scenario
from m20.model import M20, _model_xml
from m20.safety import LIMITS
from m20.simulation import Reference, kinematic_audit, track, tracking_metrics


def surfaces_at_angle(angle: float) -> tuple[ContactSurface, ...]:
    base = quad_stepping_stones_scenario().surfaces
    gradient = np.tan(np.deg2rad(angle))
    surfaces = [base[0]]
    for surface in base[1:-1]:
        vertices = surface.vertices.copy()
        vertices[:, 2] += gradient * (vertices[:, 0] - vertices[:, 0].mean())
        surfaces.append(ContactSurface(surface.surface_id, vertices, surface.name))
    return (*surfaces, base[-1])


def stone_model(path: Path, surfaces: tuple[ContactSurface, ...],
                ground_z: float | None = None) -> M20:
    """Make solid prisms under the contact planes and enable Earth gravity."""
    root = _model_xml(path, remove_floor=True)
    if ground_z is not None:
        ET.SubElement(root.find("worldbody"), "geom", type="plane", name="safety_floor",
                      size="10 10 .1", pos=f"0 0 {ground_z}", friction="1 0.01 0.01")
    for i, surface in enumerate(surfaces):
        name = f"stone_{i}"
        top = surface.vertices
        center = top.mean(axis=0)
        bottom = top.copy()
        bottom[:, 2] = min(-.30, top[:, 2].min()-.10)  # m in world coordinates
        vertices = np.vstack((top, bottom)) - center
        ET.SubElement(root.find("asset"), "mesh", name=name,
                      vertex=" ".join(map(str, vertices.ravel())))
        color = ("0.35 0.49 0.65 1" if i in (0, len(surfaces)-1)
                 else "0.21 0.60 0.52 1" if i % 2 else "0.68 0.43 0.23 1")
        ET.SubElement(root.find("worldbody"), "geom", type="mesh", mesh=name, name=name,
                      pos=" ".join(map(str, center)), friction="1 0.01 0.01", rgba=color)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.gravity[:] = [0., 0., -9.81]
    model.opt.disableflags &= ~int(mj.mjtDisableBit.mjDSBL_GRAVITY)
    # Same cylinder/mesh collision setting used by the repository's M20 tracker.
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_NATIVECCD
    return M20(model)


def supported_body(robot: M20, pose: np.ndarray, feet: np.ndarray, swing: int) -> np.ndarray:
    """Translate the base to keep the robot COM inside the three stance wheels."""
    xy = np.delete(feet[:, :2], swing, axis=0)
    center = xy.mean(axis=0)
    edges = np.roll(xy, -1, axis=0)-xy
    inward = np.column_stack((-edges[:, 1], edges[:, 0]))
    inward *= np.sign(np.sum(inward*(center-xy), axis=1))[:, None]
    inward /= np.linalg.norm(inward, axis=1)[:, None]
    reserve = .035  # m
    result = pose.copy()
    for _ in range(3):
        angles = robot.ik(result[None], feet[None])[0]
        com = robot.projected_com(result[None], angles)[0, :2]
        margin = np.einsum("ij,ij->i", inward, com-xy)
        # Move toward the triangle center just enough to get a positive inset.
        denom = np.einsum("ij,ij->i", inward, center-xy)-margin
        bad = margin < reserve
        if not bad.any():
            break
        fraction = np.max((reserve-margin[bad]) / np.maximum(denom[bad], 1.e-9))
        result[:2] += np.clip(fraction, 0., 1.)*(center-com)
    return result


def reference(robot: M20, plan: QuadrupedFootstepPlan, step_s: float, *,
              weight_transfer=False) -> tuple[Reference, np.ndarray]:
    """Interpolate the CASSR waypoints and lift only the designated wheel."""
    dt = robot.model.opt.timestep
    step = max(4, round(step_s/dt))
    hold = round(.5/dt)
    take = np.arange(step)/step
    u = take**3*(10. + take*(-15. + 6.*take))
    body = np.column_stack((plan.body_positions, plan.body_rpy))
    poses, feet, contacts, steps = [], [], [], []
    previous = body[0]
    shift = max(4, round(.70/dt))
    s = np.arange(shift)/shift
    blend = s**3*(10. + s*(-15. + 6.*s))
    for k, effector in enumerate(plan.swing_effectors):
        w = M20_EFFECTORS.index(effector)
        p, p_next = plan.wheel_contacts[k:k+2]
        start_pose, end_pose = body[k:k+2]
        if weight_transfer:
            start_pose = supported_body(robot, start_pose, p, w)
            end_pose = supported_body(robot, end_pose, p_next, w)
            poses.append(previous+blend[:, None]*(start_pose-previous))
            feet.append(np.repeat(p[None], shift, axis=0))
            contacts.append(np.ones((shift, 4), dtype=bool))
            steps.append(np.full(shift, k+1, dtype=int))
        swing = p[w] + u[:, None]*(p_next[w]-p[w])
        height = max(.11, abs(p_next[w, 2]-p[w, 2])+.07)
        swing[:, 2] += height * np.sin(np.pi*take)**(4 if weight_transfer else 2)
        step_feet = np.repeat(p[None], step, axis=0)
        step_feet[:, w] = swing
        contact = np.ones((step, 4), dtype=bool)
        contact[1:, w] = False
        poses.append(start_pose + u[:, None]*(end_pose-start_pose))
        feet.append(step_feet)
        contacts.append(contact)
        steps.append(np.full(step, k+1, dtype=int))
        previous = end_pose

    if weight_transfer:
        poses.append(previous+blend[:, None]*(body[-1]-previous))
        feet.append(np.repeat(plan.wheel_contacts[-1:], shift, axis=0))
        contacts.append(np.ones((shift, 4), dtype=bool))
        steps.append(np.full(shift, plan.steps+1, dtype=int))

    pose = np.vstack((np.repeat(body[:1], hold, axis=0), *poses,
                      np.repeat(body[-1:], hold+1, axis=0)))
    feet = np.vstack((np.repeat(plan.wheel_contacts[:1], hold, axis=0), *feet,
                      np.repeat(plan.wheel_contacts[-1:], hold+1, axis=0)))
    contact = np.vstack((np.ones((hold, 4), dtype=bool), *contacts,
                         np.ones((hold+1, 4), dtype=bool)))
    step_id = np.concatenate((np.zeros(hold, dtype=int), *steps,
                              np.full(hold+1, plan.steps+1, dtype=int)))

    q = robot.positions(pose, feet)[0]
    dq = np.zeros((len(q), robot.model.nv))
    for k in range(1, len(q)-1):
        mj.mj_differentiatePos(robot.model, dq[k], 2*dt, q[k-1], q[k+1])
    return Reference(np.arange(len(q))*dt, pose, feet, contact, q, dq,
                     np.gradient(dq, dt, axis=0)), step_id


def first_stone_stance(robot: M20, plan: QuadrupedFootstepPlan,
                       goal_surface_id: int) -> dict:
    """Independently stand for one second at the first planned on-stone pose."""
    k = next((i for i, sid in enumerate(plan.swing_surface_ids, 1)
              if sid not in (0, goal_surface_id)), None)
    if k is None:
        return {"reason": "no planned landing on an intermediate stone"}
    w = M20_EFFECTORS.index(plan.swing_effectors[k-1])
    dt = robot.model.opt.timestep
    n = round(1./dt)+1
    pose = np.repeat(np.r_[plan.body_positions[k], plan.body_rpy[k]][None], n, axis=0)
    feet = np.repeat(plan.wheel_contacts[k:k+1], n, axis=0)
    contact = np.ones((n, 4), dtype=bool)
    q = robot.positions(pose, feet)[0]
    zero = np.zeros((n, robot.model.nv))
    ref = Reference(np.arange(n)*dt, pose, feet, contact, q, zero, zero)
    info = dict(step=k, wheel=plan.swing_effectors[k-1],
                surface=plan.swing_surface_ids[k-1], target_xyz_m=feet[0, w].tolist())
    try:
        out = track(robot, ref)
    except (ValueError, FloatingPointError) as error:
        return {**info, "error": str(error)}
    metrics = tracking_metrics(robot, ref, out)
    loaded = out["normal_load"][:, w] > LIMITS.load_n
    # Check which physical solid is under that wheel at the end of the trial.
    data = mj.MjData(robot.model)
    data.qpos[:] = out["q"][-1]
    mj.mj_forward(robot.model, data)
    touching = set()
    for item in data.contact:
        if item.dist > 0:
            continue
        a, b = item.geom
        for wheel_geom, ground_geom in ((a, b), (b, a)):
            if robot.model.geom_bodyid[wheel_geom] == robot.wheels[w]:
                name = robot.model.geom(ground_geom).name
                if name.startswith("stone_"):
                    touching.add(name)
    return {**info, "completed": metrics["completed"], "stop_reason": metrics["stop_reason"],
            "time_s": metrics["time_s"], "wheel_loaded_fraction": float(loaded.mean()),
            "wheel_final_load_n": float(out["normal_load"][-1, w]),
            "wheel_final_touching": sorted(touching), "tracking_flags": metrics["tracking_flags"]}


def trial(args, angle: float) -> dict:
    scene = quad_stepping_stones_scenario()
    surfaces = surfaces_at_angle(angle)
    planner = QuadrupedCASSRPlanner(surfaces, config=scene.config)
    plan = planner.plan(scene.start_body_xy, scene.target_xyz, start_yaw=scene.start_yaw)
    result = dict(angle_deg=angle, planning=dict(success=plan.success,
                  reason=plan.reason, steps=plan.steps, expanded=plan.expanded_nodes,
                  goal_error_m=plan.goal_distance))
    if not plan.success:
        return result
    robot = stone_model(args.model, surfaces, -.04 if args.weight_transfer else None)
    ref, step_id = reference(robot, plan, args.step_s, weight_transfer=args.weight_transfer)
    audit = kinematic_audit(robot, ref.pose, ref.feet, ref.contact)
    # Run the requested dynamics test even when the reference audit has issues.
    # Keep the reference and integrator checks, including in diagnostic mode.
    landing_residuals = []
    for i, (wheel, sid) in enumerate(zip(plan.swing_effectors, plan.swing_surface_ids), 1):
        point = plan.wheel_contacts[i, M20_EFFECTORS.index(wheel)]
        landing_residuals.append(abs(point[2]-surfaces[sid].height_at(point[:2])))
    result.update(gravity_m_s2=robot.model.opt.gravity.tolist(), step_s=args.step_s,
                  reference=audit,
                  max_landing_plane_error_m=float(max(landing_residuals, default=0.)),
                  first_stone_stance=first_stone_stance(robot, plan, surfaces[-1].surface_id))
    try:
        out = track(robot, ref, frequency=24. if args.weight_transfer else 42.,
                    stop_on_tracking_failure=not args.keep_running,
                    contact_friction=.6 if args.weight_transfer else None)
    except (ValueError, FloatingPointError) as error:
        result["tracking_error"] = str(error)
        first = np.flatnonzero(np.min(
            np.minimum(ref.q[:, 7:].reshape(-1, 4, 4)[:, :, :3]-robot.limits[..., 0],
                       robot.limits[..., 1]-ref.q[:, 7:].reshape(-1, 4, 4)[:, :, :3]),
            axis=(1, 2)) < LIMITS.joint_reserve_rad)
        if first.size:
            result["first_bad_reference_step"] = int(step_id[first[0]])
        return result

    metrics = tracking_metrics(robot, ref, out)
    last = len(out["q"])-1
    q = out["q"]
    tilt = np.rad2deg(np.arccos(np.clip(1.-2.*np.sum(q[:, 4:6]**2, axis=1), -1., 1.)))
    goal_error = float(np.linalg.norm(out["q"][-1, :2]-np.array(scene.target_xyz[:2])))
    result.update(tracking=metrics, continued_after_fault=args.keep_running,
                  first_fault_s={fault: float(ref.time[i])
                                 for fault, i in out["first_faults"].items()},
                  active_step=int(step_id[last]), x_m=float(q[-1, 0]),
                  furthest_x_m=float(q[:, 0].max()), min_base_height_m=float(q[:, 2].min()),
                  max_base_tilt_deg=float(tilt.max()), final_base_tilt_deg=float(tilt[-1]),
                  goal_error_m=goal_error,
                  goal_reached=bool(metrics["passed"] and goal_error <= scene.config.target_tolerance))
    np.savez_compressed(args.output/f"angle_{angle:+g}.npz", time=ref.time[:last+1],
                        q=out["q"], motors=out["motors"], normal_load=out["normal_load"],
                        step_id=step_id[:last+1], planned_contact=ref.contact[:last+1],
                        planned_q=ref.q[:last+1], measured=out["measured"],
                        tilt_deg=tilt, penetration_m=out["depth"],
                        unwanted_contacts=out["other"])
    return result


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="M20 MJCF with meshes")
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--angles", type=float, nargs="+", default=[0., 10., -10.])
    parser.add_argument("--step-s", type=float, default=.80)
    parser.add_argument("--keep-running", action="store_true",
                        help="Log tracking faults without stopping the offline dynamics run")
    parser.add_argument("--weight-transfer", action="store_true",
                        help="Preload stance wheels and use unilateral contact forces")
    args = parser.parse_args()
    if not np.isfinite(args.step_s) or args.step_s <= 0:
        parser.error("--step-s must be positive and finite")
    if not all(abs(angle) < 90 for angle in args.angles):
        parser.error("--angles must be strictly between -90 and 90 degrees")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for angle in args.angles:
        item = trial(args, angle)
        print(json.dumps(item, allow_nan=False), flush=True)
        results.append(item)
    (args.output/"report.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

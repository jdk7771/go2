"""Free-base MuJoCo tracking experiment. No root actuation or state resets."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .plane_contact import cylinder_offset, fit_plane, plane_rim, support_normal
from .spline import support_inset
from .safety import (LIMITS, Monitor, assess_tracking, joint_margin,
                     reference_flags, validate_reference)


@dataclass
class Reference:
    time: np.ndarray
    pose: np.ndarray
    feet: np.ndarray
    contact: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray


def smooth_rolling_z(z, dt, sigma_s):
    """Smooth height seams within the existing 1 mm support band, preserving endpoints."""
    if not np.isfinite(sigma_s) or sigma_s <= 0 or sigma_s > .05:
        raise ValueError("rolling smoothing sigma must be in (0, 0.05] s")
    filtered = gaussian_filter1d(z, sigma_s/dt, axis=0, mode="nearest")
    correction = np.clip(filtered-z, -.00095, .00095)
    correction[[0, -1]] = 0.
    return z + correction


def timed_reference(robot, plan, hold=.4, *, rolling_atlas=None, plane_contact=False,
                    smoothing_s=0.):
    """Sample a reference, with optional bounded smoothing on continuous rolls."""
    m = robot.model
    dt = m.opt.timestep
    time = np.arange(round((plan.duration+2*hold)/dt)+1)*dt
    pose, feet, contact = plan.sample(np.clip(time-hold, 0., plan.duration))
    if rolling_atlas is not None and contact.all():
        hits = rolling_atlas.contacts(feet[..., :2])
        if (hits.patch < 0).any() or np.any(np.diff(hits.layer, axis=0)):
            raise ValueError("discontinuous rolling support")
        ds = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=2)
        limits = rolling_atlas.lim
        if np.any(abs(np.diff(hits.z, axis=0)) > limits.roll_dz+limits.mu*ds):
            raise ValueError("rolling height jump")
        feet = feet.copy()
        feet[..., 2] = hits.z
        if smoothing_s and plane_contact:
            raise ValueError("choose a single rolling correction")
        if smoothing_s:
            feet[..., 2] = smooth_rolling_z(hits.z, dt, smoothing_s)
        if plane_contact:
            normal = support_normal(rolling_atlas)
            if normal is None:
                raise ValueError("expected one planar patch")
            feet = fit_plane(robot, pose, feet, normal)
    elif plane_contact or smoothing_s:
        raise ValueError("rolling corrections require a rolling atlas and four-wheel stance")
    q = robot.positions(pose, feet)[0]
    dq = np.zeros((len(q), m.nv))
    for i in range(1, len(q)-1):
        mj.mj_differentiatePos(m, dq[i], 2*dt, q[i-1], q[i+1])
    return Reference(time, pose, feet, contact, q, dq, np.gradient(dq, dt, axis=0))


def _contacts(robot, data):
    support = np.zeros(4, dtype=bool)
    penetration = 0.
    unwanted = 0
    for ct in data.contact:
        if ct.dist > 0:
            continue
        i, j = robot.model.geom_bodyid[ct.geom]
        if i == 0 or j == 0:
            wheel = np.flatnonzero(robot.wheels == i+j)
            if wheel.size:
                support[wheel[0]] = True
            else:
                unwanted += 1
        else:
            unwanted += 1
        penetration = max(penetration, -ct.dist)
    return support, penetration, unwanted


def kinematic_audit(robot, pose, feet, contact, *, normal=None):
    m = robot.model
    q, target, limits, reach = robot.positions(pose, feet)
    actual, com = robot.forward(q)
    tripod = contact.sum(axis=1) == 3
    inset = support_inset(com[:, :2], feet, contact)
    fk_error = np.linalg.norm(actual-target, axis=2)
    data = mj.MjData(m)
    penetration, other, swing_hit = [], [], []
    # Extremal point of each tilted cylinder in the downward direction. For a
    # horizontal wheel axis take the midpoint of the contact line.
    support = np.empty_like(feet)
    plane_axes = np.empty_like(feet) if normal is not None else None
    for i, row in enumerate(q):
        data.qpos[:] = row
        mj.mj_forward(m, data)
        axes = data.geom_xmat[robot.geom].reshape(4, 3, 3)[:, :, 2]
        if plane_axes is not None:
            plane_axes[i] = axes
        else:
            radial = axes*axes[:, 2:3]-[0., 0., 1.]
            radial /= np.maximum(1e-10, np.linalg.norm(radial, axis=1, keepdims=True))
            side = np.where(abs(axes[:, 2]) < 1e-7, 0., np.sign(axes[:, 2]))
            support[i] = (actual[i]+robot.radius[:, None]*radial
                          -(side*robot.half_width)[:, None]*axes)
        touching, depth, bad = _contacts(robot, data)
        penetration.append(depth)
        other.append(bad)
        swing_hit.append(np.any(touching & ~contact[i]))
    if plane_axes is not None:
        support = actual + cylinder_offset(robot, plane_axes, normal)
    rim = support_inset(com[:, :2], support, contact)
    return dict(samples=len(q), min_reach_margin_m=float(reach.min()),
                min_joint_limit_rad=float(limits.min()), max_fk_error_m=float(fk_error.max()),
                min_projected_com_margin_m=float(inset.min()),
                min_rim_com_margin_m=float(rim.min()),
                tripod_outside_samples=int(np.sum(tripod & (inset < 0.))),
                max_penetration_m=float(max(penetration)), unwanted_samples=int(np.count_nonzero(other)),
                swing_touch_samples=int(np.sum(swing_hit)))


def audit_reference(robot, atlas, ref, is_pcd=False, *, plane_contact=False):
    """Screen the exact reference that will be tracked, including the map."""
    try:
        validate_reference(robot, ref)
    except ValueError as exc:
        return [str(exc)], {}
    normal = support_normal(atlas) if plane_contact else None
    if plane_contact and (normal is None or not ref.contact.all()):
        return ["invalid_plane_contact"], {}
    audit = kinematic_audit(robot, ref.pose, ref.feet, ref.contact, normal=normal)
    standing = (plane_rim(robot, ref.pose, ref.feet, normal)[ref.contact]
                if plane_contact else ref.feet[ref.contact])
    support = atlas.contacts(standing[:, :2])
    audit["unsupported_points"] = int(np.count_nonzero(
        (support.patch < 0) | ~np.isfinite(support.z) |
        (np.abs(support.z - standing[:, 2]) > .001)))
    audit["wheel_clearance_violations"] = int(np.count_nonzero(~atlas.wheel_ok(ref.feet)))
    audit["min_joint_limit_rad"] = min(audit["min_joint_limit_rad"], joint_margin(robot, ref.q))
    flags = reference_flags(audit, is_pcd=is_pcd)
    # Check that the supplied tracking state agrees with the audited pose and IK.
    # Wheel spin is free and differs between rolling and spline generators.
    expected = robot.positions(ref.pose, ref.feet)[0]
    if (not np.allclose(expected[:, :3], ref.q[:, :3], atol=1e-6, rtol=0)
            or not np.allclose(abs((expected[:, 3:7]*ref.q[:, 3:7]).sum(axis=1)),
                               1., atol=1e-7, rtol=0)
            or not np.allclose(expected[:, 7:].reshape(-1, 4)[:, :3],
                               ref.q[:, 7:].reshape(-1, 4)[:, :3], atol=1e-5, rtol=0)):
        flags.append("state_mismatch")
    return flags, audit


def track(robot, ref, frequency=42., *, initial_state=None, plane_normal=None,
          stop_on_tracking_failure=True, contact_friction=None):
    """Apply inverse dynamics with an optional unilateral world-Z friction pyramid."""
    validate_reference(robot, ref)
    if joint_margin(robot, ref.q) < LIMITS.joint_reserve_rad:
        raise ValueError("reference joint reserve")
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("invalid feedback frequency")
    m = robot.model
    if plane_normal is not None:
        plane_normal = np.asarray(plane_normal, dtype=float)
        if (plane_normal.shape != (3,) or not np.isfinite(plane_normal).all()
                or not np.isclose(np.linalg.norm(plane_normal), 1.) or plane_normal[2] <= 0
                or not ref.contact.all()):
            raise ValueError("expected one upward unit normal and continuous rolling")
    monitor = Monitor()
    stop = ""
    first_faults = {}
    data = mj.MjData(m)
    if initial_state is not None:
        q0, dq0 = initial_state
        data.qpos[:] = q0
        data.qvel[:] = dq0
    else:
        data.qpos[:] = ref.q[0]
        data.qvel[:] = ref.dq[0]
    nq = len(ref.q)
    q = np.empty_like(ref.q)
    dq = np.empty_like(ref.dq)
    motors = np.empty((nq, m.nu))
    measured = np.zeros_like(ref.contact, dtype=bool)
    other = np.zeros(nq, dtype=int)
    depth = np.zeros(nq)
    error = np.zeros(m.nv)
    force = np.zeros(m.nv)
    jac = np.empty((4, 3, m.nv))
    wrench = np.empty(6)
    point_jac = np.empty((3, m.nv))
    normal_load = np.zeros((nq, 4))
    lateral = np.zeros((nq, 4))
    wheel_index = {bid: w for w, bid in enumerate(robot.wheels)}
    # Shared closed-loop frequency (rad/s) for critically damped acceleration feedback.
    freq = frequency
    regularizer = np.eye(6)*1.e-6
    if contact_friction is not None:
        if not np.isfinite(contact_friction) or contact_friction <= 0:
            raise ValueError("contact_friction must be positive and finite")
        from scipy.optimize import nnls

        # The four rays span an inscribed pyramid, with nonnegative normal force.
        # Use world Z for this nominal horizontal contact model.
        rays = np.array([[contact_friction, -contact_friction, 0., 0.],
                         [0., 0., contact_friction, -contact_friction],
                         [1., 1., 1., 1.]])
        force_maps = {k: np.kron(np.eye(k), rays) for k in (3, 4)}
    n = 0
    for i in range(nq):
        mj.mj_step1(m, data)
        if (data.warning.number.any() or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all()):
            raise FloatingPointError(f"invalid MuJoCo state at sample {i}")
        q[i], dq[i] = data.qpos, data.qvel
        measured[i], depth[i], other[i] = _contacts(robot, data)
        mj.mj_differentiatePos(m, error, 1., data.qpos, ref.q[i])
        acc = ref.ddq[i]+2.*freq*(ref.dq[i]-data.qvel)+freq**2*error
        mj.mj_mulM(m, data, force, acc)
        force += data.qfrc_bias
        if plane_normal is not None:
            axes = data.geom_xmat[robot.geom].reshape(4, 3, 3)[:, :, 2]
            offsets = cylinder_offset(robot, axes, plane_normal)
        for w in np.flatnonzero(ref.contact[i]):
            point = data.xpos[robot.wheels[w]].copy()
            if plane_normal is None:
                point[2] -= robot.radius[w]
            else:
                point += offsets[w]
            mj.mj_jac(m, data, jac[w], None, point, robot.wheels[w])
        J = jac[ref.contact[i]].reshape(-1, m.nv)
        root = J[:, :6]
        if contact_friction is None:
            ground = root @ np.linalg.solve(root.T @ root+regularizer, force[:6])
        else:
            cone = force_maps[len(J)//3]
            matrix = root.T @ cone
            columns = matrix.shape[1]
            weights, _ = nnls(np.vstack((matrix, 1.e-3*np.eye(columns))),
                              np.r_[force[:6], np.zeros(columns)])
            ground = cone @ weights
        tau = force[6:]-J[:, 6:].T @ ground
        if not np.isfinite(tau).all():
            raise FloatingPointError(f"nonfinite control at sample {i}")
        motors[i] = np.clip(tau, *m.actuator_ctrlrange.T)
        data.ctrl[:] = motors[i]
        mj.mj_step2(m, data)
        if (data.warning.number.any() or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all() or not np.isfinite(data.qacc).all()
                or abs(data.time - (i+1)*m.opt.timestep) > 1e-8):
            if not stop_on_tracking_failure and n:
                stop = "integration_fault"
                first_faults.setdefault(stop, i)
                break
            raise FloatingPointError(f"MuJoCo integration fault at sample {i}")
        # Contacts and link frames here still refer to the pre-integration pose.
        for k, ct in enumerate(data.contact):
            a, b = m.geom_bodyid[ct.geom]
            if min(a, b) != 0 or a+b not in wheel_index:
                continue
            w = wheel_index[a+b]
            mj.mj_contactForce(m, data, k, wrench)
            normal_load[i, w] += wrench[0]
            mj.mj_jac(m, data, point_jac, None, ct.pos, a+b)
            axis = data.geom_xmat[robot.geom[w]].reshape(3, 3)[:, 2]
            normal = ct.frame[:3]
            tangent = axis-(axis @ normal)*normal
            speed = (tangent @ point_jac @ dq[i])/max(np.linalg.norm(tangent), 1e-9)
            lateral[i, w] += wrench[0]*abs(speed)
        lateral[i] /= np.maximum(normal_load[i], 1.e-9)
        if not np.isfinite(lateral[i]).all() or not np.isfinite(normal_load[i]).all():
            raise FloatingPointError(f"invalid contact forces at sample {i}")
        n = i+1
        stop = monitor.observe(normal_load[i], bool(np.any(motors[i] != tau)), m.opt.timestep)
        if other[i]:
            stop = "unexpected_contact"
        elif depth[i] > LIMITS.tracking_penetration_m:
            stop = "penetration"
        elif joint_margin(robot, data.qpos) < 0:
            stop = "joint_limit"
        elif np.linalg.norm(error[:3]) > LIMITS.position_error_m:
            stop = "position_error"
        if stop:
            first_faults.setdefault(stop, i)
            if stop_on_tracking_failure:
                break
            stop = ""
    return dict(q=q[:n], dq=dq[:n], motors=motors[:n], measured=measured[:n],
                normal_load=normal_load[:n], lateral=lateral[:n],
                other=other[:n], depth=depth[:n], stop_reason=stop,
                first_faults=first_faults)


def tracking_metrics(robot, ref, out):
    m = robot.model
    q = out["q"]
    n = len(q)
    err = np.linalg.norm(ref.q[:n, :3]-q[:, :3], axis=1)
    distance = np.linalg.norm(robot.forward(q)[0]-robot.forward(ref.q[:n])[0], axis=2)
    lower, upper = m.actuator_ctrlrange.T
    saturation = (out["motors"] <= lower+1e-6) | (out["motors"] >= upper-1e-6)
    loaded = out["normal_load"] > LIMITS.load_n
    edges = np.diff(np.r_[0, loaded.sum(axis=1) < 3, 0])
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    stop = str(out.get("stop_reason", ""))
    slip = np.sum(abs(out["lateral"])*loaded, axis=0)*m.opt.timestep
    speeds = np.abs(out["dq"][:, 6:]).reshape(n, 4, 4)
    joints = q[:, 7:].reshape(n, 4, 4)[:, :, :3]
    margin = np.minimum(joints-robot.limits[..., 0], robot.limits[..., 1]-joints)
    quat_dot = np.abs(np.sum(q[:, 3:7]*ref.q[:n, 3:7], axis=1))
    metrics = dict(completed=n == len(ref.q) and not stop, stop_reason=stop,
                longest_under_three_s=float(runs.max(initial=0)*m.opt.timestep),
                time_s=float(ref.time[n-1]),
                rms_position_m=float(np.sqrt(np.mean(err**2))), max_position_m=float(err.max()),
                final_position_error_m=float(err[-1]), max_wheel_error_m=float(distance.max()),
                contact_agreement=float(np.mean(ref.contact[:n] == out["measured"])),
                loaded_agreement=float(np.mean(ref.contact[:n] == loaded)),
                peak_orientation_error_rad=float((2*np.arccos(np.clip(quat_dot, 0., 1.))).max()),
                peak_leg_speed_rad_s=float(speeds[:, :, :3].max()),
                peak_wheel_speed_rad_s=float(speeds[:, :, 3].max()),
                peak_leg_torque_nm=float(np.abs(out["motors"].reshape(n, 4, 4)[:, :, :3]).max()),
                peak_wheel_torque_nm=float(np.abs(out["motors"][:, 3::4]).max()),
                min_joint_limit_rad=float(margin.min()), lateral_travel_m=slip.tolist(),
                loaded_wheels_min_after_settle=int(loaded[min(n-1, round(.2/m.opt.timestep)):].sum(axis=1).min()),
                under_three_loaded_s=float(np.sum((ref.time[:n] >= .2)
                                                 & (loaded.sum(axis=1) < 3))*m.opt.timestep),
                unwanted_samples=int((out["other"] > 0).sum()),
                max_penetration_m=float(out["depth"].max()),
                saturation_samples=int(saturation.any(axis=1).sum()))
    metrics["tracking_flags"] = assess_tracking(metrics)
    for fault in out.get("first_faults", {}):
        if fault not in metrics["tracking_flags"]:
            metrics["tracking_flags"].append(fault)
    metrics["passed"] = not metrics["tracking_flags"]
    metrics["screening"] = LIMITS.report()
    return metrics

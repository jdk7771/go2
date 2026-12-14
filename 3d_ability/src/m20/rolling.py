"""Flat-ground rolling kinematics of the four unsteered M20 wheels."""

import mujoco as mj
import numpy as np
from scipy.integrate import cumulative_trapezoid

from .simulation import Reference


def rolling_reference(robot, half, yaw, *, compensate=True, xy=None, travel=None):
    """Level roll with optional world XY and signed forward arc length (metres)."""
    m = robot.model
    h = .40  # fixed base height (m)
    radius, width, side = robot.radius, robot.half_width, robot.side
    hip_x, hip_y = robot.hips[:, :2].T
    if not (np.allclose(abs(hip_x), hip_x[0]) and np.allclose(robot.hips[:, 2], 0)
            and np.allclose(robot.thigh, robot.shank)):
        raise ValueError("expected symmetric M20 hips and equal link lengths")
    dt = m.opt.timestep
    x = half[:, None] * np.sign(hip_x)
    dx = x - hip_x
    # For hip angle a around -X, lateral rolling requires
    # d[(side + b sign(a))(sec(a)-1) - h tan(a)] = -x d(yaw).
    a = np.zeros_like(x)
    if compensate:
        integral = cumulative_trapezoid(x, x=yaw, axis=0, initial=0.)
        for _ in range(8):
            offset = side + width * np.sign(a)
            error = offset * (1/np.cos(a) - 1) - h*np.tan(a) + integral
            a += error * np.cos(a)**2 / (h - offset*np.sin(a))
    # Use the midpoint of the contact line at zero tilt.
    sign = np.where(abs(a) < 1e-10, 0., np.sign(a))
    drop = radius*np.cos(a) + width*abs(np.sin(a))
    rim_y = -radius*np.sin(a) + width*sign*np.cos(a)
    length = (h - drop - side*np.sin(a)) / np.cos(a)
    y = hip_y + side*np.cos(a) - length*np.sin(a)
    reach = np.hypot(dx, length)/(2*robot.thigh)
    if np.any(reach > 1.) or not np.isfinite(reach).all():
        raise ValueError("unreachable wheel center")
    knee = 2*np.arccos(reach)*np.sign(hip_x)
    hip = np.arctan2(dx, length) - knee/2
    legs = np.stack((a, hip, knee), axis=2)
    if not (np.isfinite(legs).all() and (legs >= robot.limits[..., 0]).all()
            and (legs <= robot.limits[..., 1]).all()):
        raise ValueError("invalid leg configuration")
    spin = (cumulative_trapezoid(y + rim_y, x=yaw, axis=0, initial=0.) - dx)/radius - hip - knee
    q = np.zeros((len(yaw), m.nq))
    q[:, 2] = h
    q[:, 3], q[:, 6] = np.cos(yaw/2), np.sin(yaw/2)
    q[:, 7:] = np.dstack((legs, spin)).reshape(len(yaw), -1)
    if xy is not None:
        q[:, :2] = xy
        q[:, 10::4] -= travel[:, None] / radius
    dq = np.zeros((len(q), m.nv))
    for i in range(1, len(q)-1):
        mj.mj_differentiatePos(m, dq[i], 2*dt, q[i-1], q[i+1])
    c, s = np.cos(yaw[:, None]), np.sin(yaw[:, None])
    feet = np.stack((c*x-s*y, s*x+c*y, np.zeros_like(x)), axis=2)
    pose = np.zeros((len(q), 6))
    feet[:, :, :2] += q[:, None, :2]
    pose[:, :2] = q[:, :2]
    pose[:, 2], pose[:, 5] = h, yaw
    ref = Reference(np.arange(len(q))*dt, pose, feet, np.ones_like(x, dtype=bool),
                    q, dq, np.gradient(dq, dt, axis=0))
    return ref

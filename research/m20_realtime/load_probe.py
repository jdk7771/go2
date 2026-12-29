"""Nominal tripod normal forces for retimed ridge splines on one horizontal plane.

No friction, torque or impact test. The wheel material velocities are diagnostic.
All point positions, axes and loads are expressed in world coordinates.
"""
import argparse
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from m20 import spline
from m20.model import M20, load_model
from m20.plane_contact import cylinder_offset
from m20.scenes import scene
from m20.simulation import timed_reference
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner

from profile_m20 import emit
from support_probe import WHEELS, optimize_subset


def normal_coefficients(robot, ref, stride):
    """Return affine coefficients in rate squared on fixed original time samples."""
    model = robot.model
    d = mj.MjData(model)
    normal = np.array([0., 0., 1.])
    jac = np.empty((3, 3, model.nv))
    inertia = np.empty(model.nv)
    expected = np.eye(9)[2::3]
    samples = np.flatnonzero(ref.contact.sum(axis=1) == 3)[::stride]
    static, dynamic, slip = [], [], []
    for k in samples:
        if not np.array_equal(ref.contact[k], [False, True, True, True]):
            raise ValueError('ridge FL swing only')
        d.qpos[:] = ref.q[k]
        d.qvel[:] = 0.
        mj.mj_fwdPosition(model, d)
        mj.mj_fwdVelocity(model, d)
        gravity = d.qfrc_bias[:6].copy()
        d.qvel[:] = ref.dq[k]
        mj.mj_fwdVelocity(model, d)
        mj.mj_mulM(model, d, inertia, ref.ddq[k])
        bias = d.qfrc_bias[:6]-gravity
        axes = d.geom_xmat[robot.geom].reshape(4, 3, 3)[:, :, 2]
        p = d.xpos[robot.wheels]+cylinder_offset(robot, axes, normal)
        if np.max(np.abs(p[1:, 2])) > 1e-5:
            raise ValueError('non-planar contact')
        p[:, 2] = 0.
        for i, w in enumerate((1, 2, 3)):
            mj.mj_jac(model, d, jac[i], None, p[w], robot.wheels[w])
        base_map = jac.reshape(9, -1)[:, :6].T
        # Check uniqueness of normal forces independently of tangential allocation.
        projection = np.linalg.pinv(base_map)[2::3]
        if np.max(np.abs(projection @ base_map-expected)) > 1e-8:
            raise ValueError('indeterminate normal forces')
        static.append(projection @ gravity)
        dynamic.append(projection @ (inertia[:6]+bias))
        slip.append(np.linalg.norm((jac @ d.qvel)[:, :2], axis=1))
    return ref.time[samples], np.asarray(static), np.asarray(dynamic), np.asarray(slip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('stride must be positive')
    world = scene('ridge')
    robot = M20(load_model(args.model, world.boxes))
    planner = Planner(PiecewiseQuadricMap().build(world.points))
    guide = planner.plan(world.start, world.goal, smooth=False)
    for active in [(), ('FR',), ('RL',), ('RR',), WHEELS[1:], WHEELS]:
        plan = optimize_subset(robot, guide, spline.Settings(), active)
        ref = timed_reference(robot, plan)
        start = perf_counter()
        times, static, dynamic, slip = normal_coefficients(robot, ref, args.stride)
        elapsed = 1000*(perf_counter()-start)
        assert np.all(static > 0)
        assert np.allclose(static.sum(axis=1), robot.model.body_mass.sum()*9.81)
        braking = dynamic < 0.
        bound = np.sqrt(np.min(-static[braking]/dynamic[braking]))
        minima = {}
        for rate in [1., 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.]:
            f = static+rate**2*dynamic
            i, w = np.unravel_index(np.argmin(f), f.shape)
            minima[rate] = [f[i, w], WHEELS[w+1], times[i]]
        emit(active=active, n=len(times), normal_rate_limit=bound, minima=minima,
             nominal_slip_max_m_s=slip.max(), coefficients_ms=elapsed)


if __name__ == '__main__':
    main()

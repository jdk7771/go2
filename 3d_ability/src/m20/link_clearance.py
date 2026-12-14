"""Map-only leg checks for an M20 posture experiment, in metres."""

from dataclasses import replace

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def shift_height(plan, metres: float):
    """Preserve the endpoints and four wheel splines. Ramp the body over 1 s."""
    controls = plan.controls.copy()
    index = np.arange(len(controls))
    seconds = (np.minimum(index, index[::-1])-2)*plan.config.knot_dt
    u = np.clip(seconds / 1., 0., 1.)
    controls[:, 2] += metres * u**3 * (10 - 15*u + 6*u**2)
    return replace(plan, controls=controls)


def leg_clearance(robot, atlas, ref, reserve_m=.005):
    """Minimum signed distance within the reserve, clipped above at reserve_m.

    Evaluate box and cylinder collision geoms attached to hip and knee bodies
    against observed obstacle returns, using FK only (no scene geometry).
    """
    if not np.isfinite(reserve_m) or reserve_m <= 0:
        raise ValueError("invalid clearance reserve")
    m = robot.model
    data = mj.MjData(m)
    ids = np.flatnonzero(np.isin(m.geom_bodyid, robot.body_ids[:, :3]) &
                         ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
    box = m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX
    if not len(ids) or not (box | (m.geom_type[ids] == mj.mjtGeom.mjGEOM_CYLINDER)).all():
        raise ValueError("unsupported leg collision model")
    bodies = m.geom_bodyid[ids]
    local_r = Rotation.from_quat(m.geom_quat[ids][:, [1, 2, 3, 0]]).as_matrix()
    local_t = m.geom_pos[ids]
    stride = max(1, round(.020 / m.opt.timestep))
    switches = np.flatnonzero(np.any(np.diff(ref.contact, axis=0), axis=1))
    samples = np.unique(np.r_[0:len(ref.time):stride, switches, switches+1, len(ref.time)-1])
    minimum = reserve_m
    for start in range(0, len(samples), 32):
        indices = samples[start:start+32]
        positions = np.empty((len(indices), len(ids), 3))
        rotation = np.empty((*positions.shape, 3))
        for j, i in enumerate(indices):
            data.qpos[:] = ref.q[i]
            mj.mj_kinematics(m, data)
            R = data.xmat[bodies].reshape(-1, 3, 3)
            positions[j] = data.xpos[bodies] + np.einsum("bij,bj->bi", R, local_t)
            rotation[j] = R @ local_r
        near = atlas.obstacles.query_ball_point(positions, m.geom_rbound[ids] + reserve_m)
        counts = np.fromiter(map(len, near.flat), dtype=int).reshape(near.shape)
        if not counts.any():
            continue
        rows, cols = np.repeat(np.argwhere(counts), counts[counts > 0], axis=0).T
        pts = atlas.obstacles.data[np.concatenate(near[counts > 0])]
        delta = pts - positions[rows, cols]
        local = np.einsum("ni,nij->nj", delta, rotation[rows, cols])
        size = m.geom_size[ids[cols]]
        for is_box in (True, False):
            use = box[cols] == is_box
            if not use.any():
                continue
            xyz = local[use]
            if is_box:
                d = abs(xyz) - size[use]
            else:
                d = np.c_[np.linalg.norm(xyz[:, :2], axis=1), abs(xyz[:, 2])] - size[use, :2]
            sdf = np.linalg.norm(np.maximum(d, 0.), axis=1) + np.minimum(d.max(axis=1), 0.)
            minimum = min(minimum, float(sdf.min()))
    return minimum

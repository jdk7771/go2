"""Map checks for a timed M20 reference before simulation."""

import numpy as np
from scipy.spatial.transform import Rotation

from .plane_contact import plane_rim, support_normal
from .safety import LIMITS, validate_reference
from .spline import support_inset


def plan_screen(robot, atlas, ref, *, plane_contact=False):
    """Approximate 50 Hz map filter including both sides of every contact switch."""
    validate_reference(robot, ref)
    stride = max(1, round(.020 / robot.model.opt.timestep))
    changes = np.flatnonzero(np.any(np.diff(ref.contact, axis=0), axis=1))
    idx = np.unique(np.r_[0:len(ref.time):stride, changes, changes+1, len(ref.time)-1])
    pose, feet, mask = ref.pose[idx], ref.feet[idx], ref.contact[idx]
    points = feet
    if plane_contact:
        normal = support_normal(atlas)
        if normal is None or not ref.contact.all():
            raise ValueError("invalid_plane_contact")
        points = plane_rim(robot, pose, feet, normal)
    standing = points[mask]
    support = atlas.contacts(standing[:, :2])
    if (support.patch < 0).any():
        raise ValueError("missing_support")
    if not np.isfinite(support.z).all() or np.max(abs(support.z-standing[:, 2])) > .001:
        raise ValueError("support_height")
    if not atlas.wheel_ok(feet).all():
        raise ValueError("wheel_clearance")
    legs, centers, limits, reach = robot.ik(pose, feet)
    if not np.isfinite(legs).all() or reach.min() < 0 or limits.min() < LIMITS.joint_reserve_rad:
        raise ValueError("leg_reach_or_reserve")
    rotation = Rotation.from_euler("xyz", pose[:, 3:]).as_matrix()
    rim = points
    if not plane_contact:
        # Wheel axis in world coordinates. Use the lower rim of the finite cylinder.
        hip = legs[:, :, 0, None]
        axis = rotation[:, None, :, 1]*np.cos(hip) - rotation[:, None, :, 2]*np.sin(hip)
        z = axis[:, :, 2:]
        radial = axis*z - [0., 0., 1.]
        radial /= np.maximum(np.linalg.norm(radial, axis=2, keepdims=True), 1e-10)
        rim = centers + radial*robot.radius[:, None]
        rim -= axis * np.where(abs(z) < 1e-7, 0., np.sign(z)) * robot.half_width[:, None]
    com = robot.projected_com(pose, legs)
    inset = support_inset(com[:, :2], rim, mask).min()
    if not np.isfinite(inset) or inset < LIMITS.rim_reserve_m:
        raise ValueError("rim_reserve")
    # Cover an oriented body box by balls along the spine. The ESDF is discrete.
    _, hy, hz = atlas.robot.body_half_size
    spine = pose[:, None, :3] + rotation[:, None, :, 0]*atlas.spine[None, :, None]
    radius = np.linalg.norm([hy, hz, atlas.field.resolution/2])
    if not (atlas.field.distance(spine) >= radius+atlas.robot.clearance).all():
        raise ValueError("body_clearance")
    return dict(samples=len(idx), rim_m=float(inset), joint_rad=float(limits.min()))

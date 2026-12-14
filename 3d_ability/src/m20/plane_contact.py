"""Finite M20 wheel contact on one observed plane. Positions and axes are world-frame."""

import numpy as np
from scipy.spatial.transform import Rotation


def support_normal(atlas):
    """Only a single planar support patch is eligible for this approximation."""
    if len(atlas.allowed) != 1:
        return None
    patch = atlas.mapping.patches[next(iter(atlas.allowed))]
    if np.any(patch.quadric.A):
        return None
    normal = patch.quadric.normal(patch.origin)
    if not np.isfinite(normal).all() or normal[2] <= 0:
        raise ValueError("invalid support normal")
    return normal


def cylinder_offset(robot, axes, normal):
    """Wheel centre to lowest point along the plane normal (m).

    For a contact line use its midpoint. Reject a wheel resting on its end cap.
    """
    dot = (axes @ normal)[..., None]
    radial = dot*axes - normal
    norm = np.linalg.norm(radial, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("wheel axis parallel to support normal")
    side = np.where(abs(dot) < 1e-7, 0., np.sign(dot))
    return robot.radius[:, None]*radial/norm - robot.half_width[:, None]*side*axes


def plane_rim(robot, pose, feet, normal):
    """Return contact locations for the actual IK, without changing the reference."""
    legs, centres, _, _ = robot.ik(pose, feet)
    rotation = Rotation.from_euler("xyz", pose[:, 3:]).as_matrix()
    hip = legs[:, :, 0, None]
    axes = rotation[:, None, :, 1]*np.cos(hip) - rotation[:, None, :, 2]*np.sin(hip)
    return centres + cylinder_offset(robot, axes, normal)


def fit_plane(robot, pose, feet, normal):
    """Keep XY fixed. Correct vertical bottom Z until the rim touches the plane."""
    corrected = feet.copy()
    for _ in range(8):
        point = plane_rim(robot, pose, corrected, normal)
        dz = ((point - feet) @ normal) / normal[2]
        if np.max(abs(dz)) < 1e-8:
            return corrected
        corrected[..., 2] -= dz
    raise ValueError("wheel-plane contact did not converge")

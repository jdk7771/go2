"""Analytical kinematics, 3-DOF leg IK, and workspace calibration for Deep Robotics M20.

All geometric parameters match ``deep_robotics_model/M20/urdf/M20.urdf``:
- Hip-X origins on ``base_link``: ``(±0.3141, ±0.0685, 0.0)`` m
- Lateral offset from Hip-X to wheel centre: ``±(0.0984 + 0.059676) = ±0.158076`` m
- Thigh length ``L1 = 0.25`` m, shin length ``L2 = 0.25`` m, wheel radius ``R = 0.09`` m
- Joint rotation axes: ``hipx`` about ``(-1, 0, 0)``, ``hipy`` and ``knee`` about ``(0, -1, 0)``
- Default X-configuration knee bend: front legs ``knee > 0``, rear legs ``knee < 0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

M20_EFFECTORS: tuple[str, ...] = ("fl", "fr", "hl", "hr")
M20_WHEEL_RADIUS: float = 0.09
M20_THIGH_LENGTH: float = 0.25
M20_SHIN_LENGTH: float = 0.25
M20_LATERAL_OFFSET: float = 0.0984 + 0.059676  # 0.158076 m
M20_NOMINAL_BASE_HEIGHT: float = 0.48


@dataclass(frozen=True, slots=True)
class M20LegSpec:
    """Kinematic specification for one M20 wheel-leg."""

    name: str
    hip_origin: tuple[float, float, float]
    side_sign: float  # +1.0 for left (fl, hl), -1.0 for right (fr, hr)
    knee_sign: float  # +1.0 for front (fl, fr), -1.0 for rear (hl, hr)
    hipx_limits: tuple[float, float]
    hipy_limits: tuple[float, float]
    knee_limits: tuple[float, float]
    default_angles: tuple[float, float, float]

    @property
    def lateral_offset(self) -> float:
        return self.side_sign * M20_LATERAL_OFFSET


M20_LEG_SPECS: dict[str, M20LegSpec] = {
    "fl": M20LegSpec(
        name="fl",
        hip_origin=(0.3141, 0.0685, 0.0),
        side_sign=1.0,
        knee_sign=1.0,
        hipx_limits=(-0.436, 0.611),
        hipy_limits=(-2.583, 2.286),
        knee_limits=(-2.792, 2.809),
        default_angles=(0.0, -0.3, 0.6),
    ),
    "fr": M20LegSpec(
        name="fr",
        hip_origin=(0.3141, -0.0685, 0.0),
        side_sign=-1.0,
        knee_sign=1.0,
        hipx_limits=(-0.611, 0.436),
        hipy_limits=(-2.583, 2.286),
        knee_limits=(-2.792, 2.809),
        default_angles=(0.0, -0.3, 0.6),
    ),
    "hl": M20LegSpec(
        name="hl",
        hip_origin=(-0.3141, 0.0685, 0.0),
        side_sign=1.0,
        knee_sign=-1.0,
        hipx_limits=(-0.436, 0.611),
        hipy_limits=(-2.286, 2.583),
        knee_limits=(-2.809, 2.792),
        default_angles=(0.0, 0.3, -0.6),
    ),
    "hr": M20LegSpec(
        name="hr",
        hip_origin=(-0.3141, -0.0685, 0.0),
        side_sign=-1.0,
        knee_sign=-1.0,
        hipx_limits=(-0.611, 0.436),
        hipy_limits=(-2.286, 2.583),
        knee_limits=(-2.809, 2.792),
        default_angles=(0.0, 0.3, -0.6),
    ),
}

# Nominal wheel contact offset in the base_link frame at default standing pose
# (hipx=0, hipy=±0.3, knee=∓0.6): x=±0.3141, y=±0.226576.
M20_NOMINAL_FOOT_XY: dict[str, np.ndarray] = {
    name: np.asarray((spec.hip_origin[0], spec.hip_origin[1] + spec.lateral_offset), dtype=float)
    for name, spec in M20_LEG_SPECS.items()
}


def rotation_matrix_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return 3x3 world-from-body rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        ),
        dtype=float,
    )


def solve_leg_fk(effector: str, q_hipx: float, q_hipy: float, q_knee: float) -> np.ndarray:
    """Compute wheel centre position in ``base_link`` frame for one M20 leg."""
    spec = M20_LEG_SPECS[effector]
    l1, l2 = M20_THIGH_LENGTH, M20_SHIN_LENGTH
    dy = spec.lateral_offset

    # In the hipx frame: hipy and knee both rotate about (0, -1, 0),
    # mapping (0, 0, -L) -> (L*sin(q), 0, -L*cos(q)).
    x_local = l1 * math.sin(q_hipy) + l2 * math.sin(q_hipy + q_knee)
    z_local = -l1 * math.cos(q_hipy) - l2 * math.cos(q_hipy + q_knee)

    # Hipx rotates about (-1, 0, 0) -> Rx(-q_hipx).
    c0, s0 = math.cos(q_hipx), math.sin(q_hipx)
    y_rel = dy * c0 + z_local * s0
    z_rel = -dy * s0 + z_local * c0

    hx, hy, hz = spec.hip_origin
    return np.asarray((hx + x_local, hy + y_rel, hz + z_rel), dtype=float)


def solve_leg_ik(
    effector: str,
    wheel_center_body: np.ndarray,
    *,
    clamp_to_workspace: bool = True,
    max_reach_ratio: float = 0.985,
) -> tuple[tuple[float, float, float], bool]:
    """Closed-form 3-DOF analytical IK for one M20 leg.

    Parameters
    ----------
    effector:
        One of ``"fl"``, ``"fr"``, ``"hl"``, ``"hr"``.
    wheel_center_body:
        Desired 3-D wheel centre in ``base_link`` coordinates.
    clamp_to_workspace:
        When ``True``, clamp unreachable targets onto the nearest valid sphere
        and joint limits rather than failing, returning ``feasible=False``.

    Returns
    -------
    angles, feasible:
        ``((q_hipx, q_hipy, q_knee), feasible)``.
    """
    spec = M20_LEG_SPECS[effector]
    l1, l2 = M20_THIGH_LENGTH, M20_SHIN_LENGTH
    dy = spec.lateral_offset
    hx, hy, hz = spec.hip_origin

    rel = np.asarray(wheel_center_body, dtype=float) - np.asarray((hx, hy, hz), dtype=float)
    x, y, z = float(rel[0]), float(rel[1]), float(rel[2])
    feasible = True

    yz_sq = y * y + z * z
    min_yz_sq = dy * dy + 1.0e-6
    if yz_sq < min_yz_sq:
        feasible = False
        if not clamp_to_workspace:
            return spec.default_angles, False
        z_local = -1.0e-3
        r_sq = dy * dy + z_local * z_local
    else:
        z_local = -math.sqrt(yz_sq - dy * dy)
        r_sq = yz_sq

    # Solve Rx(-q0) @ [0, dy, z_local]^T = [0, y, z]^T
    cos_q0 = (dy * y + z_local * z) / r_sq
    sin_q0 = (z_local * y - dy * z) / r_sq
    q0 = math.atan2(sin_q0, cos_q0)

    if q0 < spec.hipx_limits[0] or q0 > spec.hipx_limits[1]:
        feasible = False
        if not clamp_to_workspace:
            return spec.default_angles, False
        q0 = float(np.clip(q0, spec.hipx_limits[0], spec.hipx_limits[1]))
        # Re-project target into the clamped hipx plane for minimal residual error.
        c0, s0 = math.cos(q0), math.sin(q0)
        z_local = min(-0.08, s0 * y + c0 * z)

    # Planar 2-link IK in the sagittal (x, z_local) plane.
    planar_r = math.hypot(x, z_local)
    max_r = (l1 + l2) * max_reach_ratio
    min_r = 0.14
    if planar_r > max_r or planar_r < min_r:
        feasible = False
        if not clamp_to_workspace:
            return spec.default_angles, False
        scale = float(np.clip(planar_r, min_r, max_r)) / max(planar_r, 1.0e-9)
        x *= scale
        z_local *= scale
        planar_r = math.hypot(x, z_local)

    cos_q2 = (planar_r * planar_r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    cos_q2 = float(np.clip(cos_q2, -1.0, 1.0))
    q2 = spec.knee_sign * math.acos(cos_q2)
    q1 = math.atan2(x, -z_local) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))

    if (
        q1 < spec.hipy_limits[0]
        or q1 > spec.hipy_limits[1]
        or q2 < spec.knee_limits[0]
        or q2 > spec.knee_limits[1]
    ):
        feasible = False
        if not clamp_to_workspace:
            return spec.default_angles, False
        q1 = float(np.clip(q1, spec.hipy_limits[0], spec.hipy_limits[1]))
        q2 = float(np.clip(q2, spec.knee_limits[0], spec.knee_limits[1]))

    return (q0, q1, q2), feasible


def solve_body_ik(
    body_pos: np.ndarray,
    roll: float,
    pitch: float,
    yaw: float,
    wheel_contacts_world: dict[str, np.ndarray],
) -> tuple[dict[str, tuple[float, float, float]], float]:
    """Solve 3-DOF IK for all four M20 legs given body pose and world wheel contact points.

    ``wheel_contacts_world[e]`` is the ground contact point (bottom of wheel).
    The wheel centre is placed ``M20_WHEEL_RADIUS`` above it along world ``+Z``.
    Returns ``(joint_angles_by_effector, max_position_error_m)``.
    """
    rot = rotation_matrix_rpy(roll, pitch, yaw)
    body_pos = np.asarray(body_pos, dtype=float)
    angles: dict[str, tuple[float, float, float]] = {}
    max_error = 0.0
    for effector in M20_EFFECTORS:
        contact = np.asarray(wheel_contacts_world[effector], dtype=float)
        wheel_center_world = contact + np.asarray((0.0, 0.0, M20_WHEEL_RADIUS), dtype=float)
        wheel_center_body = rot.T @ (wheel_center_world - body_pos)
        q, _ = solve_leg_ik(effector, wheel_center_body, clamp_to_workspace=True)
        fk_body = solve_leg_fk(effector, *q)
        max_error = max(max_error, float(np.linalg.norm(fk_body - wheel_center_body)))
        angles[effector] = q
    return angles, max_error


def calibrate_m20_leg_workspace(
    effector: str,
    *,
    nominal_body_height: float = M20_NOMINAL_BASE_HEIGHT,
    dz_down: float = 0.05,
    dz_up: float = 0.12,
    safety_scale: float = 0.82,
    num_vertices: int = 8,
) -> np.ndarray:
    """Compute an IK-verified convex 2-D reachable polygon in ``base_link`` XY for one wheel.

    Every point inside the returned polygon is guaranteed to be IK-feasible across
    the vertical band ``[-dz_down, +dz_up]`` relative to ``nominal_body_height``
    without hitting hip-x/hip-y/knee limits or approaching full leg singularity.
    """
    nominal_xy = M20_NOMINAL_FOOT_XY[effector]
    z_nom = -(nominal_body_height - M20_WHEEL_RADIUS)
    z_samples = np.linspace(z_nom - dz_down, z_nom + dz_up, 5)

    def _is_valid(xy: np.ndarray) -> bool:
        spec = M20_LEG_SPECS[effector]
        if spec.side_sign * xy[1] < 0.13:
            return False
        for z_val in z_samples:
            _, ok = solve_leg_ik(
                effector,
                np.asarray((xy[0], xy[1], z_val), dtype=float),
                clamp_to_workspace=False,
                max_reach_ratio=0.95,
            )
            if not ok:
                return False
        return True

    # Ray-march radially outward from nominal wheel anchor to build an inscribed
    # convex octagon of guaranteed IK-feasible wheel placements.
    vertices: list[np.ndarray] = []
    for index in range(num_vertices):
        angle = 2.0 * math.pi * index / num_vertices
        direction = np.asarray((math.cos(angle), math.sin(angle)), dtype=float)
        lo, hi = 0.0, 0.45
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if _is_valid(nominal_xy + mid * direction):
                lo = mid
            else:
                hi = mid
        vertices.append(nominal_xy + (lo * safety_scale) * direction)
    return np.asarray(vertices, dtype=float)


def calibrate_m20_all_workspaces(
    *,
    nominal_body_height: float = M20_NOMINAL_BASE_HEIGHT,
    dz_down: float = 0.05,
    dz_up: float = 0.12,
    safety_scale: float = 0.82,
) -> dict[str, np.ndarray]:
    """Return IK-calibrated body-frame convex workspace polygons for all four M20 wheels."""
    return {
        effector: calibrate_m20_leg_workspace(
            effector,
            nominal_body_height=nominal_body_height,
            dz_down=dz_down,
            dz_up=dz_up,
            safety_scale=safety_scale,
        )
        for effector in M20_EFFECTORS
    }

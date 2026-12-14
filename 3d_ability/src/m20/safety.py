"""Screening rules for M20 simulation experiments only, not hardware ratings."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Screening:
    """Provisional experiment thresholds, with units in the field names."""

    joint_reserve_rad: float = .02
    rim_reserve_m: float = .010
    box_penetration_m: float = .001
    hfield_penetration_m: float = .015
    tracking_penetration_m: float = .005
    position_error_m: float = .05
    wheel_error_m: float = .05
    load_n: float = 1.
    support_loss_s: float = .050
    saturation_s: float = .050

    def report(self) -> dict:
        return asdict(self)


LIMITS = Screening()


def joint_margin(robot, q):
    """Smallest leg joint margin in radians, excluding continuous wheel spin."""
    legs = q[..., 7:].reshape(*q.shape[:-1], 4, 4)[..., :3]
    return float(np.minimum(legs - robot.limits[..., 0], robot.limits[..., 1] - legs).min())


def validate_reference(robot, ref) -> None:
    """Reject malformed arrays before indexing contacts or running the engine."""
    m = robot.model
    n = len(ref.time)
    shapes = dict(time=(n,), pose=(n, 6), feet=(n, 4, 3), contact=(n, 4),
                  q=(n, m.nq), dq=(n, m.nv), ddq=(n, m.nv))
    for key, shape in shapes.items():
        data = getattr(ref, key)
        if data.shape != shape or not np.isfinite(data).all():
            raise ValueError(f"invalid reference {key}")
    if (n < 2 or not np.isfinite(m.opt.timestep) or m.opt.timestep <= 0 or
            not np.allclose(ref.time, np.arange(n)*m.opt.timestep, rtol=0, atol=1e-9)):
        raise ValueError("reference clock does not match MuJoCo")
    if (ref.contact.dtype != np.bool_ or (ref.contact.sum(axis=1) < 3).any()
            or not ref.contact[[0, -1]].all()):
        raise ValueError("invalid reference contact schedule")
    if not np.allclose(np.linalg.norm(ref.q[:, 3:7], axis=1), 1., rtol=0, atol=1e-6):
        raise ValueError("invalid reference quaternion")


def reference_flags(audit: dict, *, is_pcd=False) -> list[str]:
    """Screen a complete geometric audit, including map and collision checks."""
    flags = []
    if not all(np.isfinite(v) for v in audit.values()):
        flags.append("nonfinite_audit")
    if audit["unsupported_points"] or audit["wheel_clearance_violations"]:
        flags.append("support_or_clearance")
    if audit["max_fk_error_m"] > 1e-5 or audit["min_reach_margin_m"] < 0:
        flags.append("IK")
    if audit["min_joint_limit_rad"] < LIMITS.joint_reserve_rad:
        flags.append("joint_reserve")
    pen = LIMITS.hfield_penetration_m if is_pcd else LIMITS.box_penetration_m
    if (audit["max_penetration_m"] > pen or audit["unwanted_samples"]
            or audit["swing_touch_samples"]):
        flags.append("collision")
    if audit["min_rim_com_margin_m"] < LIMITS.rim_reserve_m:
        flags.append("rim_reserve")
    return flags


@dataclass
class Monitor:
    """Consecutive time counters start on the first simulated sample."""

    under_three: int = 0
    saturated: int = 0

    def observe(self, load, saturated: bool, dt: float) -> str:
        """Return the first sustained tracking fault, resetting on recovery."""
        if not np.isfinite(load).all():
            return "nonfinite_load"
        self.under_three = self.under_three + 1 if (load > LIMITS.load_n).sum() < 3 else 0
        self.saturated = self.saturated + 1 if saturated else 0
        if self.under_three * dt >= LIMITS.support_loss_s:
            return "support_loss"
        if self.saturated * dt >= LIMITS.saturation_s:
            return "sustained_saturation"
        return ""


def assess_tracking(metrics: dict) -> list[str]:
    """A completed rollout can still fail screening. Keep all measured causes."""
    flags = []
    if not metrics["completed"]:
        flags.append(metrics["stop_reason"] or "incomplete")
    for key, value in metrics.items():
        if key != "stop_reason" and not np.isfinite(value).all():
            flags.append("nonfinite_" + key)
    if metrics["min_joint_limit_rad"] < LIMITS.joint_reserve_rad:
        flags.append("joint_reserve")
    if metrics["max_position_m"] > LIMITS.position_error_m:
        flags.append("position_error")
    if metrics["max_wheel_error_m"] > LIMITS.wheel_error_m:
        flags.append("wheel_error")
    if metrics["max_penetration_m"] > LIMITS.tracking_penetration_m:
        flags.append("penetration")
    if metrics["unwanted_samples"]:
        flags.append("unexpected_contact")
    if metrics["saturation_samples"]:
        flags.append("saturation")
    if metrics["longest_under_three_s"] >= LIMITS.support_loss_s:
        flags.append("support_loss")
    return list(dict.fromkeys(flags))

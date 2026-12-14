"""Round 3B: Moving-entry transition experiment (speed, observation distance, leg config, friction).

Robot accelerates from rest to cruising speed v0 in MuJoCo, then at observation distance d_obs
before the 9 cm ridge captures the LIVE MuJoCo state (q_live, dq_live) and switches into either:
  - moving_bypass: continuous-velocity rolling bypass (no stop)
  - brake_to_lift: smooth braking from v0 to stop, then ContactSearch + adaptive spline lift

Sweeps v0 in {0.10, 0.18, 0.25} m/s, initial leg config (nominal vs -6 cm shortened), and
friction mu in {1.0, 0.4}. Compares predicted latest trigger distance vs actual MuJoCo-passing
trigger distance under m20/safety.py, and reports planning P50/P95.
"""

from pathlib import Path
from time import perf_counter
import json
import sys
import mujoco as mj
import numpy as np
from scipy.integrate import cumulative_trapezoid

from m20.model import M20, load_model
from m20.safety import LIMITS, joint_margin
from m20.scenes import scene
from m20.simulation import Reference, audit_reference, timed_reference, track, tracking_metrics
from m20.spline import Settings, optimize
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner

SCRIPTS_DIR = Path("/home/jiang/my_ws/go2/3d_ability/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from probe_rolling_turn import check_rim, rolling_reference  # noqa: E402

MJCF = Path("/home/jiang/my_ws/M20_rl_training/deep_robotics_model/M20/mjcf/M20.xml")
OUT_DIR = Path("/home/jiang/my_ws/go2/3d_ability/simulation_runs/round3_20261213/3B_moving_switch")

X_INIT = -1.65
GOAL_X = 1.00
A_BRAKE = 0.45  # m/s^2 smooth deceleration before lift
COMPRESSION = 0.06


def smooth7(u):
    return u**4 * (35.0 + u * (-84.0 + u * (70.0 - 20.0 * u)))


def smooth7_deriv(u):
    return 140.0 * u**3 * (1.0 - u) ** 3


def set_friction(robot, mu: float):
    """Apply friction mu to both wheels and all terrain geoms (MuJoCo uses max of pair)."""
    robot.model.geom_friction[:, 0] = mu


def fix_moving_endpoints(robot, ref):
    """Replace zeroed endpoint dq[0]/dq[-1] with one-sided differences to avoid Dirac ddq spikes."""
    m = robot.model
    dt = m.opt.timestep
    dq = ref.dq.copy()
    mj.mj_differentiatePos(m, dq[0], dt, ref.q[0], ref.q[1])
    mj.mj_differentiatePos(m, dq[-1], dt, ref.q[-2], ref.q[-1])
    ddq = np.gradient(dq, dt, axis=0)
    return Reference(ref.time, ref.pose, ref.feet, ref.contact, ref.q, dq, ddq)


def run_approach_to_trigger(robot, v0: float, x_trig: float, initial_delta: float = 0.0):
    """Roll in MuJoCo from X_INIT accelerating smoothly to v0 until reaching x_trig; return live (q, dq)."""
    dt = robot.model.opt.timestep
    t_acc = 0.45
    d_acc = 0.5 * v0 * t_acc
    d_cruise = (x_trig - X_INIT) - d_acc
    if d_cruise < 0.02:
        raise ValueError("x_trig too close to X_INIT")
    t_cruise = d_cruise / max(v0, 1e-4)
    t_total = t_acc + t_cruise
    t = np.arange(int(round(t_total / dt)) + 1) * dt
    # Quintic ramp in velocity from 0 -> v0 over t_acc, then constant v0
    u = np.clip(t / t_acc, 0.0, 1.0)
    vx = np.where(t < t_acc, v0 * (u**3 * (10.0 - 15.0 * u + 6.0 * u**2)), v0)
    x = X_INIT + cumulative_trapezoid(vx, x=t, initial=0.0)
    nominal = robot.hips[0, 0]
    half = np.full_like(x, nominal + initial_delta)
    yaw = np.zeros_like(x)
    xy = np.c_[x, np.zeros_like(x)]
    travel = x - x[0]
    ref = fix_moving_endpoints(robot, rolling_reference(robot, half, yaw, xy=xy, travel=travel))
    ref.q[:, 10::4] += (initial_delta * np.sign(robot.hips[:, 0]) / robot.radius)
    out = track(robot, ref)
    m = tracking_metrics(robot, ref, out)
    if not m["completed"]:
        raise RuntimeError(f"approach failed: {m['stop_reason']}")
    return out["q"][-1].copy(), out["dq"][-1].copy(), float(x[-1])


def plan_moving_bypass(robot, atlas, x_start: float, v0: float, initial_delta: float = 0.0):
    """Plan continuous-velocity moving bypass from (x_start, 0, v0) around ridge at (0, 0.225)."""
    dt = robot.model.opt.timestep
    nominal = robot.hips[0, 0]
    cfg = Settings()
    cands = []
    for gate in (0.16, 0.22, 0.28, 0.34):
        for offset in (-0.15, -0.16):
            if -gate <= x_start + 0.08:
                continue
            grid = np.linspace(x_start, GOAL_X, 2001)
            span = np.where(grid < 0.0, -gate - x_start, GOAL_X - gate)
            u = np.clip((np.abs(grid) - gate) / np.maximum(span, 1e-4), 0.0, 1.0)
            y_g = offset * (smooth7(u) - 1.0)
            slope = offset * smooth7_deriv(u) * np.sign(grid) / np.maximum(span, 1e-4)
            yaw_g = np.arctan(slope)
            v_yaw = cfg.yaw_rate / np.maximum(np.abs(np.gradient(yaw_g, grid)), 1e-4)
            v_cap = np.minimum(cfg.roll_speed, v_yaw)
            v_prof = np.minimum(v_cap, np.maximum(v0, cfg.roll_speed * 0.9))
            w_start = np.clip((grid - x_start) / 0.08, 0.0, 1.0)
            v_prof = (1.0 - w_start) * v0 + w_start * v_prof
            d_rem = np.maximum(GOAL_X - grid, 0.0)
            v_stop = np.sqrt(np.maximum(2.0 * A_BRAKE * d_rem, 0.002**2))
            v_prof = np.minimum(v_prof, v_stop)
            pace = 1.0 / np.maximum(v_prof * np.cos(yaw_g), 0.01)
            t_grid = cumulative_trapezoid(pace, x=grid, initial=0.0)
            t = np.arange(int(round(t_grid[-1] / dt)) + 1) * dt
            x = np.interp(t, t_grid, grid)
            hold = round(0.25 / dt)
            x = np.pad(x, (0, hold), mode="edge")
            span_x = np.where(x < 0.0, -gate - x_start, GOAL_X - gate)
            u_x = np.clip((np.abs(x) - gate) / np.maximum(span_x, 1e-4), 0.0, 1.0)
            y = offset * (smooth7(u_x) - 1.0)
            yaw = np.arctan(offset * smooth7_deriv(u_x) * np.sign(x) / np.maximum(span_x, 1e-4))
            half = np.full_like(x, nominal + initial_delta)
            travel = cumulative_trapezoid(1.0 / np.cos(yaw), x=x, initial=0.0)
            try:
                ref = fix_moving_endpoints(robot, rolling_reference(robot, half, yaw, xy=np.c_[x, y], travel=travel))
                if joint_margin(robot, ref.q) < LIMITS.joint_reserve_rad:
                    continue
                if not atlas.wheel_ok(ref.feet).all():
                    continue
                cands.append((float(ref.time[-1]), gate, offset, ref))
            except ValueError:
                continue
    for _, gate, offset, ref in sorted(cands, key=lambda c: c[0]):
        try:
            check_rim(robot, ref)
        except ValueError:
            continue
        flags, aud = audit_reference(robot, atlas, ref)
        if not flags:
            return (ref, flags, aud, dict(gate_m=gate, offset_m=offset))
    return None


def plan_brake_to_lift(robot, planner, x_start: float, v0: float, initial_delta: float = 0.0):
    """Smoothly brake from (x_start, v0) to stop at x_stop, then run ContactSearch + adaptive spline lift."""
    dt = robot.model.opt.timestep
    t_brake = max(v0 / A_BRAKE, 0.15)
    d_brake = 0.5 * v0 * t_brake
    x_stop = x_start + d_brake
    # Plan static lift from x_stop to GOAL_X
    try:
        guide = planner.plan((x_stop, 0.0, 0.0), (GOAL_X, 0.0, 0.0), smooth=False)
        if abs(initial_delta) > 1e-9:
            first = guide["samples"][0]
            pre = []
            for delta in np.linspace(initial_delta, 0.0, 7)[:-1]:
                feet = np.array(first["feet"])
                feet[:, 0] += delta * np.sign(robot.hips[:, 0])
                pre.append(dict(first, feet=feet.tolist()))
            guide["samples"] = pre + guide["samples"]
        lift_ref = timed_reference(robot, optimize(robot, guide, atlas=planner.atlas), hold=0.15)
    except Exception as exc:
        return None, [f"lift_plan:{exc}"], {}, dict(x_stop=x_stop)

    # Prepend smooth braking segment from (x_start, v0) -> (x_stop, 0)
    n_b = int(round(t_brake / dt))
    tb = np.arange(n_b) * dt
    u = tb / t_brake
    # Smooth deceleration: v(0)=v0, v(1)=0, integral = 0.5*v0*t_brake
    vb = v0 * (1.0 - (u**3 * (10.0 - 15.0 * u + 6.0 * u**2)))
    xb = x_start + cumulative_trapezoid(vb, x=tb, initial=0.0)
    # Match exact x_stop at junction
    scale = (x_stop - x_start) / max(xb[-1] - x_start, 1e-6)
    xb = x_start + (xb - x_start) * scale
    nominal = robot.hips[0, 0]
    half_b = np.full_like(xb, nominal + initial_delta)
    brake_ref = fix_moving_endpoints(
        robot,
        rolling_reference(robot, half_b, np.zeros_like(xb), xy=np.c_[xb, np.zeros_like(xb)], travel=xb - xb[0]),
    )
    brake_ref.q[:, 10::4] += (initial_delta * np.sign(robot.hips[:, 0]) / robot.radius)

    # Stitch brake_ref + lift_ref with continuous wheel spin
    q_lift = lift_ref.q.copy()
    q_lift[:, 10::4] += (brake_ref.q[-1, 10::4] - q_lift[0, 10::4])
    q = np.vstack((brake_ref.q, q_lift))
    dq = np.vstack((brake_ref.dq, lift_ref.dq))
    ddq = np.vstack((brake_ref.ddq, lift_ref.ddq))
    pose = np.vstack((brake_ref.pose, lift_ref.pose))
    feet = np.vstack((brake_ref.feet, lift_ref.feet))
    contact = np.vstack((brake_ref.contact, lift_ref.contact))
    full_ref = Reference(np.arange(len(q)) * dt, pose, feet, contact, q, dq, ddq)
    flags, aud = audit_reference(robot, planner.atlas, full_ref)
    return (full_ref if not flags else None), flags, aud, dict(x_stop=round(x_stop, 3), d_brake=round(d_brake, 3))


def track_from_live(robot, ref, q_live, dq_live):
    """Align continuous wheel spin to live state and execute MuJoCo closed-loop tracking."""
    ref_a = Reference(ref.time, ref.pose, ref.feet, ref.contact, ref.q.copy(), ref.dq, ref.ddq)
    ref_a.q[:, 10::4] += (q_live[10::4] - ref.q[0, 10::4])
    out = track(robot, ref_a, initial_state=(q_live, dq_live))
    met = tracking_metrics(robot, ref_a, out)
    return met


def run_condition(label, v0, initial_delta, mu, distances):
    w = scene("ridge")
    robot = M20(load_model(MJCF, w.boxes))
    set_friction(robot, mu)
    mapping = PiecewiseQuadricMap().build(w.points)
    planner = Planner(mapping)

    # Measure planning latency (3 samples on mid distance for P50/P95)
    bp_times, lift_times = [], []
    for _ in range(3):
        t0 = perf_counter()
        plan_moving_bypass(robot, planner.atlas, -0.85, v0, initial_delta)
        bp_times.append(1000.0 * (perf_counter() - t0))
        t0 = perf_counter()
        plan_brake_to_lift(robot, planner, -0.85, v0, initial_delta)
        lift_times.append(1000.0 * (perf_counter() - t0))
    bp_p50, bp_p95 = float(np.percentile(bp_times, 50)), float(np.percentile(bp_times, 95))
    lift_p50, lift_p95 = float(np.percentile(lift_times, 50)), float(np.percentile(lift_times, 95))

    # Analytical prediction of latest feasible trigger distance
    d_brake_pred = 0.5 * v0 * max(v0 / A_BRAKE, 0.15)
    # Static minimum stop distance before ridge for ContactSearch lift is ~0.46 m
    d_pred_lift = round(0.46 + d_brake_pred + v0 * (lift_p95 / 1000.0), 3)
    # Static minimum start distance for bypass is ~0.73 m (nominal) or ~0.62 m (shortened -6cm)
    d_static_bp = 0.62 if initial_delta < -0.01 else 0.73
    d_pred_bypass = round(d_static_bp + v0 * (bp_p95 / 1000.0), 3)

    rows = []
    for d_obs in distances:
        x_trig = -d_obs
        q_live, dq_live, x_act = run_approach_to_trigger(robot, v0, x_trig, initial_delta)
        v_live = float(dq_live[0])

        # Try moving bypass
        bp = plan_moving_bypass(robot, planner.atlas, x_act, v_live, initial_delta)
        if bp is None:
            bp_rec = dict(status="ref_rejected", passed=False)
        else:
            met = track_from_live(robot, bp[0], q_live, dq_live)
            bp_rec = dict(
                status=("passed" if met["passed"] else ("aborted" if not met["completed"] else "tracking_rejected")),
                passed=bool(met["passed"]),
                duration_s=round(float(bp[0].time[-1]), 3),
                rms_mm=round(met["rms_position_m"] * 1e3, 2),
                wheel_err_mm=round(met["max_wheel_error_m"] * 1e3, 2),
                longest_u3_ms=round(met["longest_under_three_s"] * 1e3, 1),
                flags=met["tracking_flags"],
            )

        # Try brake-to-lift
        lref, lflags, _, lmeta = plan_brake_to_lift(robot, planner, x_act, v_live, initial_delta)
        if lref is None:
            lift_rec = dict(status="ref_rejected", passed=False, flags=lflags, **lmeta)
        else:
            met = track_from_live(robot, lref, q_live, dq_live)
            lift_rec = dict(
                status=("passed" if met["passed"] else ("aborted" if not met["completed"] else "tracking_rejected")),
                passed=bool(met["passed"]),
                duration_s=round(float(lref.time[-1]), 3),
                rms_mm=round(met["rms_position_m"] * 1e3, 2),
                wheel_err_mm=round(met["max_wheel_error_m"] * 1e3, 2),
                longest_u3_ms=round(met["longest_under_three_s"] * 1e3, 1),
                flags=met["tracking_flags"],
                **lmeta,
            )

        rows.append(dict(d_obs_m=d_obs, v_live_m_s=round(v_live, 3), bypass=bp_rec, brake_lift=lift_rec))

    actual_min_bp = min((r["d_obs_m"] for r in rows if r["bypass"]["passed"]), default=None)
    actual_min_lift = min((r["d_obs_m"] for r in rows if r["brake_lift"]["passed"]), default=None)
    return dict(
        condition=label,
        v0_m_s=v0,
        initial_delta_m=initial_delta,
        mu=mu,
        plan_ms=dict(bypass_p50=round(bp_p50, 1), bypass_p95=round(bp_p95, 1),
                     lift_p50=round(lift_p50, 1), lift_p95=round(lift_p95, 1)),
        predicted_min_d_m=dict(bypass=d_pred_bypass, brake_lift=d_pred_lift),
        actual_min_d_m=dict(bypass=actual_min_bp, brake_lift=actual_min_lift),
        pred_error_mm=dict(
            bypass=(round((d_pred_bypass - actual_min_bp) * 1e3, 1) if actual_min_bp is not None else None),
            brake_lift=(round((d_pred_lift - actual_min_lift) * 1e3, 1) if actual_min_lift is not None else None),
        ),
        trials=rows,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    distances = [1.05, 0.90, 0.80, 0.72, 0.65, 0.58, 0.50]
    conditions = [
        ("v0.10_nom_mu1.0", 0.10, 0.0, 1.0),
        ("v0.18_nom_mu1.0", 0.18, 0.0, 1.0),
        ("v0.25_nom_mu1.0", 0.25, 0.0, 1.0),
        ("v0.18_short6_mu1.0", 0.18, -COMPRESSION, 1.0),
        ("v0.18_nom_mu0.4", 0.18, 0.0, 0.4),
    ]
    results = []
    print("=== 3B Moving-Entry Transition Sweep (Live MuJoCo State Handoff, safety.py Screened) ===")
    for label, v0, delta, mu in conditions:
        r = run_condition(label, v0, delta, mu, distances)
        results.append(r)
        print(f"\n[{label}] bypass_P95={r['plan_ms']['bypass_p95']}ms | lift_P95={r['plan_ms']['lift_p95']}ms | "
              f"min_d bypass pred={r['predicted_min_d_m']['bypass']}m vs act={r['actual_min_d_m']['bypass']}m | "
              f"lift pred={r['predicted_min_d_m']['brake_lift']}m vs act={r['actual_min_d_m']['brake_lift']}m", flush=True)
        for t in r["trials"]:
            bp, lf = t["bypass"], t["brake_lift"]
            print(f"  d={t['d_obs_m']:.2f}m (v={t['v_live_m_s']:.2f}) | "
                  f"bypass={bp['status']:17s} (t={bp.get('duration_s','-')},w={bp.get('wheel_err_mm','-')}) | "
                  f"lift={lf['status']:17s} (t={lf.get('duration_s','-')},w={lf.get('wheel_err_mm','-')},u3={lf.get('longest_u3_ms','-')})")

    (OUT_DIR / "results_3b.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

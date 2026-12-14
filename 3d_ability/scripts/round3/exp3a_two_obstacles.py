"""Round 3A: Two consecutive obstacles — minimal falsification test of exit-aware planning.

Obstacle 1 sits at (0, +0.225 * mirror), allowing either fast rolling bypass to y_exit = -0.15 * mirror
or slower straight wheel-lift staying at y_exit = 0.0.
Obstacle 2 sits in the bypass exit lane at (x_mid + d_gap, +0.077 * mirror) across 3 fixed spacings
(near, mid, far) x 2 mirrors (+1, -1), plus a no-obstacle-2 control.

All strategies share the exact same finite action library (A1, A2), controller, and safety.py gates.
Segment 2 starts from Segment 1's ACTUAL MuJoCo end state (q_end, dq_end) — never reset to nominal.
"""

from pathlib import Path
from time import perf_counter
import json
import numpy as np
from scipy.integrate import cumulative_trapezoid

from m20.model import M20, load_model
from m20.safety import LIMITS, joint_margin
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import Settings, optimize
from quadric_map import MapConfig, PiecewiseQuadricMap
from quadric_map.route import Planner
from quadric_map.scenes import xy_grid
from quadric_map.stance import Atlas
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from probe_rolling_turn import check_rim, rolling_reference  # noqa: E402

MJCF = Path("/home/jiang/my_ws/M20_rl_training/deep_robotics_model/M20/mjcf/M20.xml")
OUT_DIR = Path("/home/jiang/my_ws/go2/3d_ability/simulation_runs/round3_20261213/3A_two_obstacles")

START_X = -0.80
X_MID = 0.46
COMPRESSION = 0.06
PREPARE_S = 0.60


def smooth5(u):
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def smooth7(u):
    return u**4 * (35.0 + u * (-84.0 + u * (70.0 - 20.0 * u)))


def smooth7_deriv(u):
    return 140.0 * u**3 * (1.0 - u) ** 3


def build_two_obstacle_scene(mirror: int, d_gap: float | None, *, second_y_m=.077):
    """Build matched point cloud and MuJoCo boxes for Obstacle 1 (+ optional Obstacle 2)."""
    floor_xy = xy_grid((-1.8, 3.2, -1.5, 1.5), 0.03)
    parts = [np.column_stack((floor_xy, np.zeros(len(floor_xy))))]
    boxes = []

    # Obstacle 1: 4 x 5 x 9 cm box under FL/RL (mirror=+1) or FR/RR (mirror=-1)
    y1 = 0.225 * mirror
    b1_xy = xy_grid((-0.02, 0.02, y1 - 0.025, y1 + 0.025), 0.01)
    parts.append(np.column_stack((b1_xy, np.full(len(b1_xy), 0.09))))
    boxes.append(([0.0, y1, 0.045], [0.02, 0.025, 0.045]))

    if d_gap is not None:
        # Obstacle 2: 4 x 5 x 9 cm box directly on the bypass-lane wheel track y_obs2 = +0.077 * mirror
        # (-0.15 + 0.227 = +0.077), which is completely straddled (15 cm clear) when robot is at y = 0.0!
        x2 = X_MID + d_gap
        y2 = second_y_m * mirror
        b2_xy = xy_grid((x2 - 0.02, x2 + 0.02, y2 - 0.025, y2 + 0.025), 0.01)
        parts.append(np.column_stack((b2_xy, np.full(len(b2_xy), 0.09))))
        boxes.append(([x2, y2, 0.045], [0.02, 0.025, 0.045]))

    return np.vstack(parts), boxes


def lane_change_reference(robot, x0, x1, y0, y1, x_shift_start, x_shift_end,
                          initial_delta=0.0, approach_delta=0.0, exit_delta=0.0, hold_s=0.25):
    """Smooth nonholonomic-rolling lane change from (x0, y0) to (x1, y1) with optional wheelbase compression."""
    dt = robot.model.opt.timestep
    grid = np.linspace(x0, x1, 4001)
    span = max(x_shift_end - x_shift_start, 1e-4)
    u = np.clip((grid - x_shift_start) / span, 0.0, 1.0)
    dy_dx = (y1 - y0) * smooth7_deriv(u) / span
    yaw = np.arctan(dy_dx)
    cfg = Settings()
    pace = np.hypot(1.0 / (cfg.roll_speed * np.cos(yaw)), np.gradient(yaw, grid) / cfg.yaw_rate)
    schedule = cumulative_trapezoid(pace, x=grid, initial=0.0)
    ramp = 0.40
    t_move = np.arange(round((schedule[-1] + ramp) / dt) + 1) * dt
    s = np.minimum(t_move, t_move[-1] - t_move)
    ur = np.clip(s / ramp, 0.0, 1.0)
    clock = np.where(s >= ramp, s - 0.5 * ramp, ramp * ur**3 * (1.0 - 0.5 * ur))
    clock = np.where(t_move > t_move[-1] / 2.0, t_move[-1] - ramp - clock, clock)
    x = np.interp(clock * schedule[-1] / max(t_move[-1] - ramp, 1e-6), schedule, grid)

    nominal = robot.hips[0, 0]
    u_x = np.clip((x - x_shift_start) / span, 0.0, 1.0)
    y = y0 + (y1 - y0) * smooth7(u_x)
    yaw_t = np.arctan((y1 - y0) * smooth7_deriv(u_x) / span)

    # Wheelbase transition: hold approach_delta during lane change, blend to exit_delta on final straight
    u_exit = np.clip((x - x_shift_end) / max(x1 - x_shift_end, 0.08), 0.0, 1.0)
    half = nominal + approach_delta + (exit_delta - approach_delta) * smooth5(u_exit)

    if abs(initial_delta - approach_delta) > 1e-9:
        prep = np.linspace(0.0, 1.0, round(PREPARE_S / dt), endpoint=False)
        half = np.r_[nominal + initial_delta + (approach_delta - initial_delta) * smooth5(prep), half]
        x = np.r_[np.full_like(prep, x0), x]
        y = np.r_[np.full_like(prep, y0), y]
        yaw_t = np.r_[np.zeros_like(prep), yaw_t]

    hold = round(hold_s / dt)
    x, y, yaw_t, half = (np.pad(v, hold, mode="edge") for v in (x, y, yaw_t, half))
    travel = cumulative_trapezoid(1.0 / np.cos(yaw_t), x=x, initial=0.0)
    ref = rolling_reference(robot, half, yaw_t, xy=np.c_[x, y], travel=travel)
    ref.q[:, 10::4] += (initial_delta * np.sign(robot.hips[:, 0]) / robot.radius)
    return ref


def lift_reference(robot, planner, x0, y0, x1, y1, initial_delta=0.0):
    """Straight-line ContactSearch + adaptive B-spline transfer from (x0, y0, 0) to (x1, y1, 0)."""
    guide = planner.plan((x0, y0, 0.0), (x1, y1, 0.0), smooth=False)
    if abs(initial_delta) > 1e-9:
        first = guide["samples"][0]
        pre = []
        for delta in np.linspace(initial_delta, 0.0, 7)[:-1]:
            feet = np.array(first["feet"])
            feet[:, 0] += delta * np.sign(robot.hips[:, 0])
            pre.append(dict(first, feet=feet.tolist()))
        guide["samples"] = pre + guide["samples"]
    return timed_reference(robot, optimize(robot, guide, atlas=planner.atlas), hold=0.25)


def screen_reference(robot, atlas, ref, is_rolling=False):
    """Full reference screening under m20/safety.py (+ rim speed check for rolling curves)."""
    if is_rolling:
        try:
            check_rim(robot, ref)
        except ValueError as exc:
            return [f"rim:{exc}"], {}
    return audit_reference(robot, atlas, ref)


def generate_seg1_candidates(robot, planner, mirror):
    """Finite Segment 1 action library from (START_X, 0, 0) to x = X_MID."""
    atlas = planner.atlas
    y_lane = -0.15 * mirror
    candidates = {}

    # 1) bypass_lane: fast rolling lane change to y_lane (stays at y_lane at X_MID)
    best_bp = None
    for x_end in (-0.30, -0.22, -0.16, -0.10):
        try:
            ref = lane_change_reference(robot, START_X, X_MID, 0.0, y_lane, START_X + 0.02, x_end,
                                        initial_delta=0.0, approach_delta=0.0, exit_delta=0.0)
            flags, aud = screen_reference(robot, atlas, ref, is_rolling=True)
            if not flags and (best_bp is None or ref.time[-1] < best_bp[0].time[-1]):
                best_bp = (ref, flags, aud, dict(y_exit=y_lane, delta_exit=0.0, x_end=x_end))
        except ValueError:
            continue
    candidates["bypass_lane"] = best_bp

    # 2) prepare_bypass_lane: shorten wheelbase -6cm, lane change to y_lane, keep -6cm at exit
    best_pbp = None
    for x_end in (-0.30, -0.22, -0.16, -0.10):
        try:
            ref = lane_change_reference(robot, START_X, X_MID, 0.0, y_lane, START_X + 0.02, x_end,
                                        initial_delta=0.0, approach_delta=-COMPRESSION, exit_delta=-COMPRESSION)
            flags, aud = screen_reference(robot, atlas, ref, is_rolling=True)
            if not flags and (best_pbp is None or ref.time[-1] < best_pbp[0].time[-1]):
                best_pbp = (ref, flags, aud, dict(y_exit=y_lane, delta_exit=-COMPRESSION, x_end=x_end))
        except ValueError:
            continue
    candidates["prepare_bypass_lane"] = best_pbp

    # 3) lift_straight: straight ContactSearch lift over Obstacle 1, exiting cleanly at y_exit = 0.0
    try:
        ref = lift_reference(robot, planner, START_X, 0.0, X_MID, 0.0, initial_delta=0.0)
        flags, aud = screen_reference(robot, atlas, ref, is_rolling=False)
        candidates["lift_straight"] = (ref, flags, aud, dict(y_exit=0.0, delta_exit=0.0)) if not flags else None
    except Exception:
        candidates["lift_straight"] = None

    return candidates


def generate_seg2_candidates(robot, planner, mirror, y_entry, delta_entry, x_obs2, goal_x):
    """Finite Segment 2 action library from (X_MID, y_entry, delta_entry) to (goal_x, 0.0, 0.0)."""
    atlas = planner.atlas
    candidates = {}

    # 1) roll_straight / lane_return: rolling directly to (goal_x, 0.0, 0.0)
    best_roll = None
    if abs(y_entry) < 1e-6:
        try:
            ref = lane_change_reference(robot, X_MID, goal_x, 0.0, 0.0, X_MID, X_MID + 0.1,
                                        initial_delta=delta_entry, approach_delta=delta_entry, exit_delta=0.0)
            flags, aud = screen_reference(robot, atlas, ref, is_rolling=True)
            if not flags:
                best_roll = (ref, flags, aud, dict(kind="roll_straight"))
        except ValueError:
            pass
    else:
        # Try returning from y_entry to y=0.0 BEFORE obstacle 2 (if x_obs2 present) or smoothly to goal_x
        shift_ends = ([x_obs2 - g for g in (0.36, 0.30, 0.24, 0.18, 0.14)]
                      if x_obs2 is not None else [X_MID + 0.55, X_MID + 0.75])
        for x_end in shift_ends:
            if x_end <= X_MID + 0.12:
                continue
            for app_d in (delta_entry, -COMPRESSION):
                try:
                    ref = lane_change_reference(robot, X_MID, goal_x, y_entry, 0.0, X_MID + 0.02, x_end,
                                                initial_delta=delta_entry, approach_delta=app_d, exit_delta=0.0)
                    flags, aud = screen_reference(robot, atlas, ref, is_rolling=True)
                    if not flags and (best_roll is None or ref.time[-1] < best_roll[0].time[-1]):
                        kind = "bypass_return" if app_d == delta_entry else "prepare_bypass_return"
                        best_roll = (ref, flags, aud, dict(kind=kind, x_end=x_end))
                except ValueError:
                    continue
    candidates["roll_or_bypass_2"] = best_roll

    # 2) lift_over_2: if on y_entry != 0, lift straight over obstacle 2 on y_entry then return?
    # Keep action library clean: ContactSearch straight from (X_MID, y_entry) to (goal_x, y_entry) if y_entry != 0
    # (note: if x_obs2 is too close to X_MID, even ContactSearch fails because start stance hits obstacle 2!).
    best_lift = None
    try:
        ref = lift_reference(robot, planner, X_MID, y_entry, goal_x, y_entry, initial_delta=delta_entry)
        flags, aud = screen_reference(robot, atlas, ref, is_rolling=False)
        if not flags:
            best_lift = (ref, flags, aud, dict(kind="lift_over_2", y_final=y_entry))
    except Exception:
        pass
    candidates["lift_over_2"] = best_lift

    return candidates


def rollout_pair(robot, ref1, ref2):
    """Run Segment 1 in MuJoCo, hand off ACTUAL end state (q, dq) to Segment 2 (NO reset!)."""
    out1 = track(robot, ref1)
    m1 = tracking_metrics(robot, ref1, out1)
    if not m1["passed"]:
        return dict(
            seg1_passed=False, seg2_passed=False, full_passed=False,
            seg1_status=("aborted" if not m1["completed"] else "tracking_rejected"),
            seg2_status="not_run",
            seg1_metrics=m1, seg2_metrics=None,
            total_duration_s=round(float(ref1.time[-1] + ref2.time[-1]), 3),
        )
    # Align continuous wheel spin reference of ref2 to actual wheel angles at end of seg1
    q1_end = out1["q"][-1].copy()
    dq1_end = out1["dq"][-1].copy()
    ref2_aligned = type(ref2)(
        ref2.time, ref2.pose, ref2.feet, ref2.contact,
        ref2.q.copy(), ref2.dq, ref2.ddq,
    )
    spin_shift = q1_end[10::4] - ref2.q[0, 10::4]
    ref2_aligned.q[:, 10::4] += spin_shift

    out2 = track(robot, ref2_aligned, initial_state=(q1_end, dq1_end))
    m2 = tracking_metrics(robot, ref2_aligned, out2)
    return dict(
        seg1_passed=True,
        seg2_passed=bool(m2["passed"]),
        full_passed=bool(m2["passed"]),
        seg1_status="passed",
        seg2_status=("aborted" if not m2["completed"] else ("passed" if m2["passed"] else "tracking_rejected")),
        seg1_metrics=dict(
            rms_mm=round(m1["rms_position_m"] * 1e3, 2),
            wheel_err_mm=round(m1["max_wheel_error_m"] * 1e3, 2),
            longest_u3_ms=round(m1["longest_under_three_s"] * 1e3, 1),
            min_joint_rad=round(m1["min_joint_limit_rad"], 4),
            flags=m1["tracking_flags"],
        ),
        seg2_metrics=dict(
            rms_mm=round(m2["rms_position_m"] * 1e3, 2),
            wheel_err_mm=round(m2["max_wheel_error_m"] * 1e3, 2),
            longest_u3_ms=round(m2["longest_under_three_s"] * 1e3, 1),
            min_joint_rad=round(m2["min_joint_limit_rad"], 4),
            flags=m2["tracking_flags"],
        ),
        handoff_pos_err_mm=round(float(np.linalg.norm(q1_end[:3] - ref2.q[0, :3]) * 1e3), 2),
        total_duration_s=round(float(ref1.time[-1] + ref2.time[-1]), 3),
    )


def run_case(label, mirror, d_gap):
    pts, boxes = build_two_obstacle_scene(mirror, d_gap)
    robot = M20(load_model(MJCF, boxes))
    mapping = PiecewiseQuadricMap(MapConfig(window_xy=(4.8, 3.0))).build(pts, center=(0.6, 0.0, 0.0))
    planner = Planner(mapping)
    x_obs2 = (X_MID + d_gap) if d_gap is not None else None
    goal_x = (x_obs2 + 0.85) if x_obs2 is not None else (X_MID + 0.90)

    t0 = perf_counter()
    seg1_cands = generate_seg1_candidates(robot, planner, mirror)
    t_seg1_ms = 1000.0 * (perf_counter() - t0)

    # Evaluate all feasible (a1, a2) reference pairs in the finite library
    t1 = perf_counter()
    seg2_by_a1 = {}
    all_pairs = []
    for a1_name, c1 in seg1_cands.items():
        if c1 is None:
            seg2_by_a1[a1_name] = {}
            continue
        ref1, _, aud1, meta1 = c1
        c2_map = generate_seg2_candidates(robot, planner, mirror, meta1["y_exit"], meta1["delta_exit"], x_obs2, goal_x)
        seg2_by_a1[a1_name] = c2_map
        for a2_name, c2 in c2_map.items():
            if c2 is not None:
                ref2, _, aud2, meta2 = c2
                all_pairs.append((float(ref1.time[-1] + ref2.time[-1]), a1_name, a2_name, ref1, ref2, aud1, aud2))
    t_seg2_all_ms = 1000.0 * (perf_counter() - t1)

    # Strategy 1: local_greedy — pick fastest passing Segment 1 action ONLY, then try Segment 2
    feasible_s1 = [(c[0].time[-1], name, c) for name, c in seg1_cands.items() if c is not None]
    feasible_s1.sort(key=lambda x: x[0])
    greedy_a1 = feasible_s1[0][1] if feasible_s1 else None
    greedy_ref1 = feasible_s1[0][2][0] if feasible_s1 else None
    greedy_s2_opts = [(c2[0].time[-1], a2n, c2[0]) for a2n, c2 in seg2_by_a1.get(greedy_a1, {}).items() if c2 is not None]
    greedy_s2_opts.sort(key=lambda x: x[0])

    if greedy_a1 is None:
        greedy_res = dict(selected=None, status="seg1_no_candidate", seg1_ok_seg2_dead=False, full_passed=False)
    elif not greedy_s2_opts:
        # Verify seg1 actually passes MuJoCo, while seg2 has NO compatible exit!
        out1 = track(robot, greedy_ref1)
        m1 = tracking_metrics(robot, greedy_ref1, out1)
        greedy_res = dict(
            selected=(greedy_a1, None),
            status="seg1_ok_seg2_no_exit",
            seg1_passed=bool(m1["passed"]),
            seg1_ok_seg2_dead=bool(m1["passed"]),
            full_passed=False,
            seg1_duration_s=round(float(greedy_ref1.time[-1]), 3),
        )
    else:
        _, g_a2, g_ref2 = greedy_s2_opts[0]
        ro = rollout_pair(robot, greedy_ref1, g_ref2)
        greedy_res = dict(
            selected=(greedy_a1, g_a2),
            status=("passed" if ro["full_passed"] else ro["seg2_status"]),
            seg1_ok_seg2_dead=bool(ro["seg1_passed"] and not ro["seg2_passed"]),
            **ro,
        )

    # Strategy 2: exit_aware — pick fastest reference-passing pair across ALL feasible Segment 1 exits
    all_pairs.sort(key=lambda x: x[0])
    if not all_pairs:
        exit_res = dict(selected=None, status="no_compatible_pair", seg1_ok_seg2_dead=False, full_passed=False)
    else:
        _, e_a1, e_a2, e_ref1, e_ref2, _, _ = all_pairs[0]
        if greedy_res.get("selected") == (e_a1, e_a2):
            exit_res = dict(greedy_res)
        else:
            ro = rollout_pair(robot, e_ref1, e_ref2)
            exit_res = dict(
                selected=(e_a1, e_a2),
                status=("passed" if ro["full_passed"] else ro["seg2_status"]),
                seg1_ok_seg2_dead=bool(ro["seg1_passed"] and not ro["seg2_passed"]),
                **ro,
            )

    return dict(
        case=label,
        mirror=mirror,
        d_gap_m=d_gap,
        x_obs2_m=x_obs2,
        plan_ms=dict(seg1=round(t_seg1_ms, 1), seg2_all_exits=round(t_seg2_all_ms, 1)),
        feasible_seg1=sorted(k for k, v in seg1_cands.items() if v is not None),
        feasible_pairs=[(a1, a2, round(dur, 3)) for dur, a1, a2, *_ in all_pairs],
        local_greedy=greedy_res,
        exit_aware=exit_res,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 3 fixed spacings (near=0.42m, mid=0.68m, far=1.00m) x 2 mirrors (+1, -1) + 2 no_obs2 controls = 8 cases
    suite = [
        ("near_L", +1, 0.42),
        ("near_R", -1, 0.42),
        ("mid_L", +1, 0.68),
        ("mid_R", -1, 0.68),
        ("far_L", +1, 1.00),
        ("far_R", -1, 1.00),
        ("ctrl_no_obs2_L", +1, None),
        ("ctrl_no_obs2_R", -1, None),
    ]
    results = []
    print("=== 3A Two Consecutive Obstacles (Actual MuJoCo State Handoff, safety.py Screened) ===")
    for label, mirror, d_gap in suite:
        r = run_case(label, mirror, d_gap)
        results.append(r)
        g, e = r["local_greedy"], r["exit_aware"]
        print(f"  {label:15s} | d={str(d_gap):4s} | greedy={str(g['selected']):38s} -> {g['status']:20s} "
              f"(t={g.get('total_duration_s', '-')}) | "
              f"exit_aware={str(e['selected']):38s} -> {e['status']:10s} (t={e.get('total_duration_s', '-')})")

    n = len(results)
    obs_cases = [r for r in results if r["d_gap_m"] is not None]
    summary = dict(
        total_cases=n,
        two_obs_cases=len(obs_cases),
        greedy_full_pass=sum(1 for r in results if r["local_greedy"]["full_passed"]),
        greedy_seg1_ok_seg2_dead=sum(1 for r in results if r["local_greedy"]["seg1_ok_seg2_dead"]),
        exit_aware_full_pass=sum(1 for r in results if r["exit_aware"]["full_passed"]),
        exit_aware_seg1_ok_seg2_dead=sum(1 for r in results if r["exit_aware"]["seg1_ok_seg2_dead"]),
        cases=results,
    )
    print(f"\nSUMMARY (all {n} cases): local_greedy pass={summary['greedy_full_pass']}/{n} "
          f"(seg1_ok_seg2_dead={summary['greedy_seg1_ok_seg2_dead']}) | "
          f"exit_aware pass={summary['exit_aware_full_pass']}/{n} "
          f"(seg1_ok_seg2_dead={summary['exit_aware_seg1_ok_seg2_dead']})")
    (OUT_DIR / "results_3a.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

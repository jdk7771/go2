"""Round 2B: Fixed guide.json comparison of 4, 1, 0 mm vs adaptive per-knot wheel bounds.
Tests 6 stair treads + untuned validation on down (0.74/0.55/0.45 m) and staggered_steps.
Records separately for coarse guide, spline reference, and MuJoCo tracking:
first failing wheel, position, and time.
"""

from pathlib import Path
from time import perf_counter
import json
import numpy as np

from m20.experiment import run_options
from m20.model import M20, load_model
from m20.safety import LIMITS
from m20.scenes import scene
from m20.simulation import audit_reference, kinematic_audit, timed_reference, track, tracking_metrics
from m20.spline import Settings, optimize, read_guide
from quadric_map import PiecewiseQuadricMap
from quadric_map.route import Planner
from quadric_map.stance import Atlas

WHEELS = ["FL", "FR", "RL", "RR"]


def first_geom_failure(atlas, pose, feet, contact, times=None):
    """Find the first sample/wheel violating support domain or obstacle clearance."""
    n = len(pose)
    # 1. Obstacle clearance violation
    w_ok = atlas.wheel_ok(feet)  # (n, 4)
    # 2. Grounded support domain violation
    sup_bad = np.zeros((n, 4), dtype=bool)
    if contact.any():
        st = feet[contact]
        hits = atlas.contacts(st[:, :2])
        sup_bad[contact] = (hits.patch < 0) | (np.abs(hits.z - st[:, 2]) > 0.001)
    unsup_cnt = int(sup_bad.sum())
    clear_cnt = int((~w_ok).sum())
    bad = sup_bad | (~w_ok)
    if not bad.any():
        return dict(ok=True, unsupported=0, clearance_viol=0, first=None)
    idx = int(np.flatnonzero(bad.any(axis=1))[0])
    w = int(np.flatnonzero(bad[idx])[0])
    kind = "unsupported" if sup_bad[idx, w] else "clearance"
    return dict(
        ok=False,
        unsupported=unsup_cnt,
        clearance_viol=clear_cnt,
        first=dict(
            sample=idx,
            time_s=round(float(times[idx]), 3) if times is not None else None,
            wheel=WHEELS[w],
            kind=kind,
            wheel_xyz=[round(float(v), 4) for v in feet[idx, w]],
            base_x_m=round(float(pose[idx, 0]), 4),
        ),
    )


def max_consecutive_under_three(loaded, time, dt):
    mask = (time >= 0.2) & (loaded.sum(axis=1) < 3)
    total_ms = float(mask.sum() * dt * 1e3)
    if not mask.any():
        return 0.0, 0.0, None
    # Longest contiguous True run
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    longest_ms = float(np.max(ends - starts) * dt * 1e3)
    i0 = int(starts[0])
    missing = [WHEELS[w] for w in range(4) if not loaded[i0, w]]
    return round(total_ms, 1), round(longest_ms, 1), dict(
        time_s=round(float(time[i0]), 3),
        unloaded_wheels=missing,
        sample=i0,
    )


def run_scene_suite(scene_name, tread_m=None, *, model_path, output):
    label = f"{scene_name}_L{int(round(tread_m*100))}" if tread_m is not None else scene_name
    world = scene(scene_name, tread_m=tread_m)
    robot = M20(load_model(model_path, world.boxes))
    mapping = PiecewiseQuadricMap().build(world.points)
    atlas = Atlas(mapping)

    # Fix ONE identical guide.json for all 4 spline modes
    guide = Planner(mapping).plan(world.start, world.goal, smooth=False)
    guide.update(format="five_point_v1", frame="world", units="m,rad", wheels=WHEELS)
    run_dir = output / label
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "guide.json").write_text(json.dumps(guide, allow_nan=False), encoding="utf-8")

    g_pose, g_feet, g_contact = read_guide(guide)
    coarse_geom = first_geom_failure(atlas, g_pose, g_feet, g_contact)
    coarse_kin = kinematic_audit(robot, g_pose, g_feet, g_contact)

    modes = [
        ("4mm", Settings(wheel_adjust=0.004), None),
        ("1mm", Settings(wheel_adjust=0.001), None),
        ("0mm", Settings(wheel_adjust=0.000), None),
        ("adaptive", Settings(wheel_adjust=0.004), atlas),
    ]

    row = dict(
        label=label,
        scene=scene_name,
        tread_m=tread_m,
        coarse=dict(
            geom=coarse_geom,
            min_rim_com_mm=round(coarse_kin["min_rim_com_margin_m"] * 1e3, 2),
            min_joint_rad=round(coarse_kin["min_joint_limit_rad"], 4),
        ),
        modes={},
    )

    for mname, cfg, use_atlas in modes:
        t0 = perf_counter()
        plan = optimize(robot, guide, cfg, atlas=use_atlas)
        opt_ms = round(1000.0 * (perf_counter() - t0), 2)
        ref = timed_reference(robot, plan)
        s_geom = first_geom_failure(atlas, ref.pose, ref.feet, ref.contact, ref.time)
        reasons, s_kin = audit_reference(robot, atlas, ref)
        mrec = dict(
            opt_ms=opt_ms,
            ref_accepted=(len(reasons) == 0),
            reference_flags=reasons, screening=LIMITS.report(),
            spline_geom=s_geom,
            spline_min_rim_mm=round(s_kin["min_rim_com_margin_m"] * 1e3, 2) if s_kin else None,
            spline_max_pen_mm=round(s_kin["max_penetration_m"] * 1e3, 2) if s_kin else None,
            dynamics_ran=False,
            simulation=None,
        )
        if not reasons:
            try:
                res = track(robot, ref)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                mrec.update(dynamics_ran=True, simulation=dict(
                    completed=False, passed=False, stop_reason="numerical_fault", error=str(exc)))
                row["modes"][mname] = mrec
                continue
            met = tracking_metrics(robot, ref, res)
            loaded = res["normal_load"] > 1.0
            u3_tot, u3_max, u3_first = max_consecutive_under_three(loaded, ref.time[:len(loaded)], robot.model.opt.timestep)
            if u3_first is not None:
                u3_first["base_x_m"] = round(float(res["q"][u3_first["sample"], 0]), 4)
            mrec["dynamics_ran"] = True
            mrec["simulation"] = dict(
                completed=met["completed"],
                passed=met["passed"], tracking_flags=met["tracking_flags"],
                stop_reason=met["stop_reason"], time_s=met["time_s"],
                rms_pos_mm=round(met["rms_position_m"] * 1e3, 2),
                max_wheel_err_mm=round(met["max_wheel_error_m"] * 1e3, 2),
                max_slip_mm=round(max(met["lateral_travel_m"]) * 1e3, 2),
                under_three_total_ms=u3_tot,
                under_three_longest_ms=u3_max,
                first_under_three=u3_first,
                loaded_agreement_pct=round(met["loaded_agreement"] * 100.0, 2),
                unwanted_samples=met["unwanted_samples"],
                saturation_samples=met["saturation_samples"],
            )
        row["modes"][mname] = mrec
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def fmt_mode(m):
    if not m["ref_accepted"]:
        f = m["spline_geom"]["first"]
        who = f"{f['wheel']}@{f['time_s']}s({f['kind']})" if f else ",".join(m["reference_flags"])
        return f"REF_REJ[{who}]"
    s = m["simulation"]
    if not s["completed"]:
        return f"ABORT({s['stop_reason']})"
    if not s["passed"]:
        return f"REJECT({s['tracking_flags']})"
    return f"OK({s['under_three_total_ms']:.0f}/{s['under_three_longest_ms']:.0f}ms,w={s['max_wheel_err_mm']:.1f}mm)"


def main():
    args = run_options("exp2b")
    suite = [
        ("stairs", 0.74),
        ("stairs", 0.65),
        ("stairs", 0.55),
        ("stairs", 0.45),
        ("stairs", 0.38),
        ("stairs", 0.32),
        ("down", 0.74),
        ("down", 0.55),
        ("down", 0.45),
        ("staggered_steps", None),
    ]
    all_rows = []
    print("=== 2B Spline Wheel Bounds Comparison (fixed guide.json per scene) ===")
    for sc, tr in suite:
        try:
            row = run_scene_suite(sc, tr, model_path=args.model, output=args.output)
            all_rows.append(row)
            c_ok = "OK" if row["coarse"]["geom"]["ok"] else f"FAIL({row['coarse']['geom']['first']['wheel']})"
            print(f"  {row['label']:16s} | coarse={c_ok:8s} | "
                  f"4mm={fmt_mode(row['modes']['4mm']):28s} | "
                  f"1mm={fmt_mode(row['modes']['1mm']):28s} | "
                  f"0mm={fmt_mode(row['modes']['0mm']):28s} | "
                  f"adapt={fmt_mode(row['modes']['adaptive'])}")
        except Exception as e:
            print(f"  {sc} (tread={tr}) FAILED: {e}")
            all_rows.append(dict(scene=sc, tread_m=tr, error=str(e)))
    (args.output / "results_2b.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

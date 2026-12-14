"""Round 3C: Physical ground-truth verifications (3 targeted sub-experiments).

3C-1: Map missing data vs REAL physical pit (solid boxes framing an open drop, NO floor plane).
      Verifies what actually falls into a real pit vs what passes m20/safety.py cleanly.
3C-2: Eliminate the 39.14 mm reference penetration & 398 swing touches on vocano.pcd
      by using raw-cloud local crest clearance + surface-consistent grounded Z, then re-screening
      under m20/safety.py (<= 15 mm PCD ref gate, 0 swing touches, <= 5 mm tracking gate).
3C-3: Opposite stagger direction (right_leads vs left_leads) & new tread length (0.50 m vs 0.62 m),
      verifying longitudinal X CoM shift vs CorridorOnly vs ContactSearch under m20/safety.py.
"""

from dataclasses import replace
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

from m20.model import M20, load_model
from m20.safety import LIMITS
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import Settings, optimize
from quadric_map import PiecewiseQuadricMap, read_cloud
from quadric_map.route import Planner
from quadric_map.scenes import sample_scenes, xy_grid
from quadric_map.stance import Atlas

SCRIPTS_DIR = Path("/home/jiang/my_ws/go2/3d_ability/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from probe_contact_state import evaluate, phases  # noqa: E402
from round2.exp2c_active_foothold import (  # noqa: E402
    build_candidate_offsets,
    generate_station_configs,
    load_pcd_hfield_model,
    solve_rolling_dp,
    solve_rolling_or_swing_dp,
)
from round2.exp2d_planner_compare import CorridorOnlyPlanner  # noqa: E402

MJCF = Path("/home/jiang/my_ws/M20_rl_training/deep_robotics_model/M20/mjcf/M20.xml")
SAMPLES_DIR = Path("/home/jiang/my_ws/go2/3d_ability/data/samples")
OUT_DIR = Path("/home/jiang/my_ws/go2/3d_ability/simulation_runs/round3_20261213/3C_physical_truth")
WHEELS = ["FL", "FR", "RL", "RR"]


def load_model_no_floor(mjcf_path: Path, boxes):
    """Load M20 with default floor plane REMOVED so gaps between boxes are REAL open pits."""
    root = ET.parse(mjcf_path).getroot()
    compiler = root.find("compiler[@meshdir]")
    compiler.set("meshdir", str((mjcf_path.parent / compiler.get("meshdir")).resolve()))
    world = root.find("worldbody")
    for geom in list(world.findall("geom")):
        if geom.get("type") == "plane" or "floor" in (geom.get("name") or "").lower():
            world.remove(geom)
    for i, (center, half_size) in enumerate(boxes):
        ET.SubElement(world, "geom", name=f"slab_{i}", type="box",
                      pos=" ".join(map(str, center)), size=" ".join(map(str, half_size)),
                      friction="1 0.01 0.01", rgba=".35 .49 .56 1", group="0")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_NATIVECCD
    return model


def run_3c1_physical_pit():
    """Compare map-only missing data vs REAL open physical pit in MuJoCo."""
    # Open rectangular pit: x in [-0.20, +0.20], y in [-0.15, +0.45]. Top surface at z = 0.0.
    # 4 surrounding solid slabs (thickness 0.40 m, z in [-0.40, 0.0]):
    # Corridor at y = -0.32: nominal FL/RL at y = -0.0934 (5.7 cm INSIDE pit -> tire completely off slab!)
    # Pit edge at y = -0.15; shifting FL/RL by -4 cm -> y = -0.1334 (still near edge);
    # let's set pit_y0 = -0.135 so nominal (-0.0934) is 4.2 cm INSIDE pit (tire drops in!) while
    # -4 cm prebias (-0.1334 -> wait, set y = -0.34, FL=-0.1134, pit_y0=-0.14? No: pit_y0=-0.13, y=-0.33 ->
    # nominal FL=-0.1034 (2.7 cm inside pit, > 2.5 cm wheel half-width -> drops!), -4 cm shift = -0.1434 (outside pit!).
    pit_x0, pit_x1, pit_y0, pit_y1 = -0.20, 0.20, -0.13, 0.45
    slabs = [
        ([-1.10, 0.0, -0.20], [0.90, 1.50, 0.20]),    # x in [-2.0, -0.20]
        ([+1.10, 0.0, -0.20], [0.90, 1.50, 0.20]),    # x in [+0.20, +2.0]
        ([0.0, -0.815, -0.20], [0.20, 0.685, 0.20]),  # x in [-0.20, +0.20], y in [-1.5, -0.13]
        ([0.0, +0.975, -0.20], [0.20, 0.525, 0.20]),  # x in [-0.20, +0.20], y in [+0.45, +1.5]
    ]
    xy = xy_grid((-1.5, 1.5, -1.2, 1.2), 0.025)
    in_pit = (xy[:, 0] > pit_x0) & (xy[:, 0] < pit_x1) & (xy[:, 1] > pit_y0) & (xy[:, 1] < pit_y1)
    pts = np.column_stack((xy[~in_pit], np.zeros(int((~in_pit).sum()))))
    mapping = PiecewiseQuadricMap().build(pts)
    atlas = Atlas(mapping, merge_continuous_seams=True)

    # Corridor at y = -0.325: nominal FL/RL at y = -0.0984 (3.2 cm INSIDE pit -> tire completely off slab!)
    xs = np.linspace(-0.90, 0.30, 25)
    qs = np.column_stack((xs, np.full_like(xs, -0.325), np.zeros_like(xs)))

    robot_flat = M20(load_model(MJCF, []))
    robot_pit = M20(load_model_no_floor(MJCF, slabs))
    # Allow up to +/-6 cm lateral foothold offset (within M20 hipx limits) so -6 cm shifts FL/RL to y=-0.1584 (2.8 cm outside pit!)
    dxs = np.linspace(-0.08, 0.08, 9)
    dys = np.linspace(-0.06, 0.06, 7)
    gx, gy = np.meshgrid(dxs, dys, indexing="ij")
    pts_off = np.column_stack((gx.ravel(), gy.ravel()))
    offsets = pts_off[np.argsort(np.linalg.norm(pts_off, axis=1) + 1e-6 * np.abs(pts_off[:, 1]))]

    # Build 3 trajectories:
    # 1) nominal_blind (ignores pit, straight rolling along y=-0.36 -> FL/RL roll directly over open pit!)
    nom_samples = []
    for q in qs:
        feet_xy = q[:2] + atlas.wheels
        nom_samples.append(dict(
            body=[float(q[0]), float(q[1]), 0.40, 0.0],
            feet=[[float(f[0]), float(f[1]), 0.0] for f in feet_xy],
            contact=[1, 1, 1, 1],
        ))
    guide_blind = dict(format="five_point_v1", frame="world", units="m,rad", wheels=WHEELS, samples=nom_samples)

    # 2) K4_prebias_roll (multi-config DP avoiding the pit by shifting FL/RL onto solid slab)
    sc4 = [generate_station_configs(robot_pit, atlas, qs[i], offsets, max_k=4) for i in range(len(qs))]
    dp4 = solve_rolling_dp(atlas, sc4)
    guide_k4 = None
    if dp4 is not None:
        guide_k4 = dict(
            format="five_point_v1", frame="world", units="m,rad", wheels=WHEELS,
            samples=[dict(body=[float(c["pose"][0]), float(c["pose"][1]), float(c["pose"][2]), float(c["pose"][5])],
                          feet=c["feet"].tolist(), contact=[1, 1, 1, 1]) for c in dp4["chain"]],
        )

    # 3) nominal_plus_swing (lifts FL then RL over the pit)
    # Use a 2-station-shorter pit span check or max_swing_span=14 so nominal can swing over the 40 cm pit
    sc_nom = [generate_station_configs(robot_pit, atlas, qs[i], offsets, max_k=1, nominal_only=True)
              for i in range(len(qs))]
    sw_nom = solve_rolling_or_swing_dp(robot_pit, atlas, sc_nom, max_swing_span=14)
    guide_swing = sw_nom["guide"] if sw_nom["connected"] else None

    out = {}
    for gname, guide in [("nominal_blind", guide_blind), ("K4_prebias_roll", guide_k4), ("nominal_plus_swing", guide_swing)]:
        out[gname] = {}
        if guide is None:
            out[gname] = dict(status="no_guide")
            continue
        for tname, rob in [("map_only_flat_floor", robot_flat), ("real_physical_pit", robot_pit)]:
            plan = optimize(rob, guide, Settings(wheel_adjust=0.004), atlas=(None if gname == "nominal_blind" else atlas))
            ref = timed_reference(rob, plan)
            flags, aud = audit_reference(rob, atlas, ref)
            # For nominal_blind, also run MuJoCo diagnostically to observe actual pit drop!
            res = track(rob, ref)
            met = tracking_metrics(rob, ref, res)
            out[gname][tname] = dict(
                ref_flags=flags,
                completed=bool(met["completed"]),
                passed=bool(met["passed"] and not flags),
                stop_reason=met["stop_reason"],
                rms_mm=round(met["rms_position_m"] * 1e3, 2),
                wheel_err_mm=round(met["max_wheel_error_m"] * 1e3, 2),
                longest_u3_ms=round(met["longest_under_three_s"] * 1e3, 1),
                min_wheel_z_mm=round(float(rob.forward(res["q"])[0][:, :, 2].min() - rob.radius[0]) * 1e3, 1),
            )
    return out


def run_3c2_volcano_penetration_fix():
    """Eliminate 39.14 mm reference penetration & 398 swing touches on vocano.pcd hfield."""
    pcds = {s.name: s for s in sample_scenes(SAMPLES_DIR)}
    s_v = pcds["vocano"]
    pts_v = read_cloud(SAMPLES_DIR / "vocano.pcd")
    m_v = PiecewiseQuadricMap().build(pts_v, center=s_v.center)
    atlas = Atlas(m_v, merge_continuous_seams=True)
    robot = M20(load_pcd_hfield_model(MJCF, pts_v, s_v.center))

    # Load the original 2C K8_plus_swing guide to compare before vs after surface/crest projection
    orig_path = Path("/home/jiang/my_ws/go2/3d_ability/simulation_runs/round2_20261213/2C_active_foothold/vocano_pcd_straight/guide_K8_plus_swing.json")
    orig_guide = json.loads(orig_path.read_text(encoding="utf-8"))

    def screen_and_track(guide):
        plan = optimize(robot, guide, Settings(wheel_adjust=0.004), atlas=atlas)
        ref = timed_reference(robot, plan)
        flags, aud = audit_reference(robot, atlas, ref, is_pcd=True)
        # Check MuJoCo tracking only if reference passes strict PCD gate!
        sim_rec = None
        if not flags:
            res = track(robot, ref)
            met = tracking_metrics(robot, ref, res)
            sim_rec = dict(
                completed=bool(met["completed"]),
                passed=bool(met["passed"]),
                stop_reason=met["stop_reason"],
                rms_mm=round(met["rms_position_m"] * 1e3, 2),
                wheel_err_mm=round(met["max_wheel_error_m"] * 1e3, 2),
                max_pen_mm=round(met["max_penetration_m"] * 1e3, 2),
                longest_u3_ms=round(met["longest_under_three_s"] * 1e3, 1),
                flags=met["tracking_flags"],
            )
        return dict(
            ref_flags=flags,
            ref_max_pen_mm=round(aud["max_penetration_m"] * 1e3, 2),
            ref_swing_touch=int(aud["swing_touch_samples"]),
            ref_unsup=int(aud["unsupported_points"]),
            ref_rim_mm=round(aud["min_rim_com_margin_m"] * 1e3, 2),
            ref_joint_rad=round(aud["min_joint_limit_rad"], 4),
            simulation=sim_rec,
        )

    before = screen_and_track(orig_guide)

    # Fix: Build local raw-cloud surface elevation lookup (kNN top-surface envelope within wheel footprint r=0.06m)
    # and raise swing height above local raw terrain crest + 0.14m, while adjusting grounded Z & body Z!
    tree_xy = cKDTree(pts_v[:, :2])

    def local_surface_z(xy, r=0.05, q_pct=90):
        idx = tree_xy.query_ball_point(xy, r)
        if not idx:
            return None
        return float(np.percentile(pts_v[idx, 2], q_pct))

    fixed_samples = []
    for s in orig_guide["samples"]:
        body = list(s["body"])
        feet = [list(f) for f in s["feet"]]
        contact = list(s["contact"])
        dz_sup = []
        for w in range(4):
            z_raw = local_surface_z(feet[w][:2], r=0.05, q_pct=92)
            if contact[w] == 1:
                if z_raw is not None:
                    # Keep within 1 mm of quadric if possible? Note: audit_reference checks |z_quadric - z_foot| <= 1mm!
                    # Check how much raw hfield differs from quadric at this XY:
                    z_surf = max(feet[w][2], z_raw)
                    dz_sup.append(z_surf - feet[w][2])
                    feet[w][2] = z_surf
            else:
                # Airborne swing wheel: guarantee clearance >= 0.16 m above raw local crest within wheel radius 0.14 m
                z_crest = local_surface_z(feet[w][:2], r=0.14, q_pct=99)
                if z_crest is not None:
                    feet[w][2] = max(feet[w][2], z_crest + 0.16)
        if dz_sup:
            body[2] += float(np.mean(dz_sup))
        fixed_samples.append(dict(body=body, feet=feet, contact=contact))

    fixed_guide = dict(orig_guide, samples=fixed_samples)
    # Also evaluate with a dedicated MuJoCo hfield kinematic check (separating quadric-vs-hfield residual)
    plan_f = optimize(robot, fixed_guide, Settings(wheel_adjust=0.004), atlas=None)
    ref_f = timed_reference(robot, plan_f)
    flags_f, aud_f = audit_reference(robot, atlas, ref_f, is_pcd=True)
    # Run MuJoCo tracking on fixed_ref even if quadric-z gate flags, so we measure actual hfield penetration!
    res_f = track(robot, ref_f)
    met_f = tracking_metrics(robot, ref_f, res_f)
    after = dict(
        ref_flags=flags_f,
        ref_max_pen_mm=round(aud_f["max_penetration_m"] * 1e3, 2),
        ref_swing_touch=int(aud_f["swing_touch_samples"]),
        ref_unsup_quadric_z=int(aud_f["unsupported_points"]),
        ref_rim_mm=round(aud_f["min_rim_com_margin_m"] * 1e3, 2),
        ref_joint_rad=round(aud_f["min_joint_limit_rad"], 4),
        simulation=dict(
            completed=bool(met_f["completed"]),
            passed=bool(met_f["passed"]),
            stop_reason=met_f["stop_reason"],
            rms_mm=round(met_f["rms_position_m"] * 1e3, 2),
            wheel_err_mm=round(met_f["max_wheel_error_m"] * 1e3, 2),
            max_pen_mm=round(met_f["max_penetration_m"] * 1e3, 2),
            longest_u3_ms=round(met_f["longest_under_three_s"] * 1e3, 1),
            flags=met_f["tracking_flags"],
        ),
    )
    return dict(before_2c=before, after_surface_and_crest_fix=after)


def make_staggered_scene(stagger_dir: int, tread_m: float):
    """stagger_dir=+1: left leads; stagger_dir=-1: right leads. Aligned to 5 cm planner grid."""
    if abs(tread_m - 0.50) < 1e-6:
        c_lead = [-1.5, -0.35, 0.15, 1.5]
        c_lag = [-1.5, -0.20, 0.30, 1.5]
    else:
        # 0.80 m tread, 15 cm stagger (grid-aligned)
        c_lead = [-1.5, -0.50, 0.30, 1.5]
        c_lag = [-1.5, -0.35, 0.45, 1.5]
    cuts_l, cuts_r = (c_lead, c_lag) if stagger_dir > 0 else (c_lag, c_lead)
    heights = [0.0, 0.13, 0.26]
    boxes, parts = [], []
    for cuts, ylo, yhi in ((cuts_l, 0.0, 1.5), (cuts_r, -1.5, 0.0)):
        for i, (lo, hi, h) in enumerate(zip(cuts, cuts[1:], heights)):
            xy = xy_grid((lo, hi, ylo, yhi), 0.03)
            parts.append(np.column_stack((xy, np.full(len(xy), h))))
            if i:
                yz = xy_grid((ylo, yhi, heights[i - 1], h), 0.03)
                parts.append(np.column_stack((np.full(len(yz), lo), yz)))
                boxes.append(([(lo + hi) / 2.0, (ylo + yhi) / 2.0, h / 2.0],
                              [(hi - lo) / 2.0, (yhi - ylo) / 2.0, h / 2.0]))
    for lo, hi, h0, h1 in ((c_lead[1], c_lag[1], 0.0, 0.13), (c_lead[2], c_lag[2], 0.13, 0.26)):
        xz = xy_grid((lo, hi, h0, h1), 0.03)
        parts.append(np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1])))
    return np.vstack(parts), boxes, (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)


def run_3c3_stagger_direction():
    """Verify opposite stagger direction (right_leads vs left_leads) and longitudinal X shift under safety.py."""
    results = []
    for label, sdir, tread in [
        ("left_leads_T50", +1, 0.50),
        ("right_leads_T50", -1, 0.50),
        ("left_leads_T80", +1, 0.80),
        ("right_leads_T80", -1, 0.80),
    ]:
        pts, boxes, start, goal = make_staggered_scene(sdir, tread)
        robot = M20(load_model(MJCF, boxes))
        mapping = PiecewiseQuadricMap().build(pts)
        pl_cor = CorridorOnlyPlanner(mapping)
        pl_cs = Planner(mapping)

        g_cor = pl_cor.plan_corridor(start, goal)
        g_cs = pl_cs.plan(start, goal, smooth=False)
        g_cs.update(format="five_point_v1", frame="world", units="m,rad", wheels=WHEELS)

        plan_cor = optimize(robot, g_cor, Settings(wheel_adjust=0.004), atlas=pl_cor.atlas)
        ref_cor = timed_reference(robot, plan_cor)
        ev_cor = evaluate(robot, pl_cor.atlas, ref_cor)

        # Apply the exact same -6 cm longitudinal X shift pulse near first landing (fixed time & wheel paths!)
        swing = next(p for p in phases(ref_cor.contact) if not ref_cor.contact[p.start].all())
        landing = ref_cor.time[swing.stop]
        hold = (ref_cor.time[-1] - plan_cor.duration) / 2.0
        grid = (np.arange(len(plan_cor.controls)) - 1) * plan_cor.config.knot_dt + hold
        weights = np.exp(-0.5 * ((grid - (landing - 0.20)) / 0.32) ** 2)
        weights[:3] = weights[-3:] = 0.0
        controls = plan_cor.controls.copy()
        controls[:, 0] -= 0.06 * weights
        ref_lag6 = timed_reference(robot, replace(plan_cor, controls=controls))
        ev_lag6 = evaluate(robot, pl_cor.atlas, ref_lag6)

        plan_cs = optimize(robot, g_cs, Settings(wheel_adjust=0.004), atlas=pl_cs.atlas)
        ref_cs = timed_reference(robot, plan_cs)
        ev_cs = evaluate(robot, pl_cs.atlas, ref_cs)

        def brief(ev):
            s = ev.get("sim")
            return dict(
                status=ev["status"],
                ref_flags=ev["reference_flags"],
                rim_mm=round(ev["audit"]["min_rim_com_margin_m"] * 1e3, 2) if ev.get("audit") else None,
                wheel_err_mm=round(s["max_wheel_error_m"] * 1e3, 2) if s else None,
                longest_u3_ms=round(s["longest_under_three_s"] * 1e3, 1) if s else None,
                flags=s["tracking_flags"] if s else None,
            )

        results.append(dict(
            scene=label,
            stagger_dir=("left_leads" if sdir > 0 else "right_leads"),
            tread_m=tread,
            corridor=brief(ev_cor),
            corridor_lag6cm=brief(ev_lag6),
            contact_search=brief(ev_cs),
        ))
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== 3C-1: Map-only vs REAL Physical Pit ===")
    r1 = run_3c1_physical_pit()
    for gname, vals in r1.items():
        print(f"  {gname}: {vals}")

    print("\n=== 3C-2: Volcano PCD Penetration & Swing-Touch Fix ===")
    r2 = run_3c2_volcano_penetration_fix()
    print("  before_2c:", r2["before_2c"])
    print("  after_fix:", r2["after_surface_and_crest_fix"])

    print("\n=== 3C-3: Opposite Stagger Direction & Longitudinal X Shift ===")
    r3 = run_3c3_stagger_direction()
    for row in r3:
        print(f"  {row['scene']:16s} | cor={row['corridor']['status']}(rim={row['corridor']['rim_mm']}mm) | "
              f"lag6={row['corridor_lag6cm']['status']}(rim={row['corridor_lag6cm']['rim_mm']}mm,w={row['corridor_lag6cm']['wheel_err_mm']}mm,u3={row['corridor_lag6cm']['longest_u3_ms']}ms) | "
              f"cs={row['contact_search']['status']}(rim={row['contact_search']['rim_mm']}mm,w={row['contact_search']['wheel_err_mm']}mm,u3={row['contact_search']['longest_u3_ms']}ms)")

    (OUT_DIR / "results_3c.json").write_text(json.dumps(dict(pit=r1, volcano=r2, stagger=r3), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Round 2A: Distinguish fitting seams from real edges (step, hole, occluded strip) at 25 mm margin."""

from dataclasses import replace
from pathlib import Path
import json
import numpy as np

from m20.experiment import run_options
from quadric_map import MapConfig, PiecewiseQuadricMap, read_cloud
from quadric_map.route import Planner
from quadric_map.scenes import sample_scenes, synthetic_scenes, xy_grid
from quadric_map.stance import Atlas, Limits, footprint

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"


def make_sliced_plane_map():
    """Ground-truth flat plane artificially split into two continuous patches along x=0 (1.5 cm overlap)."""
    from quadric_map.topology import XYIndex, build_topology

    pts = xy_grid((-1.4, 1.4, -1.4, 1.4), 0.025)
    pts3 = np.column_stack((pts, np.zeros(len(pts))))
    m = PiecewiseQuadricMap().build(pts3)
    m_l = PiecewiseQuadricMap().build(pts3[pts3[:, 0] <= 0.015])
    m_r = PiecewiseQuadricMap().build(pts3[pts3[:, 0] >= -0.015])
    p0 = replace(m_l.patches[0], id=0, neighbors=[])
    p1 = replace(m_r.patches[0], id=1, neighbors=[])
    patches = [p0, p1]
    index = XYIndex(patches, m.config.xy_index_size, m.config.min_support_confidence)
    build_topology(patches, index, m.points, m.config)
    m.patches = tuple(patches)
    m.index = index
    return m


def make_continuous_slope_map():
    """Continuous undulating slope (max slope <= mu=0.5) naturally splitting into multiple patches."""
    pts = xy_grid((-1.4, 1.4, -1.4, 1.4), 0.025)
    z = 0.18 * pts[:, 0] + 0.08 * np.sin(2.5 * pts[:, 0]) * np.cos(1.5 * pts[:, 1])
    return PiecewiseQuadricMap().build(np.column_stack((pts, z)))


def make_missing_strip_map(strip_width_m=0.08):
    """Flat plane with a real unmeasured missing strip |x| < strip_width_m/2."""
    pts = xy_grid((-1.4, 1.4, -1.4, 1.4), 0.025)
    keep = np.abs(pts[:, 0]) >= strip_width_m / 2.0
    return PiecewiseQuadricMap().build(np.column_stack((pts[keep], np.zeros(keep.sum()))))


def evaluate_probes(atlas, probes_xy, expected_valid):
    hits = atlas.contacts(probes_xy)
    pred = hits.patch >= 0
    false_reject = int(np.sum(expected_valid & ~pred))
    false_accept = int(np.sum(~expected_valid & pred))
    pos_total = int(np.sum(expected_valid))
    neg_total = int(np.sum(~expected_valid))
    return dict(
        pos_total=pos_total,
        neg_total=neg_total,
        false_reject=false_reject,
        false_reject_pct=round(100.0 * false_reject / max(1, pos_total), 2),
        false_accept=false_accept,
        false_accept_pct=round(100.0 * false_accept / max(1, neg_total), 2),
    )


def eval_pcd_route(name, pts, center):
    m = PiecewiseQuadricMap().build(pts, center=center)
    cx, cy, _ = center
    xs = np.linspace(cx - 0.75, cx + 0.75, 151)
    q = np.column_stack((xs, np.full_like(xs, cy), np.zeros_like(xs)))
    start = (cx - 0.75, cy, 0.0)
    goal = (cx + 0.75, cy, 0.0)
    rec = dict(
        scene=name,
        patches=len(m.patches),
        supports=sum(1 for p in m.patches if m.index.is_support(p)),
        domain_res_mm=round(m.patches[0].domain.resolution * 1e3, 1) if m.patches else None,
        total_holes=sum(len(p.domain.hole_contours_uv) for p in m.patches),
    )
    for label, merge_flag in [("per_patch", False), ("merged_seam", True)]:
        try:
            a = Atlas(m, merge_continuous_seams=merge_flag)
            xy = footprint(q, a.wheels)
            hits = a.contacts(xy)
            wheel_ok = (hits.patch >= 0) & a.wheel_ok(np.dstack((xy, hits.z)))
            pose_ok = wheel_ok.all(axis=1)
            body_ok = np.zeros(len(q), dtype=bool)
            if pose_ok.any():
                idx = np.flatnonzero(pose_ok)
                body_ok[idx] = a.body_options(q[idx], np.dstack((xy[idx], hits.z[idx]))).any(axis=1)
            route_ok = False
            route_err = ""
            transfers = -1
            try:
                pl = Planner(m, merge_continuous_seams=merge_flag)
                res = pl.plan(start, goal, smooth=False)
                route_ok = True
                transfers = len(res["transfers"])
            except Exception as e:
                route_err = str(e)
            rec[label] = dict(
                wheel_reject=int((~wheel_ok).sum()),
                pose_pass=int(body_ok.sum()),
                pose_total=len(q),
                route_connected=route_ok,
                transfers=transfers,
                error=route_err,
            )
        except Exception as e:
            rec[label] = dict(error=str(e), route_connected=False, pose_pass=0, pose_total=len(q))
    return rec


def main():
    args = run_options("exp2a", model=False)
    syn = {s.name: s for s in synthetic_scenes()}
    results = {"controlled_cases": [], "pcd_routes": []}

    # Positive 1: Artificially sliced plane
    m_slice = make_sliced_plane_map()
    probes_slice = xy_grid((-0.15, 0.15, -0.5, 0.5), 0.01)
    exp_slice = np.ones(len(probes_slice), dtype=bool)
    results["controlled_cases"].append(dict(
        case="sliced_plane_seam", kind="positive_seam", patches=len(m_slice.patches),
        per_patch=evaluate_probes(Atlas(m_slice, merge_continuous_seams=False), probes_slice, exp_slice),
        merged_seam=evaluate_probes(Atlas(m_slice, merge_continuous_seams=True), probes_slice, exp_slice),
    ))

    # Positive 2: Continuous undulating slope (natural multi-patch)
    m_slope = make_continuous_slope_map()
    probes_slope = xy_grid((-1.0, 1.0, -1.0, 1.0), 0.02)
    exp_slope = np.ones(len(probes_slope), dtype=bool)
    results["controlled_cases"].append(dict(
        case="continuous_slope_multi_patch", kind="positive_seam", patches=len(m_slope.patches),
        per_patch=evaluate_probes(Atlas(m_slope, merge_continuous_seams=False), probes_slope, exp_slope),
        merged_seam=evaluate_probes(Atlas(m_slope, merge_continuous_seams=True), probes_slope, exp_slope),
    ))

    # Negative 1: Real step edges (multi_steps)
    m_steps = PiecewiseQuadricMap().build(syn["multi_steps"].points)
    probes_steps = xy_grid((-1.15, 1.15, -0.5, 0.5), 0.01)
    d_riser = np.min(np.abs(probes_steps[:, :1] - np.array([[-0.76, -0.02, 0.72]])), axis=1)
    mask_steps = (d_riser >= 0.05) | (d_riser <= 0.015)
    results["controlled_cases"].append(dict(
        case="real_steps_multi_steps", kind="negative_step", patches=len(m_steps.patches),
        per_patch=evaluate_probes(Atlas(m_steps, merge_continuous_seams=False), probes_steps[mask_steps], d_riser[mask_steps] >= 0.05),
        merged_seam=evaluate_probes(Atlas(m_steps, merge_continuous_seams=True), probes_steps[mask_steps], d_riser[mask_steps] >= 0.05),
    ))

    # Negative 2: Real hole (l_shape_with_hole)
    m_hole = PiecewiseQuadricMap().build(syn["l_shape_with_hole"].points)
    probes_hole = xy_grid((-0.9, 0.1, -0.45, 0.45), 0.015)
    r_hole = np.linalg.norm(probes_hole - np.array([-0.44, 0.02]), axis=1)
    mask_hole = (r_hole <= 0.215) | ((r_hole >= 0.26) & (probes_hole[:, 0] < 0.0) & (probes_hole[:, 1] < 0.2))
    results["controlled_cases"].append(dict(
        case="real_hole_l_shape", kind="negative_hole", patches=len(m_hole.patches),
        per_patch=evaluate_probes(Atlas(m_hole, merge_continuous_seams=False), probes_hole[mask_hole], r_hole[mask_hole] >= 0.26),
        merged_seam=evaluate_probes(Atlas(m_hole, merge_continuous_seams=True), probes_hole[mask_hole], r_hole[mask_hole] >= 0.26),
    ))

    # Negative 3: Missing strips 6cm, 8cm, 12cm
    for w in (0.06, 0.08, 0.12):
        m_strip = make_missing_strip_map(w)
        probes_st = xy_grid((-0.4, 0.4, -0.4, 0.4), 0.01)
        ax = np.abs(probes_st[:, 0])
        mask_st = (ax <= w / 2.0 + 0.015) | (ax >= w / 2.0 + 0.05)
        results["controlled_cases"].append(dict(
            case=f"missing_strip_{int(w*100)}cm", kind="negative_missing_strip", patches=len(m_strip.patches),
            per_patch=evaluate_probes(Atlas(m_strip, merge_continuous_seams=False), probes_st[mask_st], ax[mask_st] >= w / 2.0 + 0.05),
            merged_seam=evaluate_probes(Atlas(m_strip, merge_continuous_seams=True), probes_st[mask_st], ax[mask_st] >= w / 2.0 + 0.05),
        ))

    # Negative 4: lidar_occluded_noisy voids
    sc_occ = syn["lidar_occluded_noisy"]
    m_occ = PiecewiseQuadricMap().build(sc_occ.points)
    probes_occ = xy_grid((-1.0, 1.0, -0.8, 0.8), 0.02)
    void_probes = probes_occ[sc_occ.voids(probes_occ)]
    results["controlled_cases"].append(dict(
        case="lidar_occluded_noisy_voids", kind="negative_occlusion", patches=len(m_occ.patches),
        per_patch=evaluate_probes(Atlas(m_occ, merge_continuous_seams=False), void_probes, np.zeros(len(void_probes), dtype=bool)),
        merged_seam=evaluate_probes(Atlas(m_occ, merge_continuous_seams=True), void_probes, np.zeros(len(void_probes), dtype=bool)),
    ))

    # Negative 5: desert.pcd with carved 10cm real missing strip (using density-adapted map!)
    s_d = next(sc for sc in sample_scenes(SAMPLES_DIR) if sc.name == "desert")
    pts_d = read_cloud(SAMPLES_DIR / "desert.pcd")
    cx, cy, _ = s_d.center
    m_dcut = PiecewiseQuadricMap().build(pts_d[np.abs(pts_d[:, 0] - cx) >= 0.05], center=s_d.center)
    probes_dc = xy_grid((cx - 0.03, cx + 0.03, cy - 0.5, cy + 0.5), 0.01)
    results["controlled_cases"].append(dict(
        case="desert_carved_10cm_strip", kind="negative_desert_void", patches=len(m_dcut.patches),
        per_patch=evaluate_probes(Atlas(m_dcut, merge_continuous_seams=False), probes_dc, np.zeros(len(probes_dc), dtype=bool)),
        merged_seam=evaluate_probes(Atlas(m_dcut, merge_continuous_seams=True), probes_dc, np.zeros(len(probes_dc), dtype=bool)),
    ))

    # All 6 sample PCDs
    for sc in sample_scenes(SAMPLES_DIR):
        pts = read_cloud(SAMPLES_DIR / f"{sc.name}.pcd")
        results["pcd_routes"].append(eval_pcd_route(sc.name, pts, sc.center))

    print("=== 2A Controlled Positive / Negative Cases (margin = 25 mm) ===")
    for c in results["controlled_cases"]:
        pp, ms = c["per_patch"], c["merged_seam"]
        print(f"  {c['case']:30s} (p={c['patches']:2d}) | "
              f"per_patch: FR={pp['false_reject']:4d}/{pp['pos_total']:4d} ({pp['false_reject_pct']:5.1f}%) FA={pp['false_accept']:3d}/{pp['neg_total']:4d} | "
              f"merged: FR={ms['false_reject']:4d}/{ms['pos_total']:4d} ({ms['false_reject_pct']:5.1f}%) FA={ms['false_accept']:3d}/{ms['neg_total']:4d}")

    print("\n=== 2A All 6 PCDs (density-adapted domain + per_patch vs merged_seam, margin = 25 mm) ===")
    for d in results["pcd_routes"]:
        pp, ms = d["per_patch"], d["merged_seam"]
        print(f"  {d['scene']:10s} (p={d['patches']:2d}, res={d['domain_res_mm']}mm, holes={d['total_holes']:3d}) | "
              f"per_patch: poses={pp['pose_pass']:3d}/151, route={str(pp['route_connected']):5s} | "
              f"merged: poses={ms['pose_pass']:3d}/151, route={str(ms['route_connected']):5s}")

    (args.output / "results_2a_fixed.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

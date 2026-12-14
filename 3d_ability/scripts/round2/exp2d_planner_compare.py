"""Round 2D: Head-to-head comparison of CorridorOnly, ContactSearch, and OnDemandHybrid
under identical maps, endpoints, adaptive spline backend, and 30x cold-start end-to-end P50/P95 timing.
"""

from pathlib import Path
from time import perf_counter
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt

from m20.experiment import run_options
from m20.model import M20, load_model
from m20.safety import LIMITS
from m20.scenes import scene
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import Settings, optimize, read_guide
from quadric_map import PiecewiseQuadricMap, read_cloud
from quadric_map.contact_search import Knot, State
from quadric_map.route import Planner
from quadric_map.scenes import sample_scenes
from quadric_map.stance import Atlas, footprint
from quadric_map.trajectory import _sample

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"
WHEELS = ["FL", "FR", "RL", "RR"]


class CorridorOnlyPlanner(Planner):
    """Coarse A* corridor only: skips ContactSearch, uses fixed-order evenly split swing stations."""

    def _corridor_path(self, edge):
        a = self.atlas
        start, end = self.q[[edge.src, edge.dst]]
        last = max(1, int(round(np.max(np.abs(end[:2] - start[:2])) / a.lim.grid)))
        poses = np.linspace(start, end, last + 1)
        xy = footprint(poses, a.wheels)
        hits = a.contacts(xy)
        nominal = np.dstack((xy, hits.z))
        top = np.maximum(hits.z[0], hits.z[-1]) + edge.crest + a.lim.swing_clearance
        order = list(edge.swing)
        n_w = len(order)
        boundaries = [int(round(k * last / n_w)) for k in range(n_w + 1)]
        done = 0
        knots = [Knot(State(0, 0), poses[0].copy(), nominal[0].copy())]
        for idx_w, w in enumerate(order):
            s0, s1 = boundaries[idx_w], boundaries[idx_w + 1]

            def make_feet(s, cur_done, swing_w=-1, t=0.0):
                f = nominal[s].copy()
                for cw in order:
                    anchor = -1 if (cur_done & (1 << cw)) else 0
                    f[cw] = nominal[anchor, cw]
                if swing_w >= 0:
                    f[swing_w] = (1.0 - t) * nominal[0, swing_w] + t * nominal[-1, swing_w]
                    f[swing_w, 2] = top[swing_w]
                return f

            if s1 == s0:
                knots.append(Knot(State(s0, done, w, s0, s0, False), poses[s0].copy(), make_feet(s0, done, w, 0.0)))
                knots.append(Knot(State(s0, done, w, s0, s0, True), poses[s0].copy(), make_feet(s0, done, w, 1.0)))
            else:
                for s in range(s0, s1 + 1):
                    t = (s - s0) / (s1 - s0)
                    knots.append(Knot(State(s, done, w, s0, s1, False), poses[s].copy(), make_feet(s, done, w, t)))
            done |= (1 << w)
            knots.append(Knot(State(s1, done), poses[s1].copy(), make_feet(s1, done)))
        return knots

    def plan_corridor(self, start, goal):
        pair = np.array([start, goal], dtype=float)
        valid, hits, _ = self._stances(pair)
        if not valid.all():
            raise ValueError("invalid start or goal stance")
        self.q[-2:] = pair
        self.patch[-2:], self.layer[-2:] = hits.patch, hits.layer
        self.z[-2:], self.margin[-2:] = hits.z, hits.margin.min(axis=1)
        starts = self._attach(self.size, True)
        goals = self._attach(self.size + 1, False)
        edges, expanded = self._search(starts, goals, set(), self.lim.expansions)
        paths = {i: self._corridor_path(e) for i, e in enumerate(edges) if e.swing}
        data, _, _ = _sample(self, edges, False, paths)
        q, xy, wheel, height, _ = data
        q[:, 2] = np.unwrap(q[:, 2])
        hits_s = self.atlas.contacts(xy)
        airborne = np.isfinite(height)
        w = wheel[airborne]
        hits_s.z[airborne, w] = height[airborne]
        hits_s.patch[airborne, w] = -1
        feet = np.dstack((xy, hits_s.z))
        contact = hits_s.patch >= 0
        mean_support = (hits_s.z * contact).sum(axis=1) / np.maximum(contact.sum(axis=1), 1)
        body_z = mean_support + self.atlas.robot.nominal_height
        samples = [
            dict(body=[float(x), float(y), float(body_z[i]), float(yaw)],
                 feet=feet[i].tolist(),
                 contact=contact[i].astype(int).tolist())
            for i, (x, y, yaw) in enumerate(q)
        ]
        return dict(format="five_point_v1", frame="world", units="m,rad", wheels=WHEELS,
                    expanded=expanded, transfers=len(paths), samples=samples)


def load_pcd_hfield_model(mjcf_path: Path, pts: np.ndarray, center, half_xy=1.6, res=0.025):
    cx, cy, _ = center
    nx = ny = int(round(2 * half_xy / res)) + 1
    xs = np.linspace(cx - half_xy, cx + half_xy, nx)
    ys = np.linspace(cy - half_xy, cy + half_xy, ny)
    xx, yy = np.meshgrid(xs, ys)
    mask = ((pts[:, 0] >= cx - half_xy - 0.1) & (pts[:, 0] <= cx + half_xy + 0.1) &
            (pts[:, 1] >= cy - half_xy - 0.1) & (pts[:, 1] <= cy + half_xy + 0.1))
    sub = pts[mask]
    Z = LinearNDInterpolator(sub[:, :2], sub[:, 2])(np.column_stack((xx.ravel(), yy.ravel()))).reshape(ny, nx)
    valid = np.isfinite(Z)
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    Z = Z[tuple(nearest)]
    z_min, z_max = float(Z.min()), float(Z.max())
    z_span = max(z_max - z_min, 1e-3)
    Z_norm = (Z - z_min) / z_span

    root = ET.parse(mjcf_path).getroot()
    compiler = root.find("compiler[@meshdir]")
    compiler.set("meshdir", str((mjcf_path.parent / compiler.get("meshdir")).resolve()))
    asset = root.find("asset") or ET.SubElement(root, "asset")
    ET.SubElement(asset, "hfield", name="pcd_terrain", nrow=str(ny), ncol=str(nx),
                  size=f"{half_xy} {half_xy} {z_span} 0.05")
    world = root.find("worldbody")
    for geom in list(world.findall("geom")):
        if geom.get("type") == "plane" or "floor" in (geom.get("name") or "").lower():
            world.remove(geom)
    ET.SubElement(world, "geom", name="pcd_hfield_geom", type="hfield", hfield="pcd_terrain",
                  pos=f"{cx} {cy} {z_min}", friction="1 0.01 0.01", rgba=".45 .52 .42 1", group="0")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_NATIVECCD
    model.hfield_data[:] = Z_norm.ravel()
    return model


def max_consecutive_under_three(loaded, time, dt):
    mask = (time >= 0.2) & (loaded.sum(axis=1) < 3)
    total_ms = float(mask.sum() * dt * 1e3)
    if not mask.any():
        return 0.0, 0.0
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    return round(total_ms, 1), round(float(np.max(ends - starts) * dt * 1e3), 1)


def run_one_method(method, robot, mapping, start, goal, is_pcd=False):
    """Single cold-start end-to-end trial: map already built -> coarse + spline + 2ms reference audit."""
    t0 = perf_counter()
    escalated = False
    guide = None
    ref = None
    reasons = []
    audit = None

    def try_corridor():
        pl = CorridorOnlyPlanner(mapping)
        g = pl.plan_corridor(start, goal)
        p = optimize(robot, g, Settings(wheel_adjust=0.004), atlas=pl.atlas)
        r = timed_reference(robot, p)
        rs, au = audit_reference(robot, pl.atlas, r, is_pcd=is_pcd)
        return g, r, rs, au

    def try_contact():
        pl = Planner(mapping)
        g = pl.plan(start, goal, smooth=False)
        g.update(format="five_point_v1", frame="world", units="m,rad", wheels=WHEELS)
        p = optimize(robot, g, Settings(wheel_adjust=0.004), atlas=pl.atlas)
        r = timed_reference(robot, p)
        rs, au = audit_reference(robot, pl.atlas, r, is_pcd=is_pcd)
        return g, r, rs, au

    try:
        if method == "CorridorOnly":
            guide, ref, reasons, audit = try_corridor()
        elif method == "ContactSearch":
            guide, ref, reasons, audit = try_contact()
        elif method == "OnDemandHybrid":
            try:
                guide, ref, reasons, audit = try_corridor()
                if reasons:
                    escalated = True
                    guide, ref, reasons, audit = try_contact()
            except Exception:
                escalated = True
                guide, ref, reasons, audit = try_contact()
        else:
            raise ValueError(method)
    except Exception as e:
        return dict(
            e2e_ms=1000.0 * (perf_counter() - t0),
            status="coarse_or_opt_failed",
            error=str(e),
            escalated=escalated,
            guide=guide,
            ref=None,
            reasons=[f"exception:{e}"],
            audit=None,
        )
    e2e_ms = 1000.0 * (perf_counter() - t0)
    status = "ref_accepted" if not reasons else "ref_rejected"
    return dict(
        e2e_ms=e2e_ms,
        status=status,
        error="",
        escalated=escalated,
        guide=guide,
        ref=ref,
        reasons=reasons,
        audit=audit,
    )


def build_scenarios():
    pcds = {s.name: s for s in sample_scenes(SAMPLES_DIR)}
    items = []
    # Representative synthetic scenarios (flat, ridge, tight stairs L45, asymmetric staggered steps)
    for label, sc_name, tread_m in [
        ("flat", "flat", None),
        ("ridge", "ridge", None),
        ("stairs_L45", "stairs", 0.45),
        ("staggered_steps", "staggered_steps", None),
    ]:
        w = scene(sc_name, tread_m=tread_m)
        items.append(dict(label=label, points=w.points, boxes=w.boxes, start=w.start, goal=w.goal,
                          center=(0.0, 0.0, 0.0), is_pcd=False))
    # Representative natural PCD scenarios (desert [fixed in 2A] + vocano [hard])
    for name in ("desert", "vocano"):
        sc = pcds[name]
        pts = read_cloud(SAMPLES_DIR / f"{name}.pcd")
        cx, cy, _ = sc.center
        items.append(dict(label=f"{name}_pcd", points=pts, boxes=None,
                          start=(cx - 0.75, cy, 0.0), goal=(cx + 0.75, cy, 0.0),
                          center=sc.center, is_pcd=True))
    return items


def main():
    args = run_options("exp2d", timing=True)
    n_cold = args.repeats
    scenarios = build_scenarios()
    methods = ("CorridorOnly", "ContactSearch", "OnDemandHybrid")
    all_out = {"n_cold_starts": n_cold, "timing_smoke_only": n_cold < 30, "scenarios": []}

    print(f"=== 2D Planner Comparison ({n_cold}x cold starts per scene & method, adaptive spline) ===")
    for sc in scenarios:
        label = sc["label"]
        t_m0 = perf_counter()
        mapping = PiecewiseQuadricMap().build(sc["points"], center=sc["center"])
        map_ms = round(1000.0 * (perf_counter() - t_m0), 2)
        if sc["is_pcd"]:
            model = load_pcd_hfield_model(args.model, sc["points"], sc["center"])
        else:
            model = load_model(args.model, sc["boxes"])
        robot = M20(model)

        sc_dir = args.output / label
        sc_dir.mkdir(parents=True, exist_ok=False)
        sc_rec = dict(scene=label, is_pcd=sc["is_pcd"], map_ms=map_ms, methods={})

        for m in methods:
            trials = []
            last_trial = None
            for _ in range(n_cold):
                tr = run_one_method(m, robot, mapping, sc["start"], sc["goal"], is_pcd=sc["is_pcd"])
                trials.append(tr["e2e_ms"])
                last_trial = tr
            if last_trial["guide"] is not None:
                (sc_dir / f"guide_{m}.json").write_text(
                    json.dumps(last_trial["guide"], allow_nan=False), encoding="utf-8"
                )
            p50 = round(float(np.percentile(trials, 50)), 2)
            p95 = round(float(np.percentile(trials, 95)), 2)
            mrec = dict(
                e2e_p50_ms=p50,
                e2e_p95_ms=p95,
                total_with_map_p50_ms=round(map_ms + p50, 2),
                total_with_map_p95_ms=round(map_ms + p95, 2),
                trial_ms=[round(x, 2) for x in trials],
                ref_status=last_trial["status"], reference_audit=last_trial["audit"],
                escalated=last_trial["escalated"],
                reference_flags=last_trial["reasons"], screening=LIMITS.report(),
                dynamics_ran=False,
                dynamics_completed=False,
                simulation=None,
            )
            if last_trial["status"] == "ref_accepted" and last_trial["ref"] is not None:
                try:
                    res = track(robot, last_trial["ref"])
                except (FloatingPointError, np.linalg.LinAlgError) as exc:
                    mrec.update(dynamics_ran=True, simulation=dict(
                        completed=False, passed=False, stop_reason="numerical_fault", error=str(exc)))
                    sc_rec["methods"][m] = mrec
                    print(label, m, "ABORT", exc)
                    continue
                met = tracking_metrics(robot, last_trial["ref"], res)
                loaded = res["normal_load"] > 1.0
                u3_tot, u3_max = max_consecutive_under_three(loaded, last_trial["ref"].time[:len(loaded)],
                                                             robot.model.opt.timestep)
                mrec["dynamics_ran"] = True
                mrec["dynamics_completed"] = bool(met["completed"])
                mrec["simulation"] = dict(
                    completed=bool(met["completed"]),
                    passed=met["passed"], tracking_flags=met["tracking_flags"],
                    stop_reason=met["stop_reason"], time_s=met["time_s"],
                    rms_pos_mm=round(met["rms_position_m"] * 1e3, 2),
                    max_wheel_err_mm=round(met["max_wheel_error_m"] * 1e3, 2),
                    max_slip_mm=round(max(met["lateral_travel_m"]) * 1e3, 2),
                    under_three_total_ms=u3_tot,
                    under_three_longest_ms=u3_max,
                    loaded_agreement_pct=round(met["loaded_agreement"] * 100.0, 2),
                    unwanted_samples=met["unwanted_samples"],
                    saturation_samples=met["saturation_samples"],
                )
            sc_rec["methods"][m] = mrec
            sim_str = ("DYN_NOT_RUN" if not mrec["dynamics_ran"] else
                       f"ABORT" if not mrec["dynamics_completed"] else
                       "REJECT" if not mrec["simulation"]["passed"] else
                       f"OK(rms={mrec['simulation']['rms_pos_mm']}mm,w={mrec['simulation']['max_wheel_err_mm']}mm,<3={mrec['simulation']['under_three_total_ms']}/{mrec['simulation']['under_three_longest_ms']}ms)")
            print(f"  {label:15s} | {m:14s} | map={map_ms:5.1f}ms | e2e P50={p50:6.1f} P95={p95:6.1f}ms | "
                  f"ref={mrec['ref_status']:20s} | esc={str(mrec['escalated']):5s} | {sim_str}")
        all_out["scenarios"].append(sc_rec)

    (args.output / "results_2d.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

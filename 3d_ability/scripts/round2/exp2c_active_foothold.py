"""Round 2C: Test whether active leg adjustment (K=1, 4, 8 configs per station) recovers continuous rolling
along a fixed body corridor before allowing single-wheel swing.

Evaluates:
- feasible station ratio
- full-route rolling connectivity (0 lifts)
- unified rolling + single-wheel swing graph DP (strictly verified transitions, NO silent fallbacks)
- joint change, lateral slip, lift count, first recovery station, compute time
- MuJoCo dynamics tracking (with independent collision terrain: boxes for synthetic, hfield for PCD)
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
from m20.spline import Settings, optimize
from quadric_map import PiecewiseQuadricMap, read_cloud
from quadric_map.contact_search import support_margin
from quadric_map.scenes import sample_scenes, synthetic_scenes
from quadric_map.stance import Atlas, footprint

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"
WHEELS = ["FL", "FR", "RL", "RR"]


def build_candidate_offsets():
    """Shared candidate grid per wheel in body frame: dx in [-8, +8] cm, dy in [-4, +4] cm (2 cm step)."""
    dxs = np.linspace(-0.08, 0.08, 9)
    dys = np.linspace(-0.04, 0.04, 5)
    gx, gy = np.meshgrid(dxs, dys, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel()))
    order = np.argsort(np.linalg.norm(pts, axis=1) + 1e-6 * np.abs(pts[:, 1]))
    return pts[order]


def station_candidates_for_wheel(atlas, base_q, w, offsets):
    """Return feasible world XYZ, (dx, dy) offsets, and layer IDs for wheel w at one body pose."""
    nom_xy = footprint(base_q[None], atlas.wheels)[0, w]
    yaw = base_q[2]
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    world_xy = nom_xy + offsets @ rot.T
    hits = atlas.contacts(world_xy)
    feet = np.column_stack((world_xy, hits.z))
    ok = (hits.patch >= 0) & atlas.wheel_ok(feet)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return np.empty((0, 3)), np.empty((0, 2)), np.empty(0, dtype=int)
    return feet[idx], offsets[idx], hits.layer[idx]


def evaluate_config_batch(robot, atlas, base_q, feet_batch, contact_mask=None):
    """Check M20 IK, joint limits, body clearance, and support margin for a batch of 4-foot configs."""
    m = len(feet_batch)
    if m == 0:
        return np.zeros(0, dtype=bool), np.empty((0, 6)), np.empty((0, 4, 3)), np.empty(0)
    if contact_mask is None:
        contact_mask = np.ones((m, 4), dtype=bool)
    q_arr = np.broadcast_to(base_q, (m, 3))
    opts = atlas.body_options(q_arr, feet_batch, contact_mask)
    has_z = opts.any(axis=1)
    mean_z = (feet_batch[:, :, 2] * contact_mask).sum(axis=1) / np.maximum(contact_mask.sum(axis=1), 1)
    target_z = mean_z + atlas.robot.nominal_height
    z_bins = atlas.z_bins
    body_z = np.full(m, np.nan)
    for i in np.flatnonzero(has_z):
        zs = z_bins[opts[i]]
        body_z[i] = zs[np.argmin(np.abs(zs - target_z[i]))]

    ok = has_z.copy()
    poses = np.zeros((m, 6))
    poses[:, :2] = base_q[:2]
    poses[:, 2] = np.where(has_z, body_z, atlas.robot.nominal_height)
    poses[:, 5] = base_q[2]
    legs = np.zeros((m, 4, 3))
    margins = np.full(m, -1.0)
    valid_idx = np.flatnonzero(ok)
    if len(valid_idx):
        l_sub, _, j_lim, slack = robot.ik(poses[valid_idx], feet_batch[valid_idx])
        com = robot.projected_com(poses[valid_idx], l_sub)
        cm = contact_mask[valid_idx]
        m_sub = np.full(len(valid_idx), -1.0)
        for k in range(len(valid_idx)):
            if cm[k].all():
                quad = feet_batch[valid_idx[k], [0, 1, 3, 2], :2]
                m_sub[k] = support_margin(quad[None], com[k:k + 1, :2])[0]
            elif cm[k].sum() == 3:
                tri = feet_batch[valid_idx[k], cm[k], :2]
                m_sub[k] = support_margin(tri[None], com[k:k + 1, :2])[0]
        min_req = np.where(cm.all(axis=1), 0.015, 0.025)
        ik_ok = ((j_lim.min(axis=(1, 2)) >= 0.02)
                 & (slack.min(axis=1) >= 0.005)
                 & (np.abs(l_sub[:, :, 0]).max(axis=1) <= 0.30)
                 & (m_sub >= min_req))
        ok[valid_idx] = ik_ok
        legs[valid_idx] = l_sub
        margins[valid_idx] = m_sub
    return ok, poses, legs, margins


def _select_wheel_branches(f, o, l, limit=7):
    """Keep nominal + intermediate lateral/longitudinal steps so smooth rolling chains exist."""
    if len(f) <= limit:
        return f, o, l
    chosen = [0]  # closest to nominal
    # Prioritize smooth lateral steps (dy=-0.02, -0.04, +0.02, +0.04) and longitudinal steps (dx=-0.04, +0.04)
    targets = [
        (0.0, -0.02), (0.0, -0.04), (0.0, 0.02), (0.0, 0.04),
        (-0.04, 0.0), (0.04, 0.0),
    ]
    for tx, ty in targets:
        if len(chosen) >= limit:
            break
        d = np.hypot(o[:, 0] - tx, o[:, 1] - ty)
        best_i = int(np.argmin(d))
        if best_i not in chosen:
            chosen.append(best_i)
    for idx in range(len(f)):
        if len(chosen) >= limit:
            break
        if idx not in chosen:
            chosen.append(idx)
    return f[chosen], o[chosen], l[chosen]


def generate_station_configs(robot, atlas, base_q, offsets, max_k=8, nominal_only=False):
    """
    Generate up to `max_k` diverse feasible 4-wheel rolling configurations at `base_q`.
    Ensures structured coverage of nominal, lateral-dodge (-y/+y), and longitudinal-shift branches
    instead of clustering all K configs around (0, 0).
    """
    sub_off = offsets[:1] if nominal_only else offsets
    per_w_feet, per_w_off, per_w_layer = [], [], []
    for w in range(4):
        f, o, l = station_candidates_for_wheel(atlas, base_q, w, sub_off)
        if not len(f):
            return []
        if not nominal_only:
            f, o, l = _select_wheel_branches(f, o, l, limit=7)
        per_w_feet.append(f)
        per_w_off.append(o)
        per_w_layer.append(l)

    # Build structured candidate pool:
    # 1) Nearest combos (Cartesian product of top-4 per wheel -> <= 256)
    # 2) Coordinated lateral shifts (all left wheels shifted -y/+y, or single-wheel lateral/lon escapes)
    top_n = [min(len(f), 4) for f in per_w_feet]
    grids = np.meshgrid(*[np.arange(n) for n in top_n], indexing="ij")
    combos_list = [np.column_stack([g.ravel() for g in grids])]

    if not nominal_only:
        # Also include single-wheel full-branch sweeps combined with nominal (index 0) on other 3 wheels
        extra = []
        for w in range(4):
            for idx in range(len(per_w_feet[w])):
                row = [0, 0, 0, 0]
                row[w] = idx
                extra.append(row)
        # Coordinated left-side (FL+RL) and right-side (FR+RR) lateral escapes
        for i_fl in range(len(per_w_feet[0])):
            for i_rl in range(len(per_w_feet[2])):
                if abs(per_w_off[0][i_fl, 1] - per_w_off[2][i_rl, 1]) <= 0.025:
                    extra.append([i_fl, 0, i_rl, 0])
        for i_fr in range(len(per_w_feet[1])):
            for i_rr in range(len(per_w_feet[3])):
                if abs(per_w_off[1][i_fr, 1] - per_w_off[3][i_rr, 1]) <= 0.025:
                    extra.append([0, i_fr, 0, i_rr])
        if extra:
            combos_list.append(np.asarray(extra, dtype=int))

    combos = np.unique(np.vstack(combos_list), axis=0)
    feet_batch = np.stack([per_w_feet[w][combos[:, w]] for w in range(4)], axis=1)
    off_batch = np.stack([per_w_off[w][combos[:, w]] for w in range(4)], axis=1)
    layer_batch = np.stack([per_w_layer[w][combos[:, w]] for w in range(4)], axis=1)

    off_norm = np.linalg.norm(off_batch, axis=2).sum(axis=1)
    order = np.argsort(off_norm)[:(320 if max_k > 1 else 64)]
    ok, poses, legs, margins = evaluate_config_batch(robot, atlas, base_q, feet_batch[order])
    valid = np.flatnonzero(ok)
    if not len(valid):
        return []

    def make_cfg(vi):
        oi = order[vi]
        return dict(
            pose=poses[vi],
            feet=feet_batch[oi],
            offset=off_batch[oi],
            legs=legs[vi],
            layer=layer_batch[oi],
            margin=float(margins[vi]),
            off_cost=float(off_norm[oi]),
        )

    if max_k == 1:
        return [make_cfg(valid[0])]

    # Diverse farthest-point / branch-preserving selection starting from closest-to-nominal feasible config
    chosen_vi = [int(valid[0])]
    chosen_off = [off_batch[order[valid[0]]]]

    # First ensure we include distinct lateral signs (-y and +y) if available
    rem_vi = [int(v) for v in valid[1:]]
    for score_fn in (
        lambda off: -off[:, 1].mean() - 0.3 * np.linalg.norm(off),   # strong -y dodge
        lambda off: off[:, 1].mean() - 0.3 * np.linalg.norm(off),    # strong +y dodge
        lambda off: -off[:, 0].mean() - 0.3 * np.linalg.norm(off),   # -x shift
        lambda off: off[:, 0].mean() - 0.3 * np.linalg.norm(off),    # +x shift
    ):
        if len(chosen_vi) >= max_k or not rem_vi:
            break
        best_v = max(rem_vi, key=lambda v: score_fn(off_batch[order[v]]))
        off_v = off_batch[order[best_v]]
        if min(np.max(np.linalg.norm(off_v - co, axis=1)) for co in chosen_off) >= 0.015:
            chosen_vi.append(best_v)
            chosen_off.append(off_v)
            rem_vi.remove(best_v)

    # Fill remaining slots up to max_k in order of small offset with >= 1.5 cm diversity
    for v in rem_vi:
        if len(chosen_vi) >= max_k:
            break
        off_v = off_batch[order[v]]
        if min(np.max(np.linalg.norm(off_v - co, axis=1)) for co in chosen_off) >= 0.015:
            chosen_vi.append(v)
            chosen_off.append(off_v)

    return [make_cfg(v) for v in chosen_vi]


def wheel_roll_ok(atlas, c0, c1, w, max_lat_step=0.025, max_lon_step=0.06):
    """Check if a single wheel w can roll continuously from c0 to c1."""
    if c0["layer"][w] != c1["layer"][w]:
        return False
    doff = c1["offset"][w] - c0["offset"][w]
    if abs(doff[1]) > max_lat_step + 1e-9 or abs(doff[0]) > max_lon_step + 1e-9:
        return False
    mid = 0.5 * (c0["feet"][w] + c1["feet"][w])
    hits = atlas.contacts(mid[None, :2])
    if hits.patch[0] < 0 or abs(hits.z[0] - mid[2]) > 0.02:
        return False
    if not atlas.wheel_ok(mid[None])[0]:
        return False
    return True


def transition_valid_roll(atlas, c0, c1, max_lat_step=0.025, max_lon_step=0.06):
    """Check if all 4 wheels can roll continuously from c0 to c1."""
    if np.any(c0["layer"] != c1["layer"]):
        return False, np.inf, 0.0, 0.0
    doff = c1["offset"] - c0["offset"]
    if np.max(np.abs(doff[:, 1])) > max_lat_step + 1e-9 or np.max(np.abs(doff[:, 0])) > max_lon_step + 1e-9:
        return False, np.inf, 0.0, 0.0
    mid_feet = 0.5 * (c0["feet"] + c1["feet"])
    hits = atlas.contacts(mid_feet[:, :2])
    if np.any(hits.patch < 0) or np.any(np.abs(hits.z - mid_feet[:, 2]) > 0.02):
        return False, np.inf, 0.0, 0.0
    if not atlas.wheel_ok(mid_feet).all():
        return False, np.inf, 0.0, 0.0
    yaw = 0.5 * (c0["pose"][5] + c1["pose"][5])
    lat_dir = np.array([-np.sin(yaw), np.cos(yaw)])
    df = c1["feet"][:, :2] - c0["feet"][:, :2]
    lat_slip = float(np.max(np.abs(df @ lat_dir)))
    joint_delta = float(np.sum(np.abs(c1["legs"] - c0["legs"])))
    cost = 2.0 * lat_slip + 0.15 * joint_delta + 0.5 * c1["off_cost"]
    return True, cost, joint_delta, lat_slip


def solve_rolling_dp(atlas, station_configs):
    """Find a continuous 4-wheel rolling chain across all stations using DP."""
    n = len(station_configs)
    if any(len(cs) == 0 for cs in station_configs):
        return None
    dp = [[(c["off_cost"], -1, 0.0, 0.0) for c in station_configs[0]]]
    for s in range(1, n):
        cur = []
        for c1 in station_configs[s]:
            best = (np.inf, -1, 0.0, 0.0)
            for i, c0 in enumerate(station_configs[s - 1]):
                if not np.isfinite(dp[s - 1][i][0]):
                    continue
                ok, step_cost, jd, ls = transition_valid_roll(atlas, c0, c1)
                if ok and dp[s - 1][i][0] + step_cost < best[0]:
                    best = (dp[s - 1][i][0] + step_cost, i, dp[s - 1][i][2] + jd, dp[s - 1][i][3] + ls)
            cur.append(best)
        dp.append(cur)
    last_costs = [x[0] for x in dp[-1]]
    best_j = int(np.argmin(last_costs))
    if not np.isfinite(last_costs[best_j]):
        return None
    chain = [station_configs[-1][best_j]]
    idx = best_j
    for s in range(n - 1, 0, -1):
        idx = dp[s][idx][1]
        chain.append(station_configs[s - 1][idx])
    chain.reverse()
    return dict(
        chain=chain,
        total_joint_rad=round(dp[-1][best_j][2], 3),
        total_lat_slip_m=round(dp[-1][best_j][3], 4),
    )


def verify_single_wheel_swing(robot, atlas, c_start, c_end, w_sw, span_steps):
    """
    Strictly verify a single-wheel swing of wheel `w_sw` from `c_start` to `c_end` across `span_steps`.
    Requires:
    - All 3 support wheels remain continuously supported on grounded terrain with wheel_ok along the span
    - Swinging wheel `w_sw` clears terrain (`atlas.wheel_ok`) at height `lift_z`
    - Every preload, swing, and touchdown sample passes M20 IK + 3-wheel tripod CoM margin + body clearance
    Returns `(ok, swing_samples, joint_delta, lat_slip)`.
    """
    other = [w for w in range(4) if w != w_sw]
    # Check support wheels stay on same layer and don't laterally teleport
    for w in other:
        if c_start["layer"][w] != c_end["layer"][w]:
            return False, None, 0.0, 0.0
        doff = c_end["offset"][w] - c_start["offset"][w]
        if abs(doff[1]) > 0.025 * max(span_steps, 1) + 1e-9 or abs(doff[0]) > 0.06 * max(span_steps, 1) + 1e-9:
            return False, None, 0.0, 0.0

    lift_z = max(c_start["feet"][w_sw, 2], c_end["feet"][w_sw, 2]) + 0.145
    gap_n = max(6, span_steps * 3)

    tri0 = np.delete(c_start["feet"][:, :2], w_sw, axis=0)
    b_start = c_start["pose"].copy()
    b_shift0 = b_start.copy()
    b_shift0[:2] = 0.55 * b_start[:2] + 0.45 * tri0.mean(axis=0)

    tri1 = np.delete(c_end["feet"][:, :2], w_sw, axis=0)
    b_end = c_end["pose"].copy()
    b_shift1 = b_end.copy()
    b_shift1[:2] = 0.55 * b_end[:2] + 0.45 * tri1.mean(axis=0)

    # Verify preload shift (4 grounded)
    samples = []
    for t in np.linspace(0.0, 1.0, 5)[1:]:
        bt = b_start + t * (b_shift0 - b_start)
        ok_p, p_p, _, _ = evaluate_config_batch(robot, atlas, np.array([bt[0], bt[1], bt[5]]), c_start["feet"][None])
        if not ok_p[0]:
            return False, None, 0.0, 0.0
        bt[2] = p_p[0, 2]
        samples.append(dict(body=[float(bt[0]), float(bt[1]), float(bt[2]), float(bt[5])],
                            feet=c_start["feet"].tolist(), contact=[1, 1, 1, 1]))

    # Verify swing across span (3 grounded + 1 airborne)
    prev_legs = c_start["legs"]
    joint_delta = 0.0
    lat_slip = 0.0
    for k in range(1, gap_n):
        u = k / gap_n
        bt = b_shift0 + u * (b_shift1 - b_shift0)
        ft = c_start["feet"] + u * (c_end["feet"] - c_start["feet"])
        # Project the 3 support wheels onto actual terrain surface and check support + wheel_ok
        sup_xy = ft[other, :2]
        hits = atlas.contacts(sup_xy)
        if np.any(hits.patch < 0):
            return False, None, 0.0, 0.0
        ft[other, 2] = hits.z
        if not atlas.wheel_ok(ft[other]).all():
            return False, None, 0.0, 0.0
        ft[w_sw, 2] = max(ft[w_sw, 2], lift_z)
        if not atlas.wheel_ok(ft[w_sw:w_sw + 1])[0]:
            return False, None, 0.0, 0.0

        cm = np.ones((1, 4), dtype=bool)
        cm[0, w_sw] = False
        ok_b, p_b, l_b, _ = evaluate_config_batch(robot, atlas, np.array([bt[0], bt[1], bt[5]]), ft[None], cm)
        if not ok_b[0]:
            return False, None, 0.0, 0.0
        bt[2] = p_b[0, 2]
        joint_delta += float(np.sum(np.abs(l_b[0] - prev_legs)))
        prev_legs = l_b[0]
        c_list = [1, 1, 1, 1]
        c_list[w_sw] = 0
        samples.append(dict(body=[float(bt[0]), float(bt[1]), float(bt[2]), float(bt[5])],
                            feet=ft.tolist(), contact=c_list))

    # Verify touchdown & recenter (4 grounded)
    for t in np.linspace(0.0, 1.0, 5):
        bt = b_shift1 + t * (b_end - b_shift1)
        ok_t, p_t, _, _ = evaluate_config_batch(robot, atlas, np.array([bt[0], bt[1], bt[5]]), c_end["feet"][None])
        if not ok_t[0]:
            return False, None, 0.0, 0.0
        bt[2] = p_t[0, 2]
        samples.append(dict(body=[float(bt[0]), float(bt[1]), float(bt[2]), float(bt[5])],
                            feet=c_end["feet"].tolist(), contact=[1, 1, 1, 1]))

    yaw = 0.5 * (c_start["pose"][5] + c_end["pose"][5])
    lat_dir = np.array([-np.sin(yaw), np.cos(yaw)])
    df = c_end["feet"][other, :2] - c_start["feet"][other, :2]
    lat_slip = float(np.max(np.abs(df @ lat_dir)))
    return True, samples, joint_delta, lat_slip


def solve_rolling_or_swing_dp(robot, atlas, station_configs, max_swing_span=7):
    """
    Unified, strictly verified Graph DP over `(station, config_idx)`.
    Every transition is EITHER:
      - Verified 4-wheel continuous roll (`s -> s+1`, lifts += 0), OR
      - Verified single-wheel swing (`s0 -> s1`, `1 <= s1-s0 <= max_swing_span`, lifts += 1).
    ZERO silent fallbacks: if no verified chain connects station 0 to station n-1, returns connected=False.
    """
    n = len(station_configs)
    if not len(station_configs[0]) or not len(station_configs[-1]):
        return dict(connected=False, reason="start or goal has no 4-wheel stance",
                    lifts=0, first_recovery_station=None)

    # DP state: dp[s][j] = (cost, lifts, prev_s, prev_i, kind, extra_samples, total_jd, total_ls)
    LIFT_PENALTY = 5.0
    dp = [[(np.inf, 999, -1, -1, "", None, 0.0, 0.0) for _ in station_configs[s]] for s in range(n)]
    for j, c in enumerate(station_configs[0]):
        dp[0][j] = (c["off_cost"], 0, -1, -1, "start", None, 0.0, 0.0)

    furthest_s = 0
    for s in range(n - 1):
        reachable_i = [i for i in range(len(station_configs[s])) if np.isfinite(dp[s][i][0])]
        if not reachable_i:
            continue
        furthest_s = max(furthest_s, s)

        # 1) Try 4-wheel continuous rolling edges to s+1
        rolled_to_next = False
        for i in reachable_i:
            c0 = station_configs[s][i]
            base_cost, base_lifts, _, _, _, _, base_jd, base_ls = dp[s][i]
            for j, c1 in enumerate(station_configs[s + 1]):
                ok, scost, jd, ls = transition_valid_roll(atlas, c0, c1)
                if ok:
                    rolled_to_next = True
                    nc = base_cost + scost
                    if nc < dp[s + 1][j][0]:
                        dp[s + 1][j] = (nc, base_lifts, s, i, "roll", None, base_jd + jd, base_ls + ls)

        # 2) Allow single-wheel swing edges from s to s1 in [s+1 .. min(n-1, s+max_swing_span)]
        # To keep runtime tight while remaining exact on recovery, try best reachable configs at s
        # whenever rolling didn't cover s+1 OR when s+1 is empty/blocked.
        if not rolled_to_next or not len(station_configs[s + 1]):
            best_src = sorted(reachable_i, key=lambda idx: dp[s][idx][0])[:min(3, len(reachable_i))]
            for span in range(1, min(max_swing_span, n - 1 - s) + 1):
                s1 = s + span
                if not len(station_configs[s1]):
                    continue
                # Try bridging s -> s1 via single-wheel swing (check each candidate wheel)
                found_bridge = False
                for i in best_src:
                    c0 = station_configs[s][i]
                    base_cost, base_lifts, _, _, _, _, base_jd, base_ls = dp[s][i]
                    for j, c1 in enumerate(station_configs[s1][:min(3, len(station_configs[s1]))]):
                        # Determine which wheels need swinging: any wheel failing roll or blocked in interior
                        failing = [w for w in range(4) if not wheel_roll_ok(
                            atlas, c0, c1, w,
                            max_lat_step=0.025 * span, max_lon_step=0.06 * span)]
                        if len(failing) == 0:
                            # If span > 1, check which wheel was blocked in interior (s+1..s1-1)
                            # Try each wheel whose midpoint failed, or all 4 if unclear
                            cand_wheels = list(range(4))
                        elif len(failing) == 1:
                            cand_wheels = failing
                        else:
                            continue  # >=2 wheels simultaneously need lifting -> not a single-wheel swing!
                        for w_sw in cand_wheels:
                            ok_sw, sw_samples, jd, ls = verify_single_wheel_swing(robot, atlas, c0, c1, w_sw, span)
                            if ok_sw:
                                found_bridge = True
                                nc = base_cost + LIFT_PENALTY + 2.0 * ls + 0.15 * jd + 0.5 * c1["off_cost"]
                                if nc < dp[s1][j][0]:
                                    dp[s1][j] = (nc, base_lifts + 1, s, i, f"swing_{WHEELS[w_sw]}",
                                                 sw_samples, base_jd + jd, base_ls + ls)
                                break  # one valid swing wheel for this (i, j) pair suffices
                if found_bridge:
                    # Prefer shortest valid bridge span to avoid skipping unnecessarily
                    break

    last_costs = [x[0] for x in dp[-1]]
    if not last_costs or not np.isfinite(min(last_costs)):
        return dict(
            connected=False,
            reason=f"blocked after station {furthest_s}/{n - 1} (no 4-wheel roll or single-wheel swing bridge)",
            lifts=0,
            first_recovery_station=None,
        )

    best_j = int(np.argmin(last_costs))
    final_state = dp[-1][best_j]
    # Backtrack path
    edges = []
    cur_s, cur_j = n - 1, best_j
    while cur_s > 0:
        _, _, ps, pi, kind, extra, _, _ = dp[cur_s][cur_j]
        edges.append((ps, pi, cur_s, cur_j, kind, extra))
        cur_s, cur_j = ps, pi
    edges.reverse()

    samples = []
    c_init = station_configs[0][cur_j]
    samples.append(dict(
        body=[float(c_init["pose"][0]), float(c_init["pose"][1]), float(c_init["pose"][2]), float(c_init["pose"][5])],
        feet=c_init["feet"].tolist(),
        contact=[1, 1, 1, 1],
    ))
    first_recovery = None
    swing_events = []
    for ps, pi, ns, nj, kind, extra in edges:
        if kind.startswith("swing_"):
            if first_recovery is None:
                first_recovery = int(ps)
            swing_events.append(f"{kind}@{ps}->{ns}")
            samples.extend(extra)
        c_end = station_configs[ns][nj]
        samples.append(dict(
            body=[float(c_end["pose"][0]), float(c_end["pose"][1]), float(c_end["pose"][2]), float(c_end["pose"][5])],
            feet=c_end["feet"].tolist(),
            contact=[1, 1, 1, 1],
        ))

    guide = dict(format="five_point_v1", frame="world", units="m,rad", wheels=WHEELS, samples=samples)
    return dict(
        connected=True,
        lifts=int(final_state[1]),
        first_recovery_station=first_recovery,
        swing_events=swing_events,
        total_joint_rad=round(final_state[6], 3),
        total_lat_slip_m=round(final_state[7], 4),
        guide=guide,
    )


def load_pcd_hfield_model(mjcf_path: Path, pts: np.ndarray, center, half_xy=1.6, res=0.025):
    """Build an independent MuJoCo heightfield directly from raw point cloud (no quadric map)."""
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


def eval_mujoco(robot, atlas, guide, guide_path=None, *, is_pcd=False):
    """Run adaptive spline optimization, kinematic audit, and MuJoCo tracking on a verified guide."""
    if guide_path is not None:
        guide_path.write_text(json.dumps(guide, indent=2), encoding="utf-8")
    try:
        plan = optimize(robot, guide, Settings(wheel_adjust=0.004), atlas=atlas)
        ref = timed_reference(robot, plan)
        flags, aud = audit_reference(robot, atlas, ref, is_pcd=is_pcd)
        if flags:
            return dict(dynamics_ran=False, passed=False, reference_flags=flags, audit=aud)
        sim = track(robot, ref)
        met = tracking_metrics(robot, ref, sim)
        return dict(
            dynamics_ran=True, reference_flags=[], completed=bool(met["completed"]),
            passed=met["passed"], tracking_flags=met["tracking_flags"],
            stop_reason=met["stop_reason"], time_s=met["time_s"],
            max_pen_mm=round(float(aud["max_penetration_m"]) * 1e3, 2),
            rms_pos_mm=round(float(met["rms_position_m"]) * 1e3, 2),
            max_wheel_err_mm=round(float(met["max_wheel_error_m"]) * 1e3, 2),
            max_slip_mm=round(float(max(met["lateral_travel_m"])) * 1e3, 2),
            under_three_ms=round(float(met["under_three_loaded_s"]) * 1e3, 1),
            unwanted=int(met["unwanted_samples"]),
            saturation=int(met["saturation_samples"]),
        )
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        return dict(passed=False, stop_reason="numerical_fault", error=str(exc))
    except Exception as e:
        return dict(passed=False, error=str(e))


def run_corridor_case(name, mapping, boxes, poses_xyyaw, *, model_path, output, mj_model=None, run_mujoco=True):
    case_dir = output / name
    case_dir.mkdir(parents=True, exist_ok=False)
    robot = M20(mj_model if mj_model is not None else load_model(model_path, boxes))
    atlas = Atlas(mapping, merge_continuous_seams=True)
    offsets = build_candidate_offsets()
    n = len(poses_xyyaw)

    out = dict(case=name, stations=n, screening=LIMITS.report(), terrain_collision=("hfield" if mj_model is not None else "boxes"), methods={})
    if not run_mujoco:
        out.update(terrain_collision="not_evaluated", skip_reason="map_only_no_physical_void")
    cache = {}
    for mlabel, max_k, nom_only in [("nominal", 1, True), ("K1_greedy", 1, False), ("K4_dp", 4, False), ("K8_dp", 8, False)]:
        t0 = perf_counter()
        sc = [generate_station_configs(robot, atlas, poses_xyyaw[s], offsets, max_k=max_k, nominal_only=nom_only)
              for s in range(n)]
        gen_ms = 1000.0 * (perf_counter() - t0)
        cache[mlabel] = sc

        t_dp = perf_counter()
        dp_res = solve_rolling_dp(atlas, sc)
        dp_ms = 1000.0 * (perf_counter() - t_dp)
        feas_cnt = sum(1 for cs in sc if len(cs) > 0)
        rec = dict(
            feasible_stations=feas_cnt,
            feasible_ratio_pct=round(100.0 * feas_cnt / n, 1),
            roll_connected=(dp_res is not None),
            lifts=0,
            gen_ms=round(gen_ms, 1),
            dp_ms=round(dp_ms, 2),
            total_ms=round(gen_ms + dp_ms, 1),
            total_joint_rad=dp_res["total_joint_rad"] if dp_res else None,
            total_lat_slip_m=dp_res["total_lat_slip_m"] if dp_res else None,
            simulation=None,
        )
        if dp_res is not None and run_mujoco:
            guide = dict(
                format="five_point_v1", frame="world", units="m,rad", wheels=WHEELS,
                samples=[dict(body=[float(c["pose"][0]), float(c["pose"][1]), float(c["pose"][2]), float(c["pose"][5])],
                              feet=c["feet"].tolist(), contact=[1, 1, 1, 1]) for c in dp_res["chain"]],
            )
            rec["simulation"] = eval_mujoco(robot, atlas, guide, case_dir / f"guide_{mlabel}.json", is_pcd=mj_model is not None)
        out["methods"][mlabel] = rec

    # Strictly verified Rolling + Single-Wheel Swing DP on nominal and K8
    for base_label, src_key in [("nominal_plus_swing", "nominal"), ("K8_plus_swing", "K8_dp")]:
        t0 = perf_counter()
        sw = solve_rolling_or_swing_dp(robot, atlas, cache[src_key])
        sw_ms = 1000.0 * (perf_counter() - t0)
        srec = dict(
            connected=sw["connected"],
            lifts=sw["lifts"],
            first_recovery_station=sw["first_recovery_station"],
            swing_events=sw.get("swing_events", []),
            reason=sw.get("reason", ""),
            solve_ms=round(sw_ms, 1),
            total_joint_rad=sw.get("total_joint_rad"),
            total_lat_slip_m=sw.get("total_lat_slip_m"),
            simulation=None,
        )
        if sw["connected"] and run_mujoco:
            srec["simulation"] = eval_mujoco(robot, atlas, sw["guide"], case_dir / f"guide_{base_label}.json", is_pcd=mj_model is not None)
        out["methods"][base_label] = srec
    return out


def main():
    args = run_options("exp2c")
    syn = {s.name: s for s in synthetic_scenes()}
    pcds = {s.name: s for s in sample_scenes(SAMPLES_DIR)}
    results = []
    paths = dict(model_path=args.model, output=args.output)

    # The two voids only exist in the map. Keep them graph-only.
    # Case 1: l_shape_with_hole grazing corridor (y = -0.40, x in [-1.0, 0.2], 5cm step -> FL/RL graze hole)
    m_hole = PiecewiseQuadricMap().build(syn["l_shape_with_hole"].points)
    xs_h = np.linspace(-1.0, 0.2, 25)
    q_h = np.column_stack((xs_h, np.full_like(xs_h, -0.40), np.zeros_like(xs_h)))
    results.append(run_corridor_case("l_shape_hole_graze", m_hole, [], q_h, run_mujoco=False, **paths))

    # Case 2: ridge (9cm bump centered under FL at x=0, y=0.225; body straight y=0)
    w_ridge = scene("ridge")
    m_ridge = PiecewiseQuadricMap().build(w_ridge.points)
    xs_r = np.linspace(-0.65, -0.05, 13)
    q_r = np.column_stack((xs_r, np.zeros_like(xs_r), np.zeros_like(xs_r)))
    results.append(run_corridor_case("ridge_9cm_straight", m_ridge, w_ridge.boxes, q_r, run_mujoco=True, **paths))

    # Case 3: desert.pcd with carved 8cm-radius void grazing FL/RL nominal line (y = cy + 0.28)
    s_d = pcds["desert"]
    pts_d = read_cloud(SAMPLES_DIR / "desert.pcd")
    cx, cy, _ = s_d.center
    pts_d_void = pts_d[np.hypot(pts_d[:, 0] - cx, pts_d[:, 1] - (cy + 0.28)) >= 0.08]
    m_d_void = PiecewiseQuadricMap().build(pts_d_void, center=s_d.center)
    xs_d = np.linspace(cx - 0.75, cx + 0.75, 31)
    q_d = np.column_stack((xs_d, np.full_like(xs_d, cy), np.zeros_like(xs_d)))
    results.append(run_corridor_case("desert_fl_edge_void", m_d_void, [], q_d, run_mujoco=False, **paths))

    # Case 4: vocano.pcd natural straight corridor (independent hfield collision)
    s_v = pcds["vocano"]
    pts_v = read_cloud(SAMPLES_DIR / "vocano.pcd")
    m_v = PiecewiseQuadricMap().build(pts_v, center=s_v.center)
    vx, vy, _ = s_v.center
    xs_v = np.linspace(vx - 0.75, vx + 0.75, 31)
    q_v = np.column_stack((xs_v, np.full_like(xs_v, vy), np.zeros_like(xs_v)))
    results.append(run_corridor_case("vocano_pcd_straight", m_v, [], q_v,
                                     mj_model=load_pcd_hfield_model(args.model, pts_v, s_v.center), **paths))

    print("=== 2C Active Foothold Adjustment vs Multi-Config DP vs Strictly Verified Single-Wheel Swing ===")
    for r in results:
        print(f"\n[{r['case']}] ({r['stations']} stations, collision={r['terrain_collision']})")
        for mk, mv in r["methods"].items():
            if "feasible_stations" in mv:
                print(f"  {mk:20s} | feas={mv['feasible_stations']:2d}/{r['stations']} ({mv['feasible_ratio_pct']:5.1f}%) | "
                      f"roll_ok={str(mv['roll_connected']):5s} | t={mv['total_ms']:5.1f}ms | dJ={mv['total_joint_rad']} | "
                      f"lat={mv['total_lat_slip_m']}m | sim={mv['simulation']}")
            else:
                print(f"  {mk:20s} | conn={str(mv['connected']):5s} | lifts={mv['lifts']} | "
                      f"first_rec={mv['first_recovery_station']} | ev={mv['swing_events']} | "
                      f"reason={mv['reason']} | sim={mv['simulation']}")

    (args.output / "results_2c.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

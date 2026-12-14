"""Compare four planners on the same prescribed yaw arcs and wheelbase windows."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import mujoco
import numpy as np
import scipy
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import Bounds, LinearConstraint, milp

from m20.model import M20, load_model
from m20.rolling import rolling_reference
from m20.scenes import scene
from m20.simulation import audit_reference, track, tracking_metrics
from m20.viability import backward, recover
from probe_rolling_turn import check_rim
from quadric_map import PiecewiseQuadricMap
from quadric_map.stance import Atlas

BOUND_M = .12
TOL_M = 1e-7


def oracle(yaw, windows, *, presolve=True):
    """Independent full-horizon feasibility LP/MILP, one binary per split arc."""
    n = len(yaw)
    split = len(windows[0]) == 2
    width = 2*n if split else n
    matrix = np.zeros((n, width))
    matrix[:, :n] = np.tril(np.ones((n, n)))*yaw
    cap = np.full(n, BOUND_M)
    cap[-1] = 0.
    constraints = [LinearConstraint(matrix, -cap, cap)]
    lower = [w[0][0] for w in windows]
    upper = [w[-1][1] for w in windows]
    if split:
        # l lies between a+(c-a)z and b+(d-b)z for [a,b] union [c,d].
        a, b, c, d = np.array(windows).reshape(n, 4).T
        constraints.extend([
            LinearConstraint(np.c_[np.eye(n), np.diag(a-c)], a, np.inf),
            LinearConstraint(np.c_[np.eye(n), np.diag(b-d)], -np.inf, b)])
        lower.extend([0.]*n)
        upper.extend([1.]*n)
    result = milp(np.zeros(width), integrality=np.arange(width) >= n,
                  bounds=Bounds(lower, upper), constraints=constraints,
                  options={"presolve": presolve})
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:n].tolist()


def check(profile, yaw, windows):
    """Verify a witness against the original constraints, without using sets."""
    if profile is None:
        return False
    s = np.cumsum(np.multiply(yaw, profile))
    valid = (len(profile) == len(windows) and abs(s[-1]) <= TOL_M
             and abs(s).max() <= BOUND_M + TOL_M
             and all(any(a-TOL_M <= x <= b+TOL_M for a, b in w)
                     for x, w in zip(profile, windows)))
    if not valid:
        raise AssertionError((profile, yaw, windows, s))
    return True


def compare(yaw, windows, nominal):
    row = dict(yaw_rad=list(yaw), windows_m=windows)
    for mode in ("oracle", "union", "hull", "local"):
        start = perf_counter_ns()
        if mode == "oracle":
            profile = oracle(yaw, windows)
            possible = profile is not None
        else:
            if mode == "local":
                sets = [[(-BOUND_M, BOUND_M)]]*len(yaw) + [[(0., 0.)]]
            else:
                sets = backward(yaw, windows, BOUND_M, hull=mode == "hull")
            possible = any(a <= 1e-12 and b >= -1e-12 for a, b in sets[0])
            profile = recover(yaw, windows, sets, nominal) if possible else None
        elapsed = (perf_counter_ns()-start)/1000
        ok = check(profile, yaw, windows)
        row[mode] = dict(lengths_m=profile, found=ok, us=elapsed)
        if mode != "local":
            row[mode]["predicted"] = possible
        if mode == "union":
            row[mode]["max_components"] = max(map(len, sets))
    return row


def problems(seed, alternating=False):
    rng = np.random.default_rng(seed)
    for n in (2, 4, 8, 16):
        for _ in range(64):
            yaw = np.deg2rad(rng.uniform(8., 32., n)*rng.choice([-1, 1], n)).tolist()
            if alternating:
                yaw = [(-1)**i*abs(u) for i, u in enumerate(yaw)]
            # Matched pairs remove just the interior gap for the continuous case.
            cuts = np.sort(rng.uniform(.20, .46, (n, 4)), axis=1).tolist()
            yield yaw, [[(a, d)] for a, _, _, d in cuts]
            yield yaw, [[(a, b), (c, d)] for a, b, c, d in cuts]


def summarize(rows):
    truth = np.array([r["oracle"]["found"] for r in rows])
    summary = dict(count=len(rows))
    for mode in ("oracle", "union", "hull", "local"):
        stats = [r[mode] for r in rows]
        found = np.array([s["found"] for s in stats])
        times = [s["us"] for s in stats]
        entry = dict(found=int(sum(found)), disagreement=int(sum(truth != found)),
                     p50_p95_us=np.percentile(times, [50, 95]).tolist())
        if mode != "local":
            predicted = np.array([s["predicted"] for s in stats])
            entry.update(false_yes=int(sum(predicted & ~truth)),
                         false_no=int(sum(~predicted & truth)))
        summary[mode] = entry
    summary["max_components"] = max(r["union"]["max_components"] for r in rows)
    return summary


def crosscheck(folder):
    """Independently repeat every reference solve without presolve."""
    rows = json.loads((folder/"instances.json").read_text(encoding="utf-8"))
    changed = []
    for i, row in enumerate(rows):
        yaw, windows = row["yaw_rad"], row["windows_m"]
        start = perf_counter_ns()
        profile = oracle(yaw, windows, presolve=False)
        us = (perf_counter_ns()-start)/1000
        ok = check(profile, yaw, windows)
        if ok != row["oracle"]["found"]:
            changed.append(dict(index=i, lengths_m=profile))
        row["oracle"] = dict(found=ok, predicted=ok, us=us)
    return dict(changed=changed, continuous=summarize(rows[::2]), split=summarize(rows[1::2]))


def arc_parts(state, turn, half, stop_at_zero):
    """Split at a rim switch, preserving curvature and total arc duration."""
    end = state + turn*half
    if stop_at_zero and min(state, end) < -1e-10 and max(state, end) > 1e-10:
        fraction = -state/(turn*half)
        return [fraction, 1.-fraction]
    return [1.]


def reference(robot, yaw, lengths, stop_at_zero):
    """Advance 0.16 m per arc, 0.12 m per straight transition, with rest knots."""
    dt = robot.model.opt.timestep
    nominal = robot.hips[0, 0]
    last = np.array([nominal, 0., 0.])
    segments = []
    state = 0.
    for i, length in enumerate([*lengths, nominal]):
        targets = [(length, 0., .12, 1.4)]
        if i < len(yaw):
            parts = arc_parts(state, yaw[i], length, stop_at_zero)
            for fraction in parts:
                targets.append((length, yaw[i]*fraction, .16*fraction, 1.6/len(parts)))
            state += yaw[i]*length
        for half, turn, advance, duration in targets:
            u = np.linspace(0., 1., round(duration/dt)+1)[:-1, None]
            end = np.array([half, last[1]+turn, last[2]+advance])
            segments.append(last+(end-last)*u**3*(10.-15.*u+6.*u**2))
            last = end
    hold = round(.4/dt)
    half, angle, travel = np.pad(np.vstack([*segments, last]), ((hold, hold), (0, 0)),
                                 mode="edge").T
    direction = np.c_[np.cos(angle), np.sin(angle)]
    xy = cumulative_trapezoid(direction, x=travel, axis=0, initial=0.)
    return rolling_reference(robot, half, angle, xy=xy-xy[-1]/2, travel=travel)


def evaluate(robot, atlas, path, yaw, lengths, stop_at_zero):
    ref = reference(robot, yaw, lengths, stop_at_zero)
    flags, audit = audit_reference(robot, atlas, ref)
    entry = dict(reference_flags=flags, audit=audit, passed=False)
    if flags:
        return entry
    speed = check_rim(robot, ref)
    result = track(robot, ref)
    metrics = tracking_metrics(robot, ref, result)
    leg_delta = (result["q"][-1, 7:]-ref.q[0, 7:]).reshape(4, 4)[:, :3]
    error = float(np.rad2deg(np.max(abs(leg_delta))))
    entry.update(peak_rim_m_s=speed, tracking=metrics, end_leg_deg=error,
                 passed=bool(metrics["passed"] and speed < .001 and error < 1.))
    np.savez_compressed(path, time=ref.time, reference=ref.q, pose=ref.pose,
                        feet=ref.feet, contact=ref.contact, **result)
    return entry


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=61214)
    parser.add_argument("--followup", action="store_true",
                        help="Alternate turn signs and stop at interior rim switches")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    robot = M20(load_model(args.model))
    nominal = float(robot.hips[0, 0])
    compare([.1, -.1], [[(.2, .3), (.4, .46)]]*2, nominal)
    rows = [compare(y, w, nominal) for y, w in problems(args.seed, args.followup)]
    save(out/"instances.json", rows)
    report = dict(seed=args.seed, followup=args.followup,
                  scipy=scipy.__version__, mujoco=mujoco.__version__,
                  nominal_m=nominal, continuous=summarize(rows[::2]), split=summarize(rows[1::2]))
    save(out/"crosscheck.json", crosscheck(out))
    print(report, flush=True)
    cases = []
    for turns in ([18, -18], [24, -16], [-16, 24], [20, -26, 14]):
        y = np.deg2rad(turns).tolist()
        cases.append(compare(y, [[(.20, .26), (.32, .46)]]*len(y), nominal))
    if args.followup:
        # First feasible two-arc split instance missed by local selection.
        cases.append(next(r for r in rows[1::2] if len(r["yaw_rad"]) == 2
                          and r["union"]["found"] and not r["local"]["found"]))
    save(out/"selection.json", cases)
    atlas = Atlas(PiecewiseQuadricMap().build(scene("flat").points))
    for i, case in enumerate(cases):
        cache = {}
        for mode in ("union", "local", "hull", "oracle"):
            profile = case[mode]["lengths_m"]
            if profile is None:
                continue
            key = tuple(np.round(profile, 10))
            if key not in cache:
                path = out/f"{i}_{mode}.npz"
                cache[key] = (path.name, evaluate(robot, atlas, path, case["yaw_rad"],
                                                  profile, args.followup))
                print(i, mode, profile, cache[key][1]["passed"], flush=True)
            name, metrics = cache[key]
            case[mode].update(run=name, evaluation=metrics)
    save(out/"results.json", dict(**report, cases=cases))


if __name__ == "__main__":
    main()

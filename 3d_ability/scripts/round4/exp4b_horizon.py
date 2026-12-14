"""Matched endpoint trajectory ablation on two consecutive ridges (SI units)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import scipy

from m20.model import M20, load_model
from m20.safety import LIMITS
from m20.simulation import Reference, timed_reference, track, tracking_metrics
from m20.spline import optimize
from probe_route_choice import bypass
from quadric_map import MapConfig, PiecewiseQuadricMap
from round2.exp2d_planner_compare import CorridorOnlyPlanner
from round3.exp3a_two_obstacles import (
    COMPRESSION, X_MID, build_two_obstacle_scene, lane_change_reference,
    lift_reference, screen_reference,
)


def join(a: Reference, b: Reference) -> Reference:
    """Join stopped references without resetting simulated state or wheel spin."""
    q = b.q.copy()
    q[:, 10::4] += a.q[-1, 10::4] - q[0, 10::4]
    if not np.isclose(a.time[1], b.time[1], atol=1e-12, rtol=0):
        raise ValueError("clock mismatch")
    parts = []
    for name in ("pose", "feet", "contact", "q", "dq", "ddq"):
        left = getattr(a, name)
        right = q if name == "q" else getattr(b, name)
        if not np.allclose(left[-1], right[0], atol=1e-7, rtol=0):
            raise ValueError(f"join mismatch in {name}")
        parts.append(np.concatenate((left, right[1:])))
    return Reference(np.arange(len(parts[0])) * a.time[1], *parts)


def cases(seed: int, validation: bool = False) -> list[dict]:
    """Pair mirrors and obstacle positions at identical approach and gap."""
    rng = np.random.default_rng(seed)
    requests = []
    for lo, hi in ((.40, .48), (.55, .75), (.85, 1.05)):
        for mu0 in (.4, 1.):
            gap = round(float(rng.uniform(lo, hi)), 3)
            start = round(float(rng.uniform(-.91, -.73)), 3)
            for mu in ((.4, 1.) if validation else (mu0,)):
                for y in (.077, .225):
                    for mirror in (1, -1):
                        requests.append(dict(index=len(requests), gap_m=gap, start_m=start,
                                             mu=mu, second_y_m=y, mirror=mirror))
    return requests


def plan(robot, planner, case, validation):
    """Screen the entire finite library before choosing or tracking any route."""
    x0, sign = case["start_m"], case["mirror"]
    obstacle = X_MID + case["gap_m"]
    goal = obstacle + .85
    lane = -.15 * sign
    refs, log = {}, {}
    nominal = lane_change_reference(robot, x0, goal, 0., 0., x0, 0.)

    def attempt(name, make, *, rolling=False, prefix=False):
        start = perf_counter()
        record = log[name] = {}
        try:
            ref = make()
            record["duration_s"] = float(ref.time[-1])
            ends = [0] if prefix else [0, -1]
            for key in ("q", "dq"):
                actual = getattr(ref, key)[ends].copy()
                target = getattr(nominal, key)[ends]
                if key == "q":
                    actual[:, 10::4] = target[:, 10::4]
                if not np.allclose(actual, target, atol=1e-7, rtol=0):
                    raise ValueError(f"boundary mismatch in {key}")
            flags, audit = screen_reference(robot, planner.atlas, ref, is_rolling=rolling)
            record.update(flags=flags, audit=audit)
            if not flags:
                refs[name] = ref
        except ValueError as exc:
            record["error"] = str(exc)
        record["seconds"] = perf_counter() - start

    def corridor():
        guide = planner.plan_corridor((x0, 0., 0.), (goal, 0., 0.))
        return timed_reference(robot, optimize(robot, guide, atlas=planner.atlas), hold=.25)

    attempt("corridor", corridor)
    attempt("contact", lambda: lift_reference(robot, planner, x0, 0., goal, 0.))
    attempt("center", lambda: lift_reference(robot, planner, x0, 0., X_MID, 0.), prefix=True)
    if "center" in refs:
        attempt("center/full", lambda: join(
            refs["center"], lift_reference(robot, planner, X_MID, 0., goal, 0.)))

    # For each bypass exit keep the quickest screened approach. All approaches
    # end at rest with identical leg configuration within an exit class.
    prefixes = ["center"]
    for mode, delta in (("roll", 0.), ("short", -COMPRESSION)):
        for gate in (.16, .22, .30):
            name = f"{mode}_{gate}"
            attempt(name, lambda: lane_change_reference(
                robot, x0, X_MID, 0., lane, x0+.02, -gate,
                approach_delta=delta, exit_delta=delta), rolling=True, prefix=True)
            prefixes.append(name)
            attempt(f"through_{name}", lambda: bypass(
                robot, x0, gate, -lane, 0., delta, goal_x=goal, hold_s=.25), rolling=True)
            if validation and (gate == .16 or (gate == .22 and delta)):
                for kind, interval in (("early", (gate, obstacle-.18)),
                                       ("late", (obstacle+gate, goal-.10))):
                    attempt(f"variable_{kind}_{name}", lambda: bypass(
                        robot, x0, gate, -lane, 0., delta, goal_x=goal, hold_s=.25,
                        return_interval=interval), rolling=True)
        best = fastest(refs, [n for n in prefixes if n.startswith(mode)])
        if best is None:
            continue
        # Try both an early return and a return after the second ridge.
        for kind, begin, end in (("early", X_MID+.02, obstacle-.18),
                                 ("late", obstacle+.16, goal-.1)):
            attempt(f"{best}/{kind}", lambda: join(
                refs[best], lane_change_reference(
                    robot, X_MID, goal, lane, 0., begin, end,
                    initial_delta=delta, approach_delta=delta)), rolling=True)

    first = fastest(refs, prefixes)
    pairs = [n for n in refs if "/" in n]
    greedy = fastest(refs, [n for n in pairs if n.split("/")[0] == first])
    choices = dict(corridor=fastest(refs, ["corridor"]), contact=fastest(refs, ["contact"]),
                   greedy=greedy, lookahead=fastest(refs, pairs))
    for family in (("through", "variable") if validation else ("through",)):
        rolling = [n for n in refs if n.startswith(family + "_")]
        choices[family + "_only"] = fastest(refs, rolling)
        choices[family] = fastest(refs, ["contact", *rolling])
    return refs, log, first, choices


def fastest(refs, names):
    """Pick by duration, breaking ties by name."""
    return min((n for n in names if n in refs),
               key=lambda n: (refs[n].time[-1], n), default=None)


def run(case, model, output, validation):
    directory = output / str(case["index"])
    directory.mkdir()
    points, boxes = build_two_obstacle_scene(
        case["mirror"], case["gap_m"], second_y_m=case["second_y_m"])
    robot = M20(load_model(model, boxes))
    robot.model.geom_friction[:, 0] = case["mu"]
    start = perf_counter()
    mapping = PiecewiseQuadricMap(MapConfig(window_xy=(4.8, 3.))).build(
        points, center=(.6, 0., 0.))
    planner = CorridorOnlyPlanner(mapping)
    refs, log, first, choices = plan(robot, planner, case, validation)
    report = dict(case=case, candidates=log, first=first, choices=choices,
                  library_s=perf_counter() - start, tracking={})
    selected = set(choices.values()) - {None}
    if first and not choices["greedy"]:
        selected.add(first)  # diagnostic only, never credited as a full traversal
    for name in sorted(selected):
        ref = refs[name]
        result = track(robot, ref)
        report["tracking"][name] = tracking_metrics(robot, ref, result)
        np.savez_compressed(directory / (name.replace("/", "-") + ".npz"),
                            time=ref.time, pose=ref.pose, feet=ref.feet, contact=ref.contact,
                            reference=ref.q, ref_dq=ref.dq, ref_ddq=ref.ddq, **result)
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--validation", action="store_true",
                        help="pair both frictions and include variable return trajectories")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    requests = cases(args.seed, args.validation)
    protocol = dict(seed=args.seed, cases=requests, limits=LIMITS.report(),
                    numpy=np.__version__, scipy=scipy.__version__, mujoco=mujoco.__version__,
                    workers=args.workers, validation=args.validation)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    with ProcessPoolExecutor(args.workers) as pool:
        worker = partial(run, model=args.model, output=args.output, validation=args.validation)
        results = list(pool.map(worker, requests))
    (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    for method in results[0]["choices"]:
        trials = [r["tracking"][r["choices"][method]] for r in results if r["choices"][method]]
        print(method, "screened", len(trials), "passed", sum(t["passed"] for t in trials))


if __name__ == "__main__":
    main()

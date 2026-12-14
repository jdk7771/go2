"""Counterfactual checks for the round 2C/2D contact experiments.

Rebuild the candidate graph with fixed end configurations, or transplant
individual base coordinates between two guides aligned by contact phase.
"""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from m20.model import M20, load_model
from m20.scenes import scene
from m20.safety import LIMITS
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import optimize, read_guide
from quadric_map import PiecewiseQuadricMap
from quadric_map.scenes import synthetic_scenes
from quadric_map.stance import Atlas
from round2.exp2c_active_foothold import (build_candidate_offsets, generate_station_configs,
                                         solve_rolling_dp, solve_rolling_or_swing_dp)
from round2.exp2d_planner_compare import max_consecutive_under_three


def phases(contact):
    """Intervals of constant contact mask, indexed by sample number."""
    cuts = np.r_[0, 1 + np.flatnonzero(np.any(contact[1:] != contact[:-1], axis=1)), len(contact)]
    return [slice(a, b) for a, b in zip(cuts, cuts[1:])]


def transplant(base, donor, axes):
    """Leave wheel positions and contact masks unchanged. Retime after the edit."""
    result = deepcopy(base)
    _, _, contact = read_guide(base)
    donor_pose, _, other = read_guide(donor)
    for a, b in zip(phases(contact), phases(other), strict=True):
        if not np.array_equal(contact[a.start], other[b.start]):
            raise ValueError("different swing orders")
        for axis in axes:
            j = "xyz".index(axis)
            y = donor_pose[b, j]
            interp = np.interp(np.linspace(0, len(y)-1, a.stop-a.start), np.arange(len(y)), y)
            for sample, value in zip(result["samples"][a], interp):
                sample["body"][j] = float(value)
    return result


def evaluate(robot, atlas, ref, directory=None):
    """Apply the same geometric gates as 2D before running free-base dynamics."""
    flags, audit = audit_reference(robot, atlas, ref)
    row = dict(reference_flags=flags, audit=audit, duration_s=float(ref.time[-1]),
               screening=LIMITS.report(), status="reference_rejected")
    if flags:
        return row
    try:
        out = track(robot, ref)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        row.update(status="numerical_fault", error=str(exc))
        return row
    metrics = tracking_metrics(robot, ref, out)
    row["status"] = ("aborted" if not metrics["completed"] else
                     "passed" if metrics["passed"] else "tracking_rejected")
    loads = out["normal_load"] > LIMITS.load_n
    _, longest = max_consecutive_under_three(loads, ref.time[:len(loads)], robot.model.opt.timestep)
    wheel_error = np.linalg.norm(robot.forward(out["q"])[0] -
                                 robot.forward(ref.q[:len(loads)])[0], axis=2)
    i, w = np.unravel_index(wheel_error.argmax(), wheel_error.shape)
    row.update(sim=metrics, longest_ms=longest, worst_wheel=("FL", "FR", "RL", "RR")[w],
               peak_time_s=float(ref.time[i]), planned_contacts=ref.contact[i].tolist(),
               measured_loads_n=out["normal_load"][i].tolist())
    if directory is not None:
        np.savez_compressed(directory/"trajectory.npz", reference=ref.q, time=ref.time, pose=ref.pose,
                            feet=ref.feet, contact=ref.contact, **out)
    return row


def fixed_time_trials(robot, atlas, plan, ref):
    """Shift base X back near the first landing, freezing time and wheel paths."""
    swing = next(p for p in phases(ref.contact) if not ref.contact[p.start].all())
    landing = ref.time[swing.stop]
    hold = (ref.time[-1] - plan.duration) / 2
    grid = (np.arange(len(plan.controls)) - 1) * plan.config.knot_dt + hold
    # Gaussian pulse on the cubic spline controls, times in seconds.
    weights = np.exp(-.5 * ((grid - (landing - .20)) / .32)**2)
    weights[:3] = weights[-3:] = 0.
    for cm in (2, 4, 6):
        controls = plan.controls.copy()
        controls[:, 0] -= cm / 100 * weights
        changed = timed_reference(robot, replace(plan, controls=controls))
        for key in ("time", "feet", "contact"):
            np.testing.assert_array_equal(getattr(ref, key), getattr(changed, key))
        np.testing.assert_array_equal(ref.pose[:, 1:], changed.pose[:, 1:])
        row = evaluate(robot, atlas, changed)
        row.update(first_landing_s=float(landing),
                   peak_shift_m=float(np.max(ref.pose[:, 0] - changed.pose[:, 0])))
        yield f"lag{cm}", row


def stairs(model, guides):
    world = scene("staggered_steps")
    r = M20(load_model(model, world.boxes))
    atlas = Atlas(PiecewiseQuadricMap().build(world.points))
    simple = json.loads((guides / "guide_CorridorOnly.json").read_text())
    full = json.loads((guides / "guide_ContactSearch.json").read_text())
    cases = dict(corridor=simple, search=full)
    for axes in ("z", "x", "y", "xy", "xyz"):
        cases["corridor_with_" + axes] = transplant(simple, full, axes)
    cases["search_with_corridor_z"] = transplant(full, simple, "z")
    result = {}
    for name, guide in cases.items():
        pose, _, c = read_guide(guide)
        plan = optimize(r, guide, atlas=atlas)
        ref = timed_reference(r, plan)
        row = evaluate(r, atlas, ref)
        row.update(guide_z_jump_m=float(abs(np.diff(pose[:, 2])).max()),
                   order=[int(np.argmin(c[a.start])) for a in phases(c) if not c[a.start].all()])
        result[name] = row
        print(name, row["reference_flags"], row.get("longest_ms"),
              row.get("sim", {}).get("max_wheel_error_m"), flush=True)
        if name == "corridor":
            result.update(fixed_time_trials(r, atlas, plan, ref))
    return result


def endpoints(model):
    """Test the original 2C discrete graph only. No dynamics or synthetic floor."""
    terrain = next(s for s in synthetic_scenes() if s.name == "l_shape_with_hole")
    atlas = Atlas(PiecewiseQuadricMap().build(terrain.points))
    r = M20(load_model(model))
    offsets = build_candidate_offsets()
    result = {}
    for k in (4, 8):
        stations = [generate_station_configs(r, atlas, np.array([x, -.40, 0.]), offsets, max_k=k)
                    for x in np.linspace(-1., .2, 25)]
        for label, shift, fixed in [("free", None, ()), ("nominal", 0., (0, -1)),
                                    ("shifted", -.04, (0, -1)),
                                    ("entry_nominal", 0., (0,)), ("entry_shifted", -.04, (0,))]:
            graph = stations.copy()
            if shift is not None:
                for j in fixed:
                    graph[j] = [c for c in stations[j] if np.allclose(c["offset"], [0., shift])]
                    if not graph[j]:
                        raise ValueError("requested endpoint not in candidate set")
            roll = solve_rolling_dp(atlas, graph)
            swing = solve_rolling_or_swing_dp(r, atlas, graph)
            result[f"K{k}_{label}"] = dict(
                roll_chain=roll is not None,
                first_offset_m=roll["chain"][0]["offset"].tolist() if roll else None,
                last_offset_m=roll["chain"][-1]["offset"].tolist() if roll else None,
                sum_max_transverse_m=roll["total_lat_slip_m"] if roll else None,
                hybrid_chain=swing["connected"], swings=swing.get("swing_events", []))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--guides", type=Path, required=True, help="2D staggered_steps directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name, trial in [("endpoints", lambda: endpoints(args.model)),
                        ("stairs", lambda: stairs(args.model, args.guides))]:
        (args.output / (name + ".json")).write_text(
            json.dumps(trial(), indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

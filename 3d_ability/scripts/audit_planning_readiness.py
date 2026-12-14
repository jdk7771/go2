#!/usr/bin/env python3
"""Measure planning readiness and the V2.1 safety gates."""

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np

from quadric_map import (
    MapConfig, PiecewiseQuadricMap, Relation, RobotEnvelopeConfig, SurfaceRole, TrajectoryStatus,
)
from quadric_map.audit import audit_map
from quadric_map.scenes import (
    blind_beam_scene, lone_beam_scene, partially_observed_floor, sample_scenes, sparse_slope_scene,
    synthetic_scenes, xy_grid,
)
from quadric_map.topology import _boundary_samples, _vertical_samples


ROOT = Path(__file__).resolve().parents[1]
PROBES = xy_grid((-1., 1., -1., 1.), 1/3)


def beam_gate(mapping, origin):
    scene = blind_beam_scene()
    mapping.build(scene.points, viewpoints=origin)
    probes = xy_grid((-.4, .4, -.35, .35), .07)
    false_support = [any(hit.point[2] > .4 for hit in mapping.supports_at(*xy)) for xy in probes]
    false_pose = [any(q.wheel_hits[0].point[2] > .4 for q in mapping.q_geo(*xy, 0.)) for xy in probes]
    error = abs(mapping.esdf.distance([0., 0., .42]))
    poses = mapping.q_geo(0., 0., 0.)
    interval = poses[0].height_interval if len(poses) == 1 else (np.nan, np.nan)
    return dict(gate="beam", scene="without_viewpoint" if origin is None else "low_viewpoint",
                probes=len(probes), false_support_rate=np.mean(false_support), false_pose_rate=np.mean(false_pose),
                esdf_error_mm=error*1000, height_min=interval[0], height_max=interval[1],
                passed=(not any(false_support) and not any(false_pose) and error <= .020000001 and
                        np.allclose(interval, (.22, .33), rtol=0, atol=.005)))


def sparse_gate(mapping, scene):
    mapping.build(scene.points, center=scene.center)
    poses = [mapping.q_geo(*xy, 0.) for xy in PROBES + np.array(scene.center[:2])]
    recall = np.mean([bool(pose) for pose in poses])
    voxels = int(mapping.esdf.occupied.sum())
    return dict(gate="sparse", scene=scene.name, probes=len(poses), pose_recall=recall,
                obstacle_voxels=voxels, passed=recall >= .9 and voxels == 0)


def shift_gates(mapping, scene):
    probes = PROBES + np.array(scene.center[:2])
    mapping.build(scene.points, center=scene.center)
    reference = [mapping.q_geo(*xy, 0.) for xy in probes]
    for axis in (0, 1):
        for shift in (.02, .05, .1):
            mapping.build(scene.points, center=scene.center)
            center = np.array(scene.center)
            center[axis] += shift
            mapping.update(scene.points, center)
            poses = [mapping.q_geo(*xy, 0.) for xy in probes]
            flips = sum(bool(a) != bool(b) for a, b in zip(reference, poses))
            drift = [np.max(np.abs(np.subtract(a[0].height_interval, b[0].height_interval)))
                     for a, b in zip(reference, poses) if a and b]
            max_drift = max(drift, default=np.inf)
            yield dict(gate="shift", scene=scene.name, axis="xy"[axis], shift_m=shift, probes=len(probes),
                       pose_flips=flips, interval_drift_mm=max_drift*1000, update_ms=mapping.timings_ms["total"],
                       reused_fits=mapping.reused_fits, reused_domains=mapping.reused_domains,
                       passed=flips/len(probes) <= .02 and max_drift < .005)


def seam_gate(mapping, scene):
    mapping.build(scene.points, center=scene.center)
    jumps = []
    for edge in mapping.portals:
        if edge.relation != Relation.CONTINUOUS:
            continue
        for src_id, dst_id in ((edge.src_id, edge.dst_id), (edge.dst_id, edge.src_id)):
            src, dst = mapping.patches[src_id], mapping.patches[dst_id]
            border, outward = _boundary_samples(src, .015, src.domain.contours)
            boundary = border[:, :2] + outward*src.domain.resolution*.12
            left, right = boundary - outward*.001, boundary + outward*.001
            i, _ = _vertical_samples(src, left)
            j, _ = _vertical_samples(dst, right)
            for k in np.intersect1d(i, j):
                hits = [[hit for hit in mapping.supports_at(*xy) if hit.layer_id == src.layer_id]
                        for xy in (left[k], right[k])]
                if len(hits[0]) == len(hits[1]) == 1:
                    a, b = hits[0][0], hits[1][0]
                    angle = np.degrees(np.arccos(np.clip(a.normal @ b.normal, -1., 1.)))
                    jumps.append((abs(a.point[2]-b.point[2])*1000, angle))
    height, angle = np.max(jumps, axis=0) if jumps else (np.nan, np.nan)
    return dict(gate="seam", scene=scene.name, probes=len(jumps), seam_jump_mm=height,
                seam_jump_deg=angle, passed=height < 2. and angle < 2.)


def v21_gates(mapping):
    scene = blind_beam_scene(height=.18, floor_bounds=(-1.1, 1.1, -.78, .78))
    mapping.build(scene.points)
    probes = xy_grid((-.4, .4, -.35, .35), .07)
    hits = [mapping.supports_at(*xy) for xy in probes]
    false_support = np.mean([any(hit.point[2] > .1 for hit in row) for row in hits])
    ground_recall = np.mean([len(row) == 1 and abs(row[0].point[2]) < 1e-8 for row in hits])
    error = abs(mapping.esdf.distance([0., 0., .18]))
    blocked = not mapping.q_geo(0., 0., 0.)
    beam_role = any(p.role == SurfaceRole.UNCERTAIN and p.support_confidence == 0. and
                    abs(p.origin[2]-.18) < 1e-8 for p in mapping.patches)
    yield dict(gate="S1", scene=scene.name, probes=len(probes), false_support_rate=false_support,
               ground_recall=ground_recall, esdf_error_mm=1000*error, support_role="UNCERTAIN" if beam_role else "",
               candidate_poses=int(not blocked),
               passed=ground_recall == 1. and false_support == 0. and beam_role and blocked and error <= .020000001)

    for height in (.18, .42):
        scene = lone_beam_scene(height)
        for name, view, expected in (("no_view", None, SurfaceRole.UNCERTAIN),
                                     ("low_view", (0., 0., .10), SurfaceRole.CEILING),
                                     ("high_view", (0., 0., .85), SurfaceRole.SUPPORT)):
            mapping.build(scene.points, viewpoints=view)
            patch = mapping.patches[0] if len(mapping.patches) == 1 else None
            support = mapping.supports_at(0., 0.)
            candidates = mapping.q_geo(0., 0., 0.)
            poses = mapping.q_geo(0., 0., 0., verified_only=True)
            error = abs(mapping.esdf.distance([0., 0., height]))
            passed = patch is not None and patch.role == expected
            if expected == SurfaceRole.SUPPORT:
                passed = passed and patch.ray_verified and patch.support_confidence >= .85 and bool(poses)
            else:
                passed = passed and not support and not candidates and error <= .020000001
                if expected == SurfaceRole.CEILING:
                    passed = passed and patch.frame[2, 2] < 0.
            low, high = poses[0].height_interval if poses else (np.nan, np.nan)
            yield dict(gate="S2", scene=f"{scene.name}_{name}", support_role=patch.role.value if patch else "",
                       confidence=patch.support_confidence if patch else np.nan, candidate_poses=len(candidates),
                       verified_poses=len(poses), height_min=low, height_max=high,
                       esdf_error_mm=1000*error, passed=passed)

    floor = partially_observed_floor()
    for name, view in (("no_view", None), ("high_view", (0., 0., .75))):
        mapping.build(floor.points, viewpoints=view)
        candidates = mapping.q_geo(0., 0., 0.)
        verified = mapping.q_geo(0., 0., 0., verified_only=True)
        pose = (candidates if view is None else verified)
        low, high = pose[0].height_interval if len(pose) == 1 else (np.nan, np.nan)
        unknown = pose[0].unknown_fraction if len(pose) == 1 else np.nan
        correct_height = np.allclose((low, high), (.22, .52), rtol=0., atol=1e-8)
        if view is None:
            passed = correct_height and not verified and pose[0].verified_interval is None and unknown == 1.
        else:
            passed = correct_height and unknown == 0.
        yield dict(gate="S3", scene=f"flat_{name}", candidate_poses=len(candidates), verified_poses=len(verified),
                   height_min=low, height_max=high, unknown_fraction=unknown, passed=passed)

    mapping.build(floor.points, viewpoints=floor.sensor_origins)
    checks = [
        ("fully_observed", mapping.verify_trajectory([[-.9, 0., 0.], [-.55, 0., 0.]]),
         TrajectoryStatus.VERIFIED_FREE),
        ("shadow", mapping.verify_trajectory([[-.9, 0., 0., .4], [.4, 0., 0., .4]]),
         TrajectoryStatus.CAUTIOUS_UNKNOWN),
    ]
    mapping.build(blind_beam_scene(height=.18).points)
    checks.append(("low_beam", mapping.verify_trajectory([[-1., 0., 0.], [0., 0., 0.]]), TrajectoryStatus.BLOCKED))
    for name, check, expected in checks:
        passed = check.status == expected
        if expected == TrajectoryStatus.VERIFIED_FREE:
            passed = passed and check.safe_distance == check.total_distance and check.unknown_fraction == 0.
        elif expected == TrajectoryStatus.CAUTIOUS_UNKNOWN:
            passed = passed and .545 <= check.safe_distance <= .565 + 1e-12 and 0. < check.unknown_fraction < 1.
        yield dict(gate="S4", scene=name, status=check.status.value, safe_distance=check.safe_distance,
                   total_distance=check.total_distance, unknown_fraction=check.unknown_fraction,
                   min_obstacle_margin=check.min_obstacle_margin, passed=passed)


def v21_backend_comparison(config, robot, threads):
    results = [list(v21_gates(PiecewiseQuadricMap(config, robot, backend=backend, threads=threads)))
               for backend in ("python", "cpp")]
    for python, cpp in zip(*results):
        parity = all(
            value == cpp[key] if isinstance(value, (str, bool, np.bool_))
            else np.isclose(value, cpp[key], atol=1e-8, rtol=0., equal_nan=True)
            for key, value in python.items()
        )
        for backend, result in (("python", python), ("cpp", cpp)):
            yield {**result, "backend": backend, "parity": parity, "passed": parity and result["passed"]}


def v2_gates(mapping, repeats):
    pcds = {s.name: s for s in sample_scenes(ROOT/"data/samples")}
    synthetic = list(synthetic_scenes())
    rows = [beam_gate(mapping, origin) for origin in (None, (-1.2, 0., .35))]
    rows.extend(sparse_gate(mapping, scene) for scene in (pcds["quick"], sparse_slope_scene()))
    for scene in synthetic:
        if scene.voids is not None:
            mapping.build(scene.points, center=scene.center)
            audit = audit_map(mapping, scene)
            rate = audit["void_false_support_rate"]
            rows.append(dict(gate="void", scene=scene.name, probes=audit["void_probe_count"],
                             false_support_rate=rate, passed=rate == 0.))
    for name in ("mountain", "hill"):
        shifts = list(shift_gates(mapping, pcds[name]))
        rows.extend(shifts)
        latency = max(row["update_ms"] for row in shifts if row["shift_m"] == .05)
        rows.append(dict(gate="sliding", scene=name, update_ms=latency, target_ms=8, passed=latency < 8))
        rows.append(seam_gate(mapping, pcds[name]))
    for scene in (*synthetic, *pcds.values()):
        samples = []
        for _ in range(repeats):
            mapping.build(scene.points, center=scene.center)
            samples.append(mapping.timings_ms.copy())
        goal = 30 if scene.name in pcds else 15
        timings = {f"{key}_ms": median(sample[key] for sample in samples) for key in samples[0]}
        rows.append(dict(gate="cold", scene=scene.name, target_ms=goal, passed=timings["total_ms"] < goal,
                         **timings))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpp", "python"), default="cpp")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--v21-only", action="store_true", help="Run the V2.1 gates on both backends.")
    parser.add_argument("--strict", action="store_true", help="Return a nonzero status if any gate fails.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    config = MapConfig.from_json(ROOT/"configs/default_3m.json")
    robot = RobotEnvelopeConfig.from_json(ROOT/"configs/robot_m20.json")
    rows = list(v21_backend_comparison(config, robot, args.threads))
    if not args.v21_only:
        mapping = PiecewiseQuadricMap(config, robot, backend=args.backend, threads=args.threads)
        rows.extend(v2_gates(mapping, args.repeats))
    filename = "planning_safety_v2_1.csv" if args.v21_only else "planning_readiness.csv"
    output = args.output if args.output else ROOT/"outputs"/filename
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["gate", "scene", "passed", *sorted(set().union(*(r.keys() for r in rows)) -
                                                 {"gate", "scene", "passed"})]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    for gate in sorted({r["gate"] for r in rows}):
        group = [r for r in rows if r["gate"] == gate]
        print(f"{gate:5} {sum(bool(row['passed']) for row in group)}/{len(group)} passed")
    print(output)
    return int(args.strict and not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())

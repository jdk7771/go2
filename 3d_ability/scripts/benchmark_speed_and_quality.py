#!/usr/bin/env python3
"""Measure fixed micro-patches, Python and C++ map builds on identical frames."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

from quadric_map import MapConfig, PiecewiseQuadricMap
from quadric_map.audit import audit_map
from quadric_map.baseline import MicroPatchBaseline

from run_mapping_demo import ROOT, add_scene_arguments, selected_scenes, write_csv


def metadata(args, config):
    cpuinfo = Path("/proc/cpuinfo")
    cpu = platform.processor()
    if cpuinfo.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    return {
        "processor": cpu,
        "logical_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cpp_omp_threads": args.threads,
        "synthetic_spacing_m": args.spacing,
        "config": asdict(config),
        "baseline_scope": "Fixed 12 cm micro-patches and convex masks, fitting and spatial index.",
    }


def parity(reference, candidate):
    count_equal = len(reference.patches) == len(candidate.patches)
    identities = []
    coefficient_error = []
    domain_iou = []
    topology_equal = True
    for a, b in zip(reference.patches, candidate.patches):
        identities.append(a.role == b.role and a.model == b.model and a.layer_id == b.layer_id
                          and np.array_equal(a.point_indices, b.point_indices))
        coefficient_error.append(max(float(np.abs(a.quadric.A-b.quadric.A).max()),
                                     float(np.abs(a.quadric.b-b.quadric.b).max()), abs(a.quadric.c-b.quadric.c)))
        left, right = a.domain, b.domain
        if left.occupied.shape == right.occupied.shape and np.allclose(left.origin_uv, right.origin_uv, atol=1e-10):
            domain_iou.append(float(np.sum(left.occupied & right.occupied) /
                                    np.sum(left.occupied | right.occupied)))
        else:
            domain_iou.append(0.)
        topology_equal &= len(a.neighbors) == len(b.neighbors)
        for x, y in zip(a.neighbors, b.neighbors):
            topology_equal &= (x.relation, x.src_id, x.dst_id) == (y.relation, y.src_id, y.dst_id)
            topology_equal &= (np.allclose(x.src_point, y.src_point, atol=1e-9, rtol=0.) and
                               np.allclose(x.dst_point, y.dst_point, atol=1e-9, rtol=0.) and
                               np.allclose(x.ceiling_clearance, y.ceiling_clearance, atol=1e-9, rtol=0.) and
                               abs(x.crest_height-y.crest_height) <= 1e-9)
    return {
        "patch_identities_equal": count_equal and all(identities),
        "min_domain_iou": min(domain_iou, default=None) if count_equal else 0.,
        "topology_equal": count_equal and topology_equal,
        "max_global_coefficient_difference": max(coefficient_error, default=None),
        "esdf_occupancy_equal": np.array_equal(reference.esdf.occupied, candidate.esdf.occupied),
        "esdf_distance_equal": np.allclose(reference.esdf.signed_distance, candidate.esdf.signed_distance,
                                           atol=1e-12, rtol=0.),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scene_arguments(parser)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if args.threads < 2 or args.warmup < 0 or args.repeats < 1:
        parser.error("use at least two OpenMP threads, one timed run, and a nonnegative warmup")

    config = MapConfig.from_json(args.config)
    implementations = {
        "micro_12cm": MicroPatchBaseline(config),
        "python": PiecewiseQuadricMap(config),
        "cpp_1": PiecewiseQuadricMap(config, backend="cpp", threads=1),
        f"cpp_{args.threads}": PiecewiseQuadricMap(config, backend="cpp", threads=args.threads),
    }
    rows, pairs = [], []
    performance = {}
    for scene in selected_scenes(args):
        samples = {name: [] for name in implementations}
        # Rotate run order to spread any load or clock drift across backends.
        names = list(implementations)
        for trial in range(args.warmup+args.repeats):
            rotation = trial % len(names)
            for name in names[rotation:] + names[:rotation]:
                model = implementations[name].build(scene.points, center=scene.center)
                if trial >= args.warmup:
                    samples[name].append(model.timings_ms)
        results = {}
        for name, model in implementations.items():
            measured = samples[name]
            results[name] = {
                stage: {
                    "median_ms": float(np.median(values)),
                    "p95_ms": float(np.quantile(values, .95)),
                    "samples_ms": values,
                }
                for stage in measured[0]
                for values in [[item[stage] for item in measured]]
            }
            row = audit_map(model, scene)
            row["backend"] = name
            for stage, stats in results[name].items():
                row[f"{stage}_median_ms"] = stats["median_ms"]
                row[f"{stage}_p95_ms"] = stats["p95_ms"]
            rows.append(row)
            if name.startswith("cpp_"):
                checks = parity(implementations["python"], model)
                pairs.append({"scene": scene.name, "backend": name, **checks})
        performance[scene.name] = results
        totals = "  ".join(f"{name} {result['total']['median_ms']:.2f} ms"
                           for name, result in results.items())
        print(f"{scene.name:25} {totals}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "benchmark.csv", rows)
    write_csv(args.output / "backend_parity.csv", pairs)
    (args.output / "benchmark.json").write_text(
        json.dumps({"environment": metadata(args, config), "scenes": rows,
                    "backend_parity": pairs, "timings": performance},
                   indent=2, allow_nan=False)+"\n", encoding="utf-8"
    )
    required = ("patch_identities_equal", "topology_equal", "esdf_occupancy_equal", "esdf_distance_equal")
    if any(not all(row[key] for key in required) or row["min_domain_iou"] not in (1., None) for row in pairs):
        sys.exit("Backend geometry mismatch. See backend_parity.csv.")


if __name__ == "__main__":
    main()

"""Plan a five-point geometric reference from a point cloud or a built-in scene."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from quadric_map import MapConfig, PiecewiseQuadricMap, RobotEnvelopeConfig, read_cloud
from quadric_map.route import Planner, Limits
from quadric_map.scenes import synthetic_scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--scene", help="synthetic scene name")
    src.add_argument("--cloud", type=Path)
    parser.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--viewpoint", type=float, nargs=3)
    parser.add_argument("--start", type=float, nargs=3, required=True, metavar=("X", "Y", "YAW_RAD"))
    parser.add_argument("--goal", type=float, nargs=3, required=True, metavar=("X", "Y", "YAW_RAD"))
    parser.add_argument("--robot", type=Path)
    parser.add_argument("--map-config", type=Path)
    parser.add_argument("--limits", type=Path, help="JSON overrides of Limits")
    parser.add_argument("--layer", type=int, help="initial support component seed")
    parser.add_argument("--strict", action="store_true", help="require ray evidence")
    parser.add_argument("--roll-only", action="store_true")
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if args.scene:
        scene = next((s for s in synthetic_scenes() if s.name == args.scene), None)
        if scene is None:
            parser.error("unknown synthetic scene")
        points, center = scene.points, args.center or scene.center
    else:
        if args.center is None:
            parser.error("provide world --center for the cloud crop")
        points, center = read_cloud(args.cloud), args.center
    robot = RobotEnvelopeConfig.from_json(args.robot) if args.robot else RobotEnvelopeConfig()
    config = MapConfig.from_json(args.map_config) if args.map_config else MapConfig()
    limits = Limits(**json.loads(args.limits.read_text())) if args.limits else Limits()
    t0 = perf_counter()
    mapping = PiecewiseQuadricMap(config, robot).build(points, center=center, viewpoints=args.viewpoint)
    t1 = perf_counter()
    try:
        planner = Planner(mapping, limits, seed_layer=args.layer, strict=args.strict,
                          roll_only=args.roll_only)
        t2 = perf_counter()
        times = []
        for _ in range(args.repeat):
            result = planner.plan(args.start, args.goal, smooth=not args.linear)
            times.append(result["planning_ms"])
    except ValueError as err:
        parser.error(str(err))
    result.update(format="five_point_v1", frame="world", units="m,rad", wheels=["FL", "FR", "RL", "RR"],
                  robot=asdict(robot), limits=asdict(limits), roll_only=args.roll_only,
                  map_ms=1000*(t1-t0), atlas_ms=1000*(t2-t1), first_ms=times[0],
                  median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "map_ms", "atlas_ms", "first_ms",
                                             "median_ms", "p95_ms", "interpolation", "transfers",
                                             "rejections")}, indent=2))


if __name__ == "__main__":
    main()

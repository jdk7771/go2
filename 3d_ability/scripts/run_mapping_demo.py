#!/usr/bin/env python3
"""Build synthetic and PCD maps, audit their geometry and write a PNG atlas."""

import argparse
import csv
import json
from pathlib import Path

from quadric_map import MapConfig, PiecewiseQuadricMap, RobotEnvelopeConfig
from quadric_map.audit import audit_map
from quadric_map.scenes import sample_scenes, synthetic_scenes
from quadric_map.visualization import draw_scene

ROOT = Path(__file__).resolve().parents[1]


def add_scene_arguments(parser):
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default_3m.json")
    parser.add_argument("--samples", type=Path, default=ROOT / "data/samples")
    parser.add_argument("--scene", action="append", help="repeat to select individual scenes")
    parser.add_argument("--spacing", type=float, default=.03, help="synthetic return spacing in m")


def selected_scenes(args):
    if args.spacing <= 0:
        raise ValueError("spacing must be positive")
    scenes = [*synthetic_scenes(args.spacing), *sample_scenes(args.samples)]
    if args.scene:
        missing = set(args.scene) - {scene.name for scene in scenes}
        if missing:
            raise ValueError(f"unknown scenes: {', '.join(sorted(missing))}")
        return [scene for scene in scenes if scene.name in args.scene]
    return scenes


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scene_arguments(parser)
    parser.add_argument("--backend", choices=("python", "cpp"), default="python")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--robot", type=Path, default=ROOT / "configs/robot_m20.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    config = MapConfig.from_json(args.config)
    robot = RobotEnvelopeConfig.from_json(args.robot)
    mapping = PiecewiseQuadricMap(config, robot, backend=args.backend, threads=args.threads)
    scenes = selected_scenes(args)
    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.output / "figures"
    if not args.no_figures:
        figures.mkdir(exist_ok=True)
    rows = []
    for scene in scenes:
        mapping.build(scene.points, center=scene.center)
        row = audit_map(mapping, scene)
        row.update({f"{stage}_ms": value for stage, value in mapping.timings_ms.items()})
        rows.append(row)
        if not args.no_figures:
            draw_scene(mapping, scene, figures / f"{scene.name}.png")
        print(f"{scene.name:25} {len(mapping.patches):3} patches  {row['total_ms']:7.2f} ms", flush=True)
    write_csv(args.output / "quality.csv", rows)
    (args.output / "quality.json").write_text(
        json.dumps({"backend": args.backend, "threads": args.threads, "scenes": rows},
                   indent=2, allow_nan=False)+"\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

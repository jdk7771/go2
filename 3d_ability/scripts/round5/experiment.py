"""Offline matched comparisons. No terrain collision model is passed to plan()."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import scipy

from m20.map_plan import plan
from m20.model import M20, load_model
from m20.safety import LIMITS
from m20.scenes import Scene, scene
from m20.simulation import audit_reference, track, tracking_metrics
from quadric_map import MapConfig, PiecewiseQuadricMap, read_cloud
from quadric_map.scenes import sample_scenes, xy_grid
from round2.exp2d_planner_compare import load_pcd_hfield_model
from round3.exp3a_two_obstacles import build_two_obstacle_scene
from round3.exp3c_physical_truth import load_model_no_floor


def corridor(width, x, side):
    """Full-length vertical walls, one low protrusion, matched surface returns."""
    floor = xy_grid((-1.5, 1.5, -width/2, width/2), .03)
    parts = [np.column_stack((floor, np.zeros(len(floor))))]
    walls = xy_grid((-1.5, 1.5, 0., .7), .025)
    boxes = []
    for sign in (-1, 1):
        y = sign*width/2
        parts.append(np.c_[walls[:, 0], np.full(len(walls), y), walls[:, 1]])
        boxes.append(([0., y+sign*.025, .35], [1.5, .025, .35]))
    y = .225*side
    top = xy_grid((x-.02, x+.02, y-.025, y+.025), .01)
    parts.append(np.c_[top, np.full(len(top), .09)])
    boxes.append(([x, y, .045], [.02, .025, .045]))
    return Scene(np.vstack(parts), boxes, (-.95, 0., 0.), (.95, 0., 0.))


def trench(width):
    """Two solid slabs separated across the entire mapped width."""
    parts, boxes = [], []
    for lo, hi in ((-1.5, -width/2), (width/2, 1.5)):
        xy = xy_grid((lo, hi, -1.5, 1.5), .03)
        parts.append(np.c_[xy, np.zeros(len(xy))])
        boxes.append(([(lo+hi)/2, 0., -.2], [(hi-lo)/2, 1.5, .2]))
    return Scene(np.vstack(parts), boxes, (-.85, 0., 0.), (.85, 0., 0.))


def cases(seed, validation=False):
    center = (0., 0., 0.)
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-.18, .18, 3) if validation else None
    for width in ((.86, .96, 1.02, 1.09) if validation else (.85, .95, 1.10)):
        for i, x in enumerate(positions if validation else rng.uniform(-.13, .13, 2)):
            for side in (1, -1):
                yield f"wall_{width}_{i}_{side}", corridor(width, x, side), center, "boxes"
    for name in ("stairs", "down", "staggered_steps", "turn", "flat"):
        yield name, scene(name), center, "boxes"
    for width in (.10, .14, .18):
        yield f"gap_{width}", trench(width), center, "slabs"
    # Replay the two distinct failed fourth-round geometries at unit friction.
    for x in (-.898, -.881):
        for sign in (-1, 1):
            pts, boxes = build_two_obstacle_scene(sign, .404, second_y_m=.225)
            world = Scene(pts, boxes, (x, 0., 0.), (1.714, 0., 0.))
            yield f"replay_{x}_{sign}", world, (.6, 0., 0.), "boxes"
    samples = Path(__file__).resolve().parents[2]/"data"/"samples"
    for s in sample_scenes(samples):
        if s.name in ("hill", "desert", "vocano"):
            x, y, _ = s.center
            points = read_cloud(samples/f"{s.name}.pcd")
            world = Scene(points, [], (x-.75, y, 0.), (x+.75, y, 0.))
            yield s.name, world, s.center, "pcd"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def evaluate(model, world, center, kind, atlas, refs, choices, directory):
    if kind == "slabs":
        truth = load_model_no_floor(model, world.boxes)
    elif kind == "pcd":
        truth = load_pcd_hfield_model(model, world.points, center)
    else:
        truth = load_model(model, world.boxes)
    truth.geom_friction[:, 0] = 1.
    robot = M20(truth)
    results = {}
    for key in sorted(set(choices.values()) - {None}):
        ref = refs[key]
        flags, audit = audit_reference(robot, atlas, ref, is_pcd=kind == "pcd")
        result = results[key] = dict(flags=flags, audit=audit, status="rejected",
                                     lifts=int(np.sum(ref.contact[:-1] & ~ref.contact[1:])))
        actual = {}
        if not flags:
            actual = track(robot, ref)
            metrics = tracking_metrics(robot, ref, actual)
            result["tracking"] = metrics
            result["status"] = ("passed" if metrics["passed"] else
                                "failed" if metrics["completed"] else "aborted")
        np.savez_compressed(directory/f"{key}.npz", time=ref.time, pose=ref.pose,
                            feet=ref.feet, contact=ref.contact, reference=ref.q,
                            ref_dq=ref.dq, ref_ddq=ref.ddq, **actual)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=51037)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    robot = M20(load_model(args.model))
    save(args.output/"protocol.json", dict(seed=args.seed, screening=LIMITS.report(),
         numpy=np.__version__, scipy=scipy.__version__, mujoco=mujoco.__version__,
         dt_s=robot.model.opt.timestep, friction=1., validation=args.validation))
    rows = []
    for name, world, center, kind in cases(args.seed, args.validation):
        folder = args.output/name
        folder.mkdir()
        config = MapConfig(window_xy=(4.8, 3.)) if name.startswith("replay") else MapConfig()
        t0 = perf_counter()
        mapping = PiecewiseQuadricMap(config).build(world.points, center=center)
        mapped = perf_counter()
        choices, refs, log, atlas, atlas_ms = plan(
            robot, mapping, world.start, world.goal, validation=args.validation)
        row = dict(name=name, kind=kind, center=list(center), start=world.start, goal=world.goal,
                   map_ms=(mapped-t0)*1000, atlas_ms=atlas_ms, choices=choices, candidates=log,
                   all_ms=(perf_counter()-mapped)*1000)
        save(folder/"selection.json", row)
        row["evaluation"] = evaluate(args.model, world, center, kind, atlas, refs, choices, folder)
        save(folder/"report.json", row)
        rows.append(row)
        print(name, *(f"{k}={v}:{row['evaluation'][v]['status']}" if v else f"{k}=none"
                      for k, v in choices.items()), flush=True)
    save(args.output/"results.json", rows)


if __name__ == "__main__":
    main()

"""Offline sensitivity of wall-case rejections to wheel geometry, no tracking."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from round5.experiment import cases
from m20.map_plan import roll
from m20.model import M20, load_model
from quadric_map import PiecewiseQuadricMap
from quadric_map.stance import Atlas


def cylinder_clear(robot, atlas, ref):
    """Compare the same obstacle returns with the finite cylinder at 50 Hz."""
    stride = round(.020 / robot.model.opt.timestep)
    idx = np.unique(np.r_[0:len(ref.time):stride, len(ref.time)-1])
    feet, pose = ref.feet[idx], ref.pose[idx]
    if atlas.wheel_ok(feet).all():
        raise ValueError("sphere rejection did not reproduce")
    legs, centers, _, _ = robot.ik(pose, feet)
    rot = Rotation.from_euler("xyz", pose[:, 3:]).as_matrix()
    hip = legs[:, :, 0, None]
    axes = rot[:, None, :, 1]*np.cos(hip)-rot[:, None, :, 2]*np.sin(hip)
    radius = np.hypot(robot.radius, robot.half_width).max()+atlas.robot.clearance
    centers = centers.reshape(-1, 3)
    neighbors = atlas.obstacles.query_ball_point(centers, radius)
    rows = np.repeat(np.arange(len(centers)), list(map(len, neighbors)))
    if not len(rows):
        return True
    delta = atlas.obstacles.data[np.concatenate(neighbors).astype(int)]-centers[rows]
    axial = abs(np.sum(delta*axes.reshape(-1, 3)[rows], axis=1))
    radial = np.sqrt(np.maximum(0., np.sum(delta**2, axis=1)-axial**2))
    distance = np.hypot(np.maximum(0., axial-robot.half_width[rows % 4]),
                        np.maximum(0., radial-robot.radius[rows % 4]))
    return bool(distance.min() >= atlas.robot.clearance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.run/"protocol.json").read_text())
    robot = M20(load_model(args.model))
    results = {}
    for name, world, center, _ in cases(protocol["seed"], protocol["validation"]):
        if not name.startswith("wall_"):
            continue
        record = json.loads((args.run/name/"selection.json").read_text())
        atlas = Atlas(PiecewiseQuadricMap().build(world.points, center=center))
        rows = results[name] = {}
        for key, candidate in record["candidates"].items():
            if candidate.get("reject") != "wheel_clearance" or "_" not in key:
                continue
            params = candidate.get("parameters")
            if params is None:
                if key == "extra_straight":
                    params = dict(offset_m=0., fraction=.4, compression_m=0., speed=.30)
                else:
                    group, offset, span = key.split("_")
                    params = dict(offset_m=float(offset), fraction=float(span),
                                  compression_m=.06 if group == "short" else 0.)
            ref = roll(robot, world.start, world.goal, **params)
            rows[key] = cylinder_clear(robot, atlas, ref)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2)


if __name__ == "__main__":
    main()

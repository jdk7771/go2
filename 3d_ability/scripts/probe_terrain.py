"""Fixed-heading M20 terrain tests. Lock a map-only reference before collision evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from m20.link_clearance import leg_clearance, shift_height
from m20.map_plan import plan_screen
from m20.model import M20, load_model
from m20.plane_contact import support_normal
from m20.safety import LIMITS
from m20.scenes import Scene, scene
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import optimize
from quadric_map import MapConfig, PiecewiseQuadricMap
from quadric_map.route import Planner
from quadric_map.scenes import sample_scenes, xy_grid
from round2.exp2d_planner_compare import load_pcd_hfield_model
from round3.exp3c_physical_truth import load_model_no_floor
from round5.experiment import trench


# Experimental minimum distance to observed points, independent of the collision audit.
LEG_RESERVE_M = .005


def cases():
    """Units in case IDs are cm, degrees or mm (noise)."""
    return {
        "control": ["flat", "stairs", "down", "staggered_steps", "ridge"],
        "gap": [f"gap_{w}" for w in (4, 6, 7, 8, 9, 10, 11, 14, 18, 20, 22)],
        "bar": [f"{style}_{h}" for style in ("pair", "bar") for h in (4, 7, 10, 13)],
        "beam": [f"beam_{h}" for h in (40, 44, 48, 52, 56, 60)],
        "slope": [f"{axis}_{deg}" for axis in ("rise", "cross") for deg in (4, 8, 12, 16)],
        "noise": [f"noise_{mm}_{seed}" for mm in (1, 3, 6) for seed in (19, 41, 73)],
        "pcd": [f"pcd_{name}" for name in ("desert", "hill", "vocano", "forest", "mountain", "quick")],
    }


def validation_cases():
    """Additional requests outside the initial sweep, kept separate."""
    return {
        "clean": ["noise_0_19"],  # Match the 55 cm tread in the noisy cases.
        "reverse": [f"{axis}_{deg}" for axis in ("rise", "cross") for deg in (-6, -11, -15)],
        "offset": [f"pair_{h}_{x}" for h in (6, 9, 12) for x in (-7, 8)],
        "lanes": [f"pcd_{terrain}_{y}" for terrain in ("desert", "hill", "quick")
                  for y in (-10, 10)],
        "sills": [f"bar_{h}_{x}" for h in (10, 11, 12, 13, 14) for x in (-7, 8)],
        "unknown": [f"missing_{w}" for w in (4, 6, 8, 10, 14)],
    }


def world_for(name, samples):
    origin = (0., 0., 0.)
    if name in cases()["control"]:
        return scene(name), origin
    family, parameter, *extra = name.split("_")
    if family == "pcd":
        sample = next((s for s in sample_scenes(samples) if s.name == parameter), None)
        if sample is None:
            raise FileNotFoundError(samples / (parameter + ".pcd"))
        x, y, _ = sample.center
        y += int(extra[0])/100 if extra else 0.
        return Scene(sample.points, [], (x-.75, y, 0.), (x+.75, y, 0.)), sample.center
    value = int(parameter)
    if family in ("gap", "missing"):
        world = trench(value/100)
        if family == "missing":
            world.boxes = []  # exactly the same cloud, continuous collision floor
        return world, origin
    if family == "noise":
        world = scene("stairs", tread_m=.55)
        world.points += np.random.default_rng(int(extra[0])).normal(
            0., value/1000, world.points.shape)
        return world, origin
    xy = xy_grid((-1.5, 1.5, -1.5, 1.5), .03)
    boxes = []
    parts = []
    z = np.zeros(len(xy))
    if family in ("rise", "cross"):
        z = np.tan(np.deg2rad(value))*xy[:, int(family == "cross")]
    elif family == "beam":
        h = value/100
        roof = xy_grid((-.13, .13, -.8, .8), .025)
        parts.append(np.c_[roof, np.full(len(roof), h)])
        boxes.append(([0., 0., h+.04], [.13, .8, .04]))
    elif family in ("pair", "bar"):
        h = value/100
        # Remove obscured floor returns. Two separated blocks or one transverse sill.
        ends = [(-.25, -.20), (.20, .25)] if family == "pair" else [(-1.5, 1.5)]
        for lo, hi in ends:
            x = int(extra[0])/100 if extra else 0.
            top = xy_grid((x-.02, x+.02, lo, hi), .01)
            parts.append(np.c_[top, np.full(len(top), h)])
            visible = (abs(xy[:, 0]-x) > .02) | (xy[:, 1] < lo) | (xy[:, 1] > hi)
            xy, z = xy[visible], z[visible]
            boxes.append(([x, (lo+hi)/2, h/2], [.02, (hi-lo)/2, h/2]))
    else:
        raise ValueError(name)
    return Scene(np.vstack([np.c_[xy, z], *parts]), boxes, (-.85, 0., 0.), (.85, 0., 0.)), origin


def collision_model(path, name, world, center):
    if name.startswith("pcd_"):
        return load_pcd_hfield_model(path, world.points, center)
    if name.startswith("gap_"):
        return load_model_no_floor(path, world.boxes)
    if name.startswith(("rise_", "cross_")):
        root = ET.parse(path).getroot()
        compiler = root.find("compiler[@meshdir]")
        compiler.set("meshdir", str((path.parent / compiler.get("meshdir")).resolve()))
        angle = np.deg2rad(int(name.split("_")[1]))/2
        c, s = np.cos(angle), np.sin(angle)
        axis = [0., -s, 0.] if name.startswith("rise_") else [s, 0., 0.]
        root.find("worldbody/geom[@name='floor']").set("quat", " ".join(map(str, [c, *axis])))
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_NATIVECCD
        return model
    return load_model(path, world.boxes)


def save(path, row):
    path.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")


def run(task):
    name, args = task
    output = args.output / name
    output.mkdir()
    world, center = world_for(name, args.samples)
    robot = M20(load_model(args.model))
    row = dict(name=name, start=world.start, goal=world.goal, center=center,
               points=len(world.points), stage="mapping")
    t0 = perf_counter()
    try:
        mapping = PiecewiseQuadricMap(MapConfig(region_radius=args.region_mm/1000)).build(world.points, center=center)
        row.update(map_ms=1000*(perf_counter()-t0), patches=len(mapping.patches),
                   portals=len(mapping.portals), stage="search")
        t1 = perf_counter()
        planner = Planner(mapping, allow_pivot=False, paired_obstacles=args.paired,
                          occluded_swing=args.occluded)
        atlas = planner.atlas
        if name.startswith("gap_"):
            x = np.linspace(-.2, .2, 401)
            hits = atlas.contacts(np.c_[x, np.full_like(x, atlas.wheels[0, 1])])
            row.update(unsupported_mm=int((hits.patch < 0).sum()),
                       gap_midpoint_supported=bool(hits.patch[200] >= 0))
        guide = planner.plan(world.start, world.goal, smooth=False)
        row.update(search_ms=1000*(perf_counter()-t1), stage="spline",
                   expanded=guide["expanded"], transfers=len(guide["transfers"]))
        t2 = perf_counter()
        spline = optimize(robot, guide, atlas=atlas)
        plane = args.plane and not guide["transfers"] and support_normal(atlas) is not None
        row["plane_contact"] = plane
        smoothing = args.smooth_ms/1000 if not guide["transfers"] and not plane else 0.
        row["smoothing_s"] = smoothing
        ref = timed_reference(robot, spline, rolling_atlas=atlas, plane_contact=plane,
                              smoothing_s=smoothing)
        if args.posture and guide["transfers"]:
            row.update(stage="posture", posture_trials=[])
            for offset in (0., .02, .04, .06):
                entry = dict(shift_m=offset)
                row["posture_trials"].append(entry)
                trial = ref if not offset else timed_reference(robot, shift_height(spline, offset))
                try:
                    plan_screen(robot, atlas, trial)
                except ValueError as exc:
                    entry["reject"] = str(exc)
                    continue
                clearance = leg_clearance(robot, atlas, trial, reserve_m=LEG_RESERVE_M)
                entry["leg_clearance_capped_m"] = clearance
                if clearance >= LEG_RESERVE_M:
                    ref = trial
                    row["selected_shift_m"] = offset
                    break
                entry["reject"] = "leg_clearance"
            else:
                raise ValueError("no acceptable posture")
        row.update(spline_ms=1000*(perf_counter()-t2), stage="map_screen",
                   duration_s=float(ref.time[-1]), max_yaw_rad=float(np.max(abs(ref.pose[:, 5]))),
                   lifts=int(np.count_nonzero(ref.contact[:-1] & ~ref.contact[1:])),
                   peak_ddq=float(abs(ref.ddq[:, 6:]).max()))
        if not guide["transfers"]:
            support = atlas.contacts(ref.feet[..., :2])
            jumps = np.abs(np.diff(support.z, axis=0))
            changes = np.diff(support.patch, axis=0) != 0
            row.update(max_surface_jump_m=float(jumps.max()),
                       max_patch_switch_jump_m=float(jumps[changes].max(initial=0.)),
                       patch_switches=int(changes.sum()))
        row.update(plan_screen(robot, atlas, ref, plane_contact=plane))
        row.update(planning_ms=1000*(perf_counter()-t1), stage="reference")
        save(output/"selection.json", row)
        if args.save_trajectories:
            save(output/"guide.json", guide)
        model = collision_model(args.model, name, world, center)
        model.geom_friction[:, 0] = 1.
        truth = M20(model)
        flags, audit = audit_reference(truth, atlas, ref, is_pcd=name.startswith("pcd_"),
                                       plane_contact=plane)
        row.update(flags=flags, audit=audit)
        if not flags:
            row["stage"] = "tracking"
            normal = support_normal(atlas) if plane and args.rim_force else None
            out = track(truth, ref, plane_normal=normal)
            metrics = tracking_metrics(truth, ref, out)
            row.update(tracking=metrics, stage="passed" if metrics["passed"] else
                       "tracking_rejected" if metrics["completed"] else "aborted")
            if args.save_trajectories:
                np.savez_compressed(output/"trajectory.npz", time=ref.time, reference=ref.q,
                                    feet=ref.feet, pose=ref.pose, contact=ref.contact, **out)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        row["error"] = str(exc)
    save(output/"report.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", type=Path, default=Path(__file__).resolve().parents[1]/"data/samples")
    parser.add_argument("--region-mm", type=float, default=100., help="map region-growing radius (mm)")
    parser.add_argument("--paired", action="store_true", help="allow paired obstacle crossings")
    parser.add_argument("--plane", action="store_true", help="use plane-normal cylinder contact")
    parser.add_argument("--rim-force", action="store_true", help="evaluate Jacobian at the terrain-facing rim")
    parser.add_argument("--occluded", action="store_true", help="allow verified protrusions over missing floor")
    parser.add_argument("--posture", action="store_true", help="select body height using leg geometry")
    parser.add_argument("--smooth-ms", type=float, default=0., help="bounded rolling Z smoothing sigma")
    parser.add_argument("--jobs", type=int, default=1)
    groups = {**cases(), **validation_cases()}
    parser.add_argument("--groups", choices=groups, nargs="+", default=list(cases()))
    parser.add_argument("--save-trajectories", action="store_true")
    args = parser.parse_args()
    if args.rim_force and not args.plane:
        parser.error("--rim-force requires --plane")
    if not np.isfinite(args.region_mm) or args.region_mm <= 0:
        parser.error("--region-mm must be finite and positive")
    if not 0 <= args.smooth_ms <= 50 or args.jobs < 1:
        parser.error("expected --smooth-ms in [0, 50] and positive --jobs")
    names = [n for group in dict.fromkeys(args.groups) for n in groups[group]]
    args.output.mkdir(parents=True)
    save(args.output/"protocol.json", dict(cases=names, screening=LIMITS.report(), dt_s=load_model(args.model).opt.timestep,
                                          region_mm=args.region_mm, paired=args.paired, plane=args.plane,
                                          rim_force=args.rim_force, smooth_ms=args.smooth_ms, posture=args.posture,
                                          occluded=args.occluded, leg_reserve_m=LEG_RESERVE_M,
                                          mujoco=mj.__version__, jobs=args.jobs, friction=1.))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for r in pool.map(run, [(name, args) for name in names]):
            rows.append(r)
            print(r["name"], r["stage"], r.get("error", r.get("flags", [])),
                  r.get("tracking", {}).get("tracking_flags", []), flush=True)
    save(args.output/"results.json", rows)


if __name__ == "__main__":
    main()

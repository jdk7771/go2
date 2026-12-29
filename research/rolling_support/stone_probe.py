"""Compare four-wheel CASSR and the M20 point-cloud pipeline on the same stones."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from cassr_m20.cassr import CassrError, ContactSurface
from cassr_m20.m20_kinematics import M20_EFFECTORS
from cassr_m20_demo import quad_stepping_stones_scenario, QuadrupedCASSRPlanner
from m20.model import _model_xml, M20
from m20.simulation import audit_reference, timed_reference, track, tracking_metrics
from m20.spline import optimize, Settings
from quadric_map import PiecewiseQuadricMap
from quadric_map.config import MapConfig
from quadric_map.route import Limits, Planner


SCENE = quad_stepping_stones_scenario()
WINDOW = MapConfig(window_xy=(5., 3.))  # m, includes both pads
CENTER = (1.7, 0., 0.)  # m in world coordinates
FINE = Limits(grid=.025, stride=.40)  # m, sensitivity test
LOCAL_X = .40  # m, both front wheels on the first pair
FULL_X = SCENE.target_xyz[0]
SAMPLE_M = .02
BOTTOM_Z = -.30  # m, below all tops


def terrain(angle_deg: float) -> tuple[list[np.ndarray], np.ndarray]:
    """Tilt tops about their centres, keeping XY footprints and both pads fixed."""
    tops, points = [], []
    for surface in SCENE.surfaces:
        top = surface.vertices.copy()
        lo, hi = top.min(axis=0), top.max(axis=0)
        pitch = angle_deg if 0 < surface.surface_id < len(SCENE.surfaces)-1 else 0.
        slope = np.tan(np.deg2rad(pitch))
        middle = top[:, 0].mean()
        top[:, 2] += slope * (top[:, 0]-middle)
        tops.append(top)
        x, y = np.meshgrid(*(np.linspace(a, b, round((b-a)/SAMPLE_M)+1)
                             for a, b in zip(lo[:2], hi[:2])))
        z = lo[2] + slope * (x-middle)
        points.append(np.c_[x.ravel(), y.ravel(), z.ravel()])
    return tops, np.vstack(points)


def simulator(path: Path, tops: list[np.ndarray]) -> M20:
    """Add solid vertical-sided prisms with the sampled top planes, no ground."""
    root = _model_xml(path, remove_floor=True)
    for i, top in enumerate(tops):
        name = f"prism_{i}"
        center = top.mean(axis=0)
        bottom = top.copy()
        bottom[:, 2] = BOTTOM_Z
        vertices = np.vstack((top, bottom)) - center
        ET.SubElement(root.find("asset"), "mesh", name=name,
                      vertex=" ".join(map(str, vertices.ravel())))
        ET.SubElement(root.find("worldbody"), "geom", type="mesh", name=name,
                      mesh=name, pos=" ".join(map(str, center)), friction="1 0.01 0.01")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Match the M20 load_model collision setting.
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_NATIVECCD
    return M20(model)


def landing_errors(plan, tops: list[np.ndarray]) -> dict:
    """Map original point contacts to the intended planes at identical world XY."""
    dz = []
    for k, (leg, sid) in enumerate(zip(plan.swing_effectors, plan.swing_surface_ids)):
        if sid == 0 or sid == len(tops)-1:
            continue
        top = tops[sid]
        point = plan.wheel_contacts[k+1, M20_EFFECTORS.index(leg)]
        normal = np.cross(top[1]-top[0], top[2]-top[0])
        dz.append((top[0]-point) @ normal / normal[2])
    mm = np.array(dz)*1000
    return dict(stone_landings=len(mm), mean_abs_mm=round(abs(mm).mean(), 3),
                max_abs_mm=round(abs(mm).max(), 3), over_10mm=int((abs(mm) > 10).sum()),
                below_surface_1mm=int((mm > 1).sum()), above_surface_1mm=int((mm < -1).sum()))


def trial(mapping, robot: M20, limits: Limits, goal_x: float, diagnostic: bool) -> dict:
    """Audit the normal trajectory first. Label optional rejected rollouts separately."""
    result = dict(goal_x_m=goal_x, grid_m=limits.grid, stride_m=limits.stride)
    stage = "route"
    try:
        planner = Planner(mapping, limits)
        result["connected_patches"] = len(planner.atlas.allowed)
        # FL/FR at the first pair, plus one point in the actual 95 mm right gap.
        front = planner.atlas.wheels[:2]
        gap_x = (SCENE.surfaces[0].vertices[:, 0].max()
                 + SCENE.surfaces[2].vertices[:, 0].min()) / 2
        query = np.vstack((front, front + [LOCAL_X, 0.], [gap_x, front[1, 1]]))
        result["start_front_end_front_gap_patch"] = planner.atlas.contacts(query).patch.tolist()
        route = planner.plan((*SCENE.start_body_xy, SCENE.start_yaw),
                             (goal_x, 0., 0.), smooth=False)
        order = [w for transfer in route["transfers"] for w in transfer["order"]]
        result.update(expanded=route["expanded"], transfers=len(route["transfers"]),
                      lifts=len(order), order=order)
        stage = "spline"
        ref = timed_reference(robot, optimize(robot, route, Settings()))
        stage = "audit"
        flags, audit = audit_reference(robot, planner.atlas, ref)
        result.update(reference_flags=flags, reference=audit)
        if flags and not diagnostic:
            return result
        stage = "diagnostic_only" if flags else "tracking"
        metrics = tracking_metrics(robot, ref, track(robot, ref))
        result[stage] = {key: metrics[key] for key in (
            "time_s", "completed", "stop_reason", "max_penetration_m",
            "max_wheel_error_m", "contact_agreement", "tracking_flags")}
    except (ValueError, FloatingPointError) as error:
        result["error"] = f"{stage}: {error}"
    return result


def main() -> None:
    """Print one JSON record per experiment, without writing to previous runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="M20 XML with meshes")
    parser.add_argument("--diagnostic", action="store_true",
                        help="Also simulate rejected references, retaining runtime stops")
    args = parser.parse_args()
    flat = QuadrupedCASSRPlanner(SCENE.surfaces, config=SCENE.config).plan(
        SCENE.start_body_xy, SCENE.target_xyz, start_yaw=SCENE.start_yaw)
    print(json.dumps(dict(cassr=flat.reason, steps=flat.steps, expanded=flat.expanded_nodes,
                          ik_error_m=flat.max_ik_error, goal_distance_m=flat.goal_distance)))
    if not flat.success:
        raise RuntimeError("CASSR flat baseline unavailable")
    for angle in (0, 5, 10, 15, -10):
        tops, cloud = terrain(angle)
        try:
            surfaces = [ContactSurface(i, top) for i, top in enumerate(tops)]
        except CassrError as error:
            native = str(error)
        else:
            native = flat.reason if not angle else QuadrupedCASSRPlanner(
                surfaces, config=SCENE.config).plan(
                    SCENE.start_body_xy, SCENE.target_xyz, start_yaw=SCENE.start_yaw).reason
        print(json.dumps(dict(angle_deg=angle, native=native,
                              replay=landing_errors(flat, tops))))
        mapping = PiecewiseQuadricMap(WINDOW).build(cloud, center=CENTER)
        robot = simulator(args.model, tops)
        for limits, x in ((Limits(), LOCAL_X), (Limits(), FULL_X), (FINE, FULL_X)):
            record = trial(mapping, robot, limits, x, args.diagnostic)
            print(json.dumps(dict(angle_deg=angle, patches=len(mapping.patches), **record),
                             allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the M20 CASSR footstep planner across stairs, stepping-stones, and detour scenarios.

Supports both the full 4-wheel M20 ``QuadrupedCASSRPlanner`` (default, with
IK-calibrated leg workspaces and joint Safety-Margin QP extraction) and the
legacy single-chain ``CASSRPlanner`` via ``--mode legacy``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from cassr_m20 import (
        CASSRConfig,
        CASSRPlanner,
        ContactSurface,
        QuadrupedCASSRConfig,
        QuadrupedCASSRPlanner,
        cassr_m20_reachability,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cassr_m20 import (
        CASSRConfig,
        CASSRPlanner,
        ContactSurface,
        QuadrupedCASSRConfig,
        QuadrupedCASSRPlanner,
        cassr_m20_reachability,
    )


@dataclass(frozen=True)
class QuadrupedScenario:
    """Self-contained 4-wheel M20 CASSR test scenario."""

    name: str
    title: str
    subtitle: str
    surfaces: tuple[ContactSurface, ...]
    start_body_xy: tuple[float, float]
    start_yaw: float
    target_xyz: tuple[float, float, float]
    config: QuadrupedCASSRConfig
    # Optional decorative obstacle boxes (center_xyz, size_xyz) for 3-D visualization
    obstacles: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = ()
    dead_end_ids: tuple[int | str, ...] = ()
    camera_eye: tuple[float, float, float] = (3.4, -3.4, 2.5)
    camera_target: tuple[float, float, float] = (1.4, 0.0, 0.35)


def quad_stairs_scenario() -> QuadrupedScenario:
    """Five 11 cm ascending stair treads between start and goal platforms."""
    surfaces = [ContactSurface.rectangle(0, (0.0, 0.0, 0.0), (1.05, 1.05), name="start_pad")]
    for i in range(1, 6):
        surfaces.append(
            ContactSurface.rectangle(i, (0.525 + 0.36 * (i - 0.5), 0.0, 0.11 * i), (0.34, 1.05), name=f"step_{i:02d}")
        )
    surfaces.append(ContactSurface.rectangle(6, (0.525 + 0.36 * 5 + 0.525, 0.0, 0.55), (1.05, 1.05), name="goal_pad"))
    return QuadrupedScenario(
        name="stairs",
        title="M20 CASSR · Ascending Stairs (5 × 11 cm)",
        subtitle="4-wheel continuous reachability + IK-verified Safety-Margin QP",
        surfaces=tuple(surfaces),
        start_body_xy=(0.0, 0.0),
        start_yaw=0.0,
        target_xyz=(2.75, 0.0, 0.55),
        config=QuadrupedCASSRConfig(yaw_deltas=(0.0,), max_steps=60, timeout_s=3.0),
        camera_eye=(3.5, -3.3, 2.4),
        camera_target=(1.4, 0.0, 0.45),
    )


def quad_stepping_stones_scenario() -> QuadrupedScenario:
    """Staggered discrete stepping stones with varying elevations and gaps."""
    surfaces = [ContactSurface.rectangle(0, (0.0, 0.0, 0.0), (1.05, 0.95), name="start_pad")]
    sid = 1
    for col in range(6):
        x = 0.72 + 0.38 * col
        z = 0.05 * (col % 3)
        surfaces.append(
            ContactSurface.rectangle(sid, (x + (0.05 if col % 2 else -0.04), 0.24, z), (0.30, 0.28), name=f"L_{col}")
        )
        sid += 1
        surfaces.append(
            ContactSurface.rectangle(sid, (x + (-0.04 if col % 2 else 0.05), -0.24, z), (0.30, 0.28), name=f"R_{col}")
        )
        sid += 1
    surfaces.append(ContactSurface.rectangle(sid, (0.72 + 0.38 * 6 + 0.40, 0.0, 0.05), (1.05, 0.95), name="goal_pad"))
    return QuadrupedScenario(
        name="stepping_stones",
        title="M20 CASSR · Staggered Stepping Stones",
        subtitle="Continuous Minkowski contact patches across 12 discrete stones",
        surfaces=tuple(surfaces),
        start_body_xy=(0.0, 0.0),
        start_yaw=0.0,
        target_xyz=(3.30, 0.0, 0.05),
        config=QuadrupedCASSRConfig(yaw_deltas=(0.0,), max_steps=64, timeout_s=3.0),
        camera_eye=(3.9, -3.4, 2.5),
        camera_target=(1.65, 0.0, 0.20),
    )


def quad_local_minima_scenario() -> QuadrupedScenario:
    """Dead-end obstacle forcing yaw-turning detour over an elevated bridge."""
    surfaces = (
        ContactSurface.rectangle(0, (0.0, 0.0, 0.0), (1.05, 0.95), name="start_pad"),
        ContactSurface.rectangle(1, (0.95, 0.0, 0.0), (0.65, 0.75), name="dead_end"),
        ContactSurface.rectangle(2, (0.25, 0.85, 0.0), (0.90, 0.75), name="detour_1"),
        ContactSurface.rectangle(3, (1.15, 1.35, 0.05), (0.95, 0.75), name="detour_2"),
        ContactSurface.rectangle(4, (2.05, 1.15, 0.05), (0.95, 0.75), name="detour_3"),
        ContactSurface.rectangle(5, (2.55, 0.35, 0.0), (0.90, 0.75), name="detour_4"),
        ContactSurface.rectangle(6, (2.75, -0.35, 0.0), (1.05, 0.95), name="goal_pad"),
    )
    # Visual red barrier blocking the chasm between dead_end (x=1.275) and goal (x=2.225)
    obstacles = (((1.72, 0.0, 0.30), (0.36, 0.72, 0.60)),)
    return QuadrupedScenario(
        name="local_minima",
        title="M20 CASSR · Local Minima Detour & Yaw Turning",
        subtitle="Surface-graph heuristic + discretized yaw escapes dead-end trap",
        surfaces=surfaces,
        start_body_xy=(0.0, 0.0),
        start_yaw=0.0,
        target_xyz=(2.75, -0.35, 0.0),
        config=QuadrupedCASSRConfig(
            yaw_deltas=tuple(np.deg2rad((-12.0, 0.0, 12.0)).tolist()),
            max_steps=80,
            timeout_s=4.0,
            heuristic_weight=2.2,
            duplicate_pos_tol=0.08,
            duplicate_area_tol=0.04,
        ),
        obstacles=obstacles,
        dead_end_ids=(1,),
        camera_eye=(3.4, -3.2, 3.1),
        camera_target=(1.35, 0.45, 0.15),
    )


QUADRUPED_SCENARIOS = {
    "stairs": quad_stairs_scenario,
    "stepping_stones": quad_stepping_stones_scenario,
    "local_minima": quad_local_minima_scenario,
}


# ---------------------------------------------------------------------------
# Legacy single-chain scenarios kept for benchmark_cassr_m20.py compatibility
# ---------------------------------------------------------------------------
def stairs_surfaces() -> tuple[list[ContactSurface], np.ndarray, np.ndarray]:
    surfaces = [
        ContactSurface.rectangle(index, (0.28 * index, 0.0, 0.05 * index), (0.24, 0.34), name=f"step_{index:02d}")
        for index in range(15)
    ]
    return surfaces, np.asarray((0.0, 0.0, 0.0)), np.asarray((3.92, 0.0, 0.70))


def local_minima_surfaces() -> tuple[list[ContactSurface], np.ndarray, np.ndarray]:
    points = (
        (0.0, 0.0, 0.0),
        (0.32, 0.0, 0.0),
        (0.64, 0.0, 0.0),
        (0.64, 0.42, 0.0),
        (0.96, 0.42, 0.0),
        (1.28, 0.42, 0.0),
        (1.60, 0.42, 0.0),
        (1.92, 0.20, 0.0),
        (2.24, 0.0, 0.0),
    )
    surfaces = [ContactSurface.rectangle(index, point, (0.24, 0.24), name=f"branch_{index:02d}") for index, point in enumerate(points)]
    return surfaces, np.asarray(points[0]), np.asarray((2.24, 0.0, 0.0))


def narrow_passage_surfaces() -> tuple[list[ContactSurface], np.ndarray, np.ndarray]:
    points = tuple((0.25 * index, 0.16 if index % 2 else -0.16, 0.0) for index in range(14))
    surfaces = [ContactSurface.rectangle(index, point, (0.18, 0.16), name=f"narrow_{index:02d}") for index, point in enumerate(points)]
    return surfaces, np.asarray(points[0]), np.asarray(points[-1])


def paper_contact_surfaces() -> tuple[list[ContactSurface], np.ndarray, np.ndarray]:
    x_values = tuple(-1.2 + 0.4 * index for index in range(7))
    points = tuple(
        (x, 0.35 * row, 0.0)
        for row in range(3)
        for x in (x_values if row % 2 == 0 else tuple(reversed(x_values)))
    )
    surfaces = [
        ContactSurface.rectangle(index, point, (0.22, 0.22), name=f"paper_{index:02d}")
        for index, point in enumerate(points)
    ]
    return surfaces, np.asarray(points[0]), np.asarray(points[-1])


SCENARIOS = {
    "stairs": stairs_surfaces,
    "local_minima": local_minima_surfaces,
    "narrow_passage": narrow_passage_surfaces,
    "paper": paper_contact_surfaces,
}


def run_quadruped(scenario_name: str) -> dict[str, object]:
    sc = QUADRUPED_SCENARIOS[scenario_name]()
    planner = QuadrupedCASSRPlanner(sc.surfaces, config=sc.config)
    plan = planner.plan(sc.start_body_xy, sc.target_xyz, start_yaw=sc.start_yaw)
    return {
        "mode": "quadruped",
        "scenario": sc.name,
        "success": plan.success,
        "reason": plan.reason,
        "steps": plan.steps,
        "expanded_nodes": plan.expanded_nodes,
        "elapsed_ms": round(plan.elapsed_s * 1000.0, 2),
        "qp_ms": round(plan.qp_elapsed_s * 1000.0, 2),
        "goal_distance_m": round(plan.goal_distance, 4),
        "min_safety_margin_m": round(float(plan.safety_margins.min()), 4) if len(plan.safety_margins) else 0.0,
        "max_ik_error_m": float(plan.max_ik_error),
        "swing_effectors": list(plan.swing_effectors),
        "swing_surface_ids": list(plan.swing_surface_ids),
        "body_positions_xyz": plan.body_positions.tolist(),
        "body_rpy_rad": plan.body_rpy.tolist(),
        "wheel_contacts_xyz": plan.wheel_contacts.tolist(),
    }


def run(scenario: str, timeout: float, max_steps: int) -> dict[str, object]:
    surfaces, start, target = SCENARIOS[scenario]()
    planner = CASSRPlanner(
        surfaces,
        cassr_m20_reachability(),
        CASSRConfig(timeout_s=timeout, max_steps=max_steps, surface_clearance=0.02, heuristic_weight=2.0),
    )
    result = planner.plan(start, target, start_effector="fl", start_surface_id=0)
    return {
        "mode": "legacy",
        "scenario": scenario,
        "success": result.success,
        "reason": result.reason,
        "steps": result.steps,
        "expanded_nodes": result.expanded_nodes,
        "elapsed_ms": round(result.elapsed_s * 1000.0, 3),
        "goal_distance_m": result.goal_distance,
        "effectors": list(result.effectors),
        "surface_ids": list(result.surface_ids),
        "yaws_rad": result.yaws.tolist(),
        "wheel_centres_xyz": result.positions.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quadruped", "legacy"), default="quadruped")
    parser.add_argument("--scenario", default="stairs")
    parser.add_argument("--timeout", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    if args.mode == "quadruped":
        if args.scenario not in QUADRUPED_SCENARIOS:
            parser.error(f"Unknown quadruped scenario {args.scenario!r}; choose from {sorted(QUADRUPED_SCENARIOS)}")
        payload = run_quadruped(args.scenario)
    else:
        if args.scenario not in SCENARIOS:
            parser.error(f"Unknown legacy scenario {args.scenario!r}; choose from {sorted(SCENARIOS)}")
        payload = run(args.scenario, args.timeout, args.max_steps)

    encoded = json.dumps(payload, indent=2)
    print(encoded)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

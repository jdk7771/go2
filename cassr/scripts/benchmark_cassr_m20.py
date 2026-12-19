#!/usr/bin/env python3
"""Benchmark continuous CASSR against discretised A* for the M20.

The benchmark mirrors the three qualitative cases in the CASSR paper and
reports both yaw-enabled and yaw-disabled variants.  The discrete baseline
uses a 5 cm placement grid, matching the paper's implementation detail.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from cassr_m20_demo import SCENARIOS

try:
    from cassr_m20 import CASSRConfig, CASSRPlanner, ContactSurface, Reachability, cassr_m20_reachability
except ModuleNotFoundError:
    sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))
    from cassr_m20 import CASSRConfig, CASSRPlanner, ContactSurface, Reachability, cassr_m20_reachability


@dataclass(slots=True)
class _DiscreteNode:
    point: np.ndarray
    effector: str
    surface_id: str | int
    yaw: float
    step: int
    parent: _DiscreteNode | None
    g_cost: float
    last_surface_by_effector: tuple[tuple[str, str | int], ...]
    left_surfaces_by_effector: tuple[tuple[str, tuple[str | int, ...]], ...]


@dataclass(slots=True)
class DiscreteResult:
    success: bool
    reason: str
    steps: int
    expanded_nodes: int
    elapsed_s: float
    positions: np.ndarray


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = point[None, :] - polygon
    cross = edges[:, 0] * relative[:, 1] - edges[:, 1] * relative[:, 0]
    return bool(np.all(cross >= -1.0e-8))


def _rotate(polygon: np.ndarray, yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray(((cosine, -sine), (sine, cosine)))
    return polygon @ rotation.T


def _mapping_to_tuple(mapping: dict[str, str | int]) -> tuple[tuple[str, str | int], ...]:
    return tuple(sorted(mapping.items()))


def _left_to_tuple(mapping: dict[str, set[str | int]]) -> tuple[tuple[str, tuple[str | int, ...]], ...]:
    return tuple(sorted((key, tuple(sorted(values, key=str))) for key, values in mapping.items()))


def _update_surface_state(node: _DiscreteNode, next_effector: str, surface_id: str | int):
    last = dict(node.last_surface_by_effector)
    left = {key: set(values) for key, values in node.left_surfaces_by_effector}
    previous_surface = last.get(next_effector)
    if previous_surface is not None and previous_surface != surface_id:
        left.setdefault(next_effector, set()).add(previous_surface)
    if surface_id in left.get(next_effector, set()):
        return None
    last[next_effector] = surface_id
    return _mapping_to_tuple(last), _left_to_tuple(left)


def _grid_points(surface: ContactSurface, resolution: float) -> np.ndarray:
    footprint = surface.footprint
    x_min, x_max = float(np.min(footprint[:, 0])), float(np.max(footprint[:, 0]))
    y_min, y_max = float(np.min(footprint[:, 1])), float(np.max(footprint[:, 1]))
    x_values = np.arange(math.floor(x_min / resolution), math.ceil(x_max / resolution) + 1) * resolution
    y_values = np.arange(math.floor(y_min / resolution), math.ceil(y_max / resolution) + 1) * resolution
    points = np.asarray([(x, y) for x in x_values for y in y_values if _point_in_polygon(np.asarray((x, y)), footprint)])
    return points


def discrete_a_star(
    surfaces: tuple[ContactSurface, ...],
    reachability: dict[tuple[str, str], Reachability],
    start: np.ndarray,
    target: np.ndarray,
    *,
    yaw_deltas: tuple[float, ...],
    cycle: tuple[str, ...],
    resolution: float = 0.05,
    max_steps: int = 30,
    timeout_s: float = 10.0,
) -> DiscreteResult:
    started_at = time.perf_counter()
    surfaces_by_id = {surface.surface_id: surface for surface in surfaces}
    grid_by_surface = {surface.surface_id: _grid_points(surface, resolution) for surface in surfaces}
    start_effector = cycle[0]
    start_node = _DiscreteNode(start[:2], start_effector, surfaces[0].surface_id, 0.0, 0, None, 0.0, ((start_effector, surfaces[0].surface_id),), ())
    queue: list[tuple[float, int, _DiscreteNode]] = [(0.0, 0, start_node)]
    visited: set[tuple[str, str | int, int, int, int]] = set()
    counter = 1
    expanded = 0
    while queue:
        if time.perf_counter() - started_at > timeout_s:
            return DiscreteResult(False, "timeout", 0, expanded, time.perf_counter() - started_at, np.empty((0, 3)))
        _, _, node = heapq.heappop(queue)
        key = (node.effector, node.surface_id, round(node.point[0] / resolution), round(node.point[1] / resolution), round(node.yaw / 1.0e-5))
        if key in visited:
            continue
        visited.add(key)
        expanded += 1
        current_surface = surfaces_by_id[node.surface_id]
        distance = math.hypot(float(node.point[0] - target[0]), float(node.point[1] - target[1]))
        distance = math.hypot(distance, current_surface.height - float(target[2]))
        if distance <= 0.025:
            path: list[_DiscreteNode] = []
            cursor: _DiscreteNode | None = node
            while cursor is not None:
                path.append(cursor)
                cursor = cursor.parent
            path.reverse()
            positions = np.asarray([(item.point[0], item.point[1], surfaces_by_id[item.surface_id].height) for item in path[1:]])
            return DiscreteResult(True, "goal_reached", len(path) - 1, expanded, time.perf_counter() - started_at, positions)
        if node.step >= max_steps:
            continue
        cycle_index = cycle.index(node.effector)
        next_effector = cycle[(cycle_index + 1) % len(cycle)]
        relation = reachability[(node.effector, next_effector)]
        for yaw_delta in yaw_deltas:
            yaw = node.yaw + yaw_delta
            reachable = _rotate(relation.polygon, yaw) + node.point
            for surface in surfaces:
                height_delta = surface.height - current_surface.height
                if not relation.dz_min - 1.0e-9 <= height_delta <= relation.dz_max + 1.0e-9:
                    continue
                state = _update_surface_state(node, next_effector, surface.surface_id)
                if state is None:
                    continue
                last, left = state
                for point in grid_by_surface[surface.surface_id]:
                    if not _point_in_polygon(point, reachable):
                        continue
                    child = _DiscreteNode(point, next_effector, surface.surface_id, yaw, node.step + 1, node, node.g_cost + 1.0, last, left)
                    heuristic = math.sqrt(float(np.sum((point - target[:2]) ** 2)) + height_delta**2) / 0.55
                    heapq.heappush(queue, (child.g_cost + 2.0 * heuristic, counter, child))
                    counter += 1
    return DiscreteResult(False, "queue_exhausted", 0, expanded, time.perf_counter() - started_at, np.empty((0, 3)))


def run_case(scenario: str, rotation: bool, timeout_s: float) -> dict[str, object]:
    surfaces_raw, start, target = SCENARIOS[scenario]()
    config = CASSRConfig(
        timeout_s=timeout_s,
        max_steps=30,
        surface_clearance=0.02,
        heuristic_weight=2.0,
        yaw_deltas=tuple(np.deg2rad(np.arange(-30.0, 31.0, 10.0)).tolist()) if rotation else (0.0,),
    )
    continuous = CASSRPlanner(surfaces_raw, cassr_m20_reachability(), config)
    surfaces = continuous.surfaces
    cassr_result = continuous.plan(start, target, start_effector="fl", start_surface_id=0)
    discrete_result = discrete_a_star(
        surfaces,
        continuous.reachability,
        start,
        target,
        yaw_deltas=config.yaw_deltas,
        cycle=config.effector_cycle,
        timeout_s=timeout_s,
    )
    return {
        "scenario": scenario,
        "rotation": rotation,
        "continuous_success": cassr_result.success,
        "continuous_reason": cassr_result.reason,
        "continuous_time_ms": round(cassr_result.elapsed_s * 1000.0, 3),
        "continuous_nodes": cassr_result.expanded_nodes,
        "continuous_steps": cassr_result.steps,
        "discrete_success": discrete_result.success,
        "discrete_reason": discrete_result.reason,
        "discrete_time_ms": round(discrete_result.elapsed_s * 1000.0, 3),
        "discrete_nodes": discrete_result.expanded_nodes,
        "discrete_steps": discrete_result.steps,
        "speedup_discrete_over_continuous": round(discrete_result.elapsed_s / max(cassr_result.elapsed_s, 1.0e-9), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=10.0, help="Per-planner wall-clock limit in seconds")
    parser.add_argument("--output", type=Path, default=Path("artifacts/cassr_m20_benchmark.json"))
    parser.add_argument("--csv", type=Path, default=Path("artifacts/cassr_m20_benchmark.csv"))
    args = parser.parse_args()
    rows = [run_case(scenario, rotation, args.timeout) for scenario in SCENARIOS for rotation in (False, True)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))
    print(f"saved {args.output}")
    print(f"saved {args.csv}")


if __name__ == "__main__":
    main()

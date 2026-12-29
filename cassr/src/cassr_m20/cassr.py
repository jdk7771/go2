"""Continuous A* search through reachability for the M20 wheel-legged robot.

The implementation follows the structure of CASSR [1].  A search node stores a
convex patch on one contact surface instead of a sampled foot location.  The
next reachable patch is the Minkowski sum of that patch and the continuous
wheel reachability polygon, intersected with each candidate surface.  Only yaw
is discretised, which keeps the contact positions continuous until the final
footstep extraction.

The M20 has four wheel effectors, so the biped alternation in the paper is
generalised to a configurable effector cycle.  The default cycle is a diagonal
gait and the reachability relation is configurable per pair of wheels.

This module uses NumPy only and can therefore be tested without Isaac Sim.  It
works on horizontal terrain patches, which is the representation exposed by
the M20 height-field and stair terrain.  A patch may have any convex polygonal
footprint and its own height.

Reference
---------
[1] J. Wang and S. Tonneau, "CASSR: Continuous A-Star Search through
Reachability for real time footstep planning," arXiv:2603.02989, 2026.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

ArrayLike = Sequence[Sequence[float]] | np.ndarray
M20_EFFECTOR_CYCLE = ("fl", "hr", "fr", "hl")


class CassrError(ValueError):
    """Raised when a CASSR input cannot be represented by the planner."""


def _as_float_array(value: ArrayLike, dimensions: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != dimensions or array.shape[0] < 1:
        raise CassrError(f"{name} must have shape (N, {dimensions}) with N >= 1")
    if not np.all(np.isfinite(array)):
        raise CassrError(f"{name} contains a non-finite value")
    return array.copy()


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _signed_area(polygon: np.ndarray) -> float:
    return 0.5 * float(np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) - polygon[:, 1] * np.roll(polygon[:, 0], -1)))


def _remove_collinear(polygon: np.ndarray, tolerance: float = 1.0e-10) -> np.ndarray:
    if len(polygon) < 3:
        return polygon
    kept: list[np.ndarray] = []
    for index in range(len(polygon)):
        previous = polygon[index - 1]
        current = polygon[index]
        following = polygon[(index + 1) % len(polygon)]
        if abs(_cross2(current - previous, following - current)) > tolerance:
            kept.append(current)
    return np.asarray(kept, dtype=float)


def _convex_hull(points: np.ndarray, tolerance: float = 1.0e-10) -> np.ndarray:
    """Return a counter-clockwise 2-D convex hull using Andrew's algorithm."""
    points = np.unique(np.round(points, decimals=12), axis=0)
    if len(points) <= 2:
        return points.astype(float)
    ordered = sorted((float(point[0]), float(point[1])) for point in points)

    def build_half(candidates: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
        half: list[tuple[float, float]] = []
        for candidate in candidates:
            while len(half) >= 2:
                a = np.asarray(half[-1]) - np.asarray(half[-2])
                b = np.asarray(candidate) - np.asarray(half[-1])
                if _cross2(a, b) > tolerance:
                    break
                half.pop()
            half.append(candidate)
        return half

    lower = build_half(ordered)
    upper = build_half(reversed(ordered))
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=float)
    if len(hull) >= 3 and _signed_area(hull) < 0.0:
        hull = hull[::-1]
    return hull


def _ensure_ccw(polygon: ArrayLike, name: str = "polygon") -> np.ndarray:
    result = _as_float_array(polygon, 2, name)
    result = _remove_collinear(result)
    if len(result) < 3 or abs(_signed_area(result)) <= 1.0e-10:
        raise CassrError(f"{name} must enclose a non-zero area")
    if _signed_area(result) < 0.0:
        result = result[::-1]
    return result


def _polygon_centroid(polygon: np.ndarray) -> np.ndarray:
    area_twice = float(np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) - polygon[:, 1] * np.roll(polygon[:, 0], -1)))
    if abs(area_twice) < 1.0e-12:
        return np.mean(polygon, axis=0)
    cross = polygon[:, 0] * np.roll(polygon[:, 1], -1) - polygon[:, 1] * np.roll(polygon[:, 0], -1)
    return np.sum((polygon + np.roll(polygon, -1, axis=0)) * cross[:, None], axis=0) / (3.0 * area_twice)


def _point_to_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    direction = end - start
    denominator = float(np.dot(direction, direction))
    if denominator <= 1.0e-15:
        return float(np.linalg.norm(point - start))
    parameter = float(np.clip(np.dot(point - start, direction) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + parameter * direction)))


def _point_in_convex_polygon(point: np.ndarray, polygon: np.ndarray, tolerance: float = 1.0e-9) -> bool:
    if len(polygon) < 3:
        return False
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = point[None, :] - polygon
    crosses = edges[:, 0] * relative[:, 1] - edges[:, 1] * relative[:, 0]
    return bool(np.all(crosses >= -tolerance))


def _polygon_distance(first: np.ndarray, second: np.ndarray) -> float:
    if _point_in_convex_polygon(first[0], second) or _point_in_convex_polygon(second[0], first):
        return 0.0
    if len(first) == 1 and len(second) == 1:
        return float(np.linalg.norm(first[0] - second[0]))
    distances: list[float] = []
    if len(second) >= 2:
        for point in first:
            for edge_start, edge_end in zip(second, np.roll(second, -1, axis=0)):
                distances.append(_point_to_segment_distance(point, edge_start, edge_end))
    if len(first) >= 2:
        for point in second:
            for edge_start, edge_end in zip(first, np.roll(first, -1, axis=0)):
                distances.append(_point_to_segment_distance(point, edge_start, edge_end))
    return min(distances, default=0.0)


def _clip_convex_polygon(subject: np.ndarray, clip: np.ndarray, tolerance: float = 1.0e-10) -> np.ndarray:
    """Clip one CCW polygon against another CCW polygon."""
    output = subject.copy()
    for edge_start, edge_end in zip(clip, np.roll(clip, -1, axis=0)):
        if len(output) == 0:
            break
        edge = edge_end - edge_start
        input_polygon = output
        output_points: list[np.ndarray] = []
        previous = input_polygon[-1]
        previous_inside = _cross2(edge, previous - edge_start) >= -tolerance
        for current in input_polygon:
            current_inside = _cross2(edge, current - edge_start) >= -tolerance
            if current_inside != previous_inside:
                segment = current - previous
                denominator = _cross2(edge, segment)
                if abs(denominator) > tolerance:
                    fraction = -_cross2(edge, previous - edge_start) / denominator
                    output_points.append(previous + fraction * segment)
            if current_inside:
                output_points.append(current)
            previous = current
            previous_inside = current_inside
        output = np.asarray(output_points, dtype=float)
    if len(output) < 3:
        return np.empty((0, 2), dtype=float)
    return _remove_collinear(output)


def _minkowski_sum(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    sums = np.asarray([a + b for a in first for b in second], dtype=float)
    return _convex_hull(sums)


def _rotate_polygon(polygon: np.ndarray, yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray(((cosine, -sine), (sine, cosine)), dtype=float)
    return polygon @ rotation.T


def _inset_polygon(polygon: np.ndarray, margin: float) -> np.ndarray:
    if margin <= 0.0:
        return polygon.copy()
    constraints: list[tuple[np.ndarray, float]] = []
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = end - start
        length = float(np.linalg.norm(edge))
        if length <= 1.0e-12:
            continue
        inward = np.asarray((-edge[1], edge[0])) / length
        constraints.append((inward, float(np.dot(inward, start) + margin)))
    candidates: list[np.ndarray] = []
    for first, second in itertools.combinations(constraints, 2):
        matrix = np.asarray((first[0], second[0]))
        if abs(float(np.linalg.det(matrix))) <= 1.0e-12:
            continue
        point = np.linalg.solve(matrix, np.asarray((first[1], second[1])))
        if all(float(np.dot(normal, point)) >= bound - 1.0e-9 for normal, bound in constraints):
            candidates.append(point)
    if len(candidates) < 3:
        return np.empty((0, 2), dtype=float)
    return _convex_hull(np.asarray(candidates))


def _chebyshev_center(polygon: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute the maximum-clearance point of a convex polygon.

    The half-space problem has three variables ``x``, ``y`` and the clearance
    radius.  Enumerating triples of active inequalities is small and avoids a
    mandatory linear-programming dependency.
    """
    constraints: list[tuple[float, float, float]] = []
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = end - start
        length = float(np.linalg.norm(edge))
        if length <= 1.0e-12:
            continue
        # a*x + b*y + r <= c
        inward = np.asarray((-edge[1], edge[0])) / length
        constraints.append((-inward[0], -inward[1], 1.0, float(np.dot(-inward, start))))
    if len(constraints) < 3:
        center = _polygon_centroid(polygon)
        return center, 0.0
    best: tuple[np.ndarray, float] | None = None
    for indices in itertools.combinations(range(len(constraints)), 3):
        matrix = np.asarray([[constraints[index][0], constraints[index][1], constraints[index][2]] for index in indices])
        if abs(float(np.linalg.det(matrix))) < 1.0e-12:
            continue
        rhs = np.asarray([constraints[index][3] for index in indices])
        solution = np.linalg.solve(matrix, rhs)
        point, radius = solution[:2], float(solution[2])
        if radius < -1.0e-9:
            continue
        if all(a * point[0] + b * point[1] + r <= c + 1.0e-8 for a, b, r, c in constraints) and (best is None or radius > best[1]):
            best = (point, radius)
    if best is None:
        center = _polygon_centroid(polygon)
        return center, 0.0
    return best


@dataclass(frozen=True, slots=True)
class ContactSurface:
    """A convex planar patch represented by its XY footprint and height function."""

    surface_id: str | int
    vertices: np.ndarray
    name: str | None = None
    _center: np.ndarray = field(init=False, repr=False, compare=False)
    _gradient: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        vertices = _as_float_array(self.vertices, 3, "surface vertices")
        footprint = _ensure_ccw(vertices[:, :2], "surface footprint")
        if len(footprint) != len(vertices):
            footprint = _convex_hull(vertices[:, :2])
        center = vertices.mean(axis=0)
        if np.ptp(vertices[:, 2]) <= 1.0e-7:
            center[2] = vertices[0, 2]
            gradient = np.zeros(2)
        else:
            xy = vertices[:, :2] - center[:2]
            dz = vertices[:, 2] - center[2]
            gradient, _, rank, _ = np.linalg.lstsq(xy, dz, rcond=None)
            if rank != 2 or np.max(abs(xy @ gradient - dz)) > 1.0e-7:
                raise CassrError("contact surface must be a planar height function")
        object.__setattr__(self, "_center", center)
        object.__setattr__(self, "_gradient", gradient)
        object.__setattr__(self, "vertices", np.column_stack((footprint, self.height_at(footprint))))

    @classmethod
    def rectangle(
        cls,
        surface_id: str | int,
        center: Sequence[float],
        size: Sequence[float],
        name: str | None = None,
    ) -> ContactSurface:
        if len(center) != 3 or len(size) != 2:
            raise CassrError("rectangle center must have 3 values and size must have 2 values")
        half_x, half_y = float(size[0]) / 2.0, float(size[1]) / 2.0
        x, y, z = (float(value) for value in center)
        vertices = ((x - half_x, y - half_y, z), (x + half_x, y - half_y, z), (x + half_x, y + half_y, z), (x - half_x, y + half_y, z))
        return cls(surface_id, np.asarray(vertices), name)

    @property
    def height(self) -> float:
        """Representative height at the center of the input vertices, in metres."""
        return float(self._center[2])

    @property
    def inclined(self) -> bool:
        return bool(np.any(self._gradient))

    def height_at(self, xy: np.ndarray) -> np.ndarray | np.float64:
        """Evaluate the world height in metres at XY coordinates on the plane."""
        return self.height + (np.asarray(xy) - self._center[:2]) @ self._gradient

    @property
    def footprint(self) -> np.ndarray:
        return self.vertices[:, :2].copy()

    def with_clearance(self, clearance: float) -> ContactSurface | None:
        footprint = _inset_polygon(self.footprint, clearance)
        if len(footprint) < 3:
            return None
        vertices = np.column_stack((footprint, self.height_at(footprint)))
        return ContactSurface(self.surface_id, vertices, self.name)


@dataclass(frozen=True, slots=True)
class Reachability:
    """Continuous relative reachability for one ordered effector pair."""

    polygon: np.ndarray
    dz_min: float = -math.inf
    dz_max: float = math.inf

    def __post_init__(self) -> None:
        polygon = _ensure_ccw(self.polygon, "reachability polygon")
        if self.dz_min > self.dz_max:
            raise CassrError("dz_min must be <= dz_max")
        object.__setattr__(self, "polygon", polygon)

    @classmethod
    def rectangle(
        cls,
        x_limits: Sequence[float],
        y_limits: Sequence[float],
        dz_limits: Sequence[float] = (-math.inf, math.inf),
    ) -> Reachability:
        if len(x_limits) != 2 or len(y_limits) != 2 or len(dz_limits) != 2:
            raise CassrError("reachability limits must each contain two values")
        x_min, x_max = map(float, x_limits)
        y_min, y_max = map(float, y_limits)
        polygon = ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))
        return cls(np.asarray(polygon), float(dz_limits[0]), float(dz_limits[1]))

    def rotated(self, yaw: float) -> Reachability:
        return Reachability(_rotate_polygon(self.polygon, yaw), self.dz_min, self.dz_max)


@dataclass(frozen=True, slots=True)
class CASSRConfig:
    """Search and robot-specific settings."""

    effector_cycle: tuple[str, ...] = M20_EFFECTOR_CYCLE
    yaw_deltas: tuple[float, ...] = tuple(np.deg2rad(np.arange(-30.0, 31.0, 10.0)).tolist())
    max_steps: int = 30
    max_stride: float = 0.55
    heuristic_weight: float = 1.0
    yaw_penalty: float = 0.0
    duplicate_threshold: float = 0.02
    timeout_s: float = 0.25
    surface_clearance: float = 0.0
    allow_same_surface: bool = True
    target_tolerance: float = 0.025

    def __post_init__(self) -> None:
        if not self.effector_cycle or len(set(self.effector_cycle)) != len(self.effector_cycle):
            raise CassrError("effector_cycle must contain unique effector names")
        if self.max_steps < 1 or self.max_stride <= 0.0 or self.timeout_s <= 0.0:
            raise CassrError("max_steps, max_stride and timeout_s must be positive")
        if not self.yaw_deltas:
            raise CassrError("yaw_deltas cannot be empty")


@dataclass(slots=True)
class _SearchNode:
    node_id: int
    effector: str
    surface_id: str | int | None
    patch: np.ndarray
    yaw: float
    step: int
    parent: _SearchNode | None
    g_cost: float
    h_cost: float
    last_surface_by_effector: tuple[tuple[str, str | int], ...]
    left_surfaces_by_effector: tuple[tuple[str, tuple[str | int, ...]], ...]

    @property
    def f_cost(self) -> float:
        return self.g_cost + self.h_cost


@dataclass(slots=True)
class FootstepPlan:
    """Result returned by :meth:`CASSRPlanner.plan`."""

    success: bool
    reason: str
    positions: np.ndarray
    effectors: tuple[str, ...]
    yaws: np.ndarray
    surface_ids: tuple[str | int, ...]
    node_path: tuple[_SearchNode, ...]
    expanded_nodes: int
    elapsed_s: float
    goal_distance: float

    @property
    def steps(self) -> int:
        return len(self.effectors)


class CASSRPlanner:
    """Continuous A* planner for horizontal M20 wheel contact patches."""

    def __init__(
        self,
        surfaces: Sequence[ContactSurface],
        reachability: Mapping[tuple[str, str], Reachability] | Reachability,
        config: CASSRConfig | None = None,
    ) -> None:
        if not surfaces:
            raise CassrError("at least one contact surface is required")
        if any(surface.inclined for surface in surfaces):
            raise CassrError("the legacy single-chain planner requires horizontal surfaces")
        self.config = config or CASSRConfig()
        if isinstance(reachability, Reachability):
            self.reachability = {
                (source, target): reachability
                for source in self.config.effector_cycle
                for target in self.config.effector_cycle
                if source != target
            }
        else:
            self.reachability = dict(reachability)
        self.surfaces = tuple(self._prepare_surface(surface) for surface in surfaces)
        self._surfaces_by_id = {surface.surface_id: surface for surface in self.surfaces}
        if len(self._surfaces_by_id) != len(self.surfaces):
            raise CassrError("surface_id values must be unique")
        self._next_node_id = 0

    def _prepare_surface(self, surface: ContactSurface) -> ContactSurface:
        prepared = surface.with_clearance(self.config.surface_clearance)
        if prepared is None:
            raise CassrError(f"surface {surface.surface_id!r} disappears after clearance")
        return prepared

    def _new_node(self, **kwargs: object) -> _SearchNode:
        node = _SearchNode(node_id=self._next_node_id, **kwargs)  # type: ignore[arg-type]
        self._next_node_id += 1
        return node

    @staticmethod
    def _normalise_target(target: Sequence[float] | ContactSurface | ArrayLike) -> tuple[np.ndarray, float | None]:
        if isinstance(target, ContactSurface):
            return target.footprint, target.height
        array = np.asarray(target, dtype=float)
        if array.ndim == 1 and array.shape == (3,):
            return array[None, :2], float(array[2])
        if array.ndim == 2 and array.shape[1] == 3:
            if np.ptp(array[:, 2]) > 1.0e-7:
                raise CassrError("target polygon must be horizontal")
            return _ensure_ccw(array[:, :2], "target polygon"), float(array[0, 2])
        if array.ndim == 2 and array.shape[1] == 2:
            return _ensure_ccw(array, "target polygon"), None
        raise CassrError("target must be a 3-D point or horizontal polygon")

    def _get_reachability(self, source: str, target: str) -> Reachability | None:
        return self.reachability.get((source, target)) or self.reachability.get((source, "*")) or self.reachability.get(("*", target)) or self.reachability.get(("*", "*"))

    def _heuristic(self, patch: np.ndarray, patch_z: float, target_xy: np.ndarray, target_z: float | None) -> float:
        if len(target_xy) == 1:
            horizontal = float(np.min(np.linalg.norm(patch - target_xy[0], axis=1)))
        else:
            horizontal = _polygon_distance(patch, target_xy)
        vertical = 0.0 if target_z is None else abs(patch_z - target_z)
        return self.config.heuristic_weight * math.hypot(horizontal, vertical) / self.config.max_stride

    def _goal_distance(self, patch: np.ndarray, patch_z: float, target_xy: np.ndarray, target_z: float | None) -> float:
        if len(target_xy) == 1:
            horizontal = min(float(np.linalg.norm(vertex - target_xy[0])) for vertex in patch)
            if len(patch) >= 3 and _point_in_convex_polygon(target_xy[0], patch):
                horizontal = 0.0
        else:
            horizontal = _polygon_distance(patch, target_xy)
        vertical = 0.0 if target_z is None else abs(patch_z - target_z)
        return math.hypot(horizontal, vertical)

    def _goal_reached(
        self,
        node: _SearchNode,
        target_xy: np.ndarray,
        target_z: float | None,
        goal_effector: str | None,
    ) -> bool:
        if goal_effector is not None and node.effector != goal_effector:
            return False
        return self._goal_distance(node.patch, self._surfaces_by_id[node.surface_id].height, target_xy, target_z) <= self.config.target_tolerance

    @staticmethod
    def _mapping_to_tuple(mapping: Mapping[str, str | int]) -> tuple[tuple[str, str | int], ...]:
        return tuple(sorted(mapping.items(), key=lambda item: item[0]))

    @staticmethod
    def _left_to_tuple(mapping: Mapping[str, set[str | int]]) -> tuple[tuple[str, tuple[str | int, ...]], ...]:
        return tuple(sorted((key, tuple(sorted(values, key=str))) for key, values in mapping.items()))

    @staticmethod
    def _tuple_to_mapping(values: tuple[tuple[str, str | int], ...]) -> dict[str, str | int]:
        return dict(values)

    @staticmethod
    def _tuple_to_left(values: tuple[tuple[str, tuple[str | int, ...]], ...]) -> dict[str, set[str | int]]:
        return {key: set(surface_ids) for key, surface_ids in values}

    def _make_child_state(
        self,
        parent: _SearchNode,
        next_effector: str,
        surface_id: str | int,
    ) -> tuple[tuple[tuple[str, str | int], ...], tuple[tuple[str, tuple[str | int, ...]], ...]] | None:
        last = self._tuple_to_mapping(parent.last_surface_by_effector)
        left = self._tuple_to_left(parent.left_surfaces_by_effector)
        previous_surface = last.get(next_effector)
        if previous_surface is not None and previous_surface != surface_id:
            left.setdefault(next_effector, set()).add(previous_surface)
        if surface_id in left.get(next_effector, set()):
            return None
        last[next_effector] = surface_id
        return self._mapping_to_tuple(last), self._left_to_tuple(left)

    @staticmethod
    def _patch_signature(patch: np.ndarray) -> tuple[float, float, float]:
        center = _polygon_centroid(patch)
        area = abs(_signed_area(patch))
        return float(center[0]), float(center[1]), area

    def _is_duplicate(self, node: _SearchNode, closed: dict[tuple[str, str | int | None, int], list[np.ndarray]]) -> bool:
        yaw_bin = round(node.yaw / 1.0e-5)
        key = (node.effector, node.surface_id, yaw_bin)
        signature = self._patch_signature(node.patch)
        for previous_patch in closed.get(key, []):
            previous_signature = self._patch_signature(previous_patch)
            if math.hypot(signature[0] - previous_signature[0], signature[1] - previous_signature[1]) <= self.config.duplicate_threshold and abs(signature[2] - previous_signature[2]) <= self.config.duplicate_threshold**2:
                return True
        closed.setdefault(key, []).append(node.patch)
        return False

    def _expand(self, node: _SearchNode, target_xy: np.ndarray, target_z: float | None) -> list[_SearchNode]:
        cycle_index = self.config.effector_cycle.index(node.effector)
        next_effector = self.config.effector_cycle[(cycle_index + 1) % len(self.config.effector_cycle)]
        relation = self._get_reachability(node.effector, next_effector)
        if relation is None:
            return []
        current_surface = self._surfaces_by_id[node.surface_id]
        children: list[_SearchNode] = []
        for yaw_delta in self.config.yaw_deltas:
            yaw = node.yaw + float(yaw_delta)
            rotated_relation = relation.rotated(yaw)
            for surface in self.surfaces:
                if surface.surface_id == node.surface_id and not self.config.allow_same_surface:
                    continue
                height_delta = surface.height - current_surface.height
                if not relation.dz_min - 1.0e-9 <= height_delta <= relation.dz_max + 1.0e-9:
                    continue
                reachable = _minkowski_sum(node.patch, rotated_relation.polygon)
                intersection = _clip_convex_polygon(reachable, surface.footprint)
                if len(intersection) < 3:
                    continue
                state = self._make_child_state(node, next_effector, surface.surface_id)
                if state is None:
                    continue
                last, left = state
                h_cost = self._heuristic(intersection, surface.height, target_xy, target_z)
                edge_cost = 1.0 + self.config.yaw_penalty * abs(float(yaw_delta))
                children.append(
                    self._new_node(
                        effector=next_effector,
                        surface_id=surface.surface_id,
                        patch=intersection,
                        yaw=yaw,
                        step=node.step + 1,
                        parent=node,
                        g_cost=node.g_cost + edge_cost,
                        h_cost=h_cost,
                        last_surface_by_effector=last,
                        left_surfaces_by_effector=left,
                    )
                )
        return children

    def plan(
        self,
        start_position: Sequence[float],
        target: Sequence[float] | ContactSurface | ArrayLike,
        *,
        start_effector: str | None = None,
        start_surface_id: str | int | None = None,
        start_yaw: float = 0.0,
        goal_effector: str | None = None,
    ) -> FootstepPlan:
        """Search from a known wheel position to a point or contact polygon."""
        started_at = time.perf_counter()
        start = np.asarray(start_position, dtype=float)
        if start.shape != (3,) or not np.all(np.isfinite(start)):
            raise CassrError("start_position must contain three finite values")
        target_xy, target_z = self._normalise_target(target)
        current_effector = start_effector or self.config.effector_cycle[0]
        if current_effector not in self.config.effector_cycle:
            raise CassrError(f"unknown start effector {current_effector!r}")
        if start_surface_id is not None and start_surface_id not in self._surfaces_by_id:
            raise CassrError(f"unknown start surface {start_surface_id!r}")
        self._next_node_id = 0
        # A point is intentionally retained as a one-vertex patch.  The first
        # Minkowski operation then creates the continuous reachable region.
        last = {} if start_surface_id is None else {current_effector: start_surface_id}
        start_node = self._new_node(
            effector=current_effector,
            surface_id=start_surface_id,
            patch=start[None, :2],
            yaw=float(start_yaw),
            step=0,
            parent=None,
            g_cost=0.0,
            h_cost=0.0,
            last_surface_by_effector=self._mapping_to_tuple(last),
            left_surfaces_by_effector=(),
        )
        # A start node has no surface height lookup, so goal checking is done
        # directly before entering the priority queue.
        if len(target_xy) == 1 and (target_z is None or abs(start[2] - target_z) <= self.config.target_tolerance) and float(np.linalg.norm(start[:2] - target_xy[0])) <= self.config.target_tolerance:
            return FootstepPlan(True, "already_at_goal", np.empty((0, 3)), (), np.empty((0,)), (), (start_node,), 0, time.perf_counter() - started_at, 0.0)
        if start_surface_id is None:
            return FootstepPlan(False, "start_surface_required_for_search", np.empty((0, 3)), (), np.empty((0,)), (), (start_node,), 0, time.perf_counter() - started_at, float("inf"))
        queue: list[tuple[float, int, _SearchNode]] = []
        heapq.heappush(queue, (0.0, start_node.node_id, start_node))
        closed: dict[tuple[str, str | int | None, int], list[np.ndarray]] = {}
        expanded = 0
        best_node = start_node
        best_distance = float("inf")
        reason = "queue_exhausted"
        while queue:
            if time.perf_counter() - started_at > self.config.timeout_s:
                reason = "timeout"
                break
            _, _, node = heapq.heappop(queue)
            if self._is_duplicate(node, closed):
                continue
            expanded += 1
            surface_height = self._surfaces_by_id[node.surface_id].height
            distance = self._goal_distance(node.patch, surface_height, target_xy, target_z)
            if distance < best_distance:
                best_distance, best_node = distance, node
            if self._goal_reached(node, target_xy, target_z, goal_effector):
                reason = "goal_reached"
                best_node = node
                break
            if node.step >= self.config.max_steps:
                continue
            for child in self._expand(node, target_xy, target_z):
                heapq.heappush(queue, (child.f_cost, child.node_id, child))
        path: list[_SearchNode] = []
        cursor: _SearchNode | None = best_node
        while cursor is not None:
            path.append(cursor)
            cursor = cursor.parent
        path.reverse()
        if reason != "goal_reached":
            return FootstepPlan(False, reason, np.empty((0, 3)), (), np.empty((0,)), (), tuple(path), expanded, time.perf_counter() - started_at, best_distance)
        positions, effectors, yaws, surface_ids = self._solve_footsteps(path, start)
        if positions is None:
            return FootstepPlan(False, "qp_extraction_failed", np.empty((0, 3)), (), np.empty((0,)), (), tuple(path), expanded, time.perf_counter() - started_at, best_distance)
        return FootstepPlan(True, reason, positions, effectors, yaws, surface_ids, tuple(path), expanded, time.perf_counter() - started_at, best_distance)

    @staticmethod
    def _placement_candidates(polygon: np.ndarray) -> list[np.ndarray]:
        center, _ = _chebyshev_center(polygon)
        candidates = [center, _polygon_centroid(polygon)]
        candidates.extend(polygon)
        candidates.extend((start + end) / 2.0 for start, end in zip(polygon, np.roll(polygon, -1, axis=0)))
        unique: list[np.ndarray] = []
        for candidate in candidates:
            if _point_in_convex_polygon(candidate, polygon, tolerance=1.0e-7) and not any(np.linalg.norm(candidate - previous) < 1.0e-8 for previous in unique):
                unique.append(candidate)
        return unique

    def _solve_footsteps(
        self,
        path: Sequence[_SearchNode],
        start_position: np.ndarray,
    ) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str | int, ...]] | tuple[None, None, None, None]:
        if len(path) <= 1:
            return np.empty((0, 3)), (), np.empty((0,)), ()
        positions: list[np.ndarray] = []

        def search(index: int, previous_position: np.ndarray) -> bool:
            if index == len(path):
                return True
            parent = path[index - 1]
            child = path[index]
            relation = self._get_reachability(parent.effector, child.effector)
            if relation is None:
                return False
            parent_surface = self._surfaces_by_id[parent.surface_id]
            child_surface = self._surfaces_by_id[child.surface_id]
            dz = child_surface.height - parent_surface.height
            if not relation.dz_min - 1.0e-9 <= dz <= relation.dz_max + 1.0e-9:
                return False
            reachable = _minkowski_sum(previous_position[None, :2], relation.rotated(child.yaw).polygon)
            intersection = _clip_convex_polygon(reachable, child.patch)
            if len(intersection) < 3:
                return False
            candidates = self._placement_candidates(intersection)
            _, center_margin = _chebyshev_center(intersection)
            candidates.sort(key=lambda point: -min(center_margin, _point_margin(point, intersection)))
            for candidate_xy in candidates:
                candidate = np.asarray((candidate_xy[0], candidate_xy[1], child_surface.height))
                positions.append(candidate)
                if search(index + 1, candidate):
                    return True
                positions.pop()
            return False

        if not search(1, start_position):
            return None, None, None, None
        return np.asarray(positions), tuple(node.effector for node in path[1:]), np.asarray([node.yaw for node in path[1:]]), tuple(node.surface_id for node in path[1:])


def _point_margin(point: np.ndarray, polygon: np.ndarray) -> float:
    return min(_point_to_segment_distance(point, start, end) for start, end in zip(polygon, np.roll(polygon, -1, axis=0)))


def cassr_m20_reachability(
    *,
    x_limits: Sequence[float] = (-0.52, 0.52),
    y_limits: Sequence[float] = (-0.38, 0.38),
    dz_limits: Sequence[float] = (-0.20, 0.20),
    cycle: Sequence[str] = M20_EFFECTOR_CYCLE,
) -> dict[tuple[str, str], Reachability]:
    """Build the default conservative M20 wheel-to-wheel reachability map.

    The bounds are a planning approximation around the four M20 hip anchors.
    Replace them with a workspace sampled from inverse kinematics when a robot
    model and calibrated leg limits are available.
    """
    reach = Reachability.rectangle(x_limits, y_limits, dz_limits)
    cycle = tuple(cycle)
    return {(source, target): reach for source in cycle for target in cycle if source != target}


__all__ = [
    "M20_EFFECTOR_CYCLE",
    "CASSRConfig",
    "CASSRPlanner",
    "CassrError",
    "ContactSurface",
    "FootstepPlan",
    "Reachability",
    "cassr_m20_reachability",
]

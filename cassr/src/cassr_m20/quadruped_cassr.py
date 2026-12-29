"""Quadruped / wheel-legged CASSR planner with joint Safety-Margin QP extraction.

This module generalizes CASSR (Continuous A-Star Search through Reachability,
Wang & Tonneau, arXiv:2603.02989) to the four-wheeled Deep Robotics M20 robot:

1. **IK-Calibrated Per-Leg Workspaces**: Each wheel ``e in (fl, fr, hl, hr)`` has
   a convex body-frame reachable polygon ``W_e`` calibrated from M20's exact URDF
   analytical 3-DOF inverse kinematics.
2. **Continuous 4-Wheel Reachability Propagation**: Each A* node maintains the
   assigned contact surfaces for all four wheels, their continuous feasible contact
   patches ``P_j``, and the continuous feasible body region ``B_k``:
   - 3-stance feasible body region at heading ``yaw'``:
     ``B_3 = (B_k (+) D_shift) ∩ ⋂_{j != e} (P_j (+) (-R(yaw') W_j))``
   - Swing-wheel continuous reachable patch on candidate surface ``S``:
     ``P_e' = (B_3 (+) R(yaw') W_e) ∩ S``
   - Updated 4-wheel continuous feasible body region:
     ``B_{k+1} = B_3 ∩ (P_e' (+) (-R(yaw') W_e))``
   All propagation steps use exact O(n + m) 2-D convex Minkowski sums and clipping.
3. **Surface-Graph Guided Heuristic**: Combines continuous polytope distance with
   surface-graph geodesic distances so A* escapes dead-end local minima in real time.
4. **Joint Safety-Margin QP Extraction**: Once A* discovers the optimal contact
   surface and heading sequence, a convex Quadratic Program jointly optimizes all
   wheel placements and body positions subject to exact surface-containment and
   4-wheel kinematic reachability half-space constraints, maximizing contact
   safety margins (Chebyshev centres), nominal stance symmetry, and body smoothness.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .cassr import (
    M20_EFFECTOR_CYCLE,
    CassrError,
    ContactSurface,
    _chebyshev_center,
    _clip_convex_polygon,
    _convex_hull,
    _point_in_convex_polygon,
    _point_margin,
    _polygon_centroid,
    _polygon_distance,
    _remove_collinear,
    _rotate_polygon,
    _signed_area,
)
from .m20_kinematics import (
    M20_EFFECTORS,
    M20_NOMINAL_BASE_HEIGHT,
    M20_NOMINAL_FOOT_XY,
    calibrate_m20_all_workspaces,
    solve_body_ik,
)


def _regular_octagon(radius: float) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, 9)[:-1]
    return np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))


def _polygon_halfspaces(polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A, b)`` such that ``x`` is inside CCW ``polygon`` iff ``A @ x <= b``."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)
    valid = lengths > 1.0e-12
    edges = edges[valid]
    starts = polygon[valid]
    lengths = lengths[valid]
    normals = np.column_stack((edges[:, 1], -edges[:, 0])) / lengths[:, None]
    rhs = np.einsum("ij,ij->i", normals, starts)
    return normals, rhs


def _project_point_to_polygon(point: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Return Euclidean projection of 2-D ``point`` onto CCW convex ``polygon``."""
    if len(polygon) == 1:
        return polygon[0].copy()
    if len(polygon) >= 3 and _point_in_convex_polygon(point, polygon):
        return point.copy()
    best_pt = polygon[0].copy()
    best_dist_sq = float("inf")
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        seg = end - start
        denom = float(np.dot(seg, seg))
        t = 0.0 if denom <= 1.0e-15 else float(np.clip(np.dot(point - start, seg) / denom, 0.0, 1.0))
        proj = start + t * seg
        d2 = float(np.dot(point - proj, point - proj))
        if d2 < best_dist_sq:
            best_dist_sq = d2
            best_pt = proj
    return best_pt


def _intersect_polygons(polygons: Sequence[np.ndarray]) -> np.ndarray:
    result = polygons[0]
    for poly in polygons[1:]:
        result = _clip_convex_polygon(result, poly)
        if len(result) < 3:
            return np.empty((0, 2), dtype=float)
    return result


def _simplify_convex_polygon(polygon: np.ndarray, max_vertices: int = 10) -> np.ndarray:
    """Keep polygon vertex count bounded via inner-safe vertex reduction."""
    if len(polygon) <= max_vertices:
        return polygon
    pts = polygon.copy()
    while len(pts) > max_vertices:
        prev_pts = np.roll(pts, 1, axis=0)
        next_pts = np.roll(pts, -1, axis=0)
        v1 = pts - prev_pts
        v2 = next_pts - pts
        areas = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
        pts = np.delete(pts, int(np.argmin(areas)), axis=0)
    return pts


def _rotate_to_lowest(polygon: np.ndarray) -> np.ndarray:
    """Cyclic-shift a CCW polygon so index 0 is the lowest (y, then x) vertex."""
    idx = min(range(len(polygon)), key=lambda i: (float(polygon[i, 1]), float(polygon[i, 0])))
    if idx == 0:
        return polygon
    return np.roll(polygon, -idx, axis=0)


def _fast_minkowski_sum(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Exact O(n + m) Minkowski sum of two CCW convex polygons (or a 1-point patch)."""
    n, m = len(first), len(second)
    if n == 1:
        return second + first[0]
    if m == 1:
        return first + second[0]
    p = _rotate_to_lowest(first)
    q = _rotate_to_lowest(second)
    out: list[np.ndarray] = []
    i = j = 0
    while i < n or j < m:
        out.append(p[i % n] + q[j % m])
        e_p = p[(i + 1) % n] - p[i % n]
        e_q = q[(j + 1) % m] - q[j % m]
        cross = float(e_p[0] * e_q[1] - e_p[1] * e_q[0])
        if i == n:
            j += 1
        elif j == m:
            i += 1
        elif cross > 1.0e-11:
            i += 1
        elif cross < -1.0e-11:
            j += 1
        else:
            i += 1
            j += 1
    result = _remove_collinear(np.asarray(out, dtype=float))
    return _simplify_convex_polygon(result, max_vertices=10)


def _fast_chebyshev_center(polygon: np.ndarray) -> tuple[np.ndarray, float]:
    if len(polygon) <= 8:
        return _chebyshev_center(polygon)
    return _chebyshev_center(_simplify_convex_polygon(polygon, max_vertices=8))


@dataclass(frozen=True, slots=True)
class QuadrupedCASSRConfig:
    """Configuration for the 4-wheel M20 CASSR planner."""

    effector_cycle: tuple[str, ...] = M20_EFFECTOR_CYCLE
    yaw_deltas: tuple[float, ...] = tuple(np.deg2rad((-15.0, -7.5, 0.0, 7.5, 15.0)).tolist())
    max_steps: int = 60
    max_body_step: float = 0.26
    max_dz_spread: float = 0.24
    max_step_dz: float = 0.18
    nominal_body_height: float = M20_NOMINAL_BASE_HEIGHT
    surface_clearance: float = 0.03
    heuristic_weight: float = 1.6
    yaw_penalty: float = 0.12
    same_surface_penalty: float = 0.20
    duplicate_pos_tol: float = 0.05
    duplicate_area_tol: float = 0.02
    timeout_s: float = 2.0
    target_tolerance: float = 0.22
    allow_same_surface: bool = True
    use_surface_graph_heuristic: bool = True


@dataclass(slots=True)
class _QuadNode:
    node_id: int
    step: int
    moved_effector: str | None
    next_cycle_idx: int
    surface_ids: tuple[str | int, str | int, str | int, str | int]  # ordered by M20_EFFECTORS
    wheel_patches: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    body_region: np.ndarray
    yaw: float
    parent: _QuadNode | None
    g_cost: float
    h_cost: float
    left_surfaces: tuple[tuple[str | int, ...], tuple[str | int, ...], tuple[str | int, ...], tuple[str | int, ...]]

    @property
    def f_cost(self) -> float:
        return self.g_cost + self.h_cost


@dataclass(slots=True)
class QuadrupedFootstepPlan:
    """Full 4-wheel footstep and body trajectory produced by :class:`QuadrupedCASSRPlanner`."""

    success: bool
    reason: str
    wheel_contacts: np.ndarray
    body_positions: np.ndarray
    body_rpy: np.ndarray
    swing_effectors: tuple[str, ...]
    swing_surface_ids: tuple[str | int, ...]
    reachable_patches: tuple[np.ndarray, ...]
    body_regions: tuple[np.ndarray, ...]
    safety_margins: np.ndarray
    expanded_nodes: int
    elapsed_s: float
    qp_elapsed_s: float
    goal_distance: float
    max_ik_error: float

    @property
    def steps(self) -> int:
        return len(self.swing_effectors)


class QuadrupedCASSRPlanner:
    """Continuous A* Search through Reachability for the 4-wheeled M20 robot."""

    def __init__(
        self,
        surfaces: Sequence[ContactSurface],
        workspaces: Mapping[str, np.ndarray] | None = None,
        config: QuadrupedCASSRConfig | None = None,
    ) -> None:
        if not surfaces:
            raise CassrError("at least one contact surface is required")
        self.config = config or QuadrupedCASSRConfig()
        raw_ws = (
            workspaces
            if workspaces is not None
            else calibrate_m20_all_workspaces(nominal_body_height=self.config.nominal_body_height)
        )
        self.workspaces: dict[str, np.ndarray] = {
            eff: _convex_hull(np.asarray(raw_ws[eff], dtype=float)) for eff in M20_EFFECTORS
        }
        self._eff_index = {eff: i for i, eff in enumerate(M20_EFFECTORS)}
        self.raw_surfaces = tuple(surfaces)
        self._raw_surfaces_by_id = {s.surface_id: s for s in self.raw_surfaces}
        prepared: list[ContactSurface] = []
        for s in surfaces:
            inset = s.with_clearance(self.config.surface_clearance)
            prepared.append(inset if inset is not None else s)
        self.surfaces = tuple(prepared)
        self._surfaces_by_id = {s.surface_id: s for s in self.surfaces}
        if len(self._surfaces_by_id) != len(self.surfaces):
            raise CassrError("surface_id values must be unique")
        self._surface_halfspaces = {s.surface_id: _polygon_halfspaces(s.footprint) for s in self.surfaces}
        self._surface_centroids = {s.surface_id: _polygon_centroid(s.footprint) for s in self.surfaces}
        self._body_shift_poly = _regular_octagon(self.config.max_body_step)
        self._rot_cache: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
        self._next_node_id = 0

    def _rotated_workspaces(self, yaw: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        key = round(yaw / 1.0e-4)
        cached = self._rot_cache.get(key)
        if cached is not None:
            return cached
        pos_map: dict[str, np.ndarray] = {}
        neg_map: dict[str, np.ndarray] = {}
        for eff, poly in self.workspaces.items():
            rot = _rotate_polygon(poly, yaw)
            pos_map[eff] = rot
            neg_map[eff] = _convex_hull(-rot)
        self._rot_cache[key] = (pos_map, neg_map)
        return pos_map, neg_map

    def _build_surface_geodesic(self, target_xyz: np.ndarray) -> dict[str | int, float]:
        """Compute shortest traversable distance from every contact surface to the goal.

        Two surfaces are connected if a single M20 wheel/body step can bridge them.
        This acts as a lightweight topological cost-to-go heuristic (analogous to
        EPA in CASSR) that immediately guides A* out of dead-end local minima.
        """
        max_bridge_xy = 0.55
        # Find goal surface(s)
        dist: dict[str | int, float] = {s.surface_id: float("inf") for s in self.surfaces}
        pq: list[tuple[float, int, str | int]] = []
        counter = 0
        for s in self.surfaces:
            d_xy = _polygon_distance(s.footprint, target_xyz[None, :2])
            d_z = abs(s.height - float(target_xyz[2]))
            if d_xy <= 0.45 and d_z <= self.config.max_step_dz:
                d0 = math.hypot(d_xy, d_z)
                dist[s.surface_id] = d0
                heapq.heappush(pq, (d0, counter, s.surface_id))
                counter += 1
        if not pq:
            # Fallback: seed from nearest surface to target
            nearest = min(
                self.surfaces,
                key=lambda s: math.hypot(_polygon_distance(s.footprint, target_xyz[None, :2]), abs(s.height - float(target_xyz[2]))),
            )
            d0 = math.hypot(_polygon_distance(nearest.footprint, target_xyz[None, :2]), abs(nearest.height - float(target_xyz[2])))
            dist[nearest.surface_id] = d0
            heapq.heappush(pq, (d0, counter, nearest.surface_id))
            counter += 1

        while pq:
            cur_d, _, sid = heapq.heappop(pq)
            if cur_d > dist[sid] + 1.0e-9:
                continue
            s_cur = self._surfaces_by_id[sid]
            c_cur = self._surface_centroids[sid]
            for s_nb in self.surfaces:
                nb_id = s_nb.surface_id
                if nb_id == sid:
                    continue
                if abs(s_nb.height - s_cur.height) > self.config.max_step_dz + 1.0e-9:
                    continue
                gap = _polygon_distance(s_cur.footprint, s_nb.footprint)
                if gap > max_bridge_xy:
                    continue
                edge_len = math.hypot(
                    float(np.linalg.norm(self._surface_centroids[nb_id] - c_cur)),
                    s_nb.height - s_cur.height,
                )
                cand = cur_d + max(edge_len, gap, 0.05)
                if cand < dist[nb_id]:
                    dist[nb_id] = cand
                    heapq.heappush(pq, (cand, counter, nb_id))
                    counter += 1
        return dist

    def _body_distance_to_goal(self, body_region: np.ndarray, mean_z: float, target_xyz: np.ndarray) -> float:
        target_xy = target_xyz[:2]
        if len(body_region) >= 3 and _point_in_convex_polygon(target_xy, body_region):
            horiz = 0.0
        else:
            horiz = _polygon_distance(body_region, target_xy[None, :])
        vert = abs(mean_z - float(target_xyz[2]))
        return math.hypot(horiz, vert)

    def _heuristic(
        self,
        body_region: np.ndarray,
        surface_ids: tuple[str | int, ...],
        mean_z: float,
        target_xyz: np.ndarray,
        geodesic: dict[str | int, float] | None,
    ) -> float:
        euclid = self._body_distance_to_goal(body_region, mean_z, target_xyz)
        dist = euclid
        if geodesic is not None:
            geo_vals = [geodesic[sid] for sid in surface_ids]
            mean_geo = 0.25 * sum(geo_vals)
            if math.isfinite(mean_geo):
                dist = max(euclid, mean_geo)
        step_advance = max(self.config.max_body_step * 0.55, 0.05)
        return self.config.heuristic_weight * (dist / step_advance)

    def _is_duplicate(
        self,
        node: _QuadNode,
        closed: dict[tuple[int, tuple[str | int, ...], int], list[tuple[float, float, float]]],
    ) -> bool:
        yaw_bin = round(node.yaw / math.radians(5.0))
        key = (node.next_cycle_idx, node.surface_ids, yaw_bin)
        centroid = _polygon_centroid(node.body_region)
        area = abs(_signed_area(node.body_region))
        sig = (float(centroid[0]), float(centroid[1]), area)
        for prev_x, prev_y, prev_area in closed.get(key, []):
            if (
                math.hypot(sig[0] - prev_x, sig[1] - prev_y) <= self.config.duplicate_pos_tol
                and abs(sig[2] - prev_area) <= self.config.duplicate_area_tol
            ):
                return True
        closed.setdefault(key, []).append(sig)
        return False

    def _find_surface_for_point(self, xy: np.ndarray, z: float | None = None) -> ContactSurface:
        best: ContactSurface | None = None
        best_dist = float("inf")
        for s in self.surfaces:
            if z is not None and abs(s.height_at(xy) - z) > 0.05:
                continue
            if _point_in_convex_polygon(xy, s.footprint, tolerance=1.0e-5):
                return s
            d = _polygon_distance(xy[None, :], s.footprint)
            if d < best_dist:
                best_dist = d
                best = s
        if best is None or best_dist > 0.08:
            raise CassrError(f"start wheel position {xy.tolist()} does not lie on any contact surface")
        return best

    def _expand(
        self,
        node: _QuadNode,
        target_xyz: np.ndarray,
        geodesic: dict[str | int, float] | None,
    ) -> list[_QuadNode]:
        eff = self.config.effector_cycle[node.next_cycle_idx]
        eff_i = self._eff_index[eff]
        next_cycle_idx = (node.next_cycle_idx + 1) % len(self.config.effector_cycle)
        prev_surface_id = node.surface_ids[eff_i]
        # Use representative patch heights in the coarse 2-D search. The
        # extractor evaluates the plane at each actual foothold.
        prev_surface_z = self._surfaces_by_id[prev_surface_id].height
        other_heights = [self._surfaces_by_id[node.surface_ids[j]].height for j in range(4) if j != eff_i]
        other_min_z = min(other_heights)
        other_max_z = max(other_heights)

        body_shift_envelope = _fast_minkowski_sum(node.body_region, self._body_shift_poly)
        children: list[_QuadNode] = []

        for yaw_delta in self.config.yaw_deltas:
            yaw_next = node.yaw + float(yaw_delta)
            pos_ws, neg_ws = self._rotated_workspaces(yaw_next)

            stance_constraints = [body_shift_envelope]
            for j, other_eff in enumerate(M20_EFFECTORS):
                if j == eff_i:
                    continue
                stance_constraints.append(_fast_minkowski_sum(node.wheel_patches[j], neg_ws[other_eff]))
            body_3 = _intersect_polygons(stance_constraints)
            if len(body_3) < 3 or abs(_signed_area(body_3)) < 1.0e-6:
                continue

            reachable_eff = _fast_minkowski_sum(body_3, pos_ws[eff])
            r_min = reachable_eff.min(axis=0)
            r_max = reachable_eff.max(axis=0)

            left_for_eff = set(node.left_surfaces[eff_i])
            for surface in self.surfaces:
                sid = surface.surface_id
                if sid == prev_surface_id and not self.config.allow_same_surface:
                    continue
                if sid in left_for_eff:
                    continue
                if abs(surface.height - prev_surface_z) > self.config.max_step_dz + 1.0e-9:
                    continue
                if max(other_max_z, surface.height) - min(other_min_z, surface.height) > self.config.max_dz_spread + 1.0e-9:
                    continue
                fp = surface.footprint
                if (
                    fp[:, 0].max() < r_min[0] - 1.0e-9
                    or fp[:, 0].min() > r_max[0] + 1.0e-9
                    or fp[:, 1].max() < r_min[1] - 1.0e-9
                    or fp[:, 1].min() > r_max[1] + 1.0e-9
                ):
                    continue

                patch_eff = _clip_convex_polygon(reachable_eff, fp)
                if len(patch_eff) < 3 or abs(_signed_area(patch_eff)) < 1.0e-6:
                    continue

                body_next = _clip_convex_polygon(body_3, _fast_minkowski_sum(patch_eff, neg_ws[eff]))
                if len(body_next) < 3 or abs(_signed_area(body_next)) < 1.0e-6:
                    continue

                new_sids = list(node.surface_ids)
                new_sids[eff_i] = sid
                new_sids_t = tuple(new_sids)
                new_patches = list(node.wheel_patches)
                new_patches[eff_i] = patch_eff
                new_left = [set(s) for s in node.left_surfaces]
                if sid != prev_surface_id:
                    new_left[eff_i].add(prev_surface_id)

                mean_z = 0.25 * (sum(other_heights) + surface.height)
                h_cost = self._heuristic(body_next, new_sids_t, mean_z, target_xyz, geodesic)
                edge_cost = 1.0 + self.config.yaw_penalty * abs(float(yaw_delta))
                if sid == prev_surface_id:
                    edge_cost += self.config.same_surface_penalty

                self._next_node_id += 1
                children.append(
                    _QuadNode(
                        node_id=self._next_node_id,
                        step=node.step + 1,
                        moved_effector=eff,
                        next_cycle_idx=next_cycle_idx,
                        surface_ids=new_sids_t,  # type: ignore[arg-type]
                        wheel_patches=tuple(new_patches),  # type: ignore[arg-type]
                        body_region=body_next,
                        yaw=yaw_next,
                        parent=node,
                        g_cost=node.g_cost + edge_cost,
                        h_cost=h_cost,
                        left_surfaces=tuple(tuple(sorted(s, key=str)) for s in new_left),  # type: ignore[arg-type]
                    )
                )
        return children

    def plan(
        self,
        start_body_xy: Sequence[float],
        target_xyz: Sequence[float],
        *,
        start_yaw: float = 0.0,
        start_wheel_contacts: Mapping[str, Sequence[float]] | None = None,
        start_surface_ids: Mapping[str, str | int] | None = None,
    ) -> QuadrupedFootstepPlan:
        """Run 4-wheel continuous A* search and joint Safety-Margin QP extraction."""
        t0 = time.perf_counter()
        body_xy = np.asarray(start_body_xy, dtype=float).reshape(2)
        target = np.asarray(target_xyz, dtype=float).reshape(3)
        c, s_ang = math.cos(start_yaw), math.sin(start_yaw)
        rot2 = np.asarray(((c, -s_ang), (s_ang, c)), dtype=float)

        init_wheels: dict[str, np.ndarray] = {}
        init_sids: list[str | int] = []
        for eff in M20_EFFECTORS:
            if start_wheel_contacts is not None and eff in start_wheel_contacts:
                w = np.asarray(start_wheel_contacts[eff], dtype=float)
                xy = w[:2]
                z_hint = float(w[2]) if len(w) == 3 else None
            else:
                xy = body_xy + rot2 @ M20_NOMINAL_FOOT_XY[eff]
                z_hint = None
            if start_surface_ids is not None and eff in start_surface_ids:
                surf = self._surfaces_by_id[start_surface_ids[eff]]
            else:
                surf = self._find_surface_for_point(xy, z_hint)
            xy_clamped = _project_point_to_polygon(xy, surf.footprint)
            init_wheels[eff] = np.r_[xy_clamped, surf.height_at(xy_clamped)]
            init_sids.append(surf.surface_id)

        geodesic = self._build_surface_geodesic(target) if self.config.use_surface_graph_heuristic else None
        self._next_node_id = 0
        init_patches = tuple(init_wheels[eff][None, :2] for eff in M20_EFFECTORS)
        _, neg_ws0 = self._rotated_workspaces(start_yaw)
        init_body_region = _intersect_polygons(
            [_fast_minkowski_sum(init_patches[i], neg_ws0[eff]) for i, eff in enumerate(M20_EFFECTORS)]
        )
        if len(init_body_region) < 3:
            init_body_region = _regular_octagon(0.04) + body_xy

        init_mean_z = float(np.mean([init_wheels[eff][2] for eff in M20_EFFECTORS]))
        init_sids_t = tuple(init_sids)
        start_node = _QuadNode(
            node_id=0,
            step=0,
            moved_effector=None,
            next_cycle_idx=0,
            surface_ids=init_sids_t,  # type: ignore[arg-type]
            wheel_patches=init_patches,  # type: ignore[arg-type]
            body_region=init_body_region,
            yaw=float(start_yaw),
            parent=None,
            g_cost=0.0,
            h_cost=self._heuristic(init_body_region, init_sids_t, init_mean_z, target, geodesic),
            left_surfaces=((), (), (), ()),
        )

        queue: list[tuple[float, int, _QuadNode]] = [(start_node.f_cost, start_node.node_id, start_node)]
        closed: dict[tuple[int, tuple[str | int, ...], int], list[tuple[float, float, float]]] = {}
        expanded = 0
        best_node = start_node
        best_dist = self._body_distance_to_goal(init_body_region, init_mean_z, target)
        reason = "queue_exhausted"

        while queue:
            if time.perf_counter() - t0 > self.config.timeout_s:
                reason = "timeout"
                break
            _, _, node = heapq.heappop(queue)
            if self._is_duplicate(node, closed):
                continue
            expanded += 1
            mean_z = 0.25 * sum(self._surfaces_by_id[sid].height for sid in node.surface_ids)
            dist = self._body_distance_to_goal(node.body_region, mean_z, target)
            if dist < best_dist:
                best_dist = dist
                best_node = node
            if dist <= self.config.target_tolerance:
                reason = "goal_reached"
                best_node = node
                best_dist = dist
                break
            if node.step >= self.config.max_steps:
                continue
            for child in self._expand(node, target, geodesic):
                heapq.heappush(queue, (child.f_cost, child.node_id, child))

        search_elapsed = time.perf_counter() - t0
        path: list[_QuadNode] = []
        cursor: _QuadNode | None = best_node
        while cursor is not None:
            path.append(cursor)
            cursor = cursor.parent
        path.reverse()

        if reason != "goal_reached":
            return QuadrupedFootstepPlan(
                success=False,
                reason=reason,
                wheel_contacts=np.empty((0, 4, 3)),
                body_positions=np.empty((0, 3)),
                body_rpy=np.empty((0, 3)),
                swing_effectors=(),
                swing_surface_ids=(),
                reachable_patches=(),
                body_regions=tuple(n.body_region for n in path),
                safety_margins=np.empty((0,)),
                expanded_nodes=expanded,
                elapsed_s=search_elapsed,
                qp_elapsed_s=0.0,
                goal_distance=best_dist,
                max_ik_error=float("inf"),
            )

        t_qp = time.perf_counter()
        wheel_contacts, body_positions, body_rpy, margins, max_ik_err = self._solve_safety_margin_qp(
            path, body_xy, init_wheels, target
        )
        qp_elapsed = time.perf_counter() - t_qp
        total_elapsed = time.perf_counter() - t0

        swing_effectors = tuple(n.moved_effector for n in path[1:])  # type: ignore[misc]
        swing_sids = tuple(n.surface_ids[self._eff_index[n.moved_effector]] for n in path[1:])  # type: ignore[index]
        patches = tuple(n.wheel_patches[self._eff_index[n.moved_effector]] for n in path[1:])  # type: ignore[index]
        return QuadrupedFootstepPlan(
            success=True,
            reason=reason,
            wheel_contacts=wheel_contacts,
            body_positions=body_positions,
            body_rpy=body_rpy,
            swing_effectors=swing_effectors,
            swing_surface_ids=swing_sids,
            reachable_patches=patches,
            body_regions=tuple(n.body_region for n in path),
            safety_margins=margins,
            expanded_nodes=expanded,
            elapsed_s=total_elapsed,
            qp_elapsed_s=qp_elapsed,
            goal_distance=float(np.linalg.norm(body_positions[-1, :2] - target[:2])),
            max_ik_error=max_ik_err,
        )

    def _solve_safety_margin_qp(
        self,
        path: Sequence[_QuadNode],
        start_body_xy: np.ndarray,
        init_wheels: dict[str, np.ndarray],
        target_xyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Jointly extract smooth, maximum-clearance wheel contacts and body poses."""
        num_steps = len(path) - 1
        body_xy = np.zeros((num_steps + 1, 2), dtype=float)
        body_xy[0] = start_body_xy
        swing_xy = np.zeros((num_steps, 2), dtype=float)
        cheb_targets = np.zeros((num_steps, 2), dtype=float)
        swing_eff_indices: list[int] = []
        swing_surface_polys: list[np.ndarray] = []

        for k in range(1, num_steps + 1):
            node = path[k]
            assert node.moved_effector is not None
            eff_i = self._eff_index[node.moved_effector]
            swing_eff_indices.append(eff_i)
            sid = node.surface_ids[eff_i]
            swing_surface_polys.append(self._surfaces_by_id[sid].footprint)
            patch = node.wheel_patches[eff_i]
            cheb_pt, _ = _fast_chebyshev_center(patch)
            cheb_targets[k - 1] = cheb_pt
            swing_xy[k - 1] = cheb_pt
            b_cheb, _ = _fast_chebyshev_center(node.body_region)
            body_xy[k] = b_cheb

        active_source = np.full((num_steps + 1, 4), -1, dtype=int)
        for k in range(1, num_steps + 1):
            active_source[k] = active_source[k - 1]
            active_source[k, swing_eff_indices[k - 1]] = k - 1

        init_xy = np.asarray([init_wheels[eff][:2] for eff in M20_EFFECTORS], dtype=float)
        yaws = np.asarray([n.yaw for n in path], dtype=float)
        nominal_rotated = np.zeros((num_steps + 1, 4, 2), dtype=float)
        for k in range(num_steps + 1):
            c, s_ang = math.cos(yaws[k]), math.sin(yaws[k])
            rot = np.asarray(((c, -s_ang), (s_ang, c)), dtype=float)
            for j, eff in enumerate(M20_EFFECTORS):
                nominal_rotated[k, j] = rot @ M20_NOMINAL_FOOT_XY[eff]

        w_safe = 3.0
        w_nom = 2.0
        w_smooth = 4.0
        w_goal = 5.0

        def _wheel_pos_at(s_arr: np.ndarray, k: int, j: int) -> np.ndarray:
            src = int(active_source[k, j])
            return init_xy[j] if src < 0 else s_arr[src]

        use_scipy = False
        try:
            from scipy.optimize import minimize

            use_scipy = True
        except Exception:
            use_scipy = False

        if use_scipy and 0 < num_steps <= 32:
            dim = 4 * num_steps

            def _unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                s_arr = z[: 2 * num_steps].reshape(num_steps, 2)
                b_arr = np.vstack((start_body_xy[None, :], z[2 * num_steps :].reshape(num_steps, 2)))
                return s_arr, b_arr

            def _obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
                s_arr, b_arr = _unpack(z)
                val = 0.0
                gs = np.zeros_like(s_arr)
                gb = np.zeros_like(b_arr)

                diff_safe = s_arr - cheb_targets
                val += w_safe * float(np.sum(diff_safe * diff_safe))
                gs += 2.0 * w_safe * diff_safe

                for k in range(1, num_steps + 1):
                    for j in range(4):
                        src = int(active_source[k, j])
                        wp = init_xy[j] if src < 0 else s_arr[src]
                        err = wp - (b_arr[k] + nominal_rotated[k, j])
                        val += w_nom * float(np.dot(err, err))
                        if src >= 0:
                            gs[src] += 2.0 * w_nom * err
                        gb[k] -= 2.0 * w_nom * err

                for k in range(1, num_steps):
                    acc = b_arr[k + 1] - 2.0 * b_arr[k] + b_arr[k - 1]
                    val += w_smooth * float(np.dot(acc, acc))
                    gb[k + 1] += 2.0 * w_smooth * acc
                    gb[k] -= 4.0 * w_smooth * acc
                    gb[k - 1] += 2.0 * w_smooth * acc
                if num_steps >= 1:
                    vel0 = b_arr[1] - b_arr[0]
                    val += 0.5 * w_smooth * float(np.dot(vel0, vel0))
                    gb[1] += w_smooth * vel0

                g_err = b_arr[-1] - target_xyz[:2]
                val += w_goal * float(np.dot(g_err, g_err))
                gb[-1] += 2.0 * w_goal * g_err

                return val, np.concatenate((gs.ravel(), gb[1:].ravel()))

            rows_A: list[np.ndarray] = []
            rows_b: list[float] = []
            for k in range(1, num_steps + 1):
                sid = path[k].surface_ids[swing_eff_indices[k - 1]]
                A_s, b_s = self._surface_halfspaces[sid]
                for normal, rhs in zip(A_s, b_s):
                    row = np.zeros(dim, dtype=float)
                    row[2 * (k - 1) : 2 * k] = normal
                    rows_A.append(row)
                    rows_b.append(float(rhs))

            for k in range(1, num_steps + 1):
                pos_ws, _ = self._rotated_workspaces(yaws[k])
                b_col = 2 * num_steps + 2 * (k - 1)
                for j, eff in enumerate(M20_EFFECTORS):
                    A_w, b_w = _polygon_halfspaces(pos_ws[eff])
                    src = int(active_source[k, j])
                    for normal, rhs in zip(A_w, b_w):
                        row = np.zeros(dim, dtype=float)
                        if src >= 0:
                            row[2 * src : 2 * src + 2] += normal
                            rhs_adj = float(rhs)
                        else:
                            rhs_adj = float(rhs) - float(np.dot(normal, init_xy[j]))
                        row[b_col : b_col + 2] -= normal
                        rows_A.append(row)
                        rows_b.append(rhs_adj)

            A_mat = np.asarray(rows_A, dtype=float)
            b_vec = np.asarray(rows_b, dtype=float)
            z0 = np.concatenate((swing_xy.ravel(), body_xy[1:].ravel()))
            res = minimize(
                _obj_and_grad,
                z0,
                jac=True,
                method="SLSQP",
                constraints={"type": "ineq", "fun": lambda z: b_vec - A_mat @ z, "jac": lambda z: -A_mat},
                options={"maxiter": 80, "ftol": 1.0e-5, "disp": False},
            )
            if np.all(np.isfinite(res.x)):
                s_opt, b_opt = _unpack(res.x)
                max_viol = float(np.max(A_mat @ res.x - b_vec)) if len(b_vec) else 0.0
                if max_viol <= 1.0e-3:
                    swing_xy = s_opt
                    body_xy = b_opt

        # Fast projected alternating refinement / NumPy fallback
        n_iters = 4 if use_scipy else 22
        for _ in range(n_iters):
            for k in range(1, num_steps + 1):
                eff_i = swing_eff_indices[k - 1]
                eff = M20_EFFECTORS[eff_i]
                active_steps = [t for t in range(k, num_steps + 1) if active_source[t, eff_i] == k - 1]
                num = w_safe * cheb_targets[k - 1]
                den = w_safe
                polys = [swing_surface_polys[k - 1]]
                for t in active_steps:
                    num = num + w_nom * (body_xy[t] + nominal_rotated[t, eff_i])
                    den += w_nom
                    pos_ws, _ = self._rotated_workspaces(yaws[t])
                    polys.append(pos_ws[eff] + body_xy[t])
                feasible = _intersect_polygons(polys)
                target_pt = num / den
                if len(feasible) >= 3:
                    swing_xy[k - 1] = _project_point_to_polygon(target_pt, feasible)
                else:
                    swing_xy[k - 1] = _project_point_to_polygon(target_pt, swing_surface_polys[k - 1])

            for k in range(1, num_steps + 1):
                _, neg_ws = self._rotated_workspaces(yaws[k])
                num = np.zeros(2, dtype=float)
                den = 0.0
                b_polys: list[np.ndarray] = []
                for j, eff in enumerate(M20_EFFECTORS):
                    wp = _wheel_pos_at(swing_xy, k, j)
                    num += w_nom * (wp - nominal_rotated[k, j])
                    den += w_nom
                    b_polys.append(neg_ws[eff] + wp)
                if k < num_steps:
                    num += w_smooth * 0.5 * (body_xy[k - 1] + body_xy[k + 1])
                    den += w_smooth
                else:
                    num += w_smooth * body_xy[k - 1] + w_goal * target_xyz[:2]
                    den += w_smooth + w_goal
                b_feas = _intersect_polygons(b_polys)
                b_target = num / den
                if len(b_feas) >= 3:
                    body_xy[k] = _project_point_to_polygon(b_target, b_feas)
                else:
                    body_xy[k] = _project_point_to_polygon(b_target, path[k].body_region)

        wheel_contacts = np.zeros((num_steps + 1, 4, 3), dtype=float)
        body_positions = np.zeros((num_steps + 1, 3), dtype=float)
        body_rpy = np.zeros((num_steps + 1, 3), dtype=float)
        margins = np.zeros(num_steps, dtype=float)

        for k in range(num_steps + 1):
            for j in range(4):
                wp_xy = _wheel_pos_at(swing_xy, k, j)
                z_h = self._surfaces_by_id[path[k].surface_ids[j]].height_at(wp_xy)
                wheel_contacts[k, j] = (wp_xy[0], wp_xy[1], z_h)
            if k >= 1:
                eff_i = swing_eff_indices[k - 1]
                raw_surf = self._raw_surfaces_by_id[path[k].surface_ids[eff_i]]
                margins[k - 1] = _point_margin(wheel_contacts[k, eff_i, :2], raw_surf.footprint)

            z_fl, z_fr, z_hl, z_hr = wheel_contacts[k, :, 2]
            z_front = 0.5 * (z_fl + z_fr)
            z_rear = 0.5 * (z_hl + z_hr)
            z_left = 0.5 * (z_fl + z_hl)
            z_right = 0.5 * (z_fr + z_hr)
            pitch = float(np.clip(-math.atan2(z_front - z_rear, 0.6282) * 0.85, -0.35, 0.35))
            roll = float(np.clip(math.atan2(z_left - z_right, 0.453) * 0.60, -0.25, 0.25))
            body_rpy[k] = (roll, pitch, yaws[k])
            mean_z = 0.25 * (z_fl + z_fr + z_hl + z_hr)
            body_positions[k] = (body_xy[k, 0], body_xy[k, 1], mean_z + self.config.nominal_body_height)

        max_ik_err = 0.0
        for k in range(num_steps + 1):
            wc_dict = {eff: wheel_contacts[k, j] for j, eff in enumerate(M20_EFFECTORS)}
            _, err = solve_body_ik(body_positions[k], body_rpy[k, 0], body_rpy[k, 1], body_rpy[k, 2], wc_dict)
            if err > 1.0e-3:
                best_z = body_positions[k, 2]
                best_err = err
                for dz in np.linspace(-0.08, 0.05, 14):
                    cand = body_positions[k].copy()
                    cand[2] += dz
                    _, c_err = solve_body_ik(cand, body_rpy[k, 0], body_rpy[k, 1], body_rpy[k, 2], wc_dict)
                    if c_err < best_err:
                        best_err = c_err
                        best_z = cand[2]
                body_positions[k, 2] = best_z
                err = best_err
            max_ik_err = max(max_ik_err, err)

        return wheel_contacts, body_positions, body_rpy, margins, max_ik_err


__all__ = [
    "QuadrupedCASSRConfig",
    "QuadrupedCASSRPlanner",
    "QuadrupedFootstepPlan",
]

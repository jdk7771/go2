"""Cached yaw lattice, lazy edge checks and single-wheel transitions."""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import pi, hypot
from time import perf_counter

import numpy as np
from scipy.ndimage import convolve

from .contact_search import ContactSearch
from .stance import Atlas, Limits, footprint
from .trajectory import refine, InvalidEdge


HEADINGS = 8
ANGLE = 2*pi/HEADINGS
MOVES = np.rint(np.column_stack((np.cos(np.arange(HEADINGS)*ANGLE),
                                 np.sin(np.arange(HEADINGS)*ANGLE)))).astype(int)


def wrap(a):
    return (a+pi) % (2*pi)-pi


@dataclass(frozen=True)
class Edge:
    src: int
    dst: int
    swing: tuple = ()
    crest: float = 0.


class Planner:
    """Reuse for multiple requests on one immutable map frame."""

    def __init__(self, mapping, limits=Limits(), *, success_probability=None,
                 allow_pivot=True, paired_obstacles=False, occluded_swing=False, **options):
        self.occluded_swing = occluded_swing
        self.paired_obstacles = paired_obstacles
        self.allow_pivot = allow_pivot
        # Optional frozen policy success estimator. It cannot add edges or waive checks.
        self.success_probability = success_probability
        self.atlas = a = Atlas(mapping, limits, **options)
        self.lim = limits
        self._build_lattice(a)
        self.cache = {}
        self.contact_cache = {}

    def _policy_cost(self, e):
        if self.success_probability is None:
            return 0.
        order = ()
        if e.swing:
            path = self._contact_path(e)
            if path is None:
                return float("inf")
            order = self._lift_order(path)
        i, j = e.src, e.dst
        p = float(self.success_probability(
            start=self.q[i].copy(), end=self.q[j].copy(),
            wheel_z=self.z[[i, j]], margin=self.margin[[i, j]],
            order=order, crest_m=e.crest))
        if not 0. <= p <= 1.:
            raise ValueError("policy success probability must be finite and in [0, 1]")
        return self.lim.lift_cost*(1.-p)

    def _stances(self, q):
        a = self.atlas
        xy = footprint(q, a.wheels)
        hits = a.contacts(xy)
        feet = np.dstack((xy, hits.z))
        masks = (hits.patch >= 0) & a.wheel_ok(feet)
        keep = masks.all(axis=1)
        for idx in np.array_split(np.flatnonzero(keep), 16):
            if idx.size:
                keep[idx] &= a.body_options(q[idx], feet[idx]).any(axis=1)
        return keep, hits, masks

    def _build_lattice(self, a):
        # Only compact per-node summaries survive the vectorized map pass.
        n, m = (np.floor((a.hi[:2]-a.lo[:2])/self.lim.grid+1e-8).astype(int)+1)
        self.shape = n, m, HEADINGS
        ijk = np.indices(self.shape).reshape(3, -1).T
        q = ijk * [self.lim.grid, self.lim.grid, ANGLE] + [*a.lo[:2], 0.]
        self.size = len(q)
        valid, hits, masks = self._stances(q)
        self.valid = valid.reshape(self.shape)
        self.wheel_masks = masks.reshape(*self.shape, 4)
        # Count common translations, not four independent foothold counts.
        neighborhood = np.ones((3, 3, 1), dtype=np.uint8)
        counts = convolve(self.valid.astype(np.uint8), neighborhood, mode="constant")
        self.counts = np.r_[counts.ravel(), 0, 0]
        self.q = np.vstack((q, np.zeros((2, 3))))
        self.patch = np.vstack((hits.patch, np.zeros((2, 4), dtype=int)))
        self.z = np.vstack((hits.z, np.zeros((2, 4))))
        self.layer = a.layer[self.patch]
        self.margin = np.r_[hits.margin.min(axis=1), 0., 0.]

    def _edge(self, i, j):
        # Include off-grid endpoint attachments in the fixed-heading ablation.
        if not self.allow_pivot and abs(wrap(self.q[j, 2]-self.q[i, 2])) > 1e-6:
            return None
        dz = np.abs(self.z[j]-self.z[i])
        change = self.layer[i] != self.layer[j]
        if not change.any():
            if np.max(dz) <= self.lim.roll_dz + self.lim.mu * hypot(*(self.q[j, :2]-self.q[i, :2])):
                return Edge(i, j)
            return None
        if abs(wrap(self.q[j, 2]-self.q[i, 2])) > 1e-6 or np.max(dz) > self.lim.step:
            return None
        if np.max(dz[~change], initial=0.) > self.lim.roll_dz:
            return None
        a = self.atlas
        xy = footprint(self.q[[i, j]], a.wheels)
        crest = 0.
        for w in np.flatnonzero(change):
            links = a.links.get((self.patch[i, w], self.patch[j, w]))
            if links is None:
                return None
            ab = xy[1, w]-xy[0, w]
            t = np.clip((links[:, :2]-xy[0, w]) @ ab / max(ab @ ab, 1e-9), 0, 1)
            d = np.linalg.norm(xy[0, w]+t[:, None]*ab-links[:, :2], axis=1)
            if min(d) > a.mapping.config.portal_cluster_size:
                return None
            crest = max(crest, links[d.argmin(), 2])
        # Prefer landings near the current mean height to reduce transient spread.
        order = sorted(map(int, np.flatnonzero(change)),
                       key=lambda w: abs(self.z[j, w]-self.z[i].mean()))
        return Edge(i, j, tuple(order), float(crest))

    def _step_over(self, i, j, interior):
        """Bridge observed protrusions. A pair requires two sequential single swings."""
        a = self.atlas
        if a.roll_only or not a.obstacles.n or not interior:
            return None
        # Never change to another observed layer on an obstacle bridge.
        mismatch = self.layer[interior] != self.layer[i]
        if mismatch.any() and (not self.occluded_swing or
                               np.any(mismatch & (self.layer[interior] >= 0))):
            return None
        masks = self.wheel_masks.reshape(-1, 4)[interior]
        blocked = np.flatnonzero(~masks.all(axis=0))
        if len(blocked) != 1 and not (self.paired_obstacles and
                                      tuple(blocked) in ((0, 1), (2, 3))):
            return None
        trace = [i, *interior, j]
        tracks = footprint(self.q[trace], a.wheels)
        wheels = tuple(map(int, blocked))
        crests = [self._track_crest(trace, tracks[:, w], w) for w in wheels]
        if any(h is None for h in crests):
            return None
        return Edge(i, j, wheels, max(crests))

    def _track_crest(self, trace, xy, w):
        """Require positive obstacle evidence along each affected wheel trace."""
        a = self.atlas
        seen = self.layer[trace, w] >= 0
        height = self.z[trace, w][seen]
        if not seen[0] or not seen[-1] or np.ptp(height) > self.lim.roll_dz:
            return None
        # Bound protrusions under the swept wheel by actual obstacle returns.
        mid = np.r_[xy.mean(axis=0), height.max()]
        radius = a.robot.wheel_radius+a.robot.clearance
        hits = a.obstacles.query_ball_point(mid, self.lim.stride+radius+self.lim.step)
        points = a.obstacles.data[hits]
        if not len(points):
            return None
        ab = xy[-1]-xy[0]
        t = np.clip((points[:, :2]-xy[0]) @ ab / (ab @ ab), 0, 1)
        distance = np.linalg.norm(points[:, :2]-xy[0]-t[:, None]*ab, axis=1)
        crest = np.max(points[distance <= radius, 2], initial=-np.inf)-max(height[0], height[-1])
        if not 0 < crest <= self.lim.step:
            return None
        if not seen.all():
            # Every absent interior sample must be occluded by a measured high
            # return in this wheel's swept tube. Missing data alone never suffices.
            raised = points[(distance <= radius) & (points[:, 2] > max(height[0], height[-1])
                                                     + self.lim.roll_dz)]
            if not len(raised):
                return None
            delta = xy[~seen, None, :] - raised[None, :, :2]
            if np.any(np.min(np.linalg.norm(delta, axis=2), axis=1) > radius):
                return None
        return float(crest)

    def _neighbors(self, node):
        if node in self.cache:
            return self.cache[node]
        x, y, k = np.unravel_index(node, self.shape)
        n, m, _ = self.shape
        edges = []
        for dk in (1, -1):
            h = (k+dk) % HEADINGS
            if self.valid[x, y, h]:
                e = self._edge(node, (x*m+y)*HEADINGS+h)
                if e is not None and not e.swing:
                    edges.append(e)
        dx, dy = MOVES[k]
        ds = self.lim.grid*hypot(dx, dy)
        for sign in (1, -1):
            can_lift = not self.atlas.roll_only and (self.atlas.links or self.atlas.obstacles.n)
            reach = max(1, int(self.lim.stride/ds)) if can_lift else 1
            interior = []
            for s in range(1, reach+1):
                u, v = x+s*sign*dx, y+s*sign*dy
                if not (0 <= u < n and 0 <= v < m):
                    break
                j = (u*m+v)*HEADINGS+k
                if not self.valid[u, v, k]:
                    interior.append(j)
                    continue
                if s > 1 and np.array_equal(self.layer[node], self.layer[j]):
                    e = self._step_over(node, j, interior)
                else:
                    e = self._edge(node, j)
                if e is not None and (s == 1 or e.swing):
                    edges.append(e)
                    break
                interior.append(j)
        self.cache[node] = edges
        return edges

    def _attach(self, node, start):
        q = self.q[node]
        delta = self.q[:self.size]-q
        d = np.linalg.norm(delta[:, :2], axis=1)
        nearby = (d <= 1.5*self.lim.grid) & (abs(wrap(delta[:, 2])) <= ANGLE/2+1e-8)
        links = {}
        for j in np.flatnonzero(nearby & self.valid.ravel()):
            e = self._edge(node, j) if start else self._edge(j, node)
            if e is not None and not e.swing:
                links[j] = e
        return links

    def _search(self, starts, goals, banned, remaining):
        start, goal = self.size, self.size+1
        cost, parents = {start: 0.}, {}
        queue = [(0., 0., start)]
        expanded = 0
        while queue and expanded < remaining:
            _, g, i = heappop(queue)
            if g != cost[i]:
                continue
            if i == goal:
                result = []
                while i != start:
                    result.append(parents[i])
                    i = parents[i].src
                return result[::-1], expanded
            expanded += 1
            edges = starts.values() if i == start else self._neighbors(i)
            if i in goals:
                edges = [*edges, goals[i]]
            for e in edges:
                j = e.dst
                if (i, j) in banned:
                    continue
                dx, dy, turn = self.q[j]-self.q[i]
                length = hypot(dx, dy)
                effort = length + self.lim.turn_cost*abs(wrap(turn)) + self.lim.lift_cost*len(e.swing)
                risk = length*(max(0., self.lim.reserve-self.margin[j])/self.lim.reserve
                               + 1-self.counts[j]/9)*.1
                new = g+effort+risk+self._policy_cost(e)
                if new >= cost.get(j, float("inf"))-1e-10:
                    continue
                cost[j], parents[j] = new, e
                dx, dy, turn = self.q[goal]-self.q[j]
                h = hypot(dx, dy)+self.lim.turn_cost*abs(wrap(turn))
                heappush(queue, (new+self.lim.weight*h, new, j))
        raise ValueError(f"no route within lattice and search budget ({expanded} expansions)")

    @staticmethod
    def _lift_order(path):
        return tuple(b.state.wheel for a, b in zip(path, path[1:]) if a.state.wheel < 0)

    def _contact_path(self, edge):
        if edge not in self.contact_cache:
            self.contact_cache[edge] = ContactSearch(self, edge).solve()
        return self.contact_cache[edge]

    def _contact_paths(self, edges):
        """Resolve only the transfers on the proposed route, before interpolation."""
        paths = {}
        for index, edge in enumerate(edges):
            if not edge.swing:
                continue
            paths[index] = self._contact_path(edge)
            if paths[index] is None:
                raise InvalidEdge(index, "no connected tripod sequence")
        return paths

    def plan(self, start, goal, smooth=True):
        """Return sampled geometric references for world (x, y, yaw) endpoints."""
        t0 = perf_counter()
        if self.atlas.mapping.voxels is not self.atlas.field:
            raise ValueError("stale atlas after mapping update")
        pair = np.array([start, goal], dtype=float)
        if pair.shape != (2, 3) or not np.isfinite(pair).all():
            raise ValueError("expected two finite (x, y, yaw) poses")
        valid, hits, _ = self._stances(pair)
        if not valid.all():
            raise ValueError("invalid start or goal stance")
        self.q[-2:] = pair
        self.patch[-2:], self.layer[-2:] = hits.patch, hits.layer
        self.z[-2:], self.margin[-2:] = hits.z, hits.margin.min(axis=1)
        starts = self._attach(self.size, True)
        goals = self._attach(self.size+1, False)
        banned = set()
        reasons = []
        total = 0
        for _ in range(self.lim.retries+1):
            edges, count = self._search(starts, goals, banned, self.lim.expansions-total)
            total += count
            try:
                paths = self._contact_paths(edges)
                samples, model, markers = refine(self, edges, smooth, paths)
            except InvalidEdge as exc:
                reasons.append(str(exc))
                e = edges[exc.index]
                banned.add((e.src, e.dst))
                continue
            return dict(status="GEOMETRIC_CANDIDATE", interpolation=model, expanded=total,
                        policy_scored=self.success_probability is not None,
                        strict=self.atlas.strict, rejected_edges=len(banned), rejections=reasons,
                        planning_ms=1000*(perf_counter()-t0),
                        transfers=[dict(edge=k, crest_m=edges[k].crest,
                                        order=list(self._lift_order(path)))
                                   for k, path in paths.items()],
                        contact_nodes=[dict(edge=k, sample=idx, station=s.station,
                                            swing=s.wheel, contact=samples[idx]["contact"],
                                            available=samples[idx]["available"])
                                       for k, idx, s in markers],
                        nodes=[dict(xyyaw=self.q[i].tolist(), layer=self.layer[i].tolist(),
                                    joint_count=int(self.counts[i]) if i < self.size else None,
                                    patch=self.patch[i].tolist(), wheel_z=self.z[i].tolist())
                               for i in [self.size]+[e.dst for e in edges]],
                        samples=samples)
        raise ValueError(f"no validated route after {len(banned)} edge rejections")

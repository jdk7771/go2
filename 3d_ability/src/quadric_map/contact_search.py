"""Search three- and four-contact states between two rolling stances."""

from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count

import numpy as np

from .stance import footprint


def support_margin(triangles, centers):
    """Signed minimum inset of projected body centres in support triangles, metres."""
    sides = np.roll(triangles, -1, axis=1)-triangles
    offset = centers[:, None]-triangles
    cross = sides[..., 0]*offset[..., 1]-sides[..., 1]*offset[..., 0]
    signed = cross/np.maximum(np.linalg.norm(sides, axis=2), 1e-9)
    return np.maximum(signed.min(axis=1), -signed.max(axis=1))


@dataclass(frozen=True)
class State:
    station: int
    done: int  # bitset of wheels already on their target patches
    wheel: int = -1  # -1 means four actual contacts
    launch: int = -1
    land: int = -1
    crossed: bool = False  # in-place swing has two knots at the same station


@dataclass
class Knot:
    state: State
    pose: np.ndarray
    feet: np.ndarray  # actual XYZ, including airborne wheel bottom


class ContactSearch:
    """Search lift order and swing length. No wheel can be left airborne at exit."""

    def __init__(self, planner, edge):
        self.atlas = a = planner.atlas
        self.edge = edge
        self.goal = sum(1 << w for w in edge.swing)
        start, end = planner.q[[edge.src, edge.dst]]
        # Diagonal lattice moves traverse sqrt(2) times the axial grid spacing.
        self.last = int(round(np.max(np.abs(end[:2]-start[:2]))/a.lim.grid))
        self.poses = np.linspace(start, end, self.last+1)
        xy = footprint(self.poses, a.wheels)
        hits = a.contacts(xy)
        self.nominal = np.dstack((xy, hits.z))
        self.available = (hits.patch >= 0) & a.wheel_ok(self.nominal)
        self.top = np.maximum(hits.z[0], hits.z[-1])+edge.crest+a.lim.swing_clearance
        self.cache = {}

    def _knot(self, state):
        """Keep each changing foot anchored until lift and after landing."""
        if state in self.cache:
            return self.cache[state]
        a, s, w = self.atlas, state.station, state.wheel
        q = self.poses[s].copy()
        feet = self.nominal[s].copy()
        available = self.available[s].copy()
        required = np.ones(4, dtype=bool)
        for i in self.edge.swing:
            anchor = -1 if state.done & (1 << i) else 0
            feet[i] = self.nominal[anchor, i]
            available[i] = self.available[anchor, i]
        if w >= 0:
            # A valid surface under the moving wheel does not force touchdown.
            required[w] = False
            duration = state.land-state.launch
            t = (s-state.launch)/duration if duration else float(state.crossed)
            feet[w] = (1-t)*self.nominal[0, w]+t*self.nominal[-1, w]
            feet[w, 2] = self.top[w]
            tri = np.delete(feet[:, :2], w, axis=0)
            choices = np.linspace(q[:2], tri.mean(axis=0), 17)
            margins = support_margin(tri[None], choices)
            valid = np.flatnonzero(margins >= a.lim.tripod_margin)
            if not len(valid) or not a.wheel_ok(feet[w:w+1])[0]:
                return None
            reserve = valid[margins[valid] >= 1.5*a.lim.tripod_margin]
            q[:2] = choices[reserve[0] if len(reserve) else valid[-1]]
        result = None
        if available[required].all() and a.body_options(q[None], feet[None], required[None]).any():
            result = Knot(state, q, feet)
        self.cache[state] = result
        return result

    def _next(self, state):
        s, done, w = state.station, state.done, state.wheel
        if w >= 0:
            if s < state.land:
                yield State(s+1, done, w, state.launch, state.land), 0.
            elif state.launch == state.land and not state.crossed:
                yield State(s, done, w, s, s, True), 0.
            else:
                yield State(s, done | (1 << w)), 0.
            return

        remaining = (self.goal ^ done).bit_count()
        # Distribute lattice steps between swings. Short transfers may need
        # several swings at one station; the wheel still moves in world XY.
        slots = self.last-s
        for w in self.edge.swing:
            if done & (1 << w):
                continue
            if remaining == 1:
                lengths = [slots]
            else:
                lengths = range(1, slots-remaining+2) if slots >= remaining else range(slots+1)
            for length in lengths:
                deviation = abs(length-slots/remaining)
                yield State(s, done, w, s, s+length), deviation

    def _estimate(self):
        """Solve the small relaxed problem once, ignoring obstacle and reach checks."""
        lim = self.atlas.lim
        source = self.nominal[0, :, 2]
        target = self.nominal[-1, :, 2]
        changing = self.edge.swing
        rolling = [i for i in range(4) if i not in changing]
        rolling_sum = self.nominal[:, rolling, 2].sum(axis=1)

        @lru_cache(None)
        def remaining(station, done):
            if done == self.goal:
                return 0.
            fixed_sum = sum(target[w] if done & (1 << w) else source[w] for w in changing)
            mean = (rolling_sum[station]+fixed_sum)/4
            return min(lim.lift_cost + lim.grid*dev + abs(target[n.wheel]-mean)
                       + remaining(n.land, done | (1 << n.wheel))
                       for n, dev in self._next(State(station, done)))

        return remaining

    def solve(self):
        """A* on grounded and airborne states. Costs are in equivalent metres."""
        start = State(0, 0)
        goal = State(self.last, self.goal)
        serial = count()
        queue = [(0., 0, next(serial), 0., start)]
        costs, parents = {start: 0.}, {}
        lim = self.atlas.lim
        remaining = self._estimate()
        while queue:
            _, _, _, g, state = heappop(queue)
            if g != costs[state]:
                continue
            knot = self._knot(state)
            if knot is None:
                continue
            if state == goal:
                path = [knot]
                while state != start:
                    state = parents[state]
                    path.append(self.cache[state])
                return path[::-1]
            for nxt, deviation in self._next(state):
                penalty = 0.
                if state.wheel < 0:
                    # Prefer even progress and a small spread of support heights.
                    penalty = lim.lift_cost + lim.grid*deviation
                    penalty += abs(self.nominal[-1, nxt.wheel, 2]-knot.feet[:, 2].mean())
                new = g+penalty
                if new >= costs.get(nxt, np.inf):
                    continue
                costs[nxt], parents[nxt] = new, state
                # An active swing is committed to its landing and already paid for.
                done, station = nxt.done, nxt.station
                if nxt.wheel >= 0:
                    done |= 1 << nxt.wheel
                    station = nxt.land
                estimate = new+remaining(station, done)
                heappush(queue, (round(estimate, 10), -done.bit_count(), next(serial), new, nxt))
        return None

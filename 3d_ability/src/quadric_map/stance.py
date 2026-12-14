"""Frame-local support atlas and joint feasibility of body + FL/FR/RL/RR."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.spatial import cKDTree

from .topology import indexed_roots, ray_support
from .types import Relation, SurfaceRole


@dataclass(frozen=True)
class Limits:
    """Prototype thresholds in m, except for friction and counts. Not hardware ratings."""

    grid: float = .05
    sample: float = .02
    margin: float = .025
    mu: float = .5
    roll_dz: float = .025
    step: float = .17
    gap: float = .21
    stride: float = .36
    swing_clearance: float = .055
    reach: float = .54
    tripod_margin: float = .015
    lift_cost: float = .25
    turn_cost: float = .32  # equivalent m per radian
    reserve: float = .10  # m, soft boundary preference
    weight: float = 1.2  # weighted A* heuristic
    expansions: int = 12000
    retries: int = 12

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("expected positive finite planning limits")
        if (self.grid < .02 or self.sample > self.grid or self.roll_dz >= self.step
                or self.weight < 1 or self.stride < self.grid
                or not isinstance(self.retries, int) or not isinstance(self.expansions, int)):
            raise ValueError("invalid lattice, sample or height threshold")


def axes(yaw):
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def footprint(q, offsets):
    """Fixed nominal offsets in the horizontal plane, yaw in radians."""
    fwd = axes(q[:, 2])
    side = fwd[:, ::-1] * [-1, 1]
    return (q[:, None, :2] + fwd[:, None] * offsets[:, 0, None]
            + side[:, None] * offsets[:, 1, None])


@dataclass
class Support:
    z: np.ndarray
    margin: np.ndarray
    patch: np.ndarray
    layer: np.ndarray


class Atlas:
    """Cache a single connected support component per planning query family."""

    def __init__(self, mapping, limits=Limits(), seed_layer=None, roll_only=False, strict=False,
                 merge_continuous_seams=True, seam_grid_res=0.015):
        self.mapping = mapping
        self.robot = mapping.robot
        self.lim = limits
        self.strict = strict
        self.roll_only = roll_only
        self.merge_continuous_seams = bool(merge_continuous_seams)
        self.seam_grid_res = float(seam_grid_res)
        self._layer_margins = {}
        self.wheels = np.array(self.robot.wheel_xy)
        self.field = mapping.voxels
        if self.field is None:
            raise ValueError("build a map first")
        usable = [p for p in mapping.patches if mapping.index.is_support(p)
                  and (not strict or ray_support(p, mapping.config.verified_support_confidence))]
        if not usable:
            raise ValueError("no eligible support in this frame")
        self.links = {}
        usable_ids = {p.id for p in usable}
        self.layer = np.array([p.layer_id for p in mapping.patches] + [-1])
        for e in mapping.portals:
            if roll_only or e.relation not in (Relation.STEP, Relation.GAP):
                continue
            if abs(e.delta_z) > limits.step or e.gap_width > limits.gap:
                continue
            a, b = e.src_id, e.dst_id
            if a not in usable_ids or b not in usable_ids:
                continue
            midpoint = (e.src_point[:2]+e.dst_point[:2])/2
            for pair in {(a, b), (b, a)}:
                self.links.setdefault(pair, []).append((*midpoint, e.crest_height))
        self.links = {k: np.asarray(v) for k, v in self.links.items()}
        # Never choose a different floor just because a sample on this one failed.
        layers = {p.layer_id for p in usable}
        if seed_layer is None:
            seed_layer = min(usable, key=lambda p: p.origin[2]).layer_id
        if seed_layer not in layers:
            raise ValueError("requested layer unavailable")
        component = {seed_layer}
        while True:
            more = {self.layer[b] for a, b in self.links if self.layer[a] in component} & layers
            if more <= component:
                break
            component.update(more)
        self.allowed = {p.id for p in usable if p.layer_id in component}
        self.links = {(i, j): pts for (i, j), pts in self.links.items()
                      if i in self.allowed and j in self.allowed}
        self.lo, self.hi = np.asarray(mapping.window)
        self.obstacles = cKDTree(mapping.obstacle_points)
        self._body_mask()
        if self.merge_continuous_seams:
            self._build_layer_margins()

    def _build_layer_margins(self):
        """Merge observed support masks (domain >= 0) across patches on the same CONTINUOUS layer."""
        by_layer = {}
        for p in self.mapping.patches:
            if p.id in self.allowed:
                by_layer.setdefault(p.layer_id, []).append(p)
        res = self.seam_grid_res
        nz_min = 1.0 / np.sqrt(1.0 + self.lim.mu ** 2)
        for layer_id, patches in by_layer.items():
            if len(patches) < 2:
                continue
            lo = np.min([p.bounds[0][:2] for p in patches], axis=0) - 2.0 * res
            hi = np.max([p.bounds[1][:2] for p in patches], axis=0) + 2.0 * res
            nx = int(np.ceil((hi[0] - lo[0]) / res)) + 1
            ny = int(np.ceil((hi[1] - lo[1]) / res)) + 1
            xs = lo[0] + np.arange(nx) * res
            ys = lo[1] + np.arange(ny) * res
            xx, yy = np.meshgrid(xs, ys, indexing="ij")
            xy = np.column_stack((xx.ravel(), yy.ravel()))
            occ = np.zeros(len(xy), dtype=bool)
            patch_set = {p.id for p in patches}
            for p, rows, hits in indexed_roots(self.mapping.index, xy, (SurfaceRole.SUPPORT,)):
                if p.id not in patch_set or not len(rows):
                    continue
                normals = p.quadric.normal(hits)
                m = p.domain.distance(p.local(hits)[:, :2])
                ok = ((hits[:, 2] >= max(self.lo[2], p.bounds[0][2]) - 1e-8)
                      & (hits[:, 2] <= min(self.hi[2], p.bounds[1][2]) + 1e-8)
                      & (normals[:, 2] >= nz_min)
                      & (m >= 0.0))
                occ[rows[ok]] = True
            occ_grid = occ.reshape(nx, ny)
            signed = np.where(
                occ_grid,
                (distance_transform_edt(occ_grid) - 0.5) * res,
                (0.5 - distance_transform_edt(~occ_grid)) * res,
            )
            self._layer_margins[layer_id] = (lo, res, signed)

    def _query_layer_margin(self, layer_id, xy):
        info = self._layer_margins.get(layer_id)
        if info is None or not len(xy):
            return None
        lo, res, grid = info
        nx, ny = grid.shape
        u = (xy[:, 0] - lo[0]) / res
        v = (xy[:, 1] - lo[1]) / res
        inside = (u >= 0.0) & (u <= nx - 1.0) & (v >= 0.0) & (v <= ny - 1.0)
        out = np.full(len(xy), -np.inf)
        if not np.any(inside):
            return out
        ui = np.clip(u[inside], 0.0, nx - 1.0 - 1e-12)
        vi = np.clip(v[inside], 0.0, ny - 1.0 - 1e-12)
        i0 = ui.astype(int)
        j0 = vi.astype(int)
        a = ui - i0
        b = vi - j0
        out[inside] = ((1.0 - a) * (1.0 - b) * grid[i0, j0]
                       + a * (1.0 - b) * grid[i0 + 1, j0]
                       + (1.0 - a) * b * grid[i0, j0 + 1]
                       + a * b * grid[i0 + 1, j0 + 1])
        return out

    def _body_mask(self):
        """Inflated column lookup for an upright box covered by overlapping slabs."""
        field, robot = self.field, self.robot
        h = field.resolution
        hx, hy, hz = robot.body_half_size
        self.spine = np.linspace(-hx, hx, int(np.ceil(2*hx/h))+1)
        pad = int(np.ceil((np.hypot(hy, h/2)+robot.clearance)/h))
        up = int(np.ceil((hz+robot.clearance)/h))
        blocked = field.occupied | (field.log_odds >= .4)
        if self.strict:
            blocked |= field.log_odds > -.35
        self.clear = ~maximum_filter(blocked, size=(2*pad+1, 2*pad+1, 2*up+1),
                                     mode="constant", cval=True)
        self.z_bins = field.origin[2] + h*np.arange(blocked.shape[2])
        self.clear[:, :, (self.z_bins < self.lo[2]+hz) | (self.z_bins > self.hi[2]-hz)] = False

    def contacts(self, xy):
        """Batch vertical intersections with actual bounded patches, no extrapolation."""
        shape = xy.shape[:-1]
        xy = xy.reshape(-1, 2)
        z = np.full(len(xy), np.inf)
        margin = np.full(len(xy), -np.inf)
        ids = np.full(len(xy), -1, dtype=int)
        for p, rows, hits in indexed_roots(self.mapping.index, xy, (SurfaceRole.SUPPORT,)):
            if p.id not in self.allowed or not len(rows):
                continue
            normals = p.quadric.normal(hits)
            m_patch = p.domain.distance(p.local(hits)[:, :2])
            lm = self._query_layer_margin(p.layer_id, hits[:, :2]) if self.merge_continuous_seams else None
            m = np.maximum(m_patch, lm) if lm is not None else m_patch
            use = ((hits[:, 2] >= max(self.lo[2], p.bounds[0][2])-1e-8)
                   & (hits[:, 2] <= min(self.hi[2], p.bounds[1][2])+1e-8)
                   & (normals[:, 2] >= 1/np.sqrt(1+self.lim.mu**2))
                   & (m_patch >= 0.)
                   & (m >= self.lim.margin) & ((hits[:, 2] < z[rows]-1e-6)
                   | ((abs(hits[:, 2]-z[rows]) <= 1e-6) & (m > margin[rows]))))
            r = rows[use]
            ids[r], z[r], margin[r] = p.id, hits[use, 2], m[use]
        ids = ids.reshape(shape)
        return Support(np.where(ids >= 0, z.reshape(shape), 0.), margin.reshape(shape),
                       ids, self.layer[ids])

    def wheel_ok(self, feet):
        """Wheel centres above bottom points, raw obstacle returns as a sphere proxy."""
        r = self.robot.wheel_radius
        centers = feet + [0., 0., r]
        valid = np.all((centers >= self.lo+r) & (centers <= self.hi-r), axis=-1)
        if self.obstacles.n:
            d = self.obstacles.query(centers, distance_upper_bound=r+self.robot.clearance)[0]
            valid &= d >= r+self.robot.clearance
        if self.strict:
            valid &= self.field.state_at(centers) == -1
        return valid

    def body_options(self, q, feet, contact=None):
        """Height bins relative to supporting feet. All four legs must reach."""
        robot = self.robot
        xy = q[:, None, :2] + axes(q[:, 2])[:, None]*self.spine[:, None]
        cell = np.floor((xy-self.field.corner[:2])/self.field.resolution).astype(int)
        ok = np.all((xy >= self.lo[:2]+robot.body_half_size[1])
                    & (xy <= self.hi[:2]-robot.body_half_size[1]), axis=(1, 2))
        i, j = np.clip(cell, 0, np.array(self.clear.shape[:2])-1).T
        free = self.clear[i, j].all(axis=0)
        lateral2 = np.sum((feet[:, :, :2]-footprint(q, self.wheels))**2, axis=-1)
        reach = np.sqrt(np.maximum(0., self.lim.reach**2-lateral2))
        z = feet[:, :, 2]
        if contact is None:
            contact = np.ones_like(z, dtype=bool)
        ok &= (contact.sum(axis=1) >= 3) & (lateral2 <= self.lim.reach**2).all(axis=1)
        # The airborne wheel is not a floor. Its centre must stay below its hip.
        min_height = np.where(contact, robot.min_body_height,
                              robot.wheel_radius+robot.body_half_size[2])
        max_height = np.where(contact, robot.max_body_height, np.inf)
        lower = (z+min_height).max(axis=1)
        upper = (z+np.minimum(max_height, reach+robot.body_half_size[2])).min(axis=1)
        return (free & ok[:, None] & (self.z_bins >= lower[:, None]-1e-9)
                & (self.z_bins <= upper[:, None]+1e-9))

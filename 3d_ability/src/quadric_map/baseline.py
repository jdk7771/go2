"""Reproducible 12 cm micro-patch / convex-hull comparison used by the benchmark."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .config import MapConfig
from .io import crop, window_bounds
from .topology import XYIndex
from .types import FitError, ImplicitQuadric, SurfaceModel, SurfacePatch, SurfaceRole, design


@dataclass(frozen=True)
class _ConvexDomain:
    normals: np.ndarray
    offsets: np.ndarray

    def distance(self, uv):
        return np.min(np.asarray(uv) @ self.normals.T + self.offsets, axis=-1)

    def distance_gradient(self, uv):
        distances = np.asarray(uv) @ self.normals.T + self.offsets
        active = distances.argmin(axis=-1)
        return np.min(distances, axis=-1), self.normals[active]


class MicroPatchBaseline:
    """Fixed spatial seeds with orientation and height bins, modeled on go2's surfels."""

    def __init__(self, config=None):
        self.config = MapConfig() if config is None else config
        self.portals = ()

    def build(self, points, *, center=(0., 0., 0.), viewpoints=None):
        start = perf_counter_ns()
        self.window = window_bounds(center, self.config)
        raw = crop(points, *self.window)
        self.points = np.unique(raw, axis=0)
        tree = cKDTree(self.points)
        after_crop = perf_counter_ns()
        self.patches = []
        if len(self.points) >= 15:
            self._fit(tree)
        self.index = XYIndex(self.patches, self.config.xy_index_size)
        covered = np.zeros(len(self.points), dtype=bool)
        for patch in self.patches:
            covered[patch.point_indices] = True
        self.unfitted_points = self.points[~covered]
        finish = perf_counter_ns()
        self.timings_ms = {
            "downsample": (after_crop-start)/1e6,
            "micro_patch_fit_and_hull": (finish-after_crop)/1e6,
            "total": (finish-start)/1e6,
        }
        return self

    def _fit(self, tree):
        points = self.points
        neighborhood = tree.query(points, k=min(16, len(points)))[1]
        local = points[neighborhood]
        delta = local - local.mean(axis=1, keepdims=True)
        _, basis = np.linalg.eigh(np.einsum("nki,nkj->nij", delta, delta))
        normals = basis[:, :, 0]
        cells = np.floor(points/.12).astype(np.int64)
        dominant = np.argmax(np.abs(normals), axis=1)
        canonical = normals*np.where(normals[np.arange(len(points)), dominant] < 0, -1., 1.)[:, None]
        offsets = np.rint(np.sum((points-(cells+.5)*.12)*canonical, axis=1)/.025).astype(int)
        seeds = np.unique(np.column_stack((cells, dominant, offsets)), axis=0, return_index=True)[1]
        for seed, pool in zip(seeds, tree.query_ball_point(points[seeds], .24)):
            nearby = np.asarray(pool, dtype=int)
            delta = points[nearby]-points[seed]
            mask = (np.abs(normals[nearby] @ normals[seed]) >= .94) & (
                np.abs(delta @ normals[seed]) <= .015)
            distance = np.linalg.norm(delta[mask], axis=1)
            for radius in (.12, .18, .24):
                ids = nearby[mask][distance <= radius]
                if len(ids) >= 15:
                    patch = self._micro_patch(points, tree, ids)
                    if patch is not None:
                        self.patches.append(patch)
                        break

    def _micro_patch(self, points, tree, ids):
        origin = points[ids].mean(axis=0)
        centered = points[ids] - origin
        _, frame = np.linalg.eigh(centered.T @ centered)
        normal, u = frame[:, 0], frame[:, 2]
        delta = points[tree.query_ball_point(origin, .115)]-origin
        axial = delta @ normal
        lateral = delta - axial[:, None]*normal
        material = (np.linalg.norm(lateral, axis=1) < .065) & (np.abs(axial) > .025)
        evidence = np.sum(np.sign(axial[material])/(np.abs(axial[material])+.02))
        if evidence > 1 or (abs(evidence) <= 1 and normal[2] < 0):
            normal = -normal
        frame = np.column_stack((u, np.cross(normal, u), normal))
        local = centered @ frame
        keep = np.abs(local[:, 2]) <= .015
        ids, local = ids[keep], local[keep]
        if len(local) < 15:
            return None
        phi = design(local[:, :2])
        coefficients, _, rank, _ = np.linalg.lstsq(phi, local[:, 2], rcond=None)
        residual = np.abs(phi @ coefficients - local[:, 2])
        rmse = np.sqrt(np.mean(residual**2))
        if rank < 6 or rmse > .02:
            return None
        try:
            hull = ConvexHull(local[:, :2])
        except QhullError:
            return None
        domain = _ConvexDomain(-hull.equations[:, :2], -hull.equations[:, 2])
        uv = local[hull.vertices, :2]
        width = 2*domain.distance_gradient(uv.mean(axis=0))[0]
        cos = np.cos(np.deg2rad(38))
        role = SurfaceRole.WALL
        if normal[2] >= cos and width >= .045:
            role = SurfaceRole.SUPPORT
        elif normal[2] <= -cos:
            role = SurfaceRole.CEILING
        covariance = max(rmse**2, .003**2)*np.linalg.pinv(phi.T @ phi)
        errors = FitError(float(rmse), float(residual.mean()), float(np.quantile(residual, .95)),
                          float(residual.max()), len(ids), covariance)
        quadric = ImplicitQuadric.from_local(origin, frame, coefficients)
        # Expand the enclosing tangent rectangle by an interval bound on local height.
        low, high = uv.min(axis=0), uv.max(axis=0)
        abs_uv = np.maximum(np.abs(low), np.abs(high))
        x, y = abs_uv
        extent_w = np.abs(coefficients[1:]) @ [x, y, x*x, x*y, y*y]
        midpoint = origin + frame @ np.r_[(low+high)/2, coefficients[0]]
        extent = np.abs(frame) @ np.r_[(high-low)/2, extent_w]
        return SurfacePatch(len(self.patches), role, SurfaceModel.QUADRIC, origin, frame,
                            coefficients, quadric, domain, errors, ids,
                            (midpoint-extent, midpoint+extent))

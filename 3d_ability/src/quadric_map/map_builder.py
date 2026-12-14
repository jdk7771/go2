"""Build a local piecewise-quadric map and expose geometry, voxel-field and feasibility queries."""

from dataclasses import replace
from functools import partial
from time import perf_counter_ns

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .config import MapConfig, RobotEnvelopeConfig
from planning.feasibility import ObstacleBuckets, body_samples, feasible_poses, verify_swept_trajectory
from .fitting import absorb_points, build_patches, fit_python, merge_patches, orient_fits, split_regions
from .io import voxel_centroids, window_bounds
from .occupancy import attach_esdf, build_log_odds
from .segmentation import group_indices, normals_python, regions_python
from .topology import XYIndex, build_topology, clearance_at, support_hits
from .types import Relation, SurfaceRole


def _adapt_density(points, config):
    if len(points) < config.min_region_points:
        return config, None
    tree = cKDTree(points)
    sample = points[np.linspace(0, len(points)-1, min(256, len(points)), dtype=int)]
    distances, _ = tree.query(sample, k=7)
    d2_p75 = float(np.quantile(distances[:, 1], .75))
    d6_p75 = float(np.quantile(distances[:, -1], .75))
    if d2_p75 > .90 * config.domain_resolution:
        adapted_domain = max(config.domain_resolution, min(.18, round(np.ceil(1.35 * d2_p75 / .005) * .005, 4)))
    else:
        adapted_domain = config.domain_resolution
    if d6_p75 <= .85*config.normal_radius:
        if adapted_domain <= config.domain_resolution + 1e-9:
            return config, None
        return replace(config, domain_resolution=adapted_domain), None
    sparse = replace(
        config,
        normal_radius=max(config.normal_radius, min(.36, 1.35*d6_p75)),
        region_radius=max(config.region_radius, min(.28, 1.15*d6_p75)),
        domain_resolution=max(adapted_domain, min(.18, .85*d6_p75)),
    )
    spacing, _ = tree.query(points, k=[2])
    return sparse, spacing[:, 0]


def _collision_returns(centroids, raw, inverse, patches, config, sparse):
    support = np.full(len(centroids), -1, dtype=int)
    used = np.zeros(len(centroids), dtype=bool)
    obstacle = np.zeros(len(centroids), dtype=bool)
    overhead = {edge.dst_id for patch in patches for edge in patch.neighbors if edge.relation == Relation.OVERHEAD}
    for patch in patches:
        ids = patch.point_indices
        used[ids] = True
        if patch.role == SurfaceRole.SUPPORT:
            support[ids] = patch.id
        if patch.role != SurfaceRole.SUPPORT or patch.id in overhead:
            obstacle[ids] = True
    unknown = ~used
    missing = np.flatnonzero(unknown[inverse])
    ground = np.flatnonzero((support >= 0) & ~obstacle)
    excluded = np.zeros(len(raw), dtype=bool)
    if len(ground) and len(missing):
        radius = config.region_radius if sparse else config.absorb_radius
        distance, near = cKDTree(centroids[ground]).query(raw[missing], distance_upper_bound=radius)
        nearby = np.isfinite(distance)
        missing = missing[nearby]
        owner = support[ground[near[nearby]]]
        for patch_id in np.unique(owner):
            selected = missing[owner == patch_id]
            residual, _ = patches[patch_id].quadric.distance_gradient(raw[selected])
            excluded[selected] = np.abs(residual) <= config.absorb_residual
    collision = obstacle[inverse] | (unknown[inverse] & ~excluded)
    return raw[collision], raw[unknown[inverse]]


def _parse_viewpoints(viewpoints):
    if viewpoints is None:
        return None
    viewpoints = np.asarray(viewpoints, dtype=float)
    if (viewpoints.shape != (3,) and
            (viewpoints.ndim != 2 or viewpoints.shape[1] != 3 or len(viewpoints) == 0)):
        raise ValueError("viewpoints must be an XYZ vector or an M x 3 array")
    if not np.isfinite(viewpoints).all():
        raise ValueError("viewpoints must be finite")
    return viewpoints


class PiecewiseQuadricMap:
    def __init__(self, config=None, robot=None, *, backend="python", threads=4):
        self.config = MapConfig() if config is None else config
        self.robot = RobotEnvelopeConfig() if robot is None else robot
        if backend not in ("python", "cpp"):
            raise ValueError("backend must be 'python' or 'cpp'")
        if threads < 1:
            raise ValueError("threads must be positive")
        self.backend = backend
        self._native = None
        if backend == "cpp":
            from .accel import NativeKernels
            self._native = NativeKernels(threads)
        self.patches = ()
        self.voxels = self.esdf = self.occupancy = None
        self.timings_ms = {}
        self.points = np.empty((0, 3))
        self.point_counts = np.empty(0, dtype=int)
        self.unfitted_points = np.empty((0, 3))
        self._accumulated_raw = np.empty((0, 3))
        self._pose_inputs = None
        self.obstacle_points = np.empty((0, 3))
        self._geometry_cache = (None, {}, {})
        self.reused_fits = self.reused_domains = 0
        self.index = XYIndex((), self.config.xy_index_size, self.config.min_support_confidence)
        self.window = window_bounds((0, 0, 0), self.config)

    def build(self, points, *, center=(0., 0., 0.), viewpoints=None):
        """Build one local window from scratch. All geometry uses world coordinates."""
        self._accumulated_raw = np.empty((0, 3))
        return self._build(points, center, viewpoints, (None, {}, {}), previous_voxels=None)

    def update(self, points, center, viewpoints=None):
        """Slide the local window, reusing unchanged fits and domains."""
        self._accumulated_raw = np.empty((0, 3))
        return self._build(points, center, viewpoints, self._geometry_cache, previous_voxels=None)

    def integrate_scan(self, scan_points, viewpoint, *, center=None):
        """Incrementally fuse a single live sensor scan without re-raycasting historical points."""
        vp = _parse_viewpoints(viewpoint)
        if vp is None or (vp.ndim == 2 and len(vp) not in (1, len(scan_points))):
            raise ValueError("integrate_scan requires a valid sensor viewpoint for the live scan")
        if center is None:
            center = 0.5*(self.window[0] + self.window[1])
            center[2] = self.window[0][2] - self.config.z_limits[0]
        lower, upper = window_bounds(center, self.config)
        scan = np.asarray(scan_points, dtype=float)
        if scan.ndim != 2 or scan.shape[1] < 3:
            raise ValueError("scan_points must be an N x 3 or wider array")
        xyz = scan[:, :3]
        finite = np.isfinite(xyz).all(axis=1)
        origins = vp[0] if (vp.ndim == 2 and len(vp) == 1) else (vp[finite] if vp.ndim == 2 else vp)
        raycast = {"raycast": self._native.raycast} if self._native else {}
        fused_voxels = build_log_odds(xyz[finite], origins, lower, upper, self.config,
                                      previous=self.voxels, **raycast)
        inside_new = xyz[finite & np.all((xyz >= lower) & (xyz <= upper), axis=1)]
        kept_prev = (self._accumulated_raw[np.all((self._accumulated_raw >= lower) &
                                                  (self._accumulated_raw <= upper), axis=1)]
                     if len(self._accumulated_raw) else np.empty((0, 3)))
        combined = np.vstack((kept_prev, inside_new)) if len(inside_new) else kept_prev
        if len(combined) > 32000:
            combined, _, _ = voxel_centroids(combined, 0., self.config.voxel_size*0.5)
        self._accumulated_raw = combined
        return self._build(combined, center, None, self._geometry_cache,
                           previous_voxels=fused_voxels, prebuilt_voxels=True)

    def _build(self, points, center, viewpoints, cache, *, previous_voxels=None, prebuilt_voxels=False):
        config = self.config
        native = self._native
        lower, upper = window_bounds(center, config)
        viewpoints = _parse_viewpoints(viewpoints)
        timings = {}
        start = previous = perf_counter_ns()

        def record(stage):
            nonlocal previous
            end = perf_counter_ns()
            timings[stage] = (end-previous)/1e6
            previous = end

        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("point cloud must be an N x 3 or wider array")
        xyz = points[:, :3]
        finite = np.isfinite(xyz).all(axis=1)
        inside = finite & np.all((xyz >= lower) & (xyz <= upper), axis=1)
        raw = xyz[inside]
        origins = viewpoints
        inside_origins = None
        if origins is not None and origins.ndim == 2:
            if len(origins) == 1:
                origins = inside_origins = origins[0]
            elif len(origins) == len(xyz):
                inside_origins = origins[inside]
                origins = origins[finite]
            else:
                origins = None
        elif origins is not None:
            inside_origins = origins

        centroids, counts, inverse = voxel_centroids(raw, 0., config.voxel_size)
        centroid_origins = None
        if inside_origins is not None:
            if inside_origins.ndim == 1:
                centroid_origins = inside_origins
            elif len(centroids):
                centroid_origins = np.column_stack([
                    np.bincount(inverse, weights=inside_origins[:, axis], minlength=len(counts))
                    for axis in range(3)
                ]) / counts[:, None]
        config, spacing = _adapt_density(centroids, config)
        record("downsample")

        raycast = {"raycast": native.raycast} if native else {}
        if prebuilt_voxels:
            field = previous_voxels
        else:
            occ_pts = xyz[finite] if origins is not None else raw
            field = build_log_odds(occ_pts, origins, lower, upper, config,
                                   previous=previous_voxels, **raycast)
        has_ray_evidence = prebuilt_voxels or (origins is not None)
        record("occupancy")

        normals, variation = (native.normals if native else normals_python)(centroids, config)
        record("normals")
        labels = (native.regions if native else regions_python)(centroids, normals, variation, config)
        regions = group_indices(labels, config.min_region_points)
        record("segmentation")

        cached_config, previous_fits, previous_domains = cache
        if cached_config != config:
            previous_fits, previous_domains = {}, {}
        current_fits, current_domains = {}, {}
        fit_uncached = (partial(native.fit_many, config=config) if native
                        else lambda pts, groups: [fit_python(pts[idx], config) for idx in groups])

        def fit_many(pts, groups):
            keys = [pts[idx].tobytes() for idx in groups]
            missing = {k: idx for k, idx in zip(keys, groups) if k not in previous_fits and k not in current_fits}
            for k in keys:
                if k in previous_fits:
                    current_fits[k] = previous_fits[k]
            if missing:
                current_fits.update(zip(missing, fit_uncached(pts, list(missing.values()))))
            return [current_fits[k] for k in keys]

        fits = split_regions(centroids, regions, config, fit_many, normals, variation)
        fits = absorb_points(centroids, fits, config, fit_many, native)
        fits = orient_fits(centroids, normals, fits, config, field if has_ray_evidence else None,
                           float(center[2]), (lower, upper), ray_origins=centroid_origins)
        fits = merge_patches(centroids, fits, config, fit_many, normals, variation)
        record("fitting")

        edt = native.edt if native else distance_transform_edt
        patches = build_patches(centroids, fits, config, batch=native.domains if native else None, spacing=spacing,
                                ray_evidence=has_ray_evidence,
                                previous_domains=previous_domains, current_domains=current_domains)
        record("domain")
        index = XYIndex(patches, config.xy_index_size, config.min_support_confidence)
        build_topology(patches, index, centroids, config)
        record("topology")

        obstacles, unfitted = _collision_returns(centroids, raw, inverse, patches, config, spacing is not None)
        voxels = attach_esdf(field, obstacles, edt)
        record("esdf")
        timings["total"] = (previous-start)/1e6

        self.patches, self.index = tuple(patches), index
        self.voxels = self.esdf = self.occupancy = voxels
        self.obstacle_points = obstacles
        self.points, self.point_counts = centroids, counts
        self.unfitted_points = unfitted
        self.window, self.timings_ms = (lower, upper), timings
        sample_step = voxels.resolution * .75
        self._pose_inputs = (
            index, self.patches, ObstacleBuckets(obstacles, config.xy_index_size),
            voxels, (lower, upper), body_samples(self.robot, sample_step), sample_step
        )
        self._geometry_cache = (config, current_fits, current_domains)
        self.reused_fits = len(current_fits.keys() & previous_fits.keys())
        self.reused_domains = len(current_domains.keys() & previous_domains.keys())
        return self

    @property
    def portals(self):
        """One copy of each transition. Reverse edges live on neighboring patches."""
        return tuple(edge for p in self.patches for edge in p.neighbors
                     if edge.relation == Relation.OVERHEAD or edge.src_id <= edge.dst_id)

    def supports_at(self, x, y):
        """Return all bounded upward support intersections sorted by altitude."""
        lower, upper = self.window
        if not (lower[0] <= x <= upper[0] and lower[1] <= y <= upper[1]):
            return []
        return [hit for hit in support_hits(self.index, x, y) if lower[2] <= hit.point[2] <= upper[2]]

    def clearance_at(self, x, y, base_z):
        """Vertical clearance to the lowest bounded face above base_z."""
        if not any(abs(hit.point[2] - base_z) <= 0.025 for hit in self.supports_at(x, y)):
            return None
        return clearance_at(self.index, x, y, base_z)

    def q_geo(self, x, y, yaw, *, verified_only=False, allow_cross_layer=False):
        """Return collision-checked candidate or ray-verified height intervals."""
        return self._query_poses(x, y, yaw, verified_only=verified_only, allow_cross_layer=allow_cross_layer)

    def _query_poses(self, x, y, yaw, **options):
        inputs = self._pose_inputs
        if inputs is None or not np.isfinite((x, y, yaw)).all():
            return []
        index, patches, buckets, voxels, window, samples, spacing = inputs
        return feasible_poses(index, patches, buckets, voxels, window, x, y, yaw, self.robot,
                              samples, spacing, self.config.verified_support_confidence, **options)

    def verify_trajectory(self, waypoints, *, max_step=0.02):
        """Check a sampled polyline against support, obstacle clearance and 3-state occupancy."""
        if self._pose_inputs is None:
            return verify_swept_trajectory(lambda *a, **k: [], waypoints, self.config.esdf_resolution, max_step)
        return verify_swept_trajectory(
            self._query_poses, waypoints, self.voxels.resolution, max_step,
            batch_inputs=self._pose_inputs, robot=self.robot,
            verified_conf=self.config.verified_support_confidence,
        )

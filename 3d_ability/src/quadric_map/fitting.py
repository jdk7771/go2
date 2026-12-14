"""Adaptive local graph fits, split/merge and outlier ownership."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from .domain import make_domains
from .segmentation import grounded_points, orient_from_rays, orient_offline_geometry
from .types import FitError, ImplicitQuadric, SurfaceModel, SurfacePatch, SurfaceRole, design


@dataclass
class _Fit:
    origin: np.ndarray
    frame: np.ndarray
    coefficients: np.ndarray
    model: SurfaceModel
    error: FitError
    role: SurfaceRole | None = None
    support_confidence: float = 1.
    tiled: bool = False


def tangent_frame(normal):
    normal = normal.copy()
    index = 2 if abs(normal[2]) > 1e-8 else np.argmax(np.abs(normal[:2]))
    if normal[index] < 0:
        normal *= -1
    axis = np.array([1., 0., 0.]) if abs(normal[0]) < 0.85 else np.array([0., 1., 0.])
    u = axis - (axis @ normal)*normal
    u /= np.linalg.norm(u)
    return np.column_stack((u, np.cross(normal, u), normal))


def fit_python(points, config):
    origin = points.mean(axis=0)
    centered = points - origin
    _, basis = np.linalg.eigh(centered.T @ centered)
    frame = tangent_frame(basis[:, 0])
    local = centered @ frame
    phi = design(local[:, :2])
    target = local[:, 2]
    gram = phi.T @ phi
    rhs = phi.T @ target
    # A roundoff-scale ridge also defines a stable fallback for rank-deficient planes.
    gram[np.diag_indices(6)] += [1e-12, 1e-12, 1e-12, *([config.regularization]*3)]
    plane = np.linalg.solve(gram[:3, :3], rhs[:3])
    residual = np.abs(target - (phi[:, :3] @ plane))
    plane_rmse = np.sqrt(np.mean(residual**2))
    p95 = np.quantile(residual, .95)
    coefficients = np.zeros(6)
    coefficients[:3] = plane
    model = SurfaceModel.PLANE
    n_features = 3
    if plane_rmse > config.plane_rmse or p95 > config.plane_p95:
        quadric = np.linalg.solve(gram, rhs)
        quadric_residual = np.abs(target - (phi @ quadric))
        improvement = plane_rmse - np.sqrt(np.mean(quadric_residual**2))
        if improvement >= config.quadric_improvement:
            coefficients, residual = quadric, quadric_residual
            model = SurfaceModel.QUADRIC
            n_features = 6
    variance = np.sum(residual**2) / max(len(points)-n_features, 1)
    covariance = np.zeros((6, 6))
    covariance[:n_features, :n_features] = variance*np.linalg.inv(gram[:n_features, :n_features])
    error = FitError(float(np.sqrt(np.mean(residual**2))), float(np.mean(residual)),
                     float(np.quantile(residual, .95)), float(residual.max()), len(points), covariance)
    return _Fit(origin, frame, coefficients, model, error)


def flip_fit(fit):
    # Keep a right-handed frame by switching both v and w.
    signs = np.array([-1, -1, 1, -1, 1, -1])
    old = fit.error
    error = FitError(old.rmse_m, old.mae_m, old.p95_error_m, old.max_error_m,
                     old.inlier_count, old.covariance*signs[:, None]*signs)
    return replace(fit, frame=fit.frame * [1, -1, -1], coefficients=fit.coefficients * signs, error=error)


def acceptable(fit, config):
    return fit.error.rmse_m <= config.split_rmse and fit.error.p95_error_m <= config.split_p95


def _normal_agreement(points, indices, fit, normals, variation, config):
    if fit.model == SurfaceModel.PLANE:
        return True
    # Use only regions with an adequate set of independently estimated smooth PCA normals.
    selected = indices[variation[indices] <= 0.003]
    if len(selected) < 0.8*len(indices):
        return True
    selected = selected[::max(1, len(selected)//512)]
    implicit = ImplicitQuadric.from_local(fit.origin, fit.frame, fit.coefficients)
    agreement = np.abs(np.sum(implicit.normal(points[selected])*normals[selected], axis=1))
    return np.count_nonzero(agreement < np.cos(np.deg2rad(config.quadric_normal_p90_deg))) <= 0.10*len(selected)


def _tile_split(points, indices, normal, config):
    xyz = points[indices]
    axes = np.argsort(-np.ptp(xyz, axis=0), kind="stable")
    axes = axes[axes != np.argmax(np.abs(normal))]
    for spacing in (1.2, .6, .3):
        for axis in axes:
            coordinate = xyz[:, axis]
            lo, hi = coordinate.min(), coordinate.max()
            if hi-lo <= config.min_split_extent:
                continue
            mid = (lo + hi)/2
            cuts = np.arange(np.floor(lo/spacing)+1, np.ceil(hi/spacing))*spacing
            for cut in cuts[np.argsort(np.abs(cuts-mid), kind="stable")]:
                left = indices[coordinate <= cut + config.split_overlap + 1e-10]
                right = indices[coordinate >= cut - config.split_overlap - 1e-10]
                if (min(len(left), len(right)) >= config.min_region_points and
                        max(len(left), len(right)) < len(indices)):
                    return left, right
    return ()


def split_regions(points, regions, config, fit_many, normals, variation):
    pending = [(indices, False) for indices in regions]
    patches = []
    while pending:
        next_level = []
        for (indices, tiled), fit in zip(pending, fit_many(points, [ids for ids, _ in pending])):
            fit = replace(fit, tiled=tiled)
            residual_ok = acceptable(fit, config)
            if residual_ok and _normal_agreement(points, indices, fit, normals, variation, config):
                patches.append((indices, fit))
                continue
            tiles = _tile_split(points, indices, fit.frame[:, 2], config)
            if tiles:
                next_level.extend((tile, True) for tile in tiles)
                continue
            if residual_ok:
                patches.append((indices, fit))
                continue
            quadric = ImplicitQuadric.from_local(fit.origin, fit.frame, fit.coefficients)
            residual = np.abs(quadric.distance_gradient(points[indices])[0])
            trimmed = indices[residual <= config.absorb_residual]
            if config.min_region_points <= len(trimmed) < len(indices):
                next_level.append((trimmed, tiled))
        pending = next_level
    return patches


def absorb_points(points, patches, config, fit_many, native=None):
    if not patches:
        return []
    owners = np.full(len(points), -1, dtype=np.int32)
    quadrics = []
    for i, (indices, fit) in enumerate(patches):
        owners[indices] = i
        quadrics.append(ImplicitQuadric.from_local(fit.origin, fit.frame, fit.coefficients))
    unresolved = np.flatnonzero(owners < 0)
    if not len(unresolved):
        return patches
    if native:
        assignments = native.absorb(points, owners, quadrics, config)
    else:
        covered = np.flatnonzero(owners >= 0)
        nearby = cKDTree(points[covered]).query_ball_point(
            points[unresolved], config.absorb_radius + 1e-12
        )
        assignments = np.full(len(points), -1, dtype=np.int32)
        candidate_points, candidate_patches = [], []
        for point, neighborhood in zip(unresolved, nearby):
            for patch in sorted({owners[covered[i]] for i in neighborhood}):
                candidate_points.append(point)
                candidate_patches.append(patch)
        if candidate_points:
            candidate_points, candidate_patches = np.asarray(candidate_points), np.asarray(candidate_patches)
            A = np.array([q.A for q in quadrics])[candidate_patches]
            b = np.array([q.b for q in quadrics])[candidate_patches]
            c = np.array([q.c for q in quadrics])[candidate_patches]
            p = points[candidate_points]
            Ap = np.einsum("nij,nj->ni", A, p)
            residual = np.abs(np.einsum("ni,ni->n", p, Ap + 2*b) + c) / np.linalg.norm(2*(Ap+b), axis=1)
            order = np.lexsort((candidate_patches, np.rint(residual * 1e12), candidate_points))
            order = order[residual[order] <= config.absorb_residual + 1e-12]
            chosen = order[np.unique(candidate_points[order], return_index=True)[1]]
            assignments[candidate_points[chosen]] = candidate_patches[chosen]
    groups, positions = [], []
    for i, (indices, _) in enumerate(patches):
        extra = np.flatnonzero(assignments == i)
        if len(extra):
            groups.append(np.union1d(indices, extra))
            positions.append(i)
    for idx, indices, updated in zip(positions, groups, fit_many(points, groups)):
        if acceptable(updated, config):
            patches[idx] = indices, replace(updated, tiled=patches[idx][1].tiled)
    return patches


def merge_patches(points, patches, config, fit_many, normals, variation):
    """Merge only geometrically touching, similarly oriented, same-order fits."""
    if len(patches) < 2:
        return patches
    patches = sorted(patches, key=lambda item: tuple(np.round(item[1].origin, decimals=9)))
    contact = {}
    trees = {}
    active = np.ones(len(patches), dtype=bool)
    pieces = []
    for indices, fit in patches:
        xyz = points[indices]
        pieces.append((indices, fit, (xyz.min(axis=0), xyz.max(axis=0))))
    i = 0
    support_cos = np.cos(np.deg2rad(config.support_angle_deg))
    while i < len(pieces):
        if not active[i]:
            i += 1
            continue
        left, model, (lower, upper) = pieces[i]
        for j in range(i+1, len(pieces)):
            if not active[j]:
                continue
            right, other, (other_lower, other_upper) = pieces[j]
            if (model.tiled or other.tiled or model.role != other.role or model.model != other.model or
                    model.frame[:, 2] @ other.frame[:, 2] < 0.94 or
                    (abs(model.frame[2, 2]) >= support_cos) != (abs(other.frame[2, 2]) >= support_cos) or
                    np.any(np.maximum(lower, other_lower) - np.minimum(upper, other_upper) >
                           config.domain_resolution)):
                continue
            if (i, j) not in contact:
                pad = config.domain_resolution*1.5 + 1e-12
                pts_left = points[left]
                slab = np.all((pts_left >= other_lower - pad) & (pts_left <= other_upper + pad), axis=1)
                if not np.any(slab):
                    contact[i, j] = False
                else:
                    if j not in trees:
                        trees[j] = cKDTree(points[right])
                    separation, _ = trees[j].query(pts_left[slab], k=1, distance_upper_bound=pad)
                    contact[i, j] = bool(np.isfinite(separation).any())
            if not contact[i, j]:
                continue
            combined = np.union1d(left, right)
            merged, = fit_many(points, [combined])
            if model.frame[:, 2] @ merged.frame[:, 2] < 0:
                merged = flip_fit(merged)
            limits_hold = (merged.error.rmse_m <= config.plane_rmse and
                           merged.error.p95_error_m <= config.plane_p95)
            if merged.model == model.model and acceptable(merged, config) and (
                    merged.model != SurfaceModel.PLANE or limits_hold) and _normal_agreement(
                        points, combined, merged, normals, variation, config):
                merged = replace(merged, role=model.role,
                                 support_confidence=min(model.support_confidence, other.support_confidence))
                pieces[i] = combined, merged, (np.minimum(lower, other_lower), np.maximum(upper, other_upper))
                for k in range(i+1, len(pieces)):
                    if not contact.get((i, k), False):
                        contact.pop((i, k), None)
                active[j] = False
                break
        else:
            i += 1
    return [(indices, fit) for (indices, fit, _), keep in zip(pieces, active) if keep]


def _bounds(origin, frame, a, domain):
    # Bound the entire enclosing tangent rectangle using the polynomial's extrema.
    lo, hi = domain.observed_bounds
    world = frame[:, 2, None] * a[None, :]
    world[:, 1:3] += frame[:, :2]
    corners = [(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    extrema = []
    for row in world:
        _, ax, ay, xx, xy, yy = row
        candidates = list(corners)
        if abs(xx) > 1e-14:
            for y in (lo[1], hi[1]):
                x = -(ax + xy*y)/(2*xx)
                if lo[0] < x < hi[0]:
                    candidates.append((x, y))
        if abs(yy) > 1e-14:
            for x in (lo[0], hi[0]):
                y = -(ay + xy*x)/(2*yy)
                if lo[1] < y < hi[1]:
                    candidates.append((x, y))
        det = 4*xx*yy - xy*xy
        if abs(det) > 1e-20:
            stationary = ((xy*ay - 2*yy*ax)/det, (xy*ax - 2*xx*ay)/det)
            if np.all(lo <= stationary) and np.all(stationary <= hi):
                candidates.append(stationary)
        values = design(candidates) @ row
        extrema.append((values.min(), values.max()))
    return tuple(origin + np.array(extrema).T)


def _window_cap(points, fit, window, padding):
    if fit.model != SurfaceModel.QUADRIC:
        return False
    lo, hi = window
    xy = points[:, :2]
    if not np.any((xy <= lo[:2] + padding) | (xy >= hi[:2] - padding)):
        return False
    _, du, dv, a, b, c = fit.coefficients
    metric = np.eye(2) + np.outer((du, dv), (du, dv))
    curvature = np.array([[2*a, b], [b, 2*c]]) / np.sqrt(1 + du*du + dv*dv)
    return np.linalg.eigvalsh(curvature + .08*metric)[-1] < 0.


def orient_fits(points, normals, fits, config, evidence, center_z, window, ray_origins=None):
    xy_tree = cKDTree(points[:, :2]) if evidence is None and fits else None
    grounded = (grounded_points(points, max(config.region_radius, .12), center_z + .12)
                if xy_tree is not None else None)
    support_cos = np.cos(np.deg2rad(config.support_angle_deg))
    oriented = []
    for indices, fit in fits:
        if fit.frame[2, 2] < support_cos:
            role, confidence = SurfaceRole.WALL, 0.
        elif evidence is not None:
            patch_origins = (ray_origins[indices] if (ray_origins is not None and ray_origins.ndim == 2)
                             else ray_origins)
            role, confidence, _ = orient_from_rays(points[indices], fit.frame[:, 2], evidence, patch_origins)
        else:
            role, confidence, three_layer_top = orient_offline_geometry(points, normals, fit, indices, xy_tree)
            if (role == SurfaceRole.SUPPORT and not three_layer_top and not grounded[indices].any() and
                    not _window_cap(points[indices], fit, window, config.domain_resolution)):
                role, confidence = SurfaceRole.UNCERTAIN, 0.
        if role == SurfaceRole.CEILING:
            fit = flip_fit(fit)
        oriented.append((indices, replace(fit, role=role, support_confidence=confidence)))
    return oriented


def build_patches(points, fits, config, *, batch=None, spacing=None, ray_evidence=False,
                  previous_domains=None, current_domains=None):
    patches = []
    support_cos = np.cos(np.deg2rad(config.support_angle_deg))
    if not config.fit_vertical_walls:
        fits = [(indices, fit) for indices, fit in fits if abs(fit.frame[2, 2]) >= support_cos]
    charts = []
    for indices, fit in fits:
        axes = fit.frame[:, :2]
        charts.append(((points[indices]-fit.origin) @ axes, fit.origin @ axes))
    domains = make_domains(charts, config, batch=batch, previous=previous_domains, current=current_domains)
    for (indices, fit), domain in zip(fits, domains):
        nz = fit.frame[2, 2]
        if fit.role == SurfaceRole.UNCERTAIN:
            role = fit.role
        elif nz <= -support_cos:
            role = SurfaceRole.CEILING
        elif nz >= support_cos and domain.max_width >= config.min_support_width:
            role = (SurfaceRole.SUPPORT if fit.support_confidence >= config.min_support_confidence
                    else SurfaceRole.UNCERTAIN)
        elif config.fit_vertical_walls:
            role = SurfaceRole.WALL
        else:
            continue
        quadric = ImplicitQuadric.from_local(fit.origin, fit.frame, fit.coefficients)
        density = 1. if spacing is None else np.clip(.06/np.median(spacing[indices]), .3, 1.)
        patches.append(SurfacePatch(
            len(patches), role, fit.model, fit.origin.copy(), fit.frame.copy(), fit.coefficients.copy(), quadric,
            domain, replace(fit.error, covariance=fit.error.covariance.copy()), indices,
            _bounds(fit.origin, fit.frame, fit.coefficients, domain),
            support_confidence=fit.support_confidence if role in (SurfaceRole.SUPPORT, SurfaceRole.UNCERTAIN) else 0.,
            density_confidence=float(density),
            ray_verified=ray_evidence and role == SurfaceRole.SUPPORT,
        ))
    return patches

"""Radius-gated PCA, smooth region growing, and decoupled ray vs offline orientation."""

import numpy as np
from scipy.ndimage import label as grid_label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .types import SurfaceRole, VoxelState


def normals_python(points, config):
    size = len(points)
    if not size:
        return np.empty((0, 3)), np.empty(0)
    tree = cKDTree(points)
    k = config.max_neighbors
    radius = config.normal_radius
    distances, indices = tree.query(points, k=k+12, distance_upper_bound=radius + 1e-12)
    keys = np.rint(distances**2 * 1e12)
    cutoff = distances[:, k-1]
    ties = np.flatnonzero(np.isfinite(distances[:, -1]) & (keys[:, -1] == keys[:, k-1]))
    indices = np.take_along_axis(indices, np.lexsort((indices, keys), axis=1)[:, :k], axis=1)
    for idx, candidate in zip(ties, tree.query_ball_point(points[ties], cutoff[ties] + 1e-10)):
        candidate = np.asarray(candidate)
        delta = points[candidate] - points[idx]
        key = np.rint(np.einsum("ij,ij->i", delta, delta) * 1e12).astype(np.int64)
        indices[idx] = candidate[np.lexsort((candidate, key))[:k]]
    mask = indices != size
    count = mask.sum(axis=1)
    neighbors = points[np.minimum(indices, size-1)] - points[:, None, :]
    neighbors *= mask[..., None]
    mean = neighbors.sum(axis=1) / np.maximum(count[:, None], 1)
    centered = (neighbors - mean[:, None, :]) * mask[..., None]
    cov = np.einsum("nki,nkj->nij", centered, centered)
    eigenvalues, basis = np.linalg.eigh(cov)
    variation = np.maximum(eigenvalues[:, 0], 0) / np.maximum(eigenvalues.sum(axis=1), 1e-20)
    variation[(count < 6) | (eigenvalues[:, 1] < 3e-10)] = np.inf
    return np.ascontiguousarray(basis[:, :, 0]), variation


def regions_python(points, normals, variation, config):
    size = len(points)
    if not size:
        return np.empty(0, dtype=np.int32)
    pairs = cKDTree(points).query_pairs(config.region_radius + 1e-12, output_type="ndarray")
    i, j = pairs.T
    displacement = points[i] - points[j]
    ni, nj = normals[i], normals[j]
    allowed = (
        np.isfinite(variation[i]) & np.isfinite(variation[j]) &
        (np.abs(np.einsum("ij,ij->i", ni, nj)) >= np.cos(np.deg2rad(config.region_angle_deg)) - 1e-12) &
        (np.abs(np.einsum("ij,ij->i", displacement, ni)) <= config.region_plane_distance + 1e-12) &
        (np.abs(np.einsum("ij,ij->i", displacement, nj)) <= config.region_plane_distance + 1e-12)
    )
    i, j = i[allowed], j[allowed]
    interior = variation <= config.grow_variation + 1e-12
    both = interior[i] & interior[j]
    graph = coo_matrix((np.ones(np.count_nonzero(both), dtype=bool), (i[both], j[both])),
                       shape=(size, size)).tocsr()
    n_components, components = connected_components(graph, directed=False)
    seeds = np.flatnonzero(variation <= config.seed_variation + 1e-12)
    seeds = seeds[np.argsort(np.rint(variation[seeds]*1e12), kind="stable")]
    seeded, first = np.unique(components[seeds], return_index=True)
    seeded = seeded[np.argsort(first)]
    rank = np.full(n_components, size, dtype=np.int32)
    rank[seeded] = np.arange(len(seeded))
    labels = rank[components]
    for src, dst in ((i, j), (j, i)):
        fringe = interior[src] & ~interior[dst]
        np.minimum.at(labels, dst[fringe], labels[src[fringe]])
    labels[labels == size] = -1
    return labels


def group_indices(labels, minimum):
    if not np.any(labels >= 0):
        return []
    order = np.argsort(labels, kind="stable")
    cuts = np.flatnonzero(np.diff(labels[order])) + 1
    return [group for group in np.split(order, cuts)
            if len(group) >= minimum and labels[group[0]] >= 0]


def probe_points(points, plane):
    local = (points - plane.origin) @ plane.frame
    fractions = np.array([(u, v) for u in (.19, .5, .81) for v in (.19, .5, .81)])
    lower, upper = local[:, :2].min(axis=0), local[:, :2].max(axis=0)
    _, anchors = cKDTree(local[:, :2]).query(lower + fractions*(upper-lower))
    return np.unique(anchors)


def grounded_points(points, radius, ground_z):
    """O(N) 3D coarse-grid connected-component check to base ground elevation."""
    grounded = points[:, 2] <= ground_z
    if grounded.all() or not grounded.any():
        return grounded
    cell_size = radius / 1.5
    lo = points.min(axis=0)
    cells = np.floor((points - lo)/cell_size + 1e-10).astype(int)
    grid = np.zeros(cells.max(axis=0) + 1, dtype=bool)
    grid[tuple(cells.T)] = True
    labels, n_comp = grid_label(grid, structure=np.ones((3, 3, 3), dtype=bool))
    pt_labels = labels[tuple(cells.T)]
    keep = np.zeros(n_comp + 1, dtype=bool)
    keep[pt_labels[grounded]] = True
    return keep[pt_labels]


def orient_from_rays(surface, normal, evidence, ray_origins=None):
    """Primary real-robot orientation path using sensor line-of-sight and voxel evidence."""
    anchors = surface[probe_points(surface, type("P", (), {"origin": surface.mean(0), "frame": _quick_frame(normal)}))]
    offsets = np.linspace(.04, .14, 6)[:, None]*normal
    above_free = evidence.state_at(anchors[:, None] + offsets) == VoxelState.FREE
    below_free = evidence.state_at(anchors[:, None] - offsets) == VoxelState.FREE
    above, below = above_free.mean(), below_free.mean()

    if ray_origins is not None:
        los = ray_origins - surface
        norm = np.linalg.norm(los, axis=1)
        valid = norm > 1e-6
        if np.any(valid):
            sin_alpha = (los[valid] @ normal) / norm[valid]
            med = float(np.median(sin_alpha))
            # Direct grazing-safe line-of-sight orientation, cross-checked against opposite-side free rays.
            if med >= .025 and np.mean(sin_alpha > 0.) >= .85 and below == 0.:
                return SurfaceRole.SUPPORT, .95, False
            if med <= -.025 and np.mean(sin_alpha < 0.) >= .85 and above == 0.:
                return SurfaceRole.CEILING, 0., False

    if above >= .5 and below == 0.:
        return SurfaceRole.SUPPORT, .95, False
    near_underside = above == 0. and np.mean(below_free[:, :2].all(axis=1)) >= .8
    if (below >= .5 and above < .5) or near_underside:
        return SurfaceRole.CEILING, 0., False
    return SurfaceRole.UNCERTAIN, .2, False


def _quick_frame(normal):
    axis = np.array([1., 0., 0.]) if abs(normal[0]) < .85 else np.array([0., 1., 0.])
    u = axis - (axis @ normal)*normal
    u /= np.linalg.norm(u)
    return np.column_stack((u, np.cross(normal, u), normal))


def orient_offline_geometry(points, normals, fit, indices, xy_tree):
    """Isolated fallback for static viewpoint-free point clouds."""
    normal = fit.frame[:, 2]
    surface = points[indices]
    anchors = surface[probe_points(surface, fit)]
    required = max(2, (len(anchors)+2)//3)
    reach = .22*np.linalg.norm(normal[:2]) + .045
    neighborhoods = xy_tree.query_ball_point(anchors[:, :2], reach)
    owners = np.repeat(np.arange(len(anchors)), [len(nearby) for nearby in neighborhoods])
    nearby = np.concatenate(neighborhoods)
    delta = points[nearby] - anchors[owners]
    column = ((np.abs(normals[nearby, 2]) >= .7) & (np.sum(delta[:, :2]**2, axis=1) <= .045**2))
    if len(np.unique(owners[column & (delta[:, 2] <= -.04)])) < required:
        return SurfaceRole.SUPPORT, .70, False
    axial = delta @ normal
    tangent = delta - axial[:, None]*normal
    aligned = np.abs(normals[nearby] @ normal) >= np.cos(np.deg2rad(22))
    cylinder = (np.einsum("ij,ij->i", tangent, tangent) <= .045**2) & aligned
    paired_below = cylinder & (axial >= -.22) & (axial <= -.03)
    upper = np.bincount(owners[cylinder & (axial >= .03) & (axial <= .22)], minlength=len(anchors))
    lower = np.bincount(owners[paired_below], minlength=len(anchors))
    deepest = np.full(len(anchors), -np.inf)
    deepest[owners[paired_below]] = np.inf
    np.minimum.at(deepest, owners[paired_below], axial[paired_below])
    deep = np.zeros(len(anchors), dtype=bool)
    deep[owners[column & (delta[:, 2] <= deepest[owners] - .12)]] = True
    upper_pair = np.count_nonzero((upper >= 2) & (upper > lower)) >= required
    three_layer_top = np.count_nonzero((lower >= 2) & (lower > upper) & deep) >= required
    if upper_pair and not three_layer_top:
        return SurfaceRole.CEILING, 0., False
    if three_layer_top and not upper_pair:
        return SurfaceRole.SUPPORT, .70, True
    return SurfaceRole.UNCERTAIN, 0., False

"""Audits against independent synthetic truth, and inlier-only PCD metrics."""

from collections import Counter

import numpy as np
from scipy.ndimage import distance_transform_edt

from .scenes import xy_grid
from .topology import _indexed_roots
from .types import Relation, SurfaceModel, SurfaceRole

_ROLES = (SurfaceRole.SUPPORT, SurfaceRole.CEILING)


def _rmse(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None


def _p95(values):
    return float(np.quantile(values, .95)) if len(values) else None


def _truth_metrics(mapping, scene, spacing):
    lower, upper = mapping.window
    bounds = (lower[0], upper[0], lower[1], upper[1])
    xy = xy_grid(bounds, spacing)
    predicted = {role: np.zeros(len(xy), dtype=bool) for role in _ROLES}
    expected = {role: np.zeros(len(xy), dtype=bool) for role in _ROLES}
    ground_prediction, ceiling_prediction = np.full((2, len(xy)), np.inf)
    roots = list(_indexed_roots(mapping.index, xy, _ROLES))
    for patch, i, xyz in roots:
        role = patch.role
        valid = (xyz[:, 2] >= lower[2]) & (xyz[:, 2] <= upper[2])
        i, z = i[valid], xyz[valid, 2]
        predicted[role][i] = True
        minimum = ground_prediction if role == SurfaceRole.SUPPORT else ceiling_prediction
        np.minimum.at(minimum, i, z)
    heights, angles = [], []
    ground_truth, ceiling_truth = np.full((2, len(xy)), np.inf)
    truth_count, matched_count = 0, 0
    for truth in scene.truth:
        valid = truth.covered(xy)
        if not valid.any():
            continue
        pr, truth_xyz = np.flatnonzero(valid), truth.xyz(xy[valid])
        # Keep targets within the configured z crop as well as its XY window.
        inside = (truth_xyz[:, 2] >= lower[2]) & (truth_xyz[:, 2] <= upper[2])
        pr, truth_xyz = pr[inside], truth_xyz[inside]
        z_truth = np.full(len(xy), np.inf)
        z_truth[pr] = truth_xyz[:, 2]
        expected[truth.role][pr] = True
        minimum = ground_truth if truth.role == SurfaceRole.SUPPORT else ceiling_truth
        np.minimum(minimum, z_truth, out=minimum)
        err, angle = np.full((2, len(xy)), np.inf)
        for patch, i, xyz in roots:
            if truth.role != patch.role:
                continue
            discrepancy = np.abs(z_truth[i] - xyz[:, 2])
            better = (discrepancy <= .08) & (discrepancy < err[i])
            indices, hit = i[better], xyz[better]
            if len(indices):
                normal = patch.quadric.normal(hit)
                target = truth.normals(xy[indices])
                err[indices] = discrepancy[better]
                angle[indices] = np.rad2deg(np.arccos(np.clip(np.sum(normal*target, axis=1), -1., 1.)))
        valid_hits = np.isfinite(err)
        heights.extend(err[valid_hits])
        angles.extend(angle[valid_hits])
        truth_count += len(pr)
        matched_count += int(valid_hits.sum())
    result = {
        "support_domain_iou": float(np.count_nonzero(expected[SurfaceRole.SUPPORT] & predicted[SurfaceRole.SUPPORT]) /
                                    max(1, np.count_nonzero(expected[SurfaceRole.SUPPORT] | predicted[SurfaceRole.SUPPORT]))),
        "vertical_match_rate": matched_count/max(1, truth_count),
        "height_rmse_m": _rmse(heights),
        "height_p95_m": _p95(heights),
        "normal_rmse_deg": _rmse(angles),
        "normal_p95_deg": _p95(angles),
    }
    ceiling = np.isfinite(ground_truth) & np.isfinite(ceiling_truth)
    if np.any(ceiling):
        pair = ceiling & np.isfinite(ground_prediction) & np.isfinite(ceiling_prediction)
        pair &= ceiling_prediction > ground_prediction
        clearance = (ceiling_prediction[pair]-ground_prediction[pair]) - (ceiling_truth[pair]-ground_truth[pair])
        result.update(clearance_rmse_m=_rmse(clearance), clearance_p95_m=_p95(np.abs(clearance)),
                      clearance_match_rate=float(pair.sum()/ceiling.sum()))
    if scene.voids is not None:
        voids = scene.voids(xy)
        nx = len(np.unique(xy[:, 0]))
        inset = distance_transform_edt(voids.reshape(nx, -1)).ravel()*spacing
        core = voids & (inset >= .045)
        # A roof / rail can legitimately remain visible in a shadow over the ground.
        false_support = np.abs(ground_prediction) <= .05
        result.update(
            void_probe_count=int(core.sum()),
            void_false_support_rate=float(np.mean(false_support[core])) if core.any() else None,
            void_boundary_false_support_rate=float(np.mean(false_support[voids])) if voids.any() else None,
        )
    return result


def audit_map(mapping, scene, spacing=.03):
    if not len(mapping.points):
        return {"scene": scene.name, "patches": 0, "fitting_coverage": 0.}
    patches, points = mapping.patches, mapping.points
    residual = np.full(len(points), np.inf)
    for patch in patches:
        error = np.abs(patch.quadric.distance_gradient(points[patch.point_indices])[0])
        np.minimum.at(residual, patch.point_indices, error)
    observed = np.isfinite(residual)
    roles = Counter(p.role for p in patches)
    relations = Counter(edge.relation for edge in mapping.portals)
    support = [p for p in patches if p.role == SurfaceRole.SUPPORT]
    supported_points = Counter()
    for patch in support:
        if patch.layer_id >= 0:
            supported_points[patch.layer_id] += len(patch.point_indices)
    result = {
        "scene": scene.name,
        "input_kind": "synthetic_truth" if scene.truth else "pcd",
        "mapping_points": len(points),
        "patches": len(patches),
        "planes": sum(p.model == SurfaceModel.PLANE for p in patches),
        "quadrics": sum(p.model == SurfaceModel.QUADRIC for p in patches),
        "supports": roles[SurfaceRole.SUPPORT],
        "ceilings": roles[SurfaceRole.CEILING],
        "walls": roles[SurfaceRole.WALL],
        "uncertain": roles[SurfaceRole.UNCERTAIN],
        "samples_per_patch": int(observed.sum())/len(patches) if patches else None,
        "inlier_rmse_m": _rmse(residual[observed]),
        "inlier_p95_m": _p95(residual[observed]),
        "fitting_coverage": float(observed.mean()),
        "unfitted_raw_returns": len(mapping.unfitted_points),
        "layers": len(supported_points) if supported_points else None,
        "largest_support_layer_fraction": max(supported_points.values())/sum(supported_points.values())
        if supported_points else None,
        "continuous": relations[Relation.CONTINUOUS],
        "step": relations[Relation.STEP],
        "gap": relations[Relation.GAP],
        "overhead": relations[Relation.OVERHEAD],
        "max_gap_crest_m": max((edge.crest_height for edge in mapping.portals
                                if edge.relation == Relation.GAP), default=None),
    }
    if hasattr(mapping, "esdf"):
        result["esdf_obstacle_voxels"] = int(mapping.esdf.occupied.sum())
    if scene.truth:
        result.update(_truth_metrics(mapping, scene, spacing))
    return result

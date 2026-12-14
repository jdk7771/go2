"""Export bounded 3D geometry and rolling support grids from a 3d_ability map."""

import argparse
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, LSQBivariateSpline
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Delaunay, QhullError


def fit_spline(xy: np.ndarray, z: np.ndarray, knot_spacing: float) -> LSQBivariateSpline:
    """Fit a scattered-data cubic tensor spline with simple interior knots."""
    if not np.isfinite(knot_spacing) or knot_spacing <= 0:
        raise ValueError("knot spacing in metres must be positive")
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    # Uniformly distribute knots without a tiny final span at the boundary.
    spans = np.maximum(1, np.ceil((hi-lo) / knot_spacing).astype(int))
    if len(z) < (int(spans[0])+3) * (int(spans[1])+3):
        raise ValueError("insufficient observations for this spline knot spacing")
    knots = [np.linspace(a, b, n + 1)[1:-1] for a, b, n in zip(lo, hi, spans)]
    with warnings.catch_warnings():
        # FITPACK reports a rank-deficient tensor basis through a warning.
        warnings.simplefilter("error", UserWarning)
        try:
            return LSQBivariateSpline(*xy.T, z, *knots)
        except UserWarning as err:
            raise ValueError("spline fit is underdetermined on this support domain") from err


def validated_spline(xy: np.ndarray, z: np.ndarray, knot_spacing: float, error_limit: float):
    """Compare spline and observation interpolation on deterministic held-out points."""
    # At least 20 held-out residuals for the 95th-percentile comparison.
    if len(z) < 100:
        return None
    permutation = np.random.default_rng(0).permutation(len(z))
    check, train = np.split(permutation, [len(z)//5])
    try:
        candidate = fit_spline(xy[train], z[train], knot_spacing)
        baseline = LinearNDInterpolator(xy[train], z[train])(xy[check])
        covered = np.isfinite(baseline)
        if covered.sum() < 20:
            return None
        predicted = candidate.ev(*xy[check[covered]].T)
        error = np.percentile(abs(predicted - z[check[covered]]), 95)
        raw_error = np.percentile(abs(baseline[covered] - z[check[covered]]), 95)
        if np.isfinite(error) and error <= error_limit and error < raw_error:
            return fit_spline(xy, z, knot_spacing)
    except (ValueError, QhullError):
        pass
    return None


def export_patch(mapping, patch_id: int, output: Path, resolution: float,
                 max_edge: float, mu: float, height_model: str = "auto",
                 knot_spacing: float = .18) -> str:
    """Rasterize one patch in world XY. Lengths are in metres, mu is dimensionless."""
    if not np.isfinite([resolution, max_edge, mu]).all() or min(resolution, max_edge) <= 0 or mu < 0:
        raise ValueError("resolution and max-edge must be positive, mu must be nonnegative")
    if not np.isfinite(knot_spacing) or knot_spacing <= 0:
        raise ValueError("knot spacing must be positive")
    patches = {p.id: p for p in mapping.patches if mapping.index.is_support(p)}
    if patch_id not in patches:
        raise ValueError(f"no eligible support patch {patch_id}; available IDs: {sorted(patches)}")
    patch = patches[patch_id]
    points = mapping.points[patch.point_indices]
    xyz = np.unique(points, axis=0)
    xy, z = xyz[:, :2], xyz[:, 2]
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("selected patch contains multiple heights at identical world XY")
    mesh = Delaunay(xy)
    vertices = xy[mesh.simplices]
    edges = np.linalg.norm(vertices - np.roll(vertices, 1, axis=1), axis=2)
    reliable = edges.max(axis=1) <= max_edge

    # One invalid border around the observed footprint defines the outside margin.
    lower = np.floor(xy.min(axis=0) / resolution).astype(int) - 1
    upper = np.ceil(xy.max(axis=0) / resolution).astype(int) + 1
    x, y = [np.arange(lo, hi + 1) * resolution for lo, hi in zip(lower, upper)]
    xx, yy = np.meshgrid(x, y)
    query = np.column_stack((xx.ravel(), yy.ravel()))
    simplex = mesh.find_simplex(query)
    heights = LinearNDInterpolator(mesh, z)(query)
    observed = (simplex >= 0) & reliable[np.maximum(simplex, 0)] & np.isfinite(heights)
    hits = np.flatnonzero(observed)
    uv = patch.local(np.column_stack((query[hits], heights[hits])))[:, :2]
    observed[hits] &= patch.domain.contains(uv)
    # Keep observation coverage independent of the chosen local height model.
    hits = np.flatnonzero(observed)
    selected = height_model
    spline = None
    if selected == "auto":
        if (patch.model.value == "PLANE" and patch.error.p95_error_m <= mapping.config.plane_p95
                and patch.error.rmse_m <= mapping.config.plane_rmse):
            selected = "plane"
        else:
            spline = validated_spline(xy, z, knot_spacing, mapping.config.split_p95)
            selected = "spline" if spline is not None else "observed"
    if selected == "plane" and height_model == "auto":
        normal = patch.quadric.gradient(patch.origin)
        if abs(normal[2]) < 1e-8:
            raise ValueError("support plane is vertical in world XY")
        predicted = (patch.origin[2] - (patch.quadric.value(patch.origin) +
                     (query[hits] - patch.origin[:2]) @ normal[:2]) / normal[2])
    elif selected == "spline":
        if spline is None:
            spline = fit_spline(xy, z, knot_spacing)
        predicted = spline.ev(*query[hits].T)
    elif selected == "observed":
        predicted = heights[hits]
    else:
        raise ValueError(f"unknown height model: {height_model}")
    # Withhold contact wherever smoothing disagrees with local measurements.
    observed[hits] &= np.isfinite(predicted) & (abs(predicted - heights[hits]) <= mapping.config.split_p95)
    heights[hits] = predicted
    observed = observed.reshape(xx.shape)
    if not observed.any():
        raise ValueError("patch has no observed grid nodes at this resolution")
    nearest = distance_transform_edt(~observed, return_distances=False, return_indices=True)
    height = heights.reshape(xx.shape)[tuple(nearest)]

    # Each gradient component of a bilinear cell is affine along the other axis.
    # Its largest norm occurs at a corner. All four heights must be supported.
    hx = np.diff(height, axis=1) / resolution
    hy = np.diff(height, axis=0) / resolution
    slope = np.hypot(np.maximum(abs(hx[:-1]), abs(hx[1:])),
                     np.maximum(abs(hy[:, :-1]), abs(hy[:, 1:])))
    cell = (observed[:-1, :-1] & observed[1:, :-1] & observed[:-1, 1:] &
            observed[1:, 1:] & (slope <= mu + 1e-12))
    interior = np.zeros_like(observed)
    interior[1:-1, 1:-1] = cell[:-1, :-1] & cell[1:, :-1] & cell[:-1, 1:] & cell[1:, 1:]
    if not interior.any():
        raise ValueError("no supported rolling interior after edge, domain and friction checks")
    # Every rejected cell has four negative corner margins.
    margin = np.where(interior, distance_transform_edt(interior) - .5,
                      .5 - distance_transform_edt(~interior)) * resolution
    header = f"SUPPORT_GRID_V1 {len(x)} {len(y)} {x[0]:.17g} {y[0]:.17g} {resolution:.17g}"
    np.savetxt(output, np.column_stack((height.ravel(), margin.ravel())),
               fmt="%.17g", header=header, comments="")
    return selected


def export_map(mapping, directory: Path, resolution: float, max_edge: float, mu: float,
               height_model: str, knot_spacing: float) -> None:
    """Write grids, transitions and 3D evidence from the same point-cloud frame."""
    if directory.exists():
        raise FileExistsError(f"map destination already exists: {directory}")
    if (not np.isfinite([resolution, max_edge, mu, knot_spacing]).all()
            or min(resolution, max_edge, knot_spacing) <= 0 or mu < 0):
        raise ValueError("invalid grid resolution, edge length, friction or knot spacing")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        bundle = Path(tmp) / "map"
        bundle.mkdir()
        patches = []
        geometry = dict(points_m=mapping.points, point_counts=mapping.point_counts)
        for patch in mapping.patches:
            # Preserve the chart even if friction or sampling excludes the entire patch.
            domain = patch.domain
            key = f"patch_{patch.id}"
            geometry[f"{key}_indices"] = patch.point_indices
            geometry[f"{key}_distance_m"] = domain.signed_distance
            item = dict(id=patch.id, layer_id=patch.layer_id, role=patch.role.value,
                        origin_m=patch.origin.tolist(), bounds_m=np.asarray(patch.bounds).tolist(),
                        chart=dict(model=patch.model.value, frame=patch.frame.tolist(),
                                   coefficients=patch.coefficients.tolist(),
                                   origin_uv_m=domain.origin_uv.tolist(),
                                   bounds_uv_m=np.asarray(domain.observed_bounds).tolist(),
                                   resolution_m=domain.resolution,
                                   indices=f"{key}_indices", distance_m=f"{key}_distance_m"),
                        fit_rmse_m=patch.error.rmse_m, support_confidence=patch.support_confidence,
                        ray_verified=bool(patch.ray_verified))
            if mapping.index.is_support(patch):
                path = bundle / f"support-{patch.id}.grid"
                try:
                    item["height_model"] = export_patch(mapping, patch.id, path, resolution,
                                                        max_edge, mu, height_model, knot_spacing)
                    item["grid"] = path.name
                except (ValueError, QhullError) as err:
                    item["unavailable_reason"] = str(err)
            patches.append(item)
        portals = [dict(relation=e.relation.value, src_id=e.src_id, dst_id=e.dst_id,
                        src_m=e.src_point.tolist(), dst_m=e.dst_point.tolist(),
                        dz_m=e.delta_z, gap_m=e.gap_width, crest_m=e.crest_height,
                        clearance_m=[float(h) if np.isfinite(h) else None for h in e.ceiling_clearance])
                   for e in mapping.portals]
        np.savez_compressed(bundle / "geometry.npz", **geometry)
        voxels = mapping.voxels
        np.savez_compressed(bundle / "obstacles.npz", origin_m=voxels.origin,
                            resolution_m=voxels.resolution, occupied=voxels.occupied,
                            signed_distance_m=voxels.signed_distance, log_odds=voxels.log_odds)
        manifest = dict(format="support_map_v1", frame="world", units="m",
                        window_m=np.asarray(mapping.window).tolist(), grid_spacing_m=resolution,
                        max_edge_m=max_edge, mu=mu, knot_spacing_m=knot_spacing,
                        patches=patches, portals=portals, voxels="obstacles.npz",
                        geometry="geometry.npz")
        (bundle / "map.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
        bundle.rename(directory)


def main() -> None:
    """List support IDs or export a fixed patch from the specified world-frame scan."""
    from quadric_map import PiecewiseQuadricMap, read_cloud

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", type=Path)
    parser.add_argument("--center", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--viewpoint", type=float, nargs=3, metavar=("X", "Y", "Z"))
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--patch", type=int, help="export one support patch")
    target.add_argument("--map-dir", type=Path, help="write a new complete local map directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resolution", type=float, default=.04, help="grid spacing in metres")
    parser.add_argument("--max-edge", type=float, help="maximum observation triangle edge in metres")
    parser.add_argument("--mu", type=float, help="static slope threshold, dimensionless")
    parser.add_argument("--height-model", choices=("auto", "observed", "spline"), default="auto",
                        help="auto selects a plane, a validated local spline, or observed heights")
    parser.add_argument("--knot-spacing", type=float, default=.18, help="local spline knot spacing in metres")
    args = parser.parse_args()
    if args.patch is not None and any(v is None for v in (args.output, args.max_edge, args.mu)):
        parser.error("--patch requires --output, --max-edge and --mu")
    if args.map_dir is not None and (args.max_edge is None or args.mu is None):
        parser.error("--map-dir requires --max-edge and --mu")
    mapping = PiecewiseQuadricMap().build(read_cloud(args.cloud), center=args.center,
                                          viewpoints=args.viewpoint)
    if args.map_dir is not None:
        export_map(mapping, args.map_dir, args.resolution, args.max_edge, args.mu,
                   args.height_model, args.knot_spacing)
        return
    if args.patch is None:
        for patch in mapping.patches:
            if mapping.index.is_support(patch):
                print(f"patch={patch.id} layer={patch.layer_id} origin_m={patch.origin.tolist()}")
        return
    model = export_patch(mapping, args.patch, args.output, args.resolution, args.max_edge, args.mu,
                         args.height_model, args.knot_spacing)
    print(f"patch={args.patch} height_model={model} output={args.output}")


if __name__ == "__main__":
    main()

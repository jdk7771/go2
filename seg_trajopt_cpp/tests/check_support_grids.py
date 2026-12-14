"""Exercise the observed-surface exporter and the normal rolling solver entry point."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from quadric_map import PiecewiseQuadricMap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_support_grid import export_map, export_patch
from compare_stair_maps import stair_cloud
from scipy.interpolate import RegularGridInterpolator


def make_patch(directory: Path, name: str, slopes: tuple[float, float], offset: float,
               hole: bool = False) -> Path:
    """Generate measurements of a plane, optionally with a circular observation gap."""
    x, y = np.meshgrid(np.arange(-1.2, 1.201, .025), np.arange(-.8, .801, .025))
    keep = (x + .05)**2 + (y - .25)**2 > .16**2 if hole else np.ones_like(x, dtype=bool)
    z = slopes[0] * x + slopes[1] * y + offset
    points = np.column_stack((x[keep], y[keep], z[keep]))
    mapping = PiecewiseQuadricMap().build(points, center=(0., 0., .3))
    path = directory / name
    export_patch(mapping, 0, path, resolution=.04, max_edge=.08, mu=.3)
    return path


def check_curved_patch(directory: Path) -> None:
    """A broad, curved, noisy support should benefit from a local spline."""
    rng = np.random.default_rng(42)
    x, y = np.meshgrid(np.arange(-.9, .901, .025), np.arange(-.6, .601, .025))

    def surface(x, y):
        return .115*x*x + .035*x*y + .025*y*y

    z = surface(x, y) + rng.normal(0., .003, x.shape)
    mapping = PiecewiseQuadricMap().build(np.column_stack((x.ravel(), y.ravel(), z.ravel())),
                                          center=(0., 0., .25))
    patch = max((p for p in mapping.patches if mapping.index.is_support(p)), key=lambda p: len(p.point_indices))
    path = directory / "curved.grid"
    assert export_patch(mapping, patch.id, path, .025, .08, .35) == "spline"
    with path.open() as stream:
        _, nx, ny, x0, y0, res = stream.readline().split()
        grid = np.loadtxt(stream).reshape(int(ny), int(nx), 2)
    interp = RegularGridInterpolator((float(y0) + np.arange(int(ny))*float(res),
                                      float(x0) + np.arange(int(nx))*float(res)), grid)
    xy = rng.uniform([-.73, -.42], [.73, .42], (3000, 2))
    heights, margins = interp(xy[:, ::-1]).T
    assert np.all(margins > 0)
    assert np.percentile(abs(heights-surface(*xy.T)), 95) < .002


def check_stair_map(directory: Path) -> None:
    mapping = PiecewiseQuadricMap().build(stair_cloud(42), center=(0., 0., .25))
    bundle = directory / "stair-map"
    export_map(mapping, bundle, .02, .06, .35, "auto", .18)
    manifest = json.loads((bundle / "map.json").read_text())
    planes = [p for p in manifest["patches"] if p.get("height_model") == "plane"]
    assert len(planes) == 4
    assert all((bundle / p["grid"]).is_file() for p in planes)
    assert sum(p["role"] == "WALL" for p in manifest["patches"]) == 3
    assert any(e["relation"] == "STEP" for e in manifest["portals"])
    with np.load(bundle / manifest["geometry"]) as geometry:
        np.testing.assert_array_equal(geometry["points_m"], mapping.points)
        for item, patch in zip(manifest["patches"], mapping.patches, strict=True):
            chart = item["chart"]
            np.testing.assert_array_equal(geometry[chart["indices"]], patch.point_indices)
            np.testing.assert_array_equal(geometry[chart["distance_m"]], patch.domain.signed_distance)
            np.testing.assert_array_equal(chart["frame"], patch.frame)
            np.testing.assert_array_equal(chart["coefficients"], patch.coefficients)
    with np.load(bundle / manifest["voxels"]) as voxels:
        np.testing.assert_array_equal(voxels["occupied"], mapping.voxels.occupied)
        np.testing.assert_array_equal(voxels["log_odds"], mapping.voxels.log_odds)


def check(executable: Path, directory: Path) -> None:
    waypoints = np.linspace(-.8, .8, 17)
    np.savetxt(directory / "waypoints_segmented.txt",
               np.column_stack((waypoints, 0 * waypoints, np.ones_like(waypoints))), fmt="%.8g")
    left = make_patch(directory, "left.grid", (.12, .035), .09)
    right = make_patch(directory, "right.grid", (.09, -.04), .17)
    args = [executable, directory, directory / "result", "--support-grids", left, left, right]
    # Perturb away from grid knots, where the bilinear derivative is one-sided.
    (directory / "ipopt.opt").write_text(
        "derivative_test first-order\nderivative_test_tol 1e-3\n"
        "point_perturbation_radius 0.01237\noutput_file derivatives.log\nfile_print_level 6\n"
    )
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    subprocess.run(args, cwd=directory, env=env, check=True, stdout=subprocess.DEVNULL)
    assert "No errors detected by derivative checker" in (directory / "derivatives.log").read_text()
    trajectory = np.genfromtxt(directory / "result/final_trajectory.txt", names=True)
    np.testing.assert_allclose(trajectory["zl"], .12*trajectory["xl"] + .035*trajectory["yl"] + .09,
                               rtol=0, atol=1e-8)
    np.testing.assert_allclose(trajectory["zr"], .09*trajectory["xr"] - .04*trajectory["yr"] + .17,
                               rtol=0, atol=1e-8)

    hole = make_patch(directory, "hole.grid", (.12, .035), .09, hole=True)
    data = np.loadtxt(hole, skiprows=1)
    _, nx, ny, x0, y0, spacing = hole.read_text().splitlines()[0].split()
    j = round((.25-float(y0))/float(spacing))
    i = round((-.05-float(x0))/float(spacing))
    assert data[:, 1].reshape(int(ny), int(nx))[j, i] < 0

    # A full-width missing strip strictly between the nominal collocation nodes:
    # the polynomial may satisfy every sampled constraint while crossing the strip.
    grid = np.loadtxt(left, skiprows=1)
    header = left.read_text().splitlines()[0]
    _, nx, ny, x0, _, spacing = header.split()
    margin = grid[:, 1].reshape(int(ny), int(nx))
    xs = float(x0) + np.arange(int(nx)) * float(spacing)
    margin[:] = np.minimum(margin, np.abs(xs - .04) - .015)
    np.savetxt(directory / "strip.grid", grid, header=header, comments="")
    args[2], args[5] = directory / "strip-result", directory / "strip.grid"
    result = subprocess.run(args, cwd=directory, env=env, capture_output=True, text=True)
    assert result.returncode != 0 and not (args[2] / "final_trajectory.txt").exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        check_curved_patch(directory)
        check_stair_map(directory)
        check(parser.parse_args().executable.resolve(), directory)

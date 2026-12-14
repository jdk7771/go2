"""Compare map queries on a measured synthetic staircase with known tread geometry."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.spatial.distance import cdist
from scipy.interpolate import RegularGridInterpolator
from quadric_map import PiecewiseQuadricMap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_support_grid import export_patch, fit_spline


def stair_cloud(seed: int) -> np.ndarray:
    """Four 0.30 m treads, three 0.15 m risers, independent XYZ noise in metres."""
    rng = np.random.default_rng(seed)
    y = np.linspace(-.50, .50, 51)
    faces = []
    for k in range(4):
        x0 = -.60 + k*.30
        x, yy = np.meshgrid(np.linspace(x0, x0+.30, 16), y)
        faces.append(np.column_stack((x.ravel(), yy.ravel(), np.full(x.size, k*.15))))
        if k:
            z, yy = np.meshgrid(np.linspace((k-1)*.15, k*.15, 9), y)
            faces.append(np.column_stack((np.full(z.size, x0), yy.ravel(), z.ravel())))
    cloud = np.vstack(faces)
    return cloud + rng.normal(size=cloud.shape) * [.001, .001, .003]


def rbf_predictor(points: np.ndarray):
    """Repository Gaussian convention, new ridge fit to these measurements."""
    x, y = np.meshgrid(np.arange(-.64, .65, .08), np.arange(-.56, .57, .08))
    centers = np.column_stack((x.ravel(), y.ravel()))

    def basis(xy):
        return np.exp(-cdist(xy, centers, "sqeuclidean") / (2*.14**2))

    phi = basis(points[:, :2])
    ridge = 1e-4
    weights = np.linalg.solve(phi.T @ phi + ridge*np.eye(len(centers)), phi.T @ points[:, 2])
    return lambda xy: basis(xy) @ weights


def patch_prediction(mapping, model: str, xy: np.ndarray, directory: Path) -> np.ndarray:
    """Query exported support domains, abstaining at uncovered or ambiguous XY."""
    hits = np.zeros(len(xy), dtype=int)
    z = np.full(len(xy), np.nan)
    for patch in mapping.patches:
        if not mapping.index.is_support(patch):
            continue
        path = directory / f"{model}-{patch.id}.grid"
        export_patch(mapping, patch.id, path, resolution=.02, max_edge=.06, mu=.35,
                     height_model=model, knot_spacing=.18)
        with path.open() as stream:
            _, nx, ny, x0, y0, spacing = stream.readline().split()
            grid = np.loadtxt(stream).reshape(int(ny), int(nx), 2)
        x = float(x0) + float(spacing)*np.arange(int(nx))
        y = float(y0) + float(spacing)*np.arange(int(ny))
        interp = RegularGridInterpolator((y, x), grid, bounds_error=False, fill_value=np.nan)
        values = interp(xy[:, ::-1])
        supported = values[:, 1] > 0
        z[supported] = values[supported, 0]
        hits[supported] += 1
    return np.where(hits == 1, z, np.nan)


def run(seed: int, figure: Path | None) -> None:
    points = stair_cloud(seed)
    mapping = PiecewiseQuadricMap().build(points, center=(0, 0, .25))
    print("Support patches (ID, model, centre Z in metres):",
          [(p.id, p.model.value, round(float(p.origin[2]), 3))
           for p in mapping.patches if mapping.index.is_support(p)])
    # Independent queries. Offsetting x avoids evaluating a two-valued riser itself.
    xs, ys = np.linspace(-.5395, .5395, 1080), np.linspace(-.30, .30, 13)
    x, y = np.meshgrid(xs, ys)
    xy = np.column_stack((x.ravel(), y.ravel()))
    truth = .15 * np.searchsorted([-.3, 0., .3], xy[:, 0])
    edge_distance = np.min(abs(xy[:, :1] - np.array([-.3, 0., .3])), axis=1)
    spline = fit_spline(points[:, :2], points[:, 2], .18)
    result = {"Global Gaussian RBF": rbf_predictor(points)(xy),
              "Global cubic B-spline": spline.ev(*xy.T)}
    with tempfile.TemporaryDirectory() as tmp:
        for model in ("observed", "auto", "spline"):
            result["Patch " + model] = patch_prediction(mapping, model, xy, Path(tmp))

    print("model | interior coverage %, P95 mm | edge coverage %, P95 mm")
    for name, pred in result.items():
        fields = []
        for mask in [edge_distance >= .06, edge_distance <= .02]:
            valid = mask & np.isfinite(pred)
            err = np.percentile(abs(pred[valid]-truth[valid]), 95)*1000 if valid.any() else np.nan
            fields.append(f"{100*valid.sum()/mask.sum():.1f}, {err:.2f}")
        print(name, *fields, sep=" | ")
    if figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
        section = abs(points[:, 1]) < .013
        ax.scatter(points[section, 0], points[section, 2], s=6, color=".72", label="Point cloud", zorder=1)
        for name in ["Global Gaussian RBF", "Global cubic B-spline", "Patch auto", "Patch spline"]:
            ax.plot(xs, result[name].reshape(y.shape)[len(ys)//2], label=name,
                    linestyle="--" if name == "Patch spline" else "-", linewidth=1.8)
        ax.set(xlabel="World x (m)", ylabel="Height (m)", title="Stair cross-section at y = 0 m")
        ax.legend(fontsize=8, ncol=2)
        fig.savefig(figure, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    run(args.seed, args.figure)

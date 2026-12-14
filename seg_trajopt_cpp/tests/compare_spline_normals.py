"""Compare interpolation, least squares and gridded spline normals on a noisy slope."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import RectBivariateSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_support_grid import fit_spline


def surface(x, y):
    return .115*x*x + .035*x*y + .025*y*y


def normal(dx, dy):
    vectors = np.stack((-dx, -dy, np.ones_like(dx)), axis=-1)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def errors(model, x, y):
    """Return signed height error (mm) and unsigned normal error (degrees)."""
    if model.degrees == (1, 1):
        # FITPACK does not return derivatives for order-one splines.
        eps = 1e-7
        dx = (model.ev(x+eps, y) - model.ev(x-eps, y)) / (2*eps)
        dy = (model.ev(x, y+eps) - model.ev(x, y-eps)) / (2*eps)
    else:
        dx = model.ev(x, y, dx=1)
        dy = model.ev(x, y, dy=1)
    reference = normal(.23*x + .035*y, .035*x + .05*y)
    cosine = np.sum(normal(dx, dy)*reference, axis=-1)
    return (model.ev(x, y)-surface(x, y))*1000, np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


def run(seed: int, figure: Path | None) -> None:
    rng = np.random.default_rng(seed)
    x, y = np.linspace(-.9, .9, 73), np.linspace(-.6, .6, 49)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    z = surface(xx, yy) + rng.normal(0., .003, xx.shape)
    exact = RectBivariateSpline(x, y, z, s=0)
    smooth = fit_spline(np.column_stack((xx.ravel(), yy.ravel())), z.ravel(), .18)
    gx, gy = np.linspace(-.88, .88, 45), np.linspace(-.60, .60, 31)
    grid = RectBivariateSpline(gx, gy, smooth(gx, gy), kx=1, ky=1, s=0)
    models = {"Cubic interpolation": exact, "Cubic least squares": smooth, "Fit on 4 cm grid": grid}
    xy = rng.uniform([-.73, -.42], [.73, .42], size=(3000, 2))
    for name, model in models.items():
        h, theta = errors(model, *xy.T)
        print(f"{seed} {name}: P95 {np.percentile(abs(h), 95):.3f} mm, "
              f"{np.percentile(theta, 95):.3f} deg")
    if figure:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 5.5), constrained_layout=True)
        FigureCanvasAgg(fig)
        top, bottom = fig.subplots(2, 1, sharex=True)
        positions = np.linspace(-.73, .73, 1401)
        for (label, model), color in zip(models.items(), ["#ab4822", "#087b69", "#355ac0"]):
            h, theta = errors(model, positions, np.full_like(positions, .11))
            top.plot(positions, h, lw=1.5, label=label, color=color)
            bottom.plot(positions, theta, lw=1.5, color=color)
        for ax in (top, bottom):
            ax.grid(axis="y", lw=.65, color="#d7dce7")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(positions[0], positions[-1])
        top.set_ylabel("Height error (mm)")
        bottom.set_ylabel("Normal error (degrees)")
        bottom.set_xlabel("World x (m), section at y = 0.11 m")
        top.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
        fig.suptitle("Curved terrain with 25 mm point spacing and 3 mm vertical noise", fontsize=15)
        fig.savefig(figure, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    run(args.seed, args.figure)

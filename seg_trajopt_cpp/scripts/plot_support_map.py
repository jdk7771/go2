"""Render co-registered cloud, chart geometry and rolling support from a map bundle."""

import argparse
import json
from pathlib import Path

from matplotlib import cm, ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def chart_faces(patch: dict, geometry) -> np.ndarray:
    """Draw domain cells in the local chart, including near-vertical faces."""
    chart = patch["chart"]
    cells = np.argwhere(geometry[chart["distance_m"]] > 0.)
    offsets = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    uv = chart["origin_uv_m"] + (cells[:, None, :] + offsets) * chart["resolution_m"]
    uv = np.clip(uv, *chart["bounds_uv_m"])
    u, v = uv[..., 0], uv[..., 1]
    a, b, c, d, e, f = chart["coefficients"]
    w = a + b*u + c*v + d*u*u + e*u*v + f*v*v
    local = np.stack((u, v, w), axis=-1)
    return patch["origin_m"] + local @ np.asarray(chart["frame"]).T


def rolling_nodes(path: Path) -> np.ndarray:
    with path.open() as stream:
        _, nx, ny, x0, y0, spacing = stream.readline().split()
        grid = np.loadtxt(stream).reshape(int(ny), int(nx), 2)
    rows, cols = np.where(grid[:, :, 1] > 0.)
    return np.column_stack((float(x0) + cols*float(spacing), float(y0) + rows*float(spacing),
                            grid[rows, cols, 0]))


def plot(directory: Path, output: Path) -> None:
    manifest = json.loads((directory / "map.json").read_text(encoding="utf-8"))
    if "geometry" not in manifest:
        raise ValueError("Re-export this map with geometry.npz to compare the three layers.")
    patches = manifest["patches"]
    with np.load(directory / manifest["geometry"]) as geometry:
        points = geometry["points_m"]
        faces = [chart_faces(p, geometry) for p in patches]
    if not len(points):
        raise ValueError("The mapping window contains no points.")
    grids = [rolling_nodes(directory / p["grid"]) for p in patches if "grid" in p]
    fig = Figure(figsize=(15, 5.1), facecolor="white")
    FigureCanvasAgg(fig)
    axes = [fig.add_subplot(1, 3, i, projection="3d") for i in range(1, 4)]
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = np.maximum(hi-lo, .05)
    span[2] = max(span[2], .22*span[:2].max())
    center = (lo+hi)/2
    palette = cm.viridis
    low, high = lo[2], hi[2]

    def color(z):
        return palette((z-low) / max(high-low, 1e-6))

    axes[0].scatter(*points.T, s=1.5, c=color(points[:, 2]), depthshade=False, linewidths=0)
    if faces:
        cells = np.concatenate(faces)
        shades = color(cells[:, :, 2].mean(axis=1))
        axes[1].add_collection3d(Poly3DCollection(cells, facecolors=shades, edgecolors=shades,
                                                 linewidths=.2))
    if grids:
        nodes = np.vstack(grids)
        axes[2].scatter(*nodes.T, s=6, c=color(nodes[:, 2]), depthshade=False, linewidths=0)
    titles = [f"Voxel centroids  /  {len(points):,}", f"Bounded geometry  /  {len(patches)} patches",
              f"Rolling nodes  /  {len(grids)} grids"]
    for ax, title in zip(axes, titles):
        ax.set_proj_type("ortho")
        ax.view_init(elev=26, azim=-118)
        for setter, mid, extent in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center, span):
            setter(mid-extent*.52, mid+extent*.52)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((.965, .975, .99, 1.))
            axis.set_tick_params(labelsize=8, pad=0)
            axis.set_major_locator(ticker.MaxNLocator(4))
        ax.set_box_aspect(span.copy())
        ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        ax.set_title(title, fontsize=13, color="#233d57", pad=0)
    fig.subplots_adjust(left=.015, right=.96, bottom=.08, top=.94, wspace=.05)
    fig.savefig(output, dpi=145, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.directory, args.output)

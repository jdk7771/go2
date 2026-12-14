"""Plot world XY, wheel bottom heights and the single-wheel contact sequence."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def plot(plan, output):
    """Save a headless plot. Samples have no timestamps."""
    rows = plan["samples"]
    body = np.array([s["body"] for s in rows])
    feet = np.array([s["feet"] for s in rows])
    contact = np.array([s["contact"] for s in rows], dtype=bool)
    has_masks = "available" in rows[0]
    available = np.array([s.get("available", s["contact"]) for s in rows], dtype=bool)
    knots = [n for n in plan.get("contact_nodes", []) if n["swing"] >= 0]
    colors = ["#147a83", "#65a89d", "#b75425", "#e7a547"]
    ink = "#1c3049"
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    xy, height, schedule = fig.subplots(3, 1, gridspec_kw={"height_ratios": [2, 2, 1.4]})
    fig.suptitle("Four-wheel geometric reference   /   "+plan["interpolation"],
                 fontsize=15, color=ink, weight="bold")
    xy.plot(*body[:, :2].T, color=ink, label="Body", lw=2)
    height.plot(body[:, 2], lw=2, color=ink)
    for i, (name, color) in enumerate(zip(plan["wheels"], colors)):
        xy.plot(*feet[:, i, :2].T, color=color, lw=1.6, ls="--" if i >= 2 else "-", label=name)
        height.plot(feet[:, i, 2], lw=1.8, color=color)
        active = ~contact[:, i]
        bands = [(active, "#57adbe", "Wheel in swing", -.35)]
        if has_masks:
            bands.append((~available[:, i], "#b75425", "Ground contact unavailable", .02))
        for mask, shade, label, offset in bands:
            cuts = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
            schedule.broken_barh([(lo, hi-lo) for lo, hi in cuts], (i+offset, .33),
                                 facecolors=shade, label=label if i == 0 else None)
        height.scatter(np.where(active)[0], feet[active, i, 2], s=5, c=color)
    if knots:
        schedule.scatter([n["sample"] for n in knots], [n["swing"]-.18 for n in knots],
                         c=ink, s=15, label="Search node")
    schedule.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.), frameon=False)
    xy.set(xlabel="World x (m)", ylabel="World y (m)")
    xy.legend(ncol=5, loc="upper center", frameon=False)
    xy.margins(y=.32)
    height.set(ylabel="World z (m)", xlim=(0, len(rows)-1))
    schedule.set(yticks=range(4), yticklabels=plan["wheels"], ylim=(3.5, -.5),
                 ylabel="Contact", xlabel="Sample index (nonuniform, no time law)",
                 xlim=height.get_xlim())
    for axis in fig.axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(alpha=.15)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.route.read_text()), args.output)

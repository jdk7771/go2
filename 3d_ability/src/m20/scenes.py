"""Matched point clouds and MuJoCo box terrain for repeatable simulation."""

from dataclasses import dataclass

import numpy as np

from quadric_map.scenes import synthetic_scenes, xy_grid


@dataclass
class Scene:
    points: np.ndarray
    boxes: list
    start: tuple
    goal: tuple


def scene(name, *, tread_m: float | None = None):
    """World coordinates in m. Vary the middle tread of the two-riser scenes."""
    if tread_m is not None:
        if name not in ("stairs", "down") or not 0 < tread_m < 3.:
            raise ValueError("tread_m requires stairs or down and a length inside (0, 3) m")
    if name in ("stairs", "down", "multi_steps"):
        if name == "multi_steps":
            cuts, heights = [-1.5, -.76, -.02, .72, 1.5], [0., .13, .28, .42]
            start = -.85
        else:
            half = (.74 if tread_m is None else tread_m) / 2
            cuts, heights = [-1.5, -half, half, 1.5], [0., .13, .26]
            start = -.95 if name == "stairs" else .95
        boxes, parts = [], []
        for i, (lo, hi, h) in enumerate(zip(cuts, cuts[1:], heights)):
            xy = xy_grid((lo, hi, -1.5, 1.5), .03)
            parts.append(np.column_stack((xy, np.full(len(xy), h))))
            if i:
                yz = xy_grid((-1.5, 1.5, heights[i-1], h), .03)
                parts.append(np.column_stack((np.full(len(yz), lo), yz)))
                boxes.append(([(lo+hi)/2, 0., h/2], [(hi-lo)/2, 1.5, h/2]))
        pts = (next(s.points for s in synthetic_scenes() if s.name == name)
               if name == "multi_steps" else np.vstack(parts))
        return Scene(pts, boxes, (start, 0., 0.), (-start, 0., 0.))
    if name == "staggered_steps":
        # Left side (y >= 0) and right side (y < 0) have risers staggered by 15 cm in X (50 cm tread).
        cuts_l, cuts_r = [-1.5, -.35, .15, 1.5], [-1.5, -.20, .30, 1.5]
        heights = [0., .13, .26]
        boxes, parts = [], []
        for cuts, ylo, yhi in ((cuts_l, 0., 1.5), (cuts_r, -1.5, 0.)):
            for i, (lo, hi, h) in enumerate(zip(cuts, cuts[1:], heights)):
                xy = xy_grid((lo, hi, ylo, yhi), .03)
                parts.append(np.column_stack((xy, np.full(len(xy), h))))
                if i:
                    yz = xy_grid((ylo, yhi, heights[i-1], h), .03)
                    parts.append(np.column_stack((np.full(len(yz), lo), yz)))
                    boxes.append(([(lo+hi)/2, (ylo+yhi)/2, h/2], [(hi-lo)/2, (yhi-ylo)/2, h/2]))
        # Longitudinal divider risers along y=0 where left and right heights differ
        for lo, hi, h0, h1 in ((-.35, -.20, 0., .13), (.15, .30, .13, .26)):
            xz = xy_grid((lo, hi, h0, h1), .03)
            parts.append(np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1])))
        return Scene(np.vstack(parts), boxes, (-1.0, 0., 0.), (1.0, 0., 0.))
    floor = next(s for s in synthetic_scenes() if s.name == "flat_3m").points
    if name == "flat":
        return Scene(floor, [], (-.7, 0., 0.), (.7, 0., 0.))
    if name == "turn":
        return Scene(floor, [], (0., 0., 0.), (0., 0., np.pi/4))
    if name == "ridge":
        xy = xy_grid((-.02, .02, .20, .25), .01)
        points = np.vstack((floor, np.column_stack((xy, np.full(len(xy), .09)))))
        return Scene(points, [([0., .225, .045], [.02, .025, .045])],
                     (-.65, 0., 0.), (-.05, 0., 0.))
    raise ValueError(f"unknown scene {name}")


def trench(width: float) -> Scene:
    """Two solid slabs separated across the entire mapped width."""
    parts, boxes = [], []
    for lo, hi in ((-1.5, -width/2), (width/2, 1.5)):
        xy = xy_grid((lo, hi, -1.5, 1.5), .03)
        parts.append(np.c_[xy, np.zeros(len(xy))])
        boxes.append(([(lo+hi)/2, 0., -.2], [(hi-lo)/2, 1.5, .2]))
    return Scene(np.vstack(parts), boxes, (-.85, 0., 0.), (.85, 0., 0.))

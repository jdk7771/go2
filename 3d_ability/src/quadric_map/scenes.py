"""Deterministic 3 m benchmarks with independent analytical truth where available."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .io import read_pcd
from .types import SurfaceRole

_FULL = (-1.5, 1.5, -1.5, 1.5)
_SUPPORT, _CEILING = SurfaceRole.SUPPORT, SurfaceRole.CEILING


@dataclass(frozen=True)
class TruthSurface:
    bounds: tuple[float, float, float, float]
    role: SurfaceRole
    height: Callable
    slope: Callable
    mask: Callable | None = None

    def covered(self, xy):
        xmin, xmax, ymin, ymax = self.bounds
        x, y = xy.T
        inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        return inside if self.mask is None else inside & self.mask(xy)

    def xyz(self, xy):
        return np.column_stack((xy, self.height(*xy.T)))

    def normals(self, xy):
        dx, dy = self.slope(*xy.T)
        normal = np.column_stack((-dx, -dy, np.ones(len(xy))))
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        return -normal if self.role == _CEILING else normal


@dataclass(frozen=True)
class Scene:
    name: str
    points: np.ndarray
    center: tuple[float, float, float] = (0., 0., 0.)
    truth: tuple[TruthSurface, ...] = ()
    voids: Callable | None = None
    sensor_origins: np.ndarray | None = None


def xy_grid(bounds, spacing):
    xmin, xmax, ymin, ymax = bounds
    x = np.linspace(xmin, xmax, int(np.ceil((xmax-xmin)/spacing))+1)
    y = np.linspace(ymin, ymax, int(np.ceil((ymax-ymin)/spacing))+1)
    return np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)


def _plane(z=0., bounds=_FULL, *, dx=0., dy=0., role=_SUPPORT, mask=None):
    return TruthSurface(bounds, role, lambda x, y: z + dx*x + dy*y,
                        lambda x, y: (np.full_like(x, dx), np.full_like(y, dy)), mask)


def _wall(axis, fixed, span, zmin, zmax, spacing):
    samples = xy_grid((*span, 0., 1.), spacing)
    # Resample the vertical axis with its actual physical extent.
    horizontal = np.unique(samples[:, 0])
    middle = horizontal if callable(zmin) or callable(zmax) else np.array([0.])
    bottom = zmin(middle) if callable(zmin) else zmin
    top = zmax(middle) if callable(zmax) else zmax
    count = max(1, int(np.ceil(np.max(top-bottom)/spacing)))
    base = zmin(horizontal) if callable(zmin) else np.full(len(horizontal), zmin)
    end = zmax(horizontal) if callable(zmax) else np.full(len(horizontal), zmax)
    fraction = np.linspace(0., 1., count+1)
    heights = (base[:, None] + (end-base)[:, None]*fraction).ravel()
    points = np.full((len(heights), 3), fixed, dtype=float)
    points[:, 1-axis] = np.repeat(horizontal, count+1)
    points[:, 2] = heights
    return points


def _sides(bounds, bottom, top, spacing):
    a, b, c, d = bounds
    return [_wall(0, a, (c, d), bottom, top, spacing),
            _wall(0, b, (c, d), bottom, top, spacing),
            _wall(1, c, (a, b), bottom, top, spacing),
            _wall(1, d, (a, b), bottom, top, spacing)]


def _scene(name, truth, spacing, extras=(), voids=None):
    surfaces = []
    for face in truth:
        xy = xy_grid(face.bounds, spacing)
        surfaces.append(face.xyz(xy[face.covered(xy)]))
    return Scene(name, np.vstack((*surfaces, *extras)), truth=tuple(truth), voids=voids)


def _ray_blocked(points, sensors, lower, upper):
    blocked = np.ones(len(points), dtype=bool)
    for sensor in sensors:
        direction = points - sensor
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (lower-sensor)/direction, (upper-sensor)/direction
        parallel = direction == 0
        in_slab = (sensor >= lower) & (sensor <= upper)
        near = np.where(parallel, np.where(in_slab, -np.inf, np.inf), np.minimum(a, b)).max(axis=1)
        far = np.where(parallel, np.where(in_slab, np.inf, -np.inf), np.maximum(a, b)).min(axis=1)
        blocked &= np.maximum(near, 1e-7) < np.minimum(far, 1-1e-7)
    return blocked


def synthetic_scenes(spacing=0.03):
    floor = _plane()
    yield _scene("flat_3m", [floor], spacing)

    cuts = [-1.5, -0.76, -0.02, 0.72, 1.5]
    heights = [0., 0.13, 0.28, 0.42]
    stairs = [_plane(z, (a, b, -1.5, 1.5)) for a, b, z in zip(cuts, cuts[1:], heights)]
    risers = [_wall(0, x, (-1.5, 1.5), a, b, spacing)
              for x, a, b in zip(cuts[1:-1], heights, heights[1:])]
    yield _scene("multi_steps", stairs, spacing, risers)

    panel = (-0.74, 0.74, -0.61, 0.61)
    yield _scene("low_beam_042", [floor, _plane(.42, panel, role=_CEILING), _plane(.53, panel)],
                 spacing, _sides(panel, .42, .53, spacing))

    table = (-0.79, 0.79, -0.66, 0.66)
    legs = [(x-.047, x+.047, y-.047, y+.047) for x in (-.63, .63) for y in (-.49, .49)]
    table_parts = _sides(table, 1.10, 1.20, spacing)
    for leg in legs:
        table_parts.extend(_sides(leg, 0, 1.10, spacing))
    yield _scene("table_multilayer", [floor, _plane(1.10, table, role=_CEILING),
                                     _plane(1.20, table)], spacing, table_parts)

    panel = (-1.15, 1.15, -.56, .56)
    dy = np.tan(np.deg2rad(30))
    channel = [_wall(1, y, (-1.15, 1.15), 0, .76+dy*y, spacing) for y in (-.56, .56)]
    channel.extend(_wall(0, x, (-.56, .56), lambda t: .76+dy*t,
                         lambda t: .88+dy*t, spacing) for x in (-1.15, 1.15))
    yield _scene("tilted_channel_30deg", [floor, _plane(.76, panel, dy=dy, role=_CEILING),
                                          _plane(.88, panel, dy=dy)], spacing, channel)

    rail = (-.035, .035, -.72, -.23)
    left, right = (-1.5, -.08, -1.5, 1.5), (.08, 1.5, -1.5, 1.5)
    void = lambda xy: (np.abs(xy[:, 0]) < .08) & ~(
        (np.abs(xy[:, 0]) <= .035) & (xy[:, 1] >= -.72) & (xy[:, 1] <= -.23))
    yield _scene("gap_and_rail", [_plane(0, left), _plane(0, right), _plane(.12, rail)],
                 spacing, _sides(rail, -.10, .12, spacing), void)

    arch_bounds = (-1.5, 1.5, .19, 1.5)
    dome_bounds = (-1.5, 1.5, -1.5, -.12)
    arch = TruthSurface(arch_bounds, _SUPPORT, lambda x, y: .35-.145*x*x,
                        lambda x, y: (-.29*x, y*0))
    dome = TruthSurface(dome_bounds, _SUPPORT, lambda x, y: .57-.10*x*x-.19*(y+.82)**2,
                        lambda x, y: (-.20*x, -.38*(y+.82)))
    yield _scene("arched_ramp_and_dome", [arch, dome], spacing)

    box = (-.36, .19, -.47, .39)
    a, b, c, d = box
    sensors = np.array([[-1.43, -.8, .73], [-1.40, .73, .70]])
    lower, upper = np.array([a, c, 0.]), np.array([b, d, .65])

    def shadow(xy):
        return _ray_blocked(np.column_stack((xy, np.zeros(len(xy)))), sensors, lower, upper)

    visible = _plane(mask=lambda xy: ~shadow(xy))
    top = _plane(.65, box)
    observed = _scene("lidar_occluded_noisy", [visible, top], spacing, _sides(box, 0, .65, spacing))
    points = observed.points[~_ray_blocked(observed.points, sensors, lower, upper)]
    rng = np.random.default_rng(41)
    # Apply the noise along the ray of one of the origins that actually sees each return.
    ray_indices = _ray_blocked(points, sensors[:1], lower, upper).astype(int)
    ray = points - sensors[ray_indices]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    points = points + ray*rng.normal(0, .003, size=(len(points), 1))
    yield Scene(observed.name, points, truth=(visible, top), voids=shadow, sensor_origins=sensors)

    def notch_or_hole(xy):
        x, y = xy.T
        return ((x > .37) & (y > .37)) | ((x+.44)**2 + (y-.02)**2 < .22**2)
    yield _scene("l_shape_with_hole", [_plane(mask=lambda xy: ~notch_or_hole(xy))],
                 spacing, voids=notch_or_hole)

    wave = TruthSurface(_FULL, _SUPPORT, lambda x, y: .11*np.cos(3.2*x) + .03*y*y,
                        lambda x, y: (-.352*np.sin(3.2*x), .06*y))
    yield _scene("wavy_terrain", [wave], spacing)


def blind_beam_scene(spacing=.03, *, height=.42, floor_bounds=_FULL):
    floor = _plane(bounds=floor_bounds)
    underside = _plane(height, (-.74, .74, -.61, .61), role=_CEILING)
    return _scene(f"blind_beam_{round(height*100):03d}", [floor, underside], spacing)


def lone_beam_scene(height):
    return _scene(f"lone_beam_{round(height*100):03d}", [_plane(height, role=_CEILING)], .03)


def partially_observed_floor():
    floor = _scene("partially_observed_floor", [_plane()], .03)
    xy = floor.points[:, :2]
    # Vertical rays see the floor everywhere, with body-height coverage on the left.
    origins = np.column_stack((xy, np.where(xy[:, 0] <= 0., .75, .20)))
    return Scene(floor.name, floor.points, truth=floor.truth, sensor_origins=origins)


def sparse_slope_scene():
    slope = _plane(dx=np.tan(np.deg2rad(15)))
    return _scene("sparse_slope_15deg", [slope], .15)


def sample_scenes(directory):
    for path in sorted(Path(directory).glob("*.pcd")):
        points = read_pcd(path)
        xy = np.median(points[:, :2], axis=0)
        local = np.all(np.abs(points[:, :2] - xy) <= 1.5, axis=1)
        z = np.quantile(points[local, 2], .20)
        yield Scene(path.stem, points, (*xy, float(z)))

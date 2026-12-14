"""Observed tangent-plane masks, signed boundary EDT and contour rings."""

import numpy as np
from scipy.ndimage import binary_closing, distance_transform_edt

from .types import BoundedDomain


def contour_rings(occupied, origin, spacing, bounds):
    # Trace the 0.5 isocontour of the padded mask, keeping material on the left.
    # For checkerboard cells, connect each occupied corner to itself (4-connectivity).
    cases = (
        (), ((0, 3),), ((1, 0),), ((1, 3),),
        ((2, 1),), ((0, 3), (2, 1)), ((2, 0),), ((2, 3),),
        ((3, 2),), ((0, 2),), ((1, 0), (3, 2)), ((1, 2),),
        ((3, 1),), ((0, 1),), ((3, 0),), (),
    )
    codes = (occupied[:-1, :-1].astype(np.uint8) |
             (occupied[1:, :-1].astype(np.uint8) << 1) |
             (occupied[1:, 1:].astype(np.uint8) << 2) |
             (occupied[:-1, 1:].astype(np.uint8) << 3))
    stride = 2*occupied.shape[1]
    offset = (stride, 2*stride+1, stride+2, 1)
    i, j = np.nonzero((codes != 0) & (codes != 15))
    bases = (2*i*stride+2*j).tolist()
    successor = {
        base + offset[start]: base + offset[end]
        for base, code in zip(bases, codes[i, j].tolist()) for start, end in cases[code]
    }
    outer, holes = [], []
    while successor:
        start, end = successor.popitem()
        loop = [start]
        while end != start:
            loop.append(end)
            end = successor.pop(end)
        loop = np.column_stack(np.divmod(loop, stride))
        following = np.diff(loop, axis=0, append=loop[:1])
        previous = np.concatenate((following[-1:], following[:-1]))
        turn = previous[:, 0]*following[:, 1] != previous[:, 1]*following[:, 0]
        loop = np.clip(origin + loop[turn] * (spacing/2), *bounds)
        loop = loop[np.any(np.abs(np.diff(loop, axis=0, prepend=loop[-1:])) > 1e-12, axis=1)]
        if len(loop) < 3:
            continue
        closed = np.concatenate((loop, loop[:1]))
        area = np.sum(closed[:-1, 0]*closed[1:, 1] - closed[:-1, 1]*closed[1:, 0])
        (outer if area > 0 else holes).append(closed)
    return tuple(outer), tuple(holes)


def _rasterize(uv, spacing, phase):
    phase = np.remainder(phase, spacing)
    cells = np.floor((uv + phase)/spacing + 5e-10).astype(int)
    lower = cells.min(axis=0) - 2
    cells -= lower
    shape = tuple(cells.max(axis=0) + 3)
    occupied = np.zeros(shape, dtype=bool)
    occupied[tuple(cells.T)] = True
    return occupied, (lower + 0.5)*spacing - phase, (uv.min(axis=0), uv.max(axis=0))


def _signed_mask(occupied, config, edt):
    if config.close_domain:
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        closed = binary_closing(occupied, structure=cross)
        # Fill single-cell scan-line breaks only where observations bracket the cell.
        bracket = np.zeros_like(occupied)
        bracket[1:-1, 1:-1] = ((occupied[:-2, 1:-1] & occupied[2:, 1:-1]) |
                               (occupied[1:-1, :-2] & occupied[1:-1, 2:]))
        occupied |= closed & bracket
    signed = np.where(occupied, edt(occupied) - 0.5, 0.5 - edt(~occupied))*config.domain_resolution
    return occupied, signed


def make_domains(charts, config, edt=distance_transform_edt, batch=None, previous=None, current=None):
    if current is not None:
        keys = [(uv.tobytes(), phase.tobytes()) for uv, phase in charts]
        missing = [i for i, key in enumerate(keys) if key not in previous]
        computed = make_domains([charts[i] for i in missing], config, edt, batch)
        for key in keys:
            if key in previous:
                current[key] = previous[key]
        for i, domain in zip(missing, computed):
            domain.occupied.setflags(write=False)
            domain.signed_distance.setflags(write=False)
            domain.origin_uv.setflags(write=False)
            for array in (*domain.observed_bounds, *domain.contours):
                array.setflags(write=False)
            current[keys[i]] = domain
        return [current[key] for key in keys]
    spacing = config.domain_resolution
    rasters = [_rasterize(uv, spacing, phase) for uv, phase in charts]
    if not rasters:
        return []
    masks = [occupied for occupied, _, _ in rasters]
    fields = (batch(masks, config) if batch else [_signed_mask(mask, config, edt) for mask in masks])
    domains = []
    for (_, origin, bounds), (occupied, signed) in zip(rasters, fields):
        outer, holes = contour_rings(occupied, origin, spacing, bounds)
        domains.append(BoundedDomain(origin, spacing, occupied, signed, outer, holes, bounds))
    return domains


def make_domain(uv, config, edt=distance_transform_edt, *, phase=0.):
    domain, = make_domains([(uv, phase)], config, edt)
    return domain

"""Unified world-aligned 3D voxel field: log-odds ray evidence and obstacle ESDF."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .types import ThreeStateGrid, VoxelField, VoxelState


def grid_bounds(lower, upper, resolution, padding):
    first = np.floor((lower - padding)/resolution + 1e-10).astype(int)
    last = np.ceil((upper + padding)/resolution - 1e-10).astype(int)
    return first*resolution, tuple(last - first)


def _shift_log_odds(previous, corner, shape, h):
    odds = np.zeros(shape, dtype=np.float32)
    if previous is None or not previous.log_odds.size or abs(previous.resolution - h) > 1e-12:
        return odds
    offset = np.rint((corner - previous.corner)/h).astype(int)
    old_shape = np.asarray(previous.log_odds.shape)
    new_shape = np.asarray(shape)
    src_lo = np.maximum(0, offset)
    src_hi = np.minimum(old_shape, offset + new_shape)
    if np.all(src_lo < src_hi):
        dst_lo = src_lo - offset
        dst_hi = dst_lo + (src_hi - src_lo)
        odds[dst_lo[0]:dst_hi[0], dst_lo[1]:dst_hi[1], dst_lo[2]:dst_hi[2]] = (
            previous.log_odds[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1], src_lo[2]:src_hi[2]]
        )
    return odds


def _raycast_python(starts, ends, hits, free):
    delta = ends - starts
    step = np.sign(delta).astype(int)
    moving = step != 0
    shape = np.asarray(free.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = -starts/delta
        last = (shape - starts)/delta
        entry = np.maximum(0., np.max(np.where(moving, np.minimum(first, last), -np.inf), axis=1))
        exit = np.minimum(1., np.min(np.where(moving, np.maximum(first, last), np.inf), axis=1))
        parallel_inside = moving | ((starts >= 0) & (starts < shape))
        active = np.flatnonzero((entry < exit) & np.all(parallel_inside, axis=1))
        at_entry = starts + np.clip(entry, 0., 1.)[:, None]*delta
        cell = np.floor(np.clip(at_entry + 1e-9*step, 0, shape - 1)).astype(int)
        cell = np.where(moving, cell, hits)
        crossing = np.where(moving, (cell + (step > 0) - starts)/delta, np.inf)
        increments = np.where(moving, np.abs(1/delta), np.inf)
    while len(active):
        current = cell[active]
        active = active[(np.all((current >= 0) & (current < free.shape), axis=1) &
                         np.any(current != hits[active], axis=1))]
        np.add.at(free, tuple(cell[active].T), 1)
        next_crossing = np.min(crossing[active], axis=1)
        proceed = next_crossing < exit[active] - 1e-10
        active, next_crossing = active[proceed], next_crossing[proceed]
        advance = crossing[active] <= next_crossing[:, None] + 1e-10
        cell[active] += np.where(advance, step[active], 0)
        crossing[active] += np.where(advance, increments[active], 0)


def build_log_odds(points, viewpoints, lower, upper, config, *, raycast=_raycast_python, previous=None):
    h = config.esdf_resolution
    corner, shape = grid_bounds(lower, upper, h, config.esdf_padding)
    odds = _shift_log_odds(previous, corner, shape, h)
    if len(points):
        ends = (points - corner)/h
        if viewpoints is not None:
            starts = np.broadcast_to((viewpoints - corner)/h, ends.shape)
            # Fast AABB reject for rays whose endpoints both lie outside on the same side.
            keep = ~(((starts < 0.) & (ends < 0.)) | ((starts >= shape) & (ends >= shape))).any(axis=1)
            if np.any(keep):
                s_keep = np.ascontiguousarray(starts[keep])
                e_keep = np.ascontiguousarray(ends[keep])
                c_keep = np.clip(np.floor(e_keep + 1e-10), -1, shape).astype(np.int32)
                free = np.zeros(shape, dtype=np.int32)
                raycast(s_keep, e_keep, c_keep, free)
                if previous is None:
                    odds[:] = np.maximum(-.4*free, -2.)
                else:
                    np.clip(odds - .4*free, -2., 3.5, out=odds)
                hits = c_keep[np.all((c_keep >= 0) & (c_keep < shape), axis=1)]
            else:
                hits = np.empty((0, 3), dtype=np.int32)
        else:
            cells = np.floor(ends + 1e-10).astype(np.int32)
            hits = cells[np.all((cells >= 0) & (cells < shape), axis=1)]
        if len(hits):
            if previous is None:
                odds[tuple(hits.T)] = 0.
                np.add.at(odds, tuple(hits.T), .85)
                np.minimum(odds, 3.5, out=odds)
            else:
                # Hit returns in the new scan override same-scan free traversal and accumulate log-odds.
                unique_hits, counts = np.unique(hits, axis=0, return_counts=True)
                idx = tuple(unique_hits.T)
                odds[idx] = np.clip(np.maximum(odds[idx], 0.) + .85*counts, -2., 3.5)
    empty = np.zeros((0, 0, 0), dtype=bool)
    return VoxelField(corner + h/2, h, empty, np.empty((0, 0, 0)), odds)


def attach_esdf(field, obstacles, edt=distance_transform_edt):
    h = field.resolution
    corner = field.corner
    shape = field.log_odds.shape
    occupied = np.zeros(shape, dtype=bool)
    if len(obstacles):
        cells = np.floor((obstacles - corner)/h + 1e-10).astype(int)
        inside = np.all((cells >= 0) & (cells < shape), axis=1)
        occupied[tuple(cells[inside].T)] = True
    if not occupied.any():
        signed = np.full(shape, np.inf)
    elif occupied.all():
        signed = np.full(shape, -np.inf)
    else:
        signed = np.where(occupied, 0.5 - edt(occupied), edt(~occupied) - 0.5)*h
    return VoxelField(field.origin, h, occupied, signed, field.log_odds)


def make_occupancy(points, viewpoints, lower, upper, config, raycast=_raycast_python):
    return build_log_odds(points, viewpoints, lower, upper, config, raycast=raycast)

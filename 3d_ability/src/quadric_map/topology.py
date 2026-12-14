"""Bounded-surface spatial indexing, smooth seam blending and transition portals."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .types import Relation, SurfaceHit, SurfaceRole, TransitionPortal

_SEAM_HALO = .055


class XYIndex:
    def __init__(self, patches, tile_size, min_support_confidence=.65):
        self.size = tile_size
        self.min_support_confidence = min_support_confidence
        self.tiles = defaultdict(list)
        for patch in patches:
            halo = _SEAM_HALO if self.is_support(patch) else 0.
            bounds = np.array(patch.bounds)[:, :2] + np.array([[-halo], [halo]])
            lo, hi = np.floor(bounds / self.size).astype(int)
            for i in range(lo[0], hi[0]+1):
                for j in range(lo[1], hi[1]+1):
                    self.tiles[i, j].append(patch)

    def at(self, x, y):
        return self.tiles.get((int(np.floor(x/self.size)), int(np.floor(y/self.size))), ())

    def is_support(self, patch):
        return patch.role == SurfaceRole.SUPPORT and patch.support_confidence >= self.min_support_confidence


def _hole_rings(patch, width, area):
    return [ring for ring in patch.domain.hole_contours_uv
            if np.ptp(ring, axis=0).min() >= width and
            abs(np.sum(ring[:-1, 0]*ring[1:, 1] - ring[:-1, 1]*ring[1:, 0])) >= 2*area]


def _boundary_samples(patch, spacing, rings):
    samples, outgoing = [], []
    for ring in rings:
        segments = np.diff(ring, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        counts = np.maximum(1, np.ceil(lengths/spacing-1e-10).astype(int))
        start = np.repeat(ring[:-1], counts, axis=0)
        offsets = np.repeat(np.cumsum(counts)-counts, counts)
        fraction = (np.arange(len(start))-offsets+0.5)/np.repeat(counts, counts)
        samples.append(start + fraction[:, None]*np.repeat(segments, counts, axis=0))
        outgoing.append(np.repeat(segments[:, [1, 0]]*[1, -1]/lengths[:, None], counts, axis=0))
    uv, outgoing = np.concatenate(samples), np.concatenate(outgoing)
    at_boundary = patch.surface_points(uv)
    inward = patch.surface_points(uv - patch.domain.resolution*0.12*outgoing)
    outward = at_boundary[:, :2] - inward[:, :2]
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-12)
    return np.round(inward, 10), np.round(outward, 10)


def _vertical_samples(patch, xy, margin=-1e-12):
    """Return every bounded vertical root for a batch of world XY coordinates."""
    reference = np.column_stack((xy, np.full(len(xy), patch.origin[2])))
    q = patch.quadric
    a, b, c = q.A[2, 2], q.gradient(reference)[:, 2], q.value(reference)
    if abs(a) < 1e-10:
        valid = np.abs(b) >= 1e-12
        shifts = [np.divide(-c, b, out=np.zeros_like(c), where=valid)]
    else:
        discriminant = b*b - 4*a*c
        tolerance = 16*np.finfo(float).eps*(b*b + np.abs(4*a*c))
        valid = discriminant >= -tolerance
        root = -0.5*(b + np.copysign(np.sqrt(np.maximum(discriminant, 0)), b))
        shifts = [root/a, np.divide(c, root, out=root/a, where=np.abs(root) > 1e-18)]
    rows, samples = [], []
    for shift in shifts:
        xyz = reference.copy()
        xyz[:, 2] += shift
        inside = valid & (patch.domain.distance(patch.local(xyz)[:, :2]) >= margin)
        rows.append(np.flatnonzero(inside))
        samples.append(xyz[inside])
    return np.concatenate(rows), np.concatenate(samples)


def _nearest_to(points, center):
    return np.argmin(np.rint(np.sum((points-center)**2, axis=-1)*1e11))


def _continuous(a, b, boundary_a, boundary_b, match_a, match_b):
    for source, target, boundary in ((a, b, boundary_a), (b, a, boundary_b)):
        lo, hi = target.bounds
        xy = boundary[:, :2]
        boundary = boundary[np.all((xy >= lo[:2]-1e-10) & (xy <= hi[:2]+1e-10), axis=1)]
        if not len(boundary):
            continue
        rows, dst = _vertical_samples(target, boundary[:, :2])
        src = boundary[rows]
        keep = ((np.abs(src[:, 2] - dst[:, 2]) <= 0.025) &
                (np.sum(source.quadric.normal(src)*target.quadric.normal(dst), axis=1) >=
                 np.cos(np.deg2rad(18))))
        if np.any(keep):
            indices = np.flatnonzero(keep)
            middle = src[indices].mean(axis=0)
            index = indices[_nearest_to(src[indices], middle)]
            return (src[index], dst[index]) if source is a else (dst[index], src[index])
    src, dst = boundary_a[match_a], boundary_b[match_b]
    keep = ((np.linalg.norm(src[:, :2]-dst[:, :2], axis=1) < 0.03) &
            (np.abs(src[:, 2]-dst[:, 2]) <= 0.025) &
            (np.sum(a.quadric.normal(src)*b.quadric.normal(dst), axis=1) >= np.cos(np.deg2rad(18))))
    if np.any(keep):
        i = np.flatnonzero(keep)[0]
        return src[i], dst[i]
    return None


def _overhead(lower, upper, cache):
    lo = np.maximum(lower.bounds[0][:2], upper.bounds[0][:2])
    hi = np.minimum(lower.bounds[1][:2], upper.bounds[1][:2])
    margin = min(lower.domain.resolution, upper.domain.resolution)*0.55
    if np.any(hi-lo <= 2*margin) or upper.bounds[1][2] <= lower.bounds[0][2] + 0.025:
        return None
    first = min((lower, upper), key=lambda patch: patch.domain.occupied.size)
    if first.id not in cache:
        cells = np.argwhere(first.domain.signed_distance >= margin)
        if not len(cells):
            cells = np.argwhere(first.domain.occupied)
        uv = first.domain.origin_uv + first.domain.resolution*cells
        cache[first.id] = first.surface_points(uv)
    points = cache[first.id]
    points = points[np.all((points[:, :2] >= lo) & (points[:, :2] <= hi), axis=1)]
    if not len(points):
        return None
    second = upper if first is lower else lower
    rows, hits = _vertical_samples(second, points[:, :2], margin)
    low, high = (points[rows], hits) if first is lower else (hits, points[rows])
    valid = high[:, 2] - low[:, 2] > 0.025
    if np.count_nonzero(valid) < 2:
        return None
    low, high = low[valid], high[valid]
    at = _nearest_to(low[:, :2], (lo+hi)/2)
    return low[at], high[at]


def indexed_roots(index, xy, roles):
    """Evaluate bounded roots in batches sharing the same spatial-index buckets."""
    tiles = np.floor(xy/index.size).astype(int)
    order = np.lexsort(tiles.T)
    cuts = np.flatnonzero(np.any(np.diff(tiles[order], axis=0), axis=1)) + 1
    per_patch = defaultdict(list)
    for rows in np.split(order, cuts):
        if len(rows):
            for patch in index.tiles.get(tuple(tiles[rows[0]]), ()):
                if patch.role in roles:
                    per_patch[patch.id].append((patch, rows))
    for batches in per_patch.values():
        patch = batches[0][0]
        rows = np.concatenate([batch[1] for batch in batches])
        lo, hi = patch.bounds
        rows = rows[np.all((xy[rows] >= lo[:2]-1e-10) & (xy[rows] <= hi[:2]+1e-10), axis=1)]
        if len(rows):
            matched, hits = _vertical_samples(patch, xy[rows])
            yield patch, rows[matched], hits


_indexed_roots = indexed_roots


def clearance_at(index, x, y, base_z, *, above_epsilon=0.02):
    distances = (
        hit.point[2] - base_z for patch in index.at(x, y)
        if patch.bounds[1][2] > base_z + above_epsilon
        for hit in patch.vertical_hits(x, y) if hit.point[2] > base_z + above_epsilon
    )
    return min(distances, default=float("inf"))


def _append(a, b, relation, src, dst, crest=0., clearances=(float("inf"), float("inf"))):
    dz = float(dst[2] - src[2])
    gap = float(np.linalg.norm(dst[:2]-src[:2]))
    portal = TransitionPortal(relation, a.id, b.id, src, dst, dz, gap, crest, clearances)
    a.neighbors.append(portal)
    if relation != Relation.OVERHEAD and a is not b:
        b.neighbors.append(TransitionPortal(
            relation, b.id, a.id, dst, src, -dz, gap, crest, clearances[::-1]
        ))


def _candidate_pairs(patches):
    faces = [p for p in patches if p.role != SurfaceRole.WALL]
    if len(faces) < 2:
        return []
    bounds = np.asarray([p.bounds for p in faces])
    lo, hi = bounds[:, 0, :2], bounds[:, 1, :2]
    left, right = np.triu_indices(len(faces), 1)
    gap = np.maximum(lo[left], lo[right]) - np.minimum(hi[left], hi[right])
    nearby = (gap <= .32 + 1e-10).all(axis=1)
    return [(faces[i].id, faces[j].id) for i, j in zip(left[nearby], right[nearby])]


def _boundary_index(borders):
    sizes = np.array([len(border) for border, _ in borders.values()])
    points = np.concatenate([border[:, :2] for border, _ in borders.values()])
    owners = np.repeat(list(borders), sizes)
    offsets = np.r_[0, np.cumsum(sizes[:-1])]
    local = np.arange(len(points)) - np.repeat(offsets, sizes)
    return cKDTree(points), owners, local


def _boundary_pairs(owners, local, patch_count, a, b, wanted=None):
    keep = owners[a] < owners[b]
    a, b = a[keep], b[keep]
    keys = owners[a]*patch_count + owners[b]
    if wanted is not None:
        keep = np.isin(keys, wanted)
        a, b, keys = a[keep], b[keep], keys[keep]
    order = np.argsort(keys, kind="stable")
    keys, pairs = keys[order], np.column_stack((local[a[order]], local[b[order]]))
    groups, starts = np.unique(keys, return_index=True)
    return {divmod(int(key), patch_count): group for key, group in
            zip(groups, np.split(pairs, starts[1:]))}


def _transition_candidates(src, out_src, dst, out_dst, pairs, domain_resolution, same):
    src_ids, dst_ids = pairs.T
    if not len(src_ids):
        return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=bool)
    offset = dst[dst_ids, :2] - src[src_ids, :2]
    gap = np.linalg.norm(offset, axis=1)
    src_normal, dst_normal = out_src[src_ids], out_dst[dst_ids]
    direction = offset/np.maximum(gap[:, None], 1e-12)
    outward_s = np.sum(src_normal*direction, axis=1)
    outward_d = np.sum(dst_normal*direction, axis=1)
    facing = (outward_s > 0.35) & (outward_d < -0.35)
    opposing = np.sum(src_normal*dst_normal, axis=1) < -0.80
    lateral = np.abs(src_normal[:, 0]*offset[:, 1] - src_normal[:, 1]*offset[:, 0])
    near_seam = opposing & (gap <= domain_resolution*2.1) & (lateral <= domain_resolution)
    dz = np.abs(src[src_ids, 2] - dst[dst_ids, 2])
    step = (dz > 0.025) & (dz <= 0.40) & (gap <= 0.18) & (facing | near_seam) & (not same)
    span = (dz <= 0.08) & (gap >= 0.03) & (gap <= 0.32) & facing & opposing & ~step
    keep = step | span
    take = np.flatnonzero(keep)
    order = take[np.lexsort((dst_ids[take], np.rint(gap[take]*1e10), src_ids[take]))]
    unique = order[np.unique(src_ids[order], return_index=True)[1]]
    return src_ids[unique], dst_ids[unique], step[unique]


def _append_transitions(patches, candidates, index, points, config):
    if not candidates:
        return
    source_ids, target_ids, sources, targets, steps = zip(*candidates)
    pairs = np.repeat(np.column_stack((source_ids, target_ids)), [len(src) for src in sources], axis=0)
    p0, p1, step = (np.concatenate(batches) for batches in (sources, targets, steps))
    fraction = np.array([.25, .50, .75])[None, :, None]
    samples = p0[:, None, :] + fraction*(p1-p0)[:, None, :]
    gap_probes = samples[~step].reshape(-1, 3)
    probes = np.concatenate((gap_probes, p0, p1))
    midpoint_free = np.ones(len(gap_probes), dtype=bool)
    clearance = np.full(2*len(p0), np.inf)
    for patch, rows, hits in indexed_roots(index, probes[:, :2], (SurfaceRole.SUPPORT, SurfaceRole.CEILING)):
        dz = hits[:, 2] - probes[rows, 2]
        middle = rows < len(gap_probes)
        if patch.role == SurfaceRole.SUPPORT:
            midpoint_free[rows[middle & (np.abs(dz) <= .025)]] = False
        overhead = ~middle & (dz > .02)
        np.minimum.at(clearance, rows[overhead]-len(gap_probes), dz[overhead])
    keep = step.copy()
    keep[~step] = midpoint_free.reshape(-1, 3).all(axis=1)
    valid = np.flatnonzero(keep)
    if not len(valid):
        return
    cells = np.floor((p0[valid, :2] + p1[valid, :2])/(2*config.portal_cluster_size)).astype(int)
    key = np.column_stack((pairs[valid], step[valid], cells))
    gap = np.linalg.norm(p1[valid, :2]-p0[valid, :2], axis=1)
    headroom = clearance.reshape(2, -1)
    worst_headroom = headroom[:, valid].min(axis=0)
    order = np.lexsort((valid, -np.round(worst_headroom, 10), np.round(gap, 10), *key.T[::-1]))
    change = np.r_[True, np.any(np.diff(key[order], axis=0), axis=1)]
    chosen = np.sort(valid[order[change]])
    samples = samples[chosen].reshape(-1, 3)
    near = cKDTree(points[:, :2]).query_ball_point(samples[:, :2], 0.045)
    ids = np.concatenate(near).astype(int)
    crest = np.zeros(len(chosen))
    if len(ids):
        portals = np.repeat(np.arange(len(samples))//3, [len(group) for group in near])
        endpoints = np.maximum(p0[chosen, 2], p1[chosen, 2])
        rise = points[ids, 2] - endpoints[portals]
        valid = (rise > 0) & (rise <= .4)
        np.maximum.at(crest, portals[valid], rise[valid])
    for i, rise in zip(chosen, crest):
        a, b = pairs[i]
        _append(patches[a], patches[b], Relation.STEP if step[i] else Relation.GAP,
                p0[i], p1[i], float(rise), tuple(map(float, headroom[:, i])))


def build_topology(patches, index, points, config):
    supports = [p for p in patches if index.is_support(p)]
    if not supports:
        return
    parent = list(range(len(patches)))

    def root(patch_id):
        while parent[patch_id] != patch_id:
            parent[patch_id] = parent[parent[patch_id]]
            patch_id = parent[patch_id]
        return patch_id

    holes = {p.id: _hole_rings(p, config.min_portal_hole_width, config.min_portal_hole_area)
             for p in supports}
    nearby = {}
    if len(supports) > 1:
        borders = {}
        for patch in supports:
            h = patch.domain.resolution
            rings = (*patch.domain.outer_contours_uv, *_hole_rings(patch, 1.5*h, 3*h**2))
            borders[patch.id] = _boundary_samples(patch, config.portal_spacing, rings)
        boundary_tree, owners, local = _boundary_index(borders)
        a, b = boundary_tree.query_pairs(.03, output_type="ndarray").T
        nearby = _boundary_pairs(owners, local, len(patches), a, b)
    probe_cache = {}
    remaining = []
    candidates = []
    for i, j in _candidate_pairs(patches):
        a, b = patches[i], patches[j]
        low_a, high_a = a.bounds
        low_b, high_b = b.bounds
        separation = np.maximum(low_a[:2], low_b[:2]) - np.minimum(high_a[:2], high_b[:2])
        both_support = index.is_support(a) and index.is_support(b)
        similar_height = max(low_a[2], low_b[2])-min(high_a[2], high_b[2]) <= 0.4
        if both_support and similar_height and np.all(separation <= .03 + 1e-10):
            src, _ = borders[i]
            dst, _ = borders[j]
            left, right = nearby.get((i, j), np.empty((0, 2), dtype=int)).T
            gap2 = np.sum((src[left, :2] - dst[right, :2])**2, axis=1)
            matches = np.flatnonzero(gap2 < .03**2)
            order = matches[np.lexsort((right[matches], np.rint(gap2[matches]*1e11), left[matches]))]
            first = order[np.unique(left[order], return_index=True)[1]]
            if len(first) or np.all(separation <= 0):
                seam = _continuous(a, b, src, dst, left[first], right[first])
                if seam is not None:
                    _append(a, b, Relation.CONTINUOUS, *seam)
                    ra, rb = root(i), root(j)
                    parent[max(ra, rb)] = min(ra, rb)
                    continue
        remaining.append((a, b, both_support and similar_height, np.all(separation < 0.)))
    transitions = []
    for a, b, can_transition, xy_overlap in remaining:
        if a.role == b.role == SurfaceRole.SUPPORT and root(a.id) == root(b.id):
            continue
        if xy_overlap:
            for lower, upper in ((a, b), (b, a)):
                if index.is_support(lower):
                    pair = _overhead(lower, upper, probe_cache)
                    if pair is not None:
                        _append(lower, upper, Relation.OVERHEAD, *pair)
        if can_transition:
            transitions.append((a, b))
    if transitions:
        wanted = [a.id*len(patches) + b.id for a, b in transitions]
        sources = np.flatnonzero(np.isin(owners, [a.id for a, _ in transitions]))
        near = boundary_tree.query_ball_point(boundary_tree.data[sources], .32, return_sorted=False)
        a = np.repeat(sources, [len(ids) for ids in near])
        b = np.concatenate(near).astype(int)
        crossings = _boundary_pairs(owners, local, len(patches), a, b, wanted)
        for src, dst in transitions:
            if (src.id, dst.id) in crossings:
                s_pts, out_s = borders[src.id]
                d_pts, out_d = borders[dst.id]
                left, right, step = _transition_candidates(
                    s_pts, out_s, d_pts, out_d, crossings[src.id, dst.id], config.domain_resolution, False
                )
                if len(left):
                    candidates.append((src.id, dst.id, s_pts[left], d_pts[right], step))
    for patch in supports:
        for ring in holes[patch.id]:
            border, outward = _boundary_samples(patch, config.portal_spacing, (ring,))
            pairs = cKDTree(border[:, :2]).query_pairs(.32, output_type="ndarray")
            left, right, step = _transition_candidates(
                border, outward, border, outward, pairs, config.domain_resolution, True
            )
            if len(left):
                candidates.append((patch.id, patch.id, border[left], border[right], step))
    _append_transitions(patches, candidates, index, points, config)

    layers = {}
    for patch in supports:
        patch.layer_id = layers.setdefault(root(patch.id), len(layers))


def ray_support(patch, confidence):
    return patch.ray_verified and patch.support_confidence >= confidence


def support_hits(index, x, y, *, verified_confidence=None):
    by_layer = defaultdict(list)
    fringe = []
    for patch in index.at(x, y):
        if not index.is_support(patch):
            continue
        if verified_confidence is not None and not ray_support(patch, verified_confidence):
            continue
        for hit in patch.vertical_hits(x, y, slack=_SEAM_HALO):
            if hit.normal[2] <= 0:
                continue
            if hit.margin >= -1e-12:
                by_layer[hit.layer_id].append(hit)
            else:
                fringe.append(hit)
    # Any patch in the same continuous layer contributes smoothly across the narrow seam halo
    # wherever that layer already has an in-domain observation.
    for hit in fringe:
        if hit.layer_id in by_layer:
            by_layer[hit.layer_id].append(hit)
    distinct = []
    for hits in by_layer.values():
        hits.sort(key=lambda hit: (hit.point[2], hit.patch_id))
        group = []
        for hit in hits:
            if group and hit.point[2] - group[0].point[2] > .15:
                if any(item.margin >= -1e-12 for item in group):
                    distinct.append(_blend_supports(group))
                group = []
            group.append(hit)
        if any(item.margin >= -1e-12 for item in group):
            distinct.append(_blend_supports(group))
    return sorted(distinct, key=lambda hit: (hit.point[2], hit.patch_id))


def _blend_supports(hits):
    if len(hits) == 1:
        return hits[0]
    anchor = max(hits, key=lambda hit: (hit.margin, -hit.patch_id))
    s = np.clip([(hit.margin + _SEAM_HALO)/.15 for hit in hits], 0., 1.)
    weights = s*s*(3 - 2*s)
    point = np.average([hit.point for hit in hits], axis=0, weights=weights)
    normal = weights @ np.asarray([hit.normal for hit in hits])
    normal /= np.linalg.norm(normal)
    return SurfaceHit(anchor.patch_id, anchor.layer_id, point, normal, anchor.margin)


def support_hits_batch(index, xy, *, verified_confidence=None, slack=_SEAM_HALO):
    """Batched equivalent of [support_hits(index, x, y) for x, y in xy]."""
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    if not n:
        return []
    tiles = np.floor(xy/index.size).astype(int)
    order = np.lexsort(tiles.T)
    cuts = np.flatnonzero(np.any(np.diff(tiles[order], axis=0), axis=1)) + 1
    per_patch = defaultdict(list)
    for rows in np.split(order, cuts):
        if len(rows):
            for patch in index.tiles.get(tuple(tiles[rows[0]]), ()):
                if index.is_support(patch) and (verified_confidence is None or ray_support(patch, verified_confidence)):
                    per_patch[patch.id].append((patch, rows))

    by_row_layer = [defaultdict(list) for _ in range(n)]
    fringe_by_row = [[] for _ in range(n)]
    for batches in per_patch.values():
        patch = batches[0][0]
        rows = np.concatenate([b[1] for b in batches])
        lo, hi = patch.bounds
        z_pad = max(slack, 0.12) if slack > 0. else 0.
        rows = rows[np.all((xy[rows] >= lo[:2] - slack - 1e-10) & (xy[rows] <= hi[:2] + slack + 1e-10), axis=1)]
        if not len(rows):
            continue
        matched, hits = _vertical_samples(patch, xy[rows], margin=-slack - 1e-12)
        if not len(matched):
            continue
        valid_z = (hits[:, 2] >= lo[2] - z_pad - 1e-10) & (hits[:, 2] <= hi[2] + z_pad + 1e-10)
        matched, hits = matched[valid_z], hits[valid_z]
        if not len(matched):
            continue
        normals = patch.quadric.normal(hits)
        up = normals[:, 2] > 0.
        matched, hits, normals = matched[up], hits[up], normals[up]
        if not len(matched):
            continue
        margins = patch.domain.distance(patch.local(hits)[:, :2])
        actual_rows = rows[matched]
        pid, lid = patch.id, patch.layer_id
        for r, pt, nrm, m in zip(actual_rows.tolist(), hits, normals, margins.tolist()):
            sh = SurfaceHit(pid, lid, pt, nrm, float(m))
            if m >= -1e-12:
                by_row_layer[r][lid].append(sh)
            else:
                fringe_by_row[r].append(sh)

    results = []
    for r in range(n):
        by_layer = by_row_layer[r]
        if not by_layer:
            results.append([])
            continue
        for hit in fringe_by_row[r]:
            if hit.layer_id in by_layer:
                by_layer[hit.layer_id].append(hit)
        distinct = []
        for hits in by_layer.values():
            hits.sort(key=lambda h: (h.point[2], h.patch_id))
            group = []
            for h in hits:
                if group and h.point[2] - group[0].point[2] > .15:
                    if any(item.margin >= -1e-12 for item in group):
                        distinct.append(_blend_supports(group))
                    group = []
                group.append(h)
            if any(item.margin >= -1e-12 for item in group):
                distinct.append(_blend_supports(group))
        results.append(sorted(distinct, key=lambda h: (h.point[2], h.patch_id)))
    return results

"""M20 pose envelope, cross-layer leg reachability and vectorized swept-trajectory checks."""

from itertools import product

import numpy as np

from quadric_map.topology import indexed_roots, ray_support, support_hits, support_hits_batch
from quadric_map.types import FeasiblePose, SurfaceRole, TrajectoryCheck, TrajectoryStatus, VoxelState


class ObstacleBuckets:
    """Spatial XY hash over raw obstacle returns for sub-millisecond local OBB culling."""

    def __init__(self, obstacles, tile_size=0.25):
        self.size = tile_size
        self.points = np.asarray(obstacles, dtype=float)
        self.tiles = {}
        if len(self.points):
            ij = np.floor(self.points[:, :2]/tile_size).astype(int)
            keys = ij[:, 0]*1_000_003 + ij[:, 1]
            order = np.argsort(keys, kind="stable")
            unique, starts = np.unique(keys[order], return_index=True)
            for rows in np.split(order, starts[1:]):
                ti = int(np.floor(self.points[rows[0], 0]/tile_size))
                tj = int(np.floor(self.points[rows[0], 1]/tile_size))
                self.tiles[ti, tj] = self.points[rows]

    def near(self, x, y, radius):
        if not self.tiles:
            return self.points
        lo_i, lo_j = int(np.floor((x - radius)/self.size)), int(np.floor((y - radius)/self.size))
        hi_i, hi_j = int(np.floor((x + radius)/self.size)), int(np.floor((y + radius)/self.size))
        batches = [self.tiles[i, j] for i in range(lo_i, hi_i+1) for j in range(lo_j, hi_j+1)
                   if (i, j) in self.tiles]
        return np.concatenate(batches) if batches else np.empty((0, 3))


def body_samples(robot, spacing):
    half = np.asarray(robot.body_half_size)
    step = max(spacing, 0.035)
    count = np.maximum(1, np.ceil(2*half/step).astype(int))
    axes = [np.linspace(-side, side, n+1) for side, n in zip(half, count)]
    vol = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    f_count = np.maximum(1, np.ceil(2*half[:2]/0.05).astype(int))
    fx = np.linspace(-half[0], half[0], f_count[0]+1)
    fy = np.linspace(-half[1], half[1], f_count[1]+1)
    faces = np.stack(np.meshgrid(fx, fy, [-half[2], half[2]], indexing="ij"), axis=-1).reshape(-1, 3)
    return vol, faces


def _body_frame(yaw_frame, normal):
    local_normal = normal @ yaw_frame
    roll = np.arcsin(np.clip(-local_normal[1], -1., 1.))
    pitch = np.arctan2(local_normal[0], local_normal[2])
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    frame = yaw_frame @ np.array([[cp, sp*sr, sp*cr], [0, cr, -sr], [-sp, cp*sr, cp*cr]])
    return frame, roll, pitch


def _wheel_support(index, central, yaw_frame, wheels, xy, verified_confidence):
    frame, _, _ = _body_frame(yaw_frame, central.normal)
    offsets = wheels @ frame[:, :2].T
    contacts = []
    for dx, dy, dz in offsets:
        hits = [h for h in support_hits(index, xy[0] + dx, xy[1] + dy, verified_confidence=verified_confidence)
                if h.margin >= 0. and h.layer_id == central.layer_id]
        if not hits:
            return ()
        contacts.append(min(hits, key=lambda hit: abs(hit.point[2] - (central.point[2] + dz))))
    return tuple(contacts)


def _cross_layer_tuples(index, yaw_frame, wheels, xy, verified_confidence, max_step_dz=0.45):
    offsets = wheels @ yaw_frame[:, :2].T
    per_wheel = []
    for dx, dy, _ in offsets:
        hits = [h for h in support_hits(index, xy[0] + dx, xy[1] + dy, verified_confidence=verified_confidence)
                if h.margin >= 0.]
        if not hits:
            return ()
        per_wheel.append(hits)
    return [c for c in product(*per_wheel) if max(h.point[2] for h in c) - min(h.point[2] for h in c) <= max_step_dz]


def _box_distance(offset):
    return np.linalg.norm(np.maximum(offset, 0.), axis=-1) + np.minimum(offset.max(axis=-1), 0.)


def _collision_margins(obstacles, xy, frame, half, boundaries, clearance, voxels=None):
    count = len(boundaries) - 1
    if not len(obstacles):
        return np.full(count, np.inf)
    base, limit = boundaries[[0, -1]]
    if voxels is not None and limit - base <= 0.6:
        safe_radius = np.linalg.norm(half) + 0.5*(limit - base) + clearance + 1.5*voxels.resolution
        if voxels.distance([xy[0], xy[1], 0.5*(base + limit)]) >= safe_radius:
            return np.full(count, safe_radius)
    local = (obstacles - np.r_[xy, base]) @ frame
    vertical = frame[2, :]
    sweep = (limit - base)*vertical
    distance_bound = _box_distance(np.maximum(local - np.maximum(sweep, 0.), np.minimum(sweep, 0.) - local) - half)
    radii = np.diff(boundaries)/2
    nearby = distance_bound <= clearance + radii.max() + 1e-12
    result = distance_bound[~nearby].min(initial=np.inf) - radii
    if np.any(nearby):
        points = local[nearby]
        for i, (lower, radius) in enumerate(zip(boundaries, radii)):
            center = (lower + radius - base)*vertical
            result[i] = min(result[i], _box_distance(np.abs(points - center) - half).min() - radius)
    return result


def _pose_columns(xy, contacts, normal, frame, rotated, wheels, half_z, heights, spacing):
    body = rotated + np.r_[xy, 0.]
    feet = contacts + .06*normal
    hips = np.column_stack((wheels, np.full(len(wheels), -half_z))) @ frame.T + np.r_[xy, 0.]
    ends = hips + np.column_stack((np.zeros((2, 2)), heights))[:, None]
    segments = max(1, int(np.ceil(np.linalg.norm(ends - feet, axis=-1).max()/spacing)))
    t = np.linspace(0., 1., segments+1)
    legs = feet[:, None] + t[None, :, None]*(hips - feet)[:, None]
    return np.concatenate((body, legs.reshape(-1, 3))), np.r_[np.ones(len(body)), np.tile(t, len(feet))]


def _pose_states(voxels, columns, gains, heights):
    samples = np.broadcast_to(columns, (*np.shape(heights), *columns.shape)).copy()
    samples[..., 2] += np.asarray(heights)[..., None]*gains
    return voxels.state_at(samples)


def _pose_occupancy(voxels, columns, gains, heights):
    states = _pose_states(voxels, columns, gains, heights)
    return (states == VoxelState.OCCUPIED).any(axis=-1), (states == VoxelState.UNKNOWN).mean(axis=-1)


def _true_runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _split_occupancy_intervals(voxels, columns, gains, boundaries):
    states = _pose_states(voxels, columns, gains, boundaries)
    rows, samples = np.nonzero(states[:-1] != states[1:])
    if not len(rows):
        return boundaries
    corner_z, resolution = voxels.corner[2], voxels.resolution
    end_z = columns[samples, 2] + gains[samples]*boundaries[rows+1]
    face = corner_z + np.floor((end_z - corner_z)/resolution + 1e-10)*resolution
    heights = (face - columns[samples, 2])/gains[samples]
    inside = (heights > boundaries[rows] + 1e-9) & (heights < boundaries[rows+1] - 1e-9)
    if not inside.any():
        return boundaries
    edges = np.sort(np.r_[boundaries, heights[inside]])
    return edges[np.r_[True, np.diff(edges) > 1e-9]]


def feasible_poses(index, patches, obstacle_buckets, voxels, window, x, y, yaw, robot, samples, sample_spacing,
                   verified_confidence, *, verified_only=False, allow_cross_layer=False, fast_tube=False,
                   height=None, layer_id=None, checks=None):
    lower, upper = window
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    yaw_frame = np.array([[cos_yaw, -sin_yaw, 0], [sin_yaw, cos_yaw, 0], [0, 0, 1]])
    wheels = np.asarray(robot.wheel_xy)
    xy_center = np.array([x, y])
    threshold = verified_confidence if verified_only else None
    half = np.asarray(robot.body_half_size)

    candidates = []
    if allow_cross_layer:
        for contacts in _cross_layer_tuples(index, yaw_frame, wheels, xy_center, threshold):
            candidates.append((min(contacts, key=lambda h: h.patch_id).layer_id, contacts, contacts))
    else:
        for central in support_hits(index, x, y, verified_confidence=threshold):
            if layer_id is not None and central.layer_id != layer_id:
                continue
            contacts = _wheel_support(index, central, yaw_frame, wheels, xy_center, threshold)
            if contacts:
                candidates.append((central.layer_id, contacts, (central, *contacts)))
    if not candidates:
        return []

    local_obstacles = obstacle_buckets.near(x, y, np.hypot(half[0], half[1]) + robot.clearance + 0.25)
    results = []
    for cand_layer, contacts, provenance_hits in candidates:
        contact_xyz = np.array([hit.point for hit in contacts])
        terrain, sx, sy = np.linalg.lstsq(
            np.column_stack((np.ones(4), contact_xyz[:, :2] - xy_center)), contact_xyz[:, 2], rcond=None
        )[0]
        normal = np.array([-sx, -sy, 1.])/np.sqrt(1 + sx*sx + sy*sy)
        frame, roll, pitch = _body_frame(yaw_frame, normal)
        if allow_cross_layer and (abs(roll) > np.deg2rad(38) or abs(pitch) > np.deg2rad(38)):
            continue
        rotated_vol, rotated_faces = samples[0] @ frame.T, samples[1] @ frame.T
        base = terrain + max(robot.min_body_height, half[2] + robot.clearance)/normal[2]
        limit = terrain + robot.max_body_height/normal[2]
        if allow_cross_layer:
            hips_xy = np.column_stack((wheels, np.full(len(wheels), -half[2]))) @ frame.T + np.r_[xy_center, 0.]
            horiz2 = np.sum((hips_xy[:, :2] - contact_xyz[:, :2])**2, axis=1)
            if np.any(horiz2 >= 0.54**2):
                continue
            base = max(base, float(np.max(contact_xyz[:, 2] + np.sqrt(np.maximum(0.09**2 - horiz2, 0.)) - hips_xy[:, 2])))
            limit = min(limit, float(np.min(contact_xyz[:, 2] + np.sqrt(0.54**2 - horiz2) - hips_xy[:, 2])))
        xy_faces = rotated_faces[:, :2] + xy_center
        if base > limit or (xy_faces < lower[:2]).any() or (xy_faces > upper[:2]).any():
            continue
        plane_z = terrain + rotated_faces[:, :2] @ (sx, sy)
        support_layers = {h.layer_id for h in contacts}
        for patch, rows, hits in indexed_roots(index, xy_faces, SurfaceRole):
            hz = hits[:, 2]
            below = (hz <= plane_z[rows] + 0.02) | (patch.role == SurfaceRole.SUPPORT and patch.layer_id in support_layers)
            heights = hz - rotated_faces[rows, 2]
            vc = robot.clearance / np.maximum(np.abs(patch.quadric.normal(hits)[:, 2]), 0.5)
            base = max(base, float(np.max((heights + vc)[below], initial=-np.inf)))
            limit = min(limit, float(np.min((heights - vc)[~below], initial=np.inf)))
        base = max(base, lower[2] - rotated_faces[:, 2].min())
        limit = min(limit, upper[2] - rotated_faces[:, 2].max())
        if base > limit:
            continue
        columns, gains = _pose_columns(xy_center, contact_xyz, normal, frame, rotated_vol, wheels, half[2],
                                       (base, limit), max(sample_spacing, 0.035))
        if (columns[:, :2] < lower[:2]).any() or (columns[:, :2] > upper[:2]).any():
            continue
        stationary = columns[gains == 0., 2]
        if (stationary < lower[2]).any() or (stationary > upper[2]).any():
            continue
        moving_z, moving_gain = columns[gains > 0., 2], gains[gains > 0.]
        base = max(base, np.max((lower[2] - moving_z)/moving_gain))
        limit = min(limit, np.min((upper[2] - moving_z)/moving_gain))
        if base > limit:
            continue
        is_ray_support = all(ray_support(patches[hit.patch_id], verified_confidence) for hit in provenance_hits)
        wheel_margins = tuple(hit.margin for hit in contacts)
        if height is not None:
            if height < base - 1e-10 or height > limit + 1e-10:
                continue
            occupied, unknown = _pose_occupancy(voxels, columns, gains, height)
            margin, = _collision_margins(local_obstacles, xy_center, frame, half, np.array([height, height]),
                                         robot.clearance, voxels)
            verified = is_ray_support and unknown == 0.
            pose = None
            if not occupied and margin >= robot.clearance - 1e-12 and (verified or not verified_only):
                iv = (float(height), float(height))
                pose = FeasiblePose(cand_layer, iv, float(height), float(roll), float(pitch),
                                    contacts, wheel_margins, float(margin), iv if verified else None, float(unknown))
                results.append(pose)
            if checks is not None:
                checks.append((pose, float(margin), float(unknown), len(columns)))
            continue
        height_step = min(robot.height_step, voxels.resolution)
        raw_bounds = np.linspace(base, limit, max(1, int(np.ceil((limit - base)/height_step))) + 1)
        boundaries = raw_bounds if fast_tube else _split_occupancy_intervals(voxels, columns, gains, raw_bounds)
        margin = _collision_margins(local_obstacles, xy_center, frame, half, boundaries, robot.clearance, voxels)
        valid = margin >= robot.clearance - 1e-12
        if not valid.any():
            continue
        widths = np.diff(boundaries)
        inset = np.minimum(widths/4, 1e-7 if fast_tube else 1e-8)
        starts, ends = boundaries[:-1] + inset, boundaries[1:] - inset
        sub = 1 if fast_tube else max(2, int(np.ceil(widths.max()/voxels.resolution)) + 1)
        checks_z = 0.5*(starts + ends)[:, None] if sub == 1 else np.linspace(starts, ends, sub, axis=1)
        occ, unk = _pose_occupancy(voxels, columns, gains, checks_z)
        edge_occ, edge_unk = _pose_occupancy(voxels, columns, gains, boundaries)
        valid &= ~occ.any(axis=1)
        verified = valid & (unk == 0.).all(axis=1) & is_ray_support
        for start, end in _true_runs(verified if verified_only else valid):
            edge_valid = ~edge_occ & ((edge_unk == 0.) if verified_only else True)
            low = float(boundaries[start] if edge_valid[start] else starts[start])
            high = float(boundaries[end] if edge_valid[end] else ends[end-1])
            interval = (low, high)
            nominal = float(np.clip(terrain + robot.nominal_height/normal[2], low, high))
            verified_interval = interval if verified_only else None
            if not verified_only:
                runs = _true_runs(verified[start:end])
                if len(runs):
                    first, last = runs[np.argmax(runs[:, 1] - runs[:, 0])] + start
                    verified_interval = (
                        float(boundaries[first] if edge_unk[first] == 0. and not edge_occ[first] else starts[first]),
                        float(boundaries[last] if edge_unk[last] == 0. and not edge_occ[last] else ends[last-1]),
                    )
            _, unknown = _pose_occupancy(voxels, columns, gains, nominal)
            results.append(FeasiblePose(
                cand_layer, interval, nominal, float(roll), float(pitch), contacts, wheel_margins,
                float(min(margin[start:end])), verified_interval, float(unknown),
            ))
    return results


def _plan_tube_bounds(intervals, nominals, pref_intervals, distances, step):
    tubes = []
    for r, (lo, hi) in enumerate(intervals):
        if r > 0:
            allow = max(distances[r] - distances[r-1], step)
            lo, hi = max(lo, tubes[-1][0] - allow), min(hi, tubes[-1][1] + allow)
            if lo > hi + 1e-10:
                return None, r
        tubes.append((min(lo, hi), max(lo, hi)))
    for r in range(len(tubes) - 2, -1, -1):
        allow = max(distances[r+1] - distances[r], step)
        tubes[r] = (max(tubes[r][0], tubes[r+1][0] - allow), min(tubes[r][1], tubes[r+1][1] + allow))
    heights = np.empty(len(tubes))
    for r, ((lo, hi), nom, pref) in enumerate(zip(tubes, nominals, pref_intervals)):
        p_lo, p_hi = max(lo, pref[0]), min(hi, pref[1])
        target = np.clip(nom, p_lo, p_hi) if p_lo <= p_hi else np.clip(nom, lo, hi)
        if r > 0:
            allow = max(distances[r] - distances[r-1], step)
            lo, hi = max(lo, heights[r-1] - allow), min(hi, heights[r-1] + allow)
        heights[r] = float(np.clip(target, min(lo, hi), max(lo, hi)))
    return heights, len(tubes)


def _batch_check_heights(inputs, robot, verified_conf, coords, heights, distances, step):
    index, patches, buckets, voxels, window, samples, spacing = inputs
    lower, upper = window
    k_count = len(coords)
    wheels = np.asarray(robot.wheel_xy)
    half = np.asarray(robot.body_half_size)
    vol_pts, face_pts = samples
    leg_step = max(spacing, 0.035)

    center_hits_list = support_hits_batch(index, coords[:, :2])
    central_hits = []
    layer_id = None
    for r in range(k_count):
        hits = [h for h in center_hits_list[r] if layer_id is None or h.layer_id == layer_id]
        if not hits:
            break
        if heights is not None:
            chosen = min(hits, key=lambda h: abs(h.point[2] - (heights[r] - robot.nominal_height)))
        elif r == 0:
            chosen = min(hits, key=lambda h: (not ray_support(patches[h.patch_id], verified_conf), h.point[2]))
        else:
            chosen = hits[0]
        layer_id = chosen.layer_id
        central_hits.append(chosen)
    if not central_hits:
        return None, np.empty(0, bool), True, float("inf"), 0, 0

    vp = len(central_hits)
    cy, sy = np.cos(coords[:vp, 2]), np.sin(coords[:vp, 2])
    yaw_frames = np.zeros((vp, 3, 3))
    yaw_frames[:, 0, 0], yaw_frames[:, 0, 1] = cy, -sy
    yaw_frames[:, 1, 0], yaw_frames[:, 1, 1], yaw_frames[:, 2, 2] = sy, cy, 1.
    wheel_xy_q = np.empty((vp, 4, 2))
    init_dz = np.empty((vp, 4))
    for r in range(vp):
        off = wheels @ _body_frame(yaw_frames[r], central_hits[r].normal)[0][:, :2].T
        wheel_xy_q[r] = coords[r, :2] + off[:, :2]
        init_dz[r] = central_hits[r].point[2] + off[:, 2]

    flat_wh = support_hits_batch(index, wheel_xy_q.reshape(-1, 2))
    contacts_all = np.empty((vp, 4, 3))
    ray_sup = np.ones(vp, dtype=bool)
    m = 0
    for r in range(vp):
        ray_sup[r] = ray_support(patches[central_hits[r].patch_id], verified_conf)
        ok = True
        for w in range(4):
            whits = [h for h in flat_wh[4*r + w] if h.layer_id == layer_id and h.margin >= 0.]
            if not whits:
                ok = False
                break
            best = min(whits, key=lambda h: abs(h.point[2] - init_dz[r, w]))
            contacts_all[r, w] = best.point
            ray_sup[r] &= ray_support(patches[best.patch_id], verified_conf)
        if not ok:
            break
        m += 1
    if m == 0:
        return None, np.empty(0, bool), True, float("inf"), 0, 0

    frames, normals, terrains, slopes = np.empty((m, 3, 3)), np.empty((m, 3)), np.empty(m), np.empty((m, 2))
    for r in range(m):
        t_z, sx, sy_s = np.linalg.lstsq(np.column_stack((np.ones(4), contacts_all[r, :, :2] - coords[r, :2])),
                                        contacts_all[r, :, 2], rcond=None)[0]
        nrm = np.array([-sx, -sy_s, 1.])/np.sqrt(1. + sx*sx + sy_s*sy_s)
        frames[r], normals[r], terrains[r], slopes[r] = _body_frame(yaw_frames[r], nrm)[0], nrm, t_z, (sx, sy_s)

    rot_faces = np.einsum("ni,mji->mnj", face_pts, frames)
    xy_faces = rot_faces[:, :, :2] + coords[:m, None, :2]
    bases = np.maximum(terrains + max(robot.min_body_height, half[2] + robot.clearance)/normals[:, 2],
                       lower[2] - rot_faces[:, :, 2].min(axis=1))
    limits = np.minimum(terrains + robot.max_body_height/normals[:, 2], upper[2] - rot_faces[:, :, 2].max(axis=1))
    xy_out = (xy_faces < lower[:2]).any(axis=(1, 2)) | (xy_faces > upper[:2]).any(axis=(1, 2))

    n_face = len(face_pts)
    plane_z = terrains[:, None] + np.einsum("mnk,mk->mn", rot_faces[:, :, :2], slopes)
    for patch, flat_rows, hits in indexed_roots(index, xy_faces.reshape(-1, 2), SurfaceRole):
        p_i, f_i = np.divmod(flat_rows, n_face)
        hz = hits[:, 2]
        below = (hz <= plane_z[p_i, f_i] + 0.02) | (patch.role == SurfaceRole.SUPPORT and patch.layer_id == layer_id)
        h_vals = hz - rot_faces[p_i, f_i, 2]
        vc = robot.clearance / np.maximum(np.abs(patch.quadric.normal(hits)[:, 2]), 0.5)
        if np.any(below):
            np.maximum.at(bases, p_i[below], (h_vals + vc)[below])
        if np.any(~below):
            np.minimum.at(limits, p_i[~below], (h_vals - vc)[~below])

    feet = contacts_all[:m] + .06*normals[:, None, :]
    hips_zero = np.einsum("wi,mji->mwj", np.column_stack((wheels, np.full(4, -half[2]))), frames)
    hips_zero += np.column_stack((coords[:m, :2], np.zeros(m)))[:, None, :]
    vol_rot_zero = np.einsum("ni,mji->mnj", vol_pts, frames)
    bases = np.maximum(bases, lower[2] - np.minimum(vol_rot_zero[:, :, 2].min(axis=1), hips_zero[:, :, 2].min(axis=1)))
    limits = np.minimum(limits, upper[2] - np.maximum(vol_rot_zero[:, :, 2].max(axis=1), hips_zero[:, :, 2].max(axis=1)))

    if heights is None:
        nominals = terrains + robot.nominal_height/normals[:, 2]
        ivs = []
        for r in range(m):
            if xy_out[r] or bases[r] > limits[r] + 1e-12:
                break
            pad = min(max(limits[r] - bases[r], 0.)/4, 1e-7)
            ivs.append((float(bases[r] + pad), float(limits[r] - pad)))
        if not ivs:
            return None, np.empty(0, bool), True, float("inf"), 0, 0
        planned, usable_m = _plan_tube_bounds(ivs, nominals[:len(ivs)], ivs, distances[:len(ivs)], step)
        if planned is None:
            m = usable_m
            heights = nominals
        else:
            m = usable_m
            heights = planned
        if m == 0:
            return None, np.empty(0, bool), True, float("inf"), 0, 0

    rot_vol = vol_rot_zero[:m] + np.column_stack((coords[:m, :2], heights[:m]))[:, None, :]
    hips = hips_zero[:m] + np.column_stack((np.zeros((m, 2)), heights[:m]))[:, None, :]
    n_seg = max(1, int(np.ceil(float(np.linalg.norm(hips - feet[:m], axis=-1).max())/leg_step)))
    t = np.linspace(0., 1., n_seg + 1)[None, None, :, None]
    legs = (feet[:m, :, None, :] + t*(hips - feet[:m])[:, :, None, :]).reshape(m, -1, 3)
    all_pts = np.concatenate((rot_vol, legs), axis=1)
    n_cols = all_pts.shape[1]

    pts_out = (all_pts < lower).any(axis=(1, 2)) | (all_pts > upper).any(axis=(1, 2))
    geom_bad = xy_out[:m] | pts_out | (bases[:m] > limits[:m]) | (heights[:m] < bases[:m] - 1e-10) | (heights[:m] > limits[:m] + 1e-10)
    first_bad = int(np.argmax(geom_bad)) if geom_bad.any() else m
    if first_bad == 0:
        return None, np.empty(0, bool), True, float("inf"), 0, 0

    states = voxels.state_at(all_pts[:first_bad])
    occ_flags = (states == VoxelState.OCCUPIED).any(axis=1)
    unk_fracs = (states == VoxelState.UNKNOWN).mean(axis=1)
    xy_radius = np.hypot(half[0], half[1]) + robot.clearance + 0.25
    safe_r = np.linalg.norm(half) + robot.clearance + 1.5*voxels.resolution
    esdf_d = voxels.distance(np.column_stack((coords[:first_bad, :2], heights[:first_bad])))

    min_margin = float("inf")
    unk_cnt = smp_cnt = 0
    ver_flags = np.zeros(first_bad, dtype=bool)
    for r in range(first_bad):
        pm = (float(esdf_d[r]) if len(buckets.points) else float("inf")) if esdf_d[r] >= safe_r else float(
            _collision_margins(buckets.near(coords[r, 0], coords[r, 1], xy_radius), coords[r, :2], frames[r],
                               half, np.array([heights[r], heights[r]]), robot.clearance, None)[0]
        )
        unk_cnt += round(float(unk_fracs[r])*n_cols)
        smp_cnt += n_cols
        min_margin = min(min_margin, pm)
        if occ_flags[r] or pm < robot.clearance - 1e-12:
            return None, ver_flags[:r], False, min_margin, unk_cnt, smp_cnt
        ver_flags[r] = bool(ray_sup[r] and unk_fracs[r] == 0.)

    if first_bad < k_count:
        return None, ver_flags, True, min_margin, unk_cnt, smp_cnt
    return ver_flags, ver_flags, False, min_margin, unk_cnt, smp_cnt


def verify_swept_trajectory(query_fn, waypoints, esdf_resolution, max_step=0.02, *, batch_inputs=None,
                            robot=None, verified_conf=0.85):
    points = np.array(waypoints, dtype=float, copy=True)
    if (points.ndim != 2 or points.shape[1] not in (3, 4) or not len(points) or
            not np.isfinite(points).all()):
        raise ValueError("waypoints must be a nonempty, finite M x 3 or M x 4 array")
    if not np.isfinite(max_step) or max_step <= 0.:
        raise ValueError("max_step must be positive and finite")
    points[:, 2] = np.unwrap(points[:, 2])
    lengths = np.linalg.norm(np.diff(points[:, :3], axis=0)*(1., 1., .35), axis=1)
    total = float(lengths.sum())
    step = min(max_step, esdf_resolution/2)

    samples = [(0., points[0])]
    dist = 0.
    for s_pt, e_pt, seg_len in zip(points[:-1], points[1:], lengths):
        delta = e_pt - s_pt
        cnt = max(1, int(np.ceil((max(seg_len, abs(delta[3])) if len(delta) == 4 else seg_len)/step)))
        for i in range(1, cnt + 1):
            frac = i/cnt
            samples.append((dist + frac*seg_len, s_pt + frac*delta))
        dist += seg_len
    distances = [d for d, _ in samples]
    has_z = points.shape[1] == 4

    if batch_inputs is not None and robot is not None:
        coords = np.array([s[:3] for _, s in samples])
        hs = np.array([s[3] for _, s in samples]) if has_z else None
        ver_flags, prefix_ver, geom_miss, min_m, unk_cnt, smp_cnt = _batch_check_heights(
            batch_inputs, robot, verified_conf, coords, hs, distances, step
        )
        if ver_flags is not None:
            all_ver = bool(ver_flags.all())
            first_u = int(np.argmax(~ver_flags)) if not all_ver else len(ver_flags)
            safe_d = total if all_ver else (float(distances[first_u - 1]) if first_u > 0 else 0.)
            return TrajectoryCheck(TrajectoryStatus.VERIFIED_FREE if all_ver else TrajectoryStatus.CAUTIOUS_UNKNOWN,
                                   safe_d, total, min_m, unk_cnt/smp_cnt if smp_cnt else 0.)
        if has_z or geom_miss:
            first_u = int(np.argmax(~prefix_ver)) if len(prefix_ver) and not prefix_ver.all() else len(prefix_ver)
            safe_d = float(distances[first_u - 1]) if first_u > 0 else 0.
            return TrajectoryCheck(TrajectoryStatus.BLOCKED, safe_d, total,
                                   -float("inf") if (geom_miss or not smp_cnt) else min_m,
                                   unk_cnt/smp_cnt if smp_cnt else 1.)

    # Multi-interval fallback when a 3D path splits around an isolated mid-air obstacle
    layer = None
    blocked_at = None
    planned_heights = None
    if not has_z:
        pose_lists = []
        for idx, (_, s) in enumerate(samples):
            poses = query_fn(s[0], s[1], s[2], layer_id=layer, fast_tube=True)
            if not poses:
                blocked_at = idx
                break
            if layer is None:
                layer = min(poses, key=lambda p: p.verified_interval is None).layer_id
            pose_lists.append(poses)
        if pose_lists:
            same_p = [[p for p in ps if p.layer_id == layer] for ps in pose_lists]
            if any(not ps for ps in same_p):
                blocked_at = next(i for i, ps in enumerate(same_p) if not ps)
            else:
                chosen_p = [min(ps, key=lambda p: p.verified_interval is None) for ps in same_p]
                planned_heights, fail_i = _plan_tube_bounds(
                    [p.height_interval for p in chosen_p], [p.nominal_height for p in chosen_p],
                    [p.verified_interval or p.height_interval for p in chosen_p],
                    distances[:len(chosen_p)], step
                )
                if planned_heights is None:
                    blocked_at = fail_i

    safe = 0.
    all_verified = True
    margin = float("inf")
    unk_cnt = smp_cnt = 0
    limit_idx = len(samples) if blocked_at is None else blocked_at
    missing_pose = blocked_at is not None
    for idx in range(limit_idx):
        d_val, s = samples[idx]
        chk = []
        query_fn(s[0], s[1], s[2], layer_id=layer, height=s[3] if has_z else planned_heights[idx], checks=chk)
        if not chk:
            missing_pose, blocked_at = True, idx
            break
        pose, pm, unk, cnt = min(chk, key=lambda c: (c[0] is None, c[0] is None or c[0].verified_interval is None, c[2]))
        unk_cnt += round(unk*cnt)
        smp_cnt += cnt
        margin = min(margin, pm)
        if pose is None:
            missing_pose, blocked_at = False, idx
            break
        layer = pose.layer_id
        all_verified &= pose.verified_interval is not None
        if all_verified:
            safe = float(d_val)
    if blocked_at is None:
        return TrajectoryCheck(TrajectoryStatus.VERIFIED_FREE if all_verified else TrajectoryStatus.CAUTIOUS_UNKNOWN,
                               total if all_verified else safe, total, margin, unk_cnt/smp_cnt if smp_cnt else 0.)
    return TrajectoryCheck(TrajectoryStatus.BLOCKED, safe, total,
                           -float("inf") if missing_pose or not smp_cnt else margin,
                           unk_cnt/smp_cnt if smp_cnt else 1.)

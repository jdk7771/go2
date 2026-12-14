"""Piecewise spline roll references, one-wheel swings and batch revalidation."""

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter1d

from .contact_search import support_margin as _support_margin
from .stance import footprint


class InvalidEdge(ValueError):
    def __init__(self, index, reason):
        self.index = index
        super().__init__(f"edge {index}: {reason}")


def _roll(q, step, smooth):
    q = q.copy()
    q[:, 2] = np.unwrap(q[:, 2])
    diff = np.diff(q, axis=0)
    length = np.linalg.norm(diff[:, :2], axis=1)+.45*abs(diff[:, 2])
    knots = np.r_[0., np.cumsum(length)]
    use = np.r_[True, length > 1e-8]
    cubic = smooth and use.sum() >= 4
    n = np.maximum(1, np.ceil(length*(2 if cubic else 1)/step).astype(int))
    rows = np.repeat(np.arange(len(n)), n)
    frac = (np.arange(len(rows))-np.repeat(np.cumsum(n)-n, n))/n[rows]
    if cubic:
        spline = make_interp_spline(knots[use], q[use], k=3, bc_type="natural")
        path = spline(knots[rows]+frac*length[rows])
    else:
        path = q[rows]+frac[:, None]*diff[rows]
    return path, rows, cubic


def _swing(planner, knots):
    """Interpolate the chosen support sequence, including preload and release."""
    refs, markers = [], []
    offset = 0

    def segment(q0, q1, p0, p1, wheel=-1, lift=False):
        nonlocal offset
        distance = max(np.linalg.norm(q1[:2]-q0[:2]), np.linalg.norm(p1-p0, axis=1).max())
        n = max(2, int(np.ceil(1.5*distance/planner.lim.sample)))
        t = np.arange(n)/n
        f = t*t*(3-2*t)
        q = q0+f[:, None]*(q1-q0)
        feet = p0+f[:, None, None]*(p1-p0)
        height = np.full(n, np.nan)
        if wheel >= 0:
            height[:] = feet[:, wheel, 2]
            if lift:
                height[0] = np.nan  # last grounded instant
        refs.append((q, feet[:, :, :2], np.full(n, wheel), height))
        offset += n

    for first, second in zip(knots, knots[1:]):
        markers.append(offset)
        w, v = first.state.wheel, second.state.wheel
        if w < 0:
            segment(first.pose, second.pose, first.feet, first.feet)
            segment(second.pose, second.pose, first.feet, second.feet, v, lift=True)
        elif v < 0:
            segment(first.pose, first.pose, first.feet, second.feet, w)
            segment(first.pose, second.pose, second.feet, second.feet)
        else:
            segment(first.pose, second.pose, first.feet, second.feet, w)
    markers.append(offset)
    return (*[np.concatenate(items) for items in zip(*refs)], markers)


def _sample(planner, edges, smooth, paths):
    markers = []
    offset = 0
    parts = []
    i = 0
    spline = False
    while i < len(edges):
        if edges[i].swing:
            q, xy, wheel, height, indices = _swing(planner, paths[i])
            markers.extend((i, offset+idx, k.state) for idx, k in zip(indices, paths[i]))
            parts.append((q, xy, wheel, height, np.full(len(q), i)))
            i += 1
        else:
            j = i+1
            while j < len(edges) and not edges[j].swing:
                j += 1
            nodes = [edges[i].src]+[e.dst for e in edges[i:j]]
            q, owner, cubic = _roll(planner.q[nodes], planner.lim.sample, smooth)
            spline |= cubic
            parts.append((q, footprint(q, planner.atlas.wheels), np.full(len(q), -1),
                          np.full(len(q), np.nan), i+owner))
            i = j
        offset += len(q)
    q = planner.q[[-1]]
    parts.append((q, footprint(q, planner.atlas.wheels), [-1], [np.nan], [len(edges)-1]))
    return [np.concatenate(items) for items in zip(*parts)], spline, markers


def _heights(a, options, nominal, owner):
    """Select a connected component of the free height tube and smooth inside it."""
    reachable = options.copy()
    for i in range(1, len(reachable)):
        prev = reachable[i-1]
        row = reachable[i]
        row &= prev | np.r_[prev[1:], False] | np.r_[False, prev[:-1]]
        if not row.any():
            raise InvalidEdge(owner[i], "disconnected body height intervals")
    targets = (nominal-a.z_bins[0])/a.field.resolution
    indices = np.empty(len(options), dtype=int)
    for i in range(len(options)-1, -1, -1):
        rows = np.flatnonzero(reachable[i])
        if i+1 < len(options):
            rows = rows[np.abs(rows-indices[i+1]) <= 1]
        indices[i] = rows[np.argmin(abs(rows-targets[i]))]
    cols = np.arange(len(a.z_bins))
    lo = np.max(np.where(~options & (cols < indices[:, None]), cols+1, 0), axis=1)
    hi = np.min(np.where(~options & (cols > indices[:, None]), cols-1, len(cols)-1), axis=1)
    # One-bin Lipschitz envelope in both directions.
    steps = np.arange(len(lo))
    lo = np.maximum.accumulate(lo+steps)-steps
    lo = np.maximum.accumulate((lo-steps)[::-1])[::-1]+steps
    hi = np.minimum.accumulate(hi-steps)+steps
    hi = np.minimum.accumulate((hi+steps)[::-1])[::-1]-steps
    z = np.clip(nominal, a.z_bins[lo], a.z_bins[hi])
    z = np.clip(gaussian_filter1d(z, 4, mode="nearest"), a.z_bins[lo], a.z_bins[hi])
    return z


def _validate(planner, edges, data):
    a = planner.atlas
    q, xy, wheel, height, owner = data
    q[:, 2] = np.unwrap(q[:, 2])
    hits = a.contacts(xy)
    available = (hits.patch >= 0) & a.wheel_ok(np.dstack((xy, hits.z)))
    airborne = np.isfinite(height)
    w = wheel[airborne]
    hits.z[airborne, w] = height[airborne]
    hits.patch[airborne, w] = -1
    hits.layer[airborne, w] = -1
    hits.margin[airborne, w] = np.inf
    feet = np.dstack((xy, hits.z))
    contact = hits.patch >= 0

    def require(valid, reason):
        bad = np.flatnonzero(~valid)
        if len(bad):
            raise InvalidEdge(owner[bad[0]], reason)

    require(contact.sum(axis=1) == 4-airborne.astype(int), "missing support")
    require((~contact | available).all(axis=1), "invalid ground contact")
    if airborne.any():
        clear = np.ones(len(q), dtype=bool)
        clear[airborne] = a.wheel_ok(feet[airborne, w])
        require(clear, "swing wheel collision")
    # A sample may not silently hop layers or teleport across a gap.
    both = contact[1:] & contact[:-1]
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=2)
    dz = np.abs(np.diff(hits.z, axis=0))
    jump = (np.diff(hits.layer, axis=0) != 0) | (dz > a.lim.roll_dz+a.lim.mu*ds)
    require(np.r_[~np.any((both & jump) | (ds > 1.6*a.lim.sample), axis=1), True],
            "discontinuous contact")
    if airborne.any():
        stance = xy[airborne][contact[airborne]].reshape(-1, 3, 2)
        valid = np.ones(len(q), dtype=bool)
        valid[airborne] = _support_margin(stance, q[airborne, :2]) >= a.lim.tripod_margin
        require(valid, "support triangle")
    options = a.body_options(q, feet, contact)
    require(options.any(axis=1), "no common body height")
    mean_support = (hits.z*contact).sum(axis=1)/contact.sum(axis=1)
    body_z = _heights(a, options, mean_support+a.robot.nominal_height, owner)
    hips = np.dstack((footprint(q, a.wheels), np.repeat(
        (body_z-a.robot.body_half_size[2])[:, None], 4, axis=1)))
    centers = feet+[0., 0., a.robot.wheel_radius]
    t = np.linspace(0., 1., int(np.ceil(a.lim.reach/a.lim.sample))+1)
    legs = centers[:, :, None]+(hips-centers)[:, :, None]*t[:, None]
    evidence = a.field.state_at(legs)
    require((evidence == -1 if a.strict else evidence != 1).all(axis=(1, 2)), "leg obstruction")
    return [dict(body=[float(x), float(y), float(body_z[i]), float(yaw)],
                 available=available[i].astype(int).tolist(),
                 feet=feet[i].tolist(), contact=contact[i].astype(int).tolist(),
                 patch=hits.patch[i].tolist(), layer=hits.layer[i].tolist(),
                 margin_m=float(hits.margin[i].min()), mode=int(not edges[owner[i]].swing),
                 edge=int(owner[i])) for i, (x, y, yaw) in enumerate(q)]


def refine(planner, edges, smooth, paths):
    data, cubic, markers = _sample(planner, edges, smooth, paths)
    try:
        samples = _validate(planner, edges, data)
        return samples, "cubic" if cubic else "linear", markers
    except InvalidEdge:
        if not cubic:
            raise
    data, _, markers = _sample(planner, edges, False, paths)
    return _validate(planner, edges, data), "linear_fallback", markers

"""One timed cubic B-spline for the base and four wheels with fixed contact phases."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from quadric_map.contact_search import support_margin


@dataclass(frozen=True)
class Settings:
    # Seconds, m/s and radians/s. Planning preferences, not motor ratings.
    knot_dt: float = .10
    roll_speed: float = .45
    shift_speed: float = .24
    swing_speed: float = .42
    yaw_rate: float = .5
    dwell: float = .32
    com_inset: float = .060  # m, reference reserve in tripod phases
    wheel_adjust: float = .004  # m longitudinal trust region near the A* guide


def read_guide(route):
    """Read a five_point_v1 route, converting the base to XYZ roll pitch yaw."""
    if route.get("format", "five_point_v1") != "five_point_v1":
        raise ValueError("expected five_point_v1")
    if route.get("frame", "world") != "world" or route.get("units", "m,rad") != "m,rad":
        raise ValueError("expected world coordinates in m,rad")
    if route.get("wheels", ["FL", "FR", "RL", "RR"]) != ["FL", "FR", "RL", "RR"]:
        raise ValueError("expected FL FR RL RR")
    samples = route["samples"]
    body, feet, contact = (np.asarray([s[key] for s in samples], dtype=float)
                           for key in ("body", "feet", "contact"))
    n = len(samples)
    if (n < 2 or body.shape != (n, 4) or feet.shape != (n, 4, 3) or contact.shape != (n, 4)
            or not np.isfinite(body).all() or not np.isfinite(feet).all()
            or not np.isin(contact, (0, 1)).all() or np.any(contact.sum(axis=1) < 3)
            or not contact[[0, -1]].all()):
        raise ValueError("invalid five-point route or contact sequence")
    pose = np.c_[body[:, :3], np.zeros((n, 2)), np.unwrap(body[:, 3])]
    return pose, feet, contact.astype(bool)


def support_inset(xy, feet, contact):
    """Distance to the nearest edge of projected support hull for ordered M20 feet."""
    margins = np.full(len(xy), np.inf)
    tripod = contact.sum(axis=1) == 3
    if tripod.any():
        tri = feet[tripod][contact[tripod]].reshape(-1, 3, 3)
        margins[tripod] = support_margin(tri[:, :, :2], xy[tripod])
    all_four = ~tripod
    if all_four.any():
        quad = feet[all_four][:, [0, 1, 3, 2], :2]
        margins[all_four] = support_margin(quad, xy[all_four])
    return margins


def _controls(pose, feet, contact, cfg):
    """Time-scale by the slowest point. Pad before lift and after landing."""
    diff = np.diff(pose, axis=0)
    speed = np.where(contact.all(axis=1)[:-1], cfg.roll_speed, cfg.shift_speed)
    dt = np.maximum.reduce([np.linalg.norm(diff[:, :3], axis=1)/speed,
                            abs(diff[:, 5])/cfg.yaw_rate,
                            np.linalg.norm(np.diff(feet, axis=0), axis=2).max(axis=1)/cfg.swing_speed])
    # Hold the last grounded configuration before lifting, and the first after landing.
    rows = [0]
    times = [0.]
    swings = []
    launch = None
    for i, delta in enumerate(dt):
        if contact[i].all() and not contact[i+1].all():
            rows.append(i)
            times.append(times[-1]+cfg.dwell)
            launch = (times[-1], int(np.argmin(contact[i+1])))
        if not contact[i].all() and not contact[i+1].all() and np.any(contact[i] != contact[i+1]):
            raise ValueError("missing four-wheel support between swings")
        rows.append(i+1)
        times.append(times[-1]+max(.0001, delta))
        if not contact[i].all() and contact[i+1].all():
            swings.append((*launch, times[-1]))
            rows.append(i+1)
            times.append(times[-1]+cfg.dwell)
    dt = cfg.knot_dt
    grid = np.arange(-2, int(np.ceil(times[-1]/dt))+3)*dt
    values = np.c_[pose, feet.reshape(len(feet), 12)][rows]
    controls = np.array([np.interp(grid, times, v) for v in values.T]).T
    # Mark the full support of each non-grounded basis function as swing.
    air = np.zeros((len(grid), 4))
    for t0, w, t1 in swings:
        inside = (grid > t0) & (grid < t1)
        if not inside.any():
            raise ValueError("swing shorter than knot interval")
        air[inside, w] = 1.
    return controls, air


def _evaluate(controls, air, cfg, time):
    knots = np.arange(-3, len(controls)+1)*cfg.knot_dt
    row = BSpline(knots, np.c_[controls, air], 3, extrapolate=False)(time)
    contact = row[:, 18:] <= 1e-9
    if not np.isfinite(row).all() or (contact.sum(axis=1) < 3).any():
        raise ValueError("invalid spline domain or overlapping swing intervals")
    return row[:, :6], row[:, 6:18].reshape(-1, 4, 3), contact


def _perturb(ref, delta):
    """Metre-scaled body XYZ, pitch lever arm, and four wheel travel offsets."""
    out = ref.copy()
    out[:, :3] += delta[:, :3]
    out[:, 4] += delta[:, 3]/.3
    direction = np.stack((np.cos(ref[:, 5]), np.sin(ref[:, 5])), axis=1)
    out[:, 6:].reshape(-1, 4, 3)[:, :, :2] += delta[:, 4:, None]*direction[:, None]
    return out


def _residuals(robot, controls, contact, cfg):
    pose = controls[:, :6]
    feet = controls[:, 6:].reshape(-1, 4, 3)
    legs, _, limits, reach = robot.ik(pose, feet)
    com = robot.projected_com(pose, legs)
    slack = support_inset(com[:, :2], feet, contact)
    # Positive values violate a reserve. Joint angles are scaled by a leg lever.
    return np.c_[cfg.com_inset-slack, .022-reach,
                 (.10-limits).reshape(len(feet), -1)*.10,
                 (abs(legs[:, :, 0])-.23)*.10]


def _linearize(robot, controls, contact, cfg):
    """Central differences for all rows in parallel, one pair per coordinate."""
    jac = []
    h = 1e-5
    for direction in np.eye(8):
        delta = np.broadcast_to(direction*h, (len(controls), 8))
        plus = _residuals(robot, _perturb(controls, delta), contact, cfg)
        minus = _residuals(robot, _perturb(controls, -delta), contact, cfg)
        jac.append((plus-minus)/(2*h))
    return _residuals(robot, controls, contact, cfg), np.stack(jac, axis=-1)


def _cost(x, reference, shift, value, jac):
    """Quadratic tracking, bending energy and squared positive-part violations."""
    x = x.reshape(-1, 8)
    weight = np.array([1., 1., 1., 1., 3., 3., 3., 3.])
    curve = reference+x
    bend = np.diff(curve, n=2, axis=0)
    residual = np.maximum(value+np.einsum("nij,nj->ni", jac, x-shift), 0.)
    loss = np.sum(x*x*weight)+12.*np.sum(bend*bend)+180.*np.sum(residual**2)
    grad = weight*x+180.*np.einsum("nij,ni->nj", jac, residual)
    grad[:-2] += 12.*bend
    grad[1:-1] -= 24.*bend
    grad[2:] += 12.*bend
    return .5*loss, grad.ravel()


@dataclass
class Plan:
    controls: np.ndarray
    air: np.ndarray
    config: Settings
    iterations: list

    @property
    def duration(self):
        return (len(self.controls)-3)*self.config.knot_dt

    def sample(self, time):
        return _evaluate(self.controls, self.air, self.config, np.asarray(time))


def _adaptive_wheel_bounds(atlas, ref, air, cfg, *, probe_step=0.0005, edge_guard=0.001):
    """Probe local support domain and obstacle clearance to bound each knot's wheel shift."""
    n = len(ref)
    max_adj = float(cfg.wheel_adjust)
    lo = np.full((n, 4), -max_adj)
    hi = np.full((n, 4), max_adj)
    lo[:3] = hi[:3] = lo[-3:] = hi[-3:] = 0.0
    if atlas is None or max_adj <= 0.0 or n <= 6:
        return lo, hi

    n_steps = max(1, int(round(max_adj / probe_step)))
    offsets = np.linspace(0.0, max_adj, n_steps + 1)  # 0 .. max_adj
    interior = np.arange(3, n - 3)
    tracks = ref[interior, 6:].reshape(-1, 4, 3)  # (m, 4, 3)
    fwd = np.stack((np.cos(ref[interior, 5]), np.sin(ref[interior, 5])), axis=1)  # (m, 2)

    # A knot influences B-spline values across +-2 knot intervals; treat as grounded if any neighbor is.
    grounded = np.zeros((len(interior), 4), dtype=bool)
    for k, i in enumerate(interior):
        grounded[k] = (air[max(0, i - 2):min(n, i + 3)] < 0.5).any(axis=0)

    def probe_dir(sign):
        # Shape: (m, 4, K, 3)
        shifts = (sign * offsets)[None, None, :, None] * fwd[:, None, None, :]
        pts = np.broadcast_to(tracks[:, :, None, :], (len(interior), 4, len(offsets), 3)).copy()
        pts[:, :, :, :2] += shifts
        flat = pts.reshape(-1, 3)
        ok = atlas.wheel_ok(flat).reshape(len(interior), 4, len(offsets))
        # For grounded knots, also require observed support at matching height
        g_mask = grounded
        if g_mask.any():
            g_pts = pts[g_mask].reshape(-1, 3)
            hits = atlas.contacts(g_pts[:, :2])
            sup_ok = ((hits.patch >= 0) & (np.abs(hits.z - g_pts[:, 2]) <= 0.001)).reshape(-1, len(offsets))
            ok[g_mask] &= sup_ok
        # Largest contiguous valid offset starting from 0
        cum_ok = np.cumprod(ok, axis=2).astype(bool)
        idx = cum_ok.sum(axis=2) - 1
        reach = np.where(idx >= 0, offsets[np.maximum(idx, 0)], 0.0)
        # Apply small guard if clipped below max_adj to prevent B-spline overshoot
        clipped = reach < max_adj - 1e-9
        reach = np.where(clipped, np.maximum(0.0, reach - edge_guard), reach)
        return reach

    hi[interior] = probe_dir(1.0)
    lo[interior] = -probe_dir(-1.0)
    return lo, hi


def _solve_spline(robot, ref, air, required, reference, lb, ub, cfg):
    x = np.zeros_like(lb)
    history = []
    for _ in range(3):
        values, jac = _linearize(robot, _perturb(ref, x), required, cfg)
        result = minimize(_cost, x.ravel(), args=(reference, x, values, jac), jac=True,
                          method="L-BFGS-B", bounds=np.c_[lb.ravel(), ub.ravel()],
                          options={"maxiter": 150, "ftol": 1e-10, "gtol": 1e-6})
        if not np.isfinite(result.fun) or result.status not in (0, 1):
            raise ValueError(f"spline optimizer failed: {result.message}")
        history.append(dict(steps=result.nit, converged=bool(result.success), cost=result.fun))
        dx = result.x.reshape(x.shape) - x
        x = x + dx
        if np.max(abs(dx)) < .0003:
            break
    return Plan(_perturb(ref, x), air, cfg, history), x


def optimize(robot, route, cfg=Settings(), *, atlas=None):
    """Sequentially linearize coupled M20 constraints at the spline control polygon."""
    pose, feet, contact = read_guide(route)
    ref, air = _controls(pose, feet, contact, cfg)
    # Reserve an extra knot on each side of swing for load transfer.
    required = np.maximum.reduce([air, np.roll(air, 1, axis=0), np.roll(air, -1, axis=0)]) < .5
    if np.any(required.sum(axis=1) < 3):
        raise ValueError("insufficient dwell between swings")
    # Penalize wheel path bending in the local forward direction.
    tracks = ref[:, 6:].reshape(-1, 4, 3)
    forward = np.stack([np.cos(ref[:, 5]), np.sin(ref[:, 5])], axis=1)
    along = np.einsum("nwi,ni->nw", tracks[:, :, :2], forward)
    reference = np.c_[ref[:, :3], ref[:, 4]*.3, along]
    base_b = np.tile([.095, .10, .065, .060], (len(ref), 1))
    base_b[:3] = base_b[-3:] = 0.
    if atlas is not None:
        w_lo, w_hi = _adaptive_wheel_bounds(atlas, ref, air, cfg)
    else:
        w_hi = np.full((len(ref), 4), cfg.wheel_adjust)
        w_hi[:3] = w_hi[-3:] = 0.
        w_lo = -w_hi
    lb = np.c_[-base_b, w_lo]
    ub = np.c_[base_b, w_hi]
    plan, _ = _solve_spline(robot, ref, air, required, reference, lb, ub, cfg)

    # If atlas is supplied, check dense 2 ms samples and tighten only offending wheel knots.
    if atlas is not None and cfg.wheel_adjust > 0.0:
        dt = float(robot.model.opt.timestep)
        t_grid = np.arange(round(plan.duration / dt) + 1) * dt
        for shrink in (0.25, 0.0):
            _, s_feet, s_contact = plan.sample(t_grid)
            bad = ~atlas.wheel_ok(s_feet)
            if s_contact.any():
                st_pts = s_feet[s_contact]
                hits = atlas.contacts(st_pts[:, :2])
                bad_sup = (hits.patch < 0) | (np.abs(hits.z - st_pts[:, 2]) > 0.001)
                bad_mat = np.zeros_like(s_contact)
                bad_mat[s_contact] = bad_sup
                bad |= bad_mat
            if not bad.any():
                break
            changed = False
            for w in range(4):
                rows = np.flatnonzero(bad[:, w])
                if not len(rows):
                    continue
                # Map sample times to active cubic B-spline control knot indices
                ks = np.floor(t_grid[rows] / cfg.knot_dt).astype(int)
                knots = np.unique(np.clip(ks[:, None] + np.arange(4)[None, :], 3, len(ref) - 4))
                if shrink == 0.0:
                    if np.any(lb[knots, 4 + w] != 0.0) or np.any(ub[knots, 4 + w] != 0.0):
                        lb[knots, 4 + w] = 0.0
                        ub[knots, 4 + w] = 0.0
                        changed = True
                else:
                    lb[knots, 4 + w] *= shrink
                    ub[knots, 4 + w] *= shrink
                    changed = True
            if not changed:
                break
            plan, _ = _solve_spline(robot, ref, air, required, reference, lb, ub, cfg)
    return plan

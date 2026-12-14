"""Point-cloud-only trajectory selection for a forward M20 corridor (SI units)."""

from time import perf_counter

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from quadric_map.route import Planner
from quadric_map.stance import Atlas
from .plane_contact import plane_rim, support_normal
from .rolling import rolling_reference
from .safety import LIMITS, validate_reference
from .simulation import timed_reference
from .spline import Settings, optimize, support_inset


def plan_screen(robot, atlas, ref, *, plane_contact=False):
    """Approximate 50 Hz map filter including both sides of every contact switch."""
    validate_reference(robot, ref)
    stride = max(1, round(.020 / robot.model.opt.timestep))
    changes = np.flatnonzero(np.any(np.diff(ref.contact, axis=0), axis=1))
    idx = np.unique(np.r_[0:len(ref.time):stride, changes, changes+1, len(ref.time)-1])
    pose, feet, mask = ref.pose[idx], ref.feet[idx], ref.contact[idx]
    points = feet
    if plane_contact:
        normal = support_normal(atlas)
        if normal is None or not ref.contact.all():
            raise ValueError("invalid_plane_contact")
        points = plane_rim(robot, pose, feet, normal)
    standing = points[mask]
    support = atlas.contacts(standing[:, :2])
    if (support.patch < 0).any():
        raise ValueError("missing_support")
    if not np.isfinite(support.z).all() or np.max(abs(support.z-standing[:, 2])) > .001:
        raise ValueError("support_height")
    if not atlas.wheel_ok(feet).all():
        raise ValueError("wheel_clearance")
    legs, centers, limits, reach = robot.ik(pose, feet)
    if not np.isfinite(legs).all() or reach.min() < 0 or limits.min() < LIMITS.joint_reserve_rad:
        raise ValueError("leg_reach_or_reserve")
    rotation = Rotation.from_euler("xyz", pose[:, 3:]).as_matrix()
    rim = points
    if not plane_contact:
        # Wheel axis in world coordinates. Use the lower rim of the finite cylinder.
        hip = legs[:, :, 0, None]
        axis = rotation[:, None, :, 1]*np.cos(hip) - rotation[:, None, :, 2]*np.sin(hip)
        z = axis[:, :, 2:]
        radial = axis*z - [0., 0., 1.]
        radial /= np.maximum(np.linalg.norm(radial, axis=2, keepdims=True), 1e-10)
        rim = centers + radial*robot.radius[:, None]
        rim -= axis * np.where(abs(z) < 1e-7, 0., np.sign(z)) * robot.half_width[:, None]
    com = robot.projected_com(pose, legs)
    inset = support_inset(com[:, :2], rim, mask).min()
    if not np.isfinite(inset) or inset < LIMITS.rim_reserve_m:
        raise ValueError("rim_reserve")
    # Cover an oriented body box by balls along the spine. The ESDF is discrete.
    _, hy, hz = atlas.robot.body_half_size
    spine = pose[:, None, :3] + rotation[:, None, :, 0]*atlas.spine[None, :, None]
    radius = np.linalg.norm([hy, hz, atlas.field.resolution/2])
    if not (atlas.field.distance(spine) >= radius+atlas.robot.clearance).all():
        raise ValueError("body_clearance")
    return dict(samples=len(idx), rim_m=float(inset), joint_rad=float(limits.min()))


def roll(robot, start, goal, offset_m, fraction, compression_m, *, speed=Settings().roll_speed):
    """Symmetric quintic lateral motion, fixed wheelbase during turns, level ground."""
    length = goal[0]-start[0]
    if length <= 0 or not np.allclose([goal[1]-start[1], start[2], goal[2]], 0.):
        raise ValueError("expected a forward X corridor")
    span = length*fraction

    def shape(x):
        u = np.clip(np.minimum(x, length-x)/span, 0., 1.)
        slope = offset_m*30*u**2*(1-u)**2*np.sign(length/2-x)/span
        return start[1]+offset_m*u**3*(10-15*u+6*u*u), np.arctan(slope)

    cfg = Settings()
    dt = robot.model.opt.timestep
    grid = np.linspace(0., length, 1001)
    _, yaw = shape(grid)
    pace = np.hypot(1/(speed*np.cos(yaw)), np.gradient(yaw, grid)/cfg.yaw_rate)
    clock = cumulative_trapezoid(pace, x=grid, initial=0.)
    ramp_s = .45
    duration = clock[-1]+ramp_s
    t = np.linspace(0., duration, int(np.ceil(duration/dt))+1)
    s = np.minimum(t, duration-t)
    u = np.minimum(s/ramp_s, 1.)
    phase = np.where(s < ramp_s, ramp_s*u**3*(1-.5*u), s-.5*ramp_s)
    x = np.interp(np.where(t <= duration/2, phase, clock[-1]-phase), clock, grid)
    half = np.full_like(x, robot.hips[0, 0]-compression_m)
    if compression_m:
        u = np.linspace(0., 1., round(.6/dt), endpoint=False)
        prep = robot.hips[0, 0]-compression_m*u**3*(10-15*u+6*u*u)
        half = np.r_[prep, half, prep[::-1]]
        x = np.pad(x, len(prep), mode="edge")
    x, half = (np.pad(v, round(.4/dt), mode="edge") for v in (x, half))
    y, yaw = shape(x)
    travel = cumulative_trapezoid(1/np.cos(yaw), x=x, initial=0.)
    return rolling_reference(robot, half, yaw, xy=np.c_[x+start[0], y], travel=travel)


def plan(robot, mapping, start, goal, *, validation=False):
    """Return frozen ablation selections, references and diagnostics before evaluation."""
    t0 = perf_counter()
    atlas = Atlas(mapping)
    refs, log = {}, {}
    atlas_ms = 1000*(perf_counter()-t0)

    def attempt(name, build):
        t = perf_counter()
        result = log[name] = {}
        try:
            ref = build()
            result["duration_s"] = float(ref.time[-1])
            result["yaw_rad"] = float(np.abs(np.diff(ref.pose[:, 5])).sum())
            ts = perf_counter()
            try:
                result.update(plan_screen(robot, atlas, ref))
            finally:
                result["screen_ms"] = 1000*(perf_counter()-ts)
            refs[name] = ref
        except ValueError as exc:
            result["reject"] = str(exc)
        result["ms"] = 1000*(perf_counter()-t)

    def lattice(pivot):
        planner = Planner(mapping, allow_pivot=pivot)
        guide = planner.plan(start, goal, smooth=False)
        return timed_reference(robot, optimize(robot, guide, atlas=planner.atlas),
                               rolling_atlas=atlas if validation else None)

    attempt("legacy", lambda: lattice(True))
    attempt("fixed", lambda: lattice(False))

    def sample(name, shift, width, compression, speed=Settings().roll_speed):
        params = dict(offset_m=shift, fraction=width, compression_m=compression, speed=speed)
        attempt(name, lambda: roll(robot, start, goal, **params))
        log[name]["parameters"] = params

    # Sample both directions and longitudinal spans independently of obstacle layout.
    for group, compression in (("nominal", 0.), ("short", .06)):
        for shift in (0., -.10, .10, -.15, .15):
            for width in ((.4,) if not shift else (.32, .42)):
                sample(f"{group}_{shift}_{width}", shift, width, compression)
    if validation:
        # Nine more nominal curves instead of nine compressed curves.
        for shift in (-.18, -.125, .125, .18):
            for width in (.32, .42):
                sample(f"extra_{shift}_{width}", shift, width, 0.)
        # Match the compressed straight control with a slower nominal straight.
        sample("extra_straight", 0., .4, 0., speed=.30)
    nominal = [k for k in refs if k.startswith("nominal_")]
    rolling = nominal + [k for k in refs if k.startswith("short_")]
    fixed = ["fixed"] if "fixed" in refs else []
    if fixed and refs["fixed"].contact.all():
        nominal.append("fixed")
        rolling.append("fixed")

    def choose(keys):
        return min(keys, key=lambda k: (refs[k].time[-1], k), default=None)

    choices = dict(legacy=choose(["legacy"] if "legacy" in refs else []),
                   fixed=choose(fixed), nominal=choose(nominal), rolling=choose(rolling),
                   hybrid=choose(rolling+fixed))
    if validation:
        extra = [k for k in refs if k.startswith("extra_")]
        choices["dense"] = choose(nominal+extra)
        choices["dense_hybrid"] = choose(nominal+extra+fixed)
    return choices, refs, log, atlas, atlas_ms

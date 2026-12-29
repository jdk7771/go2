"""Small M20 rolling-support counterfactuals. See README.md for assumptions."""

import numpy as np
from scipy.optimize import linprog

from cassr_m20.m20_kinematics import (
    M20_NOMINAL_BASE_HEIGHT as HEIGHT,
    M20_NOMINAL_FOOT_XY as XY,
    M20_WHEEL_RADIUS as RADIUS,
    calibrate_m20_all_workspaces,
    solve_leg_ik,
)
from cassr_m20.cassr import _convex_hull
from cassr_m20.quadruped_cassr import _polygon_halfspaces
from cassr_m20_demo import quad_stairs_scenario

# World frame in metres. FL lifts. FR, HL and HR support on the lower level.
SUPPORT = ("fr", "hl", "hr")
BASE_X = 0.09
HALF_WIDTH = XY["fl"][1]
STAIRS = quad_stairs_scenario()
STEP = STAIRS.surfaces[1]
EDGE = STEP.footprint[:, 0].min()
PAD = STAIRS.config.surface_clearance
WALL_GUARD = 0.01
FRONT_ROOM = EDGE - RADIUS - WALL_GUARD - BASE_X - XY["fr"][0]
MIN_LOAD = 0.05  # vertical force divided by total weight
SHIFT = 0.05  # m, rightward body shift
G = 9.81  # m/s^2
MU = 0.45  # illustrative, not measured
DURATION = 0.5  # s
PREP_TIME = 0.10  # s before liftoff
SPEED_LIMIT = 0.30  # m/s, forward wheel-centre speed
REAR_TRAVEL = 0.10  # m
MAX_ADVANCE = 0.15  # m, search bound
RISE_CLEARANCE = 0.03  # m
WORK = {leg: _polygon_halfspaces(_convex_hull(poly))
        for leg, poly in calibrate_m20_all_workspaces().items()}


def smooth(u: np.ndarray) -> np.ndarray:
    """Cubic blend with zero end speeds."""
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def x_slice(leg: str, relative_y: float) -> tuple[float, float]:
    """Intersect the calibrated XY workspace with a fixed lateral coordinate."""
    normal, rhs = WORK[leg]
    rem = rhs - normal[:, 1] * relative_y
    nx = normal[:, 0]
    assert np.all(rem[abs(nx) < 1e-10] >= 0)
    neg, pos = nx < -1e-10, nx > 1e-10
    return (rem[neg] / nx[neg]).max(), (rem[pos] / nx[pos]).min()


def reach(
    shift: float, travel: tuple[float, float, float], pre: bool = False,
    samples: int = 201, use_leg_workspace: bool = True,
) -> tuple[float, float, float]:
    """Max forward body travel, FL landing limit and minimum support share."""
    u = np.linspace(0, 1, samples)
    profile = np.ones_like(u) if pre else smooth(u)
    x = np.array([XY[j][0] for j in SUPPORT]) + profile[:, None] * travel
    fr, hl, hr = x.T
    # Flat contact, COM projected at (advance*u, -shift), zero acceleration
    # and angular momentum rate. Sum of vertical loads = 1.
    lam_hl = (HALF_WIDTH - shift) / (2 * HALF_WIDTH)
    assert lam_hl >= MIN_LOAD and np.all(fr > hr)
    lower = lam_hl * hl + MIN_LOAD * fr + (1 - lam_hl - MIN_LOAD) * hr
    upper = lam_hl * hl + MIN_LOAD * hr + (1 - lam_hl - MIN_LOAD) * fr
    if use_leg_workspace:
        for j, leg in enumerate(SUPPORT):
            lo, hi = x_slice(leg, XY[leg][1] + shift)
            lower = np.maximum(lower, x[:, j] - hi)
            upper = np.minimum(upper, x[:, j] - lo)
    assert lower[0] <= 0 <= upper[0]
    advance = min(MAX_ADVANCE, np.min(upper[1:] / u[1:]))
    assert advance >= max(0, np.max(lower[1:] / u[1:])) - 1e-9
    lam_fr = (advance * u - lam_hl * hl - (1 - lam_hl) * hr) / (fr - hr)
    min_share = min(lam_hl, lam_fr.min(), (1 - lam_hl - lam_fr).min())
    assert min_share >= MIN_LOAD - 1e-9
    # Keep FL landing y nominal relative to the shifted body.
    far = BASE_X + advance + x_slice("fl", HALF_WIDTH)[1]
    return advance, far, min_share


def check_example(shift: float, travel: tuple[float, float, float],
                  advance: float, target: float, pre: bool = False) -> None:
    """Sample a witness swing. Wheel clearance uses disks in the XZ slice."""
    u = np.linspace(0, 1, 501)
    move = np.ones_like(u) if pre else smooth(u)
    top = STEP.height + RISE_CLEARANCE
    z = top * smooth(u / 0.3) - RISE_CLEARANCE * smooth((u - 0.7) / 0.3)
    blend = smooth((u - 0.3) / 0.4)
    assert EDGE + PAD <= target <= STEP.footprint[:, 0].max() - PAD
    for k, t in enumerate(u):
        body = np.array([BASE_X + t * advance, -shift, HEIGHT])
        for leg, distance in zip((*SUPPORT, "fl"), (*travel, 0.0)):
            cx, cy = XY[leg] + [BASE_X + distance * move[k], 0.0]
            cz = RADIUS
            if leg == "fl":
                cx += (target - cx) * blend[k]
                cy -= shift * blend[k]
                cz += z[k]
            # Cross-section of the first step occupies x >= EDGE, z <= STEP.height.
            gap = np.hypot(max(EDGE - cx, 0), max(cz - STEP.height, 0)) - RADIUS
            assert gap >= -1e-9
            _, ok = solve_leg_ik(leg, np.array([cx, cy, cz]) - body,
                                 clamp_to_workspace=False)
            assert ok, (leg, k)


def preparation_bound() -> None:
    """Upper-bound any prior repositioning followed by equal wheel travel."""
    # With FL in swing, the left support alone carries fraction w of mg.
    w = (HALF_WIDTH - SHIFT) / (2 * HALF_WIDTH)
    equal = XY["fr"][0] * (1 - 2 * (w + MIN_LOAD)) + FRONT_ROOM
    assert np.isclose(equal, reach(SHIFT, (FRONT_ROOM,) * 3, use_leg_workspace=False)[0])
    # FR's TOTAL travel is bounded by the riser. Each rear wheel can gain
    # at most SPEED_LIMIT * PREP_TIME relative to FR before lift (no reverse).
    extra = min(SPEED_LIMIT * PREP_TIME, REAR_TRAVEL - FRONT_ROOM)
    upper = equal + (w + MIN_LOAD) * extra
    travel = (FRONT_ROOM, REAR_TRAVEL, FRONT_ROOM)
    assert 1.5 * max(travel) / DURATION <= SPEED_LIMIT + 1e-9
    moving = reach(SHIFT, travel, samples=1001)[0]
    speed, target = 0.18, 0.63  # m/s, m
    goal = speed * DURATION
    assert upper < goal < moving
    # Verify the target's support inequalities separately at all sample times.
    u = np.linspace(0, 1, 1001)
    fr, hl, hr = (np.array([XY[j][0] for j in SUPPORT])
                  + smooth(u)[:, None] * travel).T
    w_fr = (goal * u - w * hl - (1 - w) * hr) / (fr - hr)
    assert min(w_fr.min(), w, (1 - w - w_fr).min()) >= MIN_LOAD
    for leg, x in zip(SUPPORT, (fr, hl, hr)):
        lo, hi = x_slice(leg, XY[leg][1] + SHIFT)
        assert np.all((x - goal * u >= lo) & (x - goal * u <= hi))
    assert BASE_X + goal + x_slice("fl", HALF_WIDTH)[1] >= target
    check_example(SHIFT, travel, goal, target)
    need = (goal - equal) / ((w + MIN_LOAD) * SPEED_LIMIT)
    print(f"Preparation+equal upper {upper*100:.2f} cm; goal {goal*100:.2f} cm; "
          f"moving HL limit {moving*100:.2f} cm; preparation needs >= {need:.3f} s")


def accel_interval(slope_deg: float, facets: int = 16, tilted: str = "fr",
                   traction: float | None = None) -> tuple[float, float]:
    """Instantaneous a_x limits. Positive local slope rises along world +X."""
    # Variables are three XYZ ground reactions divided by mass, followed by ax.
    eq = np.zeros((6, 10))
    eq[0, -1] = -1
    rhs = np.array([0., 0., G, 0., 0., 0.])
    rows, bounds = [], []
    for j, leg in enumerate(SUPPORT):
        block = slice(3*j, 3*j+3)
        x, y = XY[leg] + [0, SHIFT]
        z = -HEIGHT
        eq[:3, block] = np.eye(3)
        eq[3:, block] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
        theta = np.deg2rad(slope_deg if leg == tilted else 0)
        n = np.array([-np.sin(theta), 0., np.cos(theta)])
        along = np.array([np.cos(theta), 0., np.sin(theta)])
        across = np.array([0., 1., 0.])
        # Inscribed polygon in the local Coulomb cone, plus vertical reserve.
        local = [np.array([0., 0., -1.]), -n]
        for angle in (np.arange(facets) + 0.5) * 2 * np.pi / facets:
            tangent = along * np.cos(angle) + across * np.sin(angle)
            local.append(tangent - MU * np.cos(np.pi / facets) * n)
        limits = [-MIN_LOAD * G] + [0.] * (len(local) - 1)
        if traction is not None:
            local.extend([along, -along])
            limits.extend([traction * G] * 2)
        mat = np.zeros((len(local), 10))
        mat[:, block] = local
        rows.extend(mat)
        bounds.extend(limits)
    result = []
    for sign in (1, -1):
        lp = linprog(sign * np.eye(10)[-1], A_ub=rows, b_ub=bounds, A_eq=eq,
                     b_eq=rhs, bounds=(None, None), method="highs")
        assert lp.success and np.max(np.abs(eq @ lp.x - rhs)) < 1e-7
        result.append(lp.x[-1])
    return tuple(result)


def main() -> None:
    """Compare independent perturbations without changing CASSR."""
    front, rear = FRONT_ROOM, REAR_TRAVEL
    cases = {
        "locked": (0., 0., 0.), "common": (front, front, front),
        "more_HR": (front, front, rear), "more_HL": (front, rear, front),
        "split": (front, rear, rear), "prepared": (front, rear, rear),
    }
    print(f"FR room {front*100:.2f} cm, FL landing x >= {(EDGE+PAD)*100:.2f} cm")
    for shift in (0.04, 0.05, 0.06):
        print(f"shift {shift*100:.0f} cm: body cm / speed m/s / FL x cm / min load")
        for name, travel in cases.items():
            pre = name == "prepared"
            if pre:
                travel = tuple(min(dx, x_slice(j, XY[j][1] + shift)[1] - XY[j][0])
                               for dx, j in zip(travel, SUPPORT))
            d, far, share = reach(shift, travel, pre)
            assert abs(d - reach(shift, travel, pre, 1001)[0]) < 1e-5
            print(f"{name:>10} {d*100:6.2f} {d/DURATION:6.3f} {far*100:6.2f} {share:.4f}")
            if far >= EDGE + PAD:
                check_example(shift, travel, d, far, pre)
    # Hold FL's candidate line and workspace fixed. Remove only the conservative
    # support workspace screen, then verify both boundary motions by actual IK.
    print("Support IK check: shift cm / mode / body cm / FL x cm")
    for shift in (0.04, 0.05, 0.06):
        for name, travel in cases.items():
            pre = name == "prepared"
            d, far, _ = reach(shift, travel, pre, 1001, use_leg_workspace=False)
            check_example(shift, travel, d, far, pre)
            print(f"{shift*100:.0f} {name:>10} {d*100:6.2f} {far*100:6.2f}")
    preparation_bound()
    for leg in SUPPORT:
        for angle in (-25, -15, 0, 15, 25):
            a_min, a_max = accel_interval(angle, tilted=leg)
            fine = accel_interval(angle, 64, tilted=leg)
            limited = accel_interval(angle, 64, tilted=leg, traction=0.10)
            assert fine[0] <= limited[0] + 1e-7 and limited[1] <= fine[1] + 1e-7
            assert fine[0] <= a_min + 1e-7 and a_max <= fine[1] + 1e-7
            print(f"{leg} {angle:+3} deg: [{a_min:.3f}, {a_max:.3f}] m/s^2; "
                  f"64 facets [{fine[0]:.3f}, {fine[1]:.3f}]; "
                  f"traction capped [{limited[0]:.3f}, {limited[1]:.3f}]")


if __name__ == "__main__":
    main()

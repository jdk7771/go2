"""Plan symmetric half wheelbases on monotone yaw arcs with free straight links."""

from math import isfinite
from typing import Sequence

Interval = tuple[float, float]
Domain = list[Interval]
_EPS = 1e-12


def _merge(parts: Domain) -> Domain:
    merged = []
    for lo, hi in sorted(parts):
        if merged and lo <= merged[-1][1] + _EPS:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def backward(yaw_rad: Sequence[float], windows_m: Sequence[Domain],
             bound_m: float, *, hull: bool = False) -> list[Domain]:
    """Return admissible s = integral(l d_yaw) in m, ending at s=0.

    hull=True relaxes each predecessor to its convex hull for comparison.
    """
    if not isfinite(bound_m) or bound_m < 0 or len(yaw_rad) != len(windows_m):
        raise ValueError("invalid state bound or segment count")
    sets = [[(0., 0.)]]
    for u, windows in zip(reversed(yaw_rad), reversed(windows_m)):
        if not isfinite(u) or any(not 0 < a <= b or not isfinite(b) for a, b in windows):
            raise ValueError("expected finite yaw and positive ordered half wheelbases")
        parts = []
        for a, b in windows:
            p, q = sorted((u*a, u*b))
            for lo, hi in sets[-1]:
                left, right = max(-bound_m, lo-q), min(bound_m, hi-p)
                if left <= right + _EPS:
                    parts.append((left, max(left, right)))
        merged = _merge(parts)
        if hull and merged:
            merged = [(merged[0][0], merged[-1][1])]
        sets.append(merged)
    return sets[::-1]


def recover(yaw_rad: Sequence[float], windows_m: Sequence[Domain],
            sets: Sequence[Domain], nominal_m: float) -> list[float] | None:
    """Prefer nominal extension among controls reaching the next allowed set."""
    if len(sets) != len(yaw_rad)+1 or len(windows_m) != len(yaw_rad):
        raise ValueError("inconsistent problem lengths")
    if not isfinite(nominal_m) or nominal_m <= 0:
        raise ValueError("expected positive nominal half wheelbase")
    state = 0.
    profile = []
    for u, windows, targets in zip(yaw_rad, windows_m, sets[1:]):
        choices = []
        for lo, hi in targets:
            for a, b in windows:
                if u == 0:
                    if not lo-_EPS <= state <= hi+_EPS:
                        continue
                    left, right = a, b
                else:
                    p, q = sorted(((lo-state)/u, (hi-state)/u))
                    left, right = max(a, p), min(b, q)
                    if left > right + _EPS:
                        continue
                choices.append(min(max(nominal_m, left), right))
        if not choices:
            return None
        length = min(choices, key=lambda x: (abs(x-nominal_m), x))
        state += u*length
        profile.append(float(length))
    return profile

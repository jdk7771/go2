"""Map records and analytical surface geometry."""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class SurfaceRole(str, Enum):
    UNCERTAIN = "UNCERTAIN"
    SUPPORT = "SUPPORT"
    CEILING = "CEILING"
    WALL = "WALL"


class SurfaceModel(str, Enum):
    PLANE = "PLANE"
    QUADRIC = "QUADRIC"


class Relation(str, Enum):
    CONTINUOUS = "CONTINUOUS"
    STEP = "STEP"
    GAP = "GAP"
    OVERHEAD = "OVERHEAD"


def design(uv):
    uv = np.asarray(uv)
    u, v = uv[..., 0], uv[..., 1]
    return np.stack((np.ones_like(u), u, v, u*u, u*v, v*v), axis=-1)


@dataclass(frozen=True)
class ImplicitQuadric:
    A: np.ndarray
    b: np.ndarray
    c: float

    @classmethod
    def from_local(cls, origin, frame, coefficients):
        a0, a1, a2, a3, a4, a5 = coefficients
        local_a = np.array([[-a3, -a4/2, 0], [-a4/2, -a5, 0], [0, 0, 0]])
        A = frame @ local_a @ frame.T
        rotated_b = frame @ (-a1/2, -a2/2, 0.5)
        return cls(A, rotated_b - A @ origin, float(origin @ (A @ origin - 2*rotated_b) - a0))

    def value(self, points):
        points = np.asarray(points)
        return np.sum((points @ self.A + 2*self.b) * points, axis=-1) + self.c

    def gradient(self, points):
        return 2 * (np.asarray(points) @ self.A + self.b)

    def normal(self, points):
        gradient = self.gradient(points)
        return gradient / np.linalg.norm(gradient, axis=-1, keepdims=True)

    def distance_gradient(self, points):
        """First-order Taubin distance and its exact analytical derivative."""
        gradient = self.gradient(points)
        magnitude = np.linalg.norm(gradient, axis=-1)
        distance = self.value(points) / magnitude
        derivative = gradient / magnitude[..., None] - (
            2 * distance / magnitude**2
        )[..., None] * (gradient @ self.A)
        return distance, derivative

    def vertical_roots(self, x, y, z_reference=0.):
        # Translate the constant term to the patch's own altitude before solving.
        reference = np.array([x, y, z_reference])
        a = self.A[2, 2]
        b = self.gradient(reference)[2]
        c = self.value(reference)
        if abs(a) < 1e-10:
            return () if abs(b) < 1e-12 else (float(z_reference - c/b),)
        discriminant = b*b - 4*a*c
        tolerance = 16*np.finfo(float).eps*(b*b + abs(4*a*c))
        if discriminant < -tolerance:
            return ()
        if discriminant <= tolerance:
            return (float(z_reference - b/(2*a)),)
        q = -0.5 * (b + np.copysign(np.sqrt(discriminant), b))
        return tuple(sorted((float(z_reference + q/a), float(z_reference + c/q))))


@dataclass(frozen=True)
class BoundedDomain:
    origin_uv: np.ndarray
    resolution: float
    occupied: np.ndarray
    signed_distance: np.ndarray
    outer_contours_uv: tuple[np.ndarray, ...]
    hole_contours_uv: tuple[np.ndarray, ...]
    observed_bounds: tuple[np.ndarray, np.ndarray]

    def _interpolation(self, uv):
        uv = np.asarray(uv, dtype=float)
        position = (uv - self.origin_uv) / self.resolution
        clipped = np.clip(position, 0, np.array(self.occupied.shape) - 1)
        ij = np.minimum(clipped.astype(int), np.array(self.occupied.shape) - 2)
        fractions = clipped - ij
        s, t = fractions[..., 0], fractions[..., 1]
        i, j = ij[..., 0], ij[..., 1]
        grid = self.signed_distance
        a, b, c, d = grid[i, j], grid[i+1, j], grid[i, j+1], grid[i+1, j+1]
        distance = (1-t)*((1-s)*a + s*b) + t*((1-s)*c + s*d)
        offset = position - clipped
        return distance, offset, (a, b, c, d, s, t)

    def distance(self, uv):
        distance, offset, _ = self._interpolation(uv)
        distance -= np.hypot(offset[..., 0], offset[..., 1])*self.resolution
        return np.minimum(distance, self._extent_margins(uv).min(axis=-1))

    def _extent_margins(self, uv):
        lower, upper = self.observed_bounds
        return np.concatenate((np.asarray(uv)-lower, upper-np.asarray(uv)), axis=-1)

    def distance_gradient(self, uv):
        distance, offset, (a, b, c, d, s, t) = self._interpolation(uv)
        derivative = np.stack(((1-t)*(b-a) + t*(d-c), (1-s)*(c-a) + s*(d-b)), axis=-1)
        length = np.linalg.norm(offset, axis=-1)
        derivative = derivative / self.resolution * (offset == 0)
        derivative -= offset / np.where(length > 0, length, 1)[..., None]
        distance -= length*self.resolution
        extents = self._extent_margins(uv)
        active = extents.argmin(axis=-1)
        margin = extents.min(axis=-1)
        edges = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        return np.minimum(distance, margin), np.where((distance <= margin)[..., None], derivative, edges[active])

    def contains(self, uv):
        return self.distance(uv) >= -1e-12

    @property
    def max_width(self):
        return float(min(2*self.signed_distance.max(), np.min(self.observed_bounds[1]-self.observed_bounds[0])))

    @property
    def contours(self):
        return self.outer_contours_uv + self.hole_contours_uv


@dataclass(frozen=True)
class FitError:
    rmse_m: float
    mae_m: float
    p95_error_m: float
    max_error_m: float
    inlier_count: int
    covariance: np.ndarray


@dataclass(frozen=True)
class TransitionPortal:
    relation: Relation
    src_id: int
    dst_id: int
    src_point: np.ndarray
    dst_point: np.ndarray
    delta_z: float
    gap_width: float
    crest_height: float = 0.
    ceiling_clearance: tuple[float, float] = (float("inf"), float("inf"))


@dataclass(frozen=True)
class SurfaceHit:
    patch_id: int
    layer_id: int
    point: np.ndarray
    normal: np.ndarray
    margin: float


@dataclass
class SurfacePatch:
    id: int
    role: SurfaceRole
    model: SurfaceModel
    origin: np.ndarray
    frame: np.ndarray
    coefficients: np.ndarray
    quadric: ImplicitQuadric
    domain: BoundedDomain
    error: FitError
    point_indices: np.ndarray
    bounds: tuple[np.ndarray, np.ndarray]
    layer_id: int = -1
    neighbors: list[TransitionPortal] = field(default_factory=list)
    support_confidence: float = 1.0
    density_confidence: float = 1.0
    ray_verified: bool = False

    def local(self, xyz):
        return (np.asarray(xyz) - self.origin) @ self.frame

    def surface_points(self, uv):
        height = design(uv) @ self.coefficients
        return self.origin + np.concatenate((uv, height[..., None]), axis=-1) @ self.frame.T

    def vertical_hits(self, x, y, *, slack=0.):
        result = []
        z_slack = max(slack, 0.12) if slack > 0. else 0.
        pad = np.array([slack, slack, z_slack]) + 1e-10
        if x < self.bounds[0][0] - pad[0] or x > self.bounds[1][0] + pad[0] or y < self.bounds[0][1] - pad[1] or y > self.bounds[1][1] + pad[1]:
            return result
        for z in self.quadric.vertical_roots(x, y, self.origin[2]):
            if z < self.bounds[0][2] - pad[2] or z > self.bounds[1][2] + pad[2]:
                continue
            p = np.array([x, y, z])
            margin = self.domain.distance(self.local(p)[:2])
            if margin >= -slack - 1e-12:
                result.append(SurfaceHit(self.id, self.layer_id, p, self.quadric.normal(p), float(margin)))
        return result

    def bounded_distance(self, xyz):
        """Return distance, world derivative, and the separate domain constraint."""
        distance, gradient = self.quadric.distance_gradient(xyz)
        margin, tangent_gradient = self.domain.distance_gradient(self.local(xyz)[..., :2])
        return distance, gradient, margin, tangent_gradient @ self.frame[:, :2].T

    def prediction_std(self, uv):
        phi = design(uv)
        return np.sqrt(np.maximum(0, np.sum((phi @ self.error.covariance)*phi, axis=-1)))

    def curvatures(self, uv):
        """Return the two signed principal, Gaussian and mean curvatures."""
        a = self.coefficients
        u, v = np.moveaxis(np.asarray(uv), -1, 0)
        du, dv = a[1] + 2*a[3]*u + a[4]*v, a[2] + a[4]*u + 2*a[5]*v
        E, F, G = 1+du**2, du*dv, 1+dv**2
        scale = np.sqrt(1+du**2+dv**2)
        L, M, N = 2*a[3]/scale, a[4]/scale, 2*a[5]/scale
        det = E*G-F**2
        mean, gaussian = (E*N + G*L - 2*F*M)/(2*det), (L*N-M**2)/det
        spread = np.sqrt(np.maximum(0, mean**2 - gaussian))
        return mean-spread, mean+spread, gaussian, mean


class VoxelState(int, Enum):
    FREE = -1
    UNKNOWN = 0
    OCCUPIED = 1


@dataclass(frozen=True)
class VoxelField:
    """Unified world-aligned 3D field holding sensor log-odds and obstacle ESDF."""

    origin: np.ndarray
    resolution: float
    occupied: np.ndarray
    signed_distance: np.ndarray
    log_odds: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 0), dtype=np.float32))

    @property
    def corner(self):
        return self.origin - self.resolution / 2

    def state_at(self, xyz):
        if not self.log_odds.size:
            shape = np.asarray(xyz).shape[:-1]
            return VoxelState.UNKNOWN if not shape else np.full(shape, VoxelState.UNKNOWN, dtype=np.int8)
        cells = np.floor((np.asarray(xyz) - self.corner)/self.resolution + 1e-10).astype(int)
        inside = np.all((cells >= 0) & (cells < self.log_odds.shape), axis=-1)
        state = np.full(cells.shape[:-1], VoxelState.UNKNOWN, dtype=np.int8)
        evidence = self.log_odds[tuple(cells[inside].T)]
        state[inside] = np.where(evidence >= .4, VoxelState.OCCUPIED,
                                 np.where(evidence <= -.35, VoxelState.FREE, VoxelState.UNKNOWN))
        return int(state.item()) if state.ndim == 0 else state

    def distance_gradient(self, xyz):
        """Trilinear sample, or (-inf, zero gradient) outside the grid."""
        position = (np.asarray(xyz, dtype=float) - self.origin) / self.resolution
        limits = np.array(self.occupied.shape) - 1
        inside = np.all((position >= -1e-10) & (position <= limits + 1e-10), axis=-1)
        clipped = np.clip(position, 0, limits)
        cell = np.minimum(clipped.astype(int), limits - 1)
        fraction = clipped - cell
        if np.isposinf(self.signed_distance.flat[0]):
            return np.where(inside, np.inf, -np.inf), np.zeros_like(position)
        if np.isneginf(self.signed_distance.flat[0]):
            return np.full(inside.shape, -np.inf), np.zeros_like(position)
        i, j, k = np.moveaxis(cell, -1, 0)
        s, t, u = np.moveaxis(fraction, -1, 0)
        grid = self.signed_distance
        a = grid[i, j, k]*(1-u) + grid[i, j, k+1]*u
        b = grid[i+1, j, k]*(1-u) + grid[i+1, j, k+1]*u
        c = grid[i, j+1, k]*(1-u) + grid[i, j+1, k+1]*u
        d = grid[i+1, j+1, k]*(1-u) + grid[i+1, j+1, k+1]*u
        distance = (1-t)*((1-s)*a + s*b) + t*((1-s)*c + s*d)
        gx = (1-t)*(b-a) + t*(d-c)
        gy = (1-s)*(c-a) + s*(d-b)
        gz = ((1-t)*((1-s)*(grid[i, j, k+1]-grid[i, j, k]) +
                     s*(grid[i+1, j, k+1]-grid[i+1, j, k])) +
              t*((1-s)*(grid[i, j+1, k+1]-grid[i, j+1, k]) +
                 s*(grid[i+1, j+1, k+1]-grid[i+1, j+1, k])))
        gradient = np.stack((gx, gy, gz), axis=-1) / self.resolution
        return np.where(inside, distance, -np.inf), np.where(inside[..., None], gradient, 0.)

    def distance(self, xyz):
        return self.distance_gradient(xyz)[0]


LocalESDF = VoxelField
ThreeStateGrid = VoxelField


@dataclass(frozen=True)
class FeasiblePose:
    layer_id: int
    height_interval: tuple[float, float]
    nominal_height: float
    roll: float
    pitch: float
    wheel_hits: tuple[SurfaceHit, ...]
    wheel_margins: tuple[float, ...]
    obstacle_margin: float
    verified_interval: tuple[float, float] | None = None
    unknown_fraction: float = 1.0


class TrajectoryStatus(str, Enum):
    VERIFIED_FREE = "VERIFIED_FREE"
    CAUTIOUS_UNKNOWN = "CAUTIOUS_UNKNOWN"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class TrajectoryCheck:
    status: TrajectoryStatus
    safe_distance: float
    total_distance: float
    min_obstacle_margin: float
    unknown_fraction: float

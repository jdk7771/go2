"""Configuration. Distances are in metres unless specified otherwise."""

import json
from dataclasses import dataclass, fields


class JsonConfig:
    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as stream:
            values = json.load(stream)
        defaults = cls()
        for field in fields(cls):
            if field.name in values and isinstance(getattr(defaults, field.name), tuple):
                values[field.name] = tuple(
                    tuple(value) if isinstance(value, list) else value
                    for value in values[field.name]
                )
        return cls(**values)


@dataclass(frozen=True)
class MapConfig(JsonConfig):
    window_xy: tuple[float, float] = (3.0, 3.0)
    z_limits: tuple[float, float] = (-0.65, 1.45)
    voxel_size: float = 0.02
    normal_radius: float = 0.12
    max_neighbors: int = 16
    region_radius: float = 0.10
    region_angle_deg: float = 14.0
    region_plane_distance: float = 0.022
    seed_variation: float = 0.035
    grow_variation: float = 0.045
    min_region_points: int = 18
    absorb_radius: float = 0.065
    absorb_residual: float = 0.018
    support_angle_deg: float = 38.0
    min_support_confidence: float = 0.65
    min_support_width: float = 0.06
    fit_vertical_walls: bool = True
    regularization: float = 1e-6
    plane_rmse: float = 0.0065
    plane_p95: float = 0.013
    quadric_improvement: float = 0.0018
    quadric_normal_p90_deg: float = 9.0
    split_rmse: float = 0.012
    split_p95: float = 0.026
    min_split_extent: float = 0.30
    split_overlap: float = 0.06
    domain_resolution: float = 0.035
    close_domain: bool = True
    esdf_resolution: float = 0.04
    esdf_padding: float = 0.12
    portal_spacing: float = 0.06
    portal_cluster_size: float = 0.18
    min_portal_hole_width: float = 0.12
    min_portal_hole_area: float = 0.03
    xy_index_size: float = 0.25
    verified_support_confidence: float = 0.85

    def __post_init__(self):
        if (len(self.window_xy) != 2 or min(self.window_xy) <= 0 or
                len(self.z_limits) != 2 or self.z_limits[0] >= self.z_limits[1]):
            raise ValueError("invalid mapping window")
        if min(self.voxel_size, self.normal_radius, self.region_radius, self.absorb_radius,
               self.domain_resolution, self.esdf_resolution, self.portal_spacing, self.portal_cluster_size,
               self.xy_index_size, self.regularization, self.min_split_extent) <= 0:
            raise ValueError("mapping scales and regularization must be positive")
        if min(self.min_portal_hole_width, self.min_portal_hole_area) < 0:
            raise ValueError("minimum portal hole dimensions must be nonnegative")
        if (self.max_neighbors < 6 or self.min_region_points < 6 or
                not 0 <= self.seed_variation <= self.grow_variation <= 1 / 3 or
                not 0 <= self.split_overlap < self.min_split_extent / 2 or
                self.esdf_padding < self.esdf_resolution or
                not 0. <= self.min_support_confidence <= self.verified_support_confidence <= 1.):
            raise ValueError("invalid segmentation, split, or ESDF parameters")


@dataclass(frozen=True)
class RobotEnvelopeConfig(JsonConfig):
    """Body heights are measured perpendicular to the local wheel support plane."""

    body_half_size: tuple[float, float, float] = (0.375, 0.115, 0.07)
    wheel_xy: tuple[tuple[float, float], ...] = (
        (0.3141, 0.226576), (0.3141, -0.226576), (-0.3141, 0.226576), (-0.3141, -0.226576)
    )
    wheel_radius: float = 0.09
    nominal_height: float = 0.40
    min_body_height: float = 0.22
    max_body_height: float = 0.52
    clearance: float = 0.02
    height_step: float = 0.02

    def __post_init__(self):
        if (len(self.body_half_size) != 3 or min(self.body_half_size) <= 0 or
                len(self.wheel_xy) != 4 or any(len(wheel) != 2 for wheel in self.wheel_xy) or
                not 0 < self.min_body_height <= self.nominal_height <= self.max_body_height or
                self.wheel_radius <= 0 or self.clearance < 0 or self.height_step <= 0):
            raise ValueError("invalid robot geometry envelope")

"""Multi-layer piecewise quadric environment representation."""

from .config import MapConfig, RobotEnvelopeConfig
from planning.feasibility import ObstacleBuckets, feasible_poses, verify_swept_trajectory
from .io import read_cloud, read_pcd
from .map_builder import PiecewiseQuadricMap
from .types import (
    BoundedDomain, FeasiblePose, FitError, ImplicitQuadric, LocalESDF, Relation,
    SurfaceHit, SurfaceModel, SurfacePatch, SurfaceRole, ThreeStateGrid, TrajectoryCheck,
    TrajectoryStatus, TransitionPortal, VoxelField, VoxelState,
)

__all__ = [
    "BoundedDomain", "FeasiblePose", "FitError", "ImplicitQuadric", "LocalESDF", "MapConfig",
    "ObstacleBuckets", "PiecewiseQuadricMap", "Relation", "RobotEnvelopeConfig", "SurfaceHit",
    "SurfaceModel", "SurfacePatch", "SurfaceRole", "ThreeStateGrid", "TrajectoryCheck",
    "TrajectoryStatus", "TransitionPortal", "VoxelField", "VoxelState", "feasible_poses",
    "read_cloud", "read_pcd", "verify_swept_trajectory",
]

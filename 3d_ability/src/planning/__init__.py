"""Planning-side geometric feasibility, cross-layer reachability and corridor checks."""

from .feasibility import ObstacleBuckets, body_samples, feasible_poses, verify_swept_trajectory

__all__ = ["ObstacleBuckets", "body_samples", "feasible_poses", "verify_swept_trajectory"]

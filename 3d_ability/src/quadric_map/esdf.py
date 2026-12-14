"""Thin compatibility wrapper over the unified VoxelField."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .occupancy import attach_esdf, grid_bounds
from .types import VoxelField


def make_esdf(obstacles, lower, upper, config, edt=distance_transform_edt):
    h = config.esdf_resolution
    corner, shape = grid_bounds(lower, upper, h, config.esdf_padding)
    base = VoxelField(corner + h/2, h, np.empty((0, 0, 0), bool), np.empty((0, 0, 0)),
                      np.zeros(shape, dtype=np.float32))
    return attach_esdf(base, obstacles, edt)

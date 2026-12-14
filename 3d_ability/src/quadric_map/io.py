"""Point cloud readers and centroid voxelization."""

from pathlib import Path

import numpy as np


def finite_points(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("point cloud must be an N x 3 or wider array")
    xyz = points[:, :3]
    return np.ascontiguousarray(xyz[np.isfinite(xyz).all(axis=1)])


def read_pcd(path):
    """Read ASCII and little-endian binary PCD with arbitrary ancillary fields."""
    with open(path, "rb") as stream:
        header = {}
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("missing PCD DATA header")
            parts = line.decode("ascii").split()
            if parts and not parts[0].startswith("#"):
                key, *values = parts
                header[key] = values
                if key == "DATA":
                    break
        try:
            names = header["FIELDS"]
            counts = list(map(int, header.get("COUNT", ["1"] * len(names))))
            n_points = int(header["POINTS"][0])
            mode = header["DATA"][0]
            xyz = [names.index(axis) for axis in "xyz"]
            if (len(counts) != len(names) or len(set(names)) != len(names)
                    or min(counts) < 1 or n_points < 0 or any(counts[i] != 1 for i in xyz)):
                raise ValueError("invalid PCD fields or point count")
            if mode == "ascii":
                if not n_points and not stream.read().strip():
                    return np.empty((0, 3))
                data = np.loadtxt(stream, ndmin=2)
                if data.shape != (n_points, sum(counts)):
                    raise ValueError("PCD ASCII data does not match header")
                offsets = np.cumsum([0, *counts[:-1]])
                return finite_points(data[:, offsets[xyz]])
            if mode != "binary":
                raise ValueError(f"unsupported PCD DATA mode {mode}")
            kinds = {"F": "f", "I": "i", "U": "u"}
            sizes, types = header["SIZE"], header["TYPE"]
            if len(sizes) != len(names) or len(types) != len(names):
                raise ValueError("PCD SIZE and TYPE must match FIELDS")
            dtype = np.dtype([
                (name, "<" + kinds[kind] + size, (count,))
                for name, kind, size, count in zip(names, types, sizes, counts)
            ])
            payload = stream.read()
            if len(payload) != n_points * dtype.itemsize:
                raise ValueError("PCD binary data does not match header")
            data = np.frombuffer(payload, dtype=dtype)
            return finite_points(np.column_stack([data[axis][:, 0] for axis in "xyz"]))
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("invalid PCD header") from error


def read_cloud(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pcd":
        return read_pcd(path)
    if suffix == ".npy":
        return finite_points(np.load(path, allow_pickle=False))
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return finite_points(data["points"])
    return finite_points(np.loadtxt(path, delimiter="," if suffix == ".csv" else None, ndmin=2))


def window_bounds(center, config):
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("center must be a finite XYZ vector")
    hx, hy = np.asarray(config.window_xy) / 2
    return center + (-hx, -hy, config.z_limits[0]), center + (hx, hy, config.z_limits[1])


def crop(points, lower, upper):
    points = finite_points(points)
    return points[np.all((points >= lower) & (points <= upper), axis=1)]


def voxel_centroids(points, origin, size):
    """Return centroids, sample counts and the domain voxel of each input point."""
    cells = np.floor((points - origin) / size + 1e-10).astype(np.int64)
    shifted = cells + (1 << 19)
    if np.all((shifted >= 0) & (shifted < (1 << 20))):
        keys = (shifted[:, 0] << 40) | (shifted[:, 1] << 20) | shifted[:, 2]
        _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    else:
        _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    sums = np.column_stack([
        np.bincount(inverse, weights=axis, minlength=len(counts)) for axis in points.T
    ])
    return sums / counts[:, None], counts, inverse

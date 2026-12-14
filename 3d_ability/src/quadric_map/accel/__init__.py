"""Compile and bind the optional C++17 kernels on first use of the cpp backend."""

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np

from ..fitting import _Fit
from ..types import FitError, SurfaceModel


def _load_library():
    source = Path(__file__).with_name("fast_kernels.cpp")
    compiler = shlex.split(os.environ.get("CXX", "g++"))
    eigen = os.environ.get("EIGEN3_INCLUDE_DIR", "/usr/include/eigen3")
    flags = ["-O3", "-march=native", "-std=c++17", "-fopenmp", "-shared", "-fPIC", f"-I{eigen}"]
    cpu = Path("/proc/cpuinfo")
    instruction_set = next((line for line in cpu.read_text().splitlines()
                            if line.startswith("flags")), "") if cpu.exists() else ""
    signature = hashlib.sha256(source.read_bytes() + repr((compiler, flags, instruction_set)).encode())
    cache = Path(tempfile.gettempdir()) / f"quadric-map-{os.getuid()}"
    cache.mkdir(mode=0o700, exist_ok=True)
    status = cache.lstat()
    if cache.is_symlink() or status.st_uid != os.getuid() or status.st_mode & 0o077:
        raise RuntimeError(f"C++ cache directory must be private and owned by this user: {cache}")
    target = cache / f"_fast_kernels_{signature.hexdigest()[:16]}.so"
    with open(cache / "build.lock", "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                artifact = Path(work) / target.name
                try:
                    subprocess.run(
                        [*compiler, *flags, str(source), "-o", str(artifact)], check=True,
                        capture_output=True, text=True,
                    )
                except (OSError, subprocess.CalledProcessError) as error:
                    raise RuntimeError(f"C++ backend build failed: {getattr(error, 'stderr', None) or error}") from error
                artifact.replace(target)
    return ctypes.CDLL(str(target))


class NativeKernels:
    def __init__(self, threads):
        self.threads = threads
        self.library = _load_library()
        dbl, i32, u8 = (np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
                        for dtype in (np.float64, np.int32, np.uint8))
        integer, real = ctypes.c_int, ctypes.c_double
        signatures = {
            "qm_normals": [dbl, integer, real, integer, integer, dbl, dbl],
            "qm_regions": [dbl, dbl, dbl, integer, real, real, real, real, real, i32],
            "qm_absorb": [dbl, integer, i32, dbl, real, real, integer, i32],
            "qm_fit": [dbl, i32, i32, integer, real, real, real, real, integer, dbl],
            "qm_edt": [u8, integer, integer, integer, integer, dbl],
            "qm_raycast_logodds": [dbl, dbl, i32, integer, integer, integer, integer, integer, i32],
            "qm_domains_batch": [u8, i32, i32, integer, real, integer, integer, dbl],
        }
        for name, args in signatures.items():
            kernel = getattr(self.library, name)
            kernel.argtypes = args
            kernel.restype = None

    def normals(self, points, config):
        normals, variation = np.empty_like(points), np.empty(len(points))
        self.library.qm_normals(points, len(points), config.normal_radius, config.max_neighbors,
                                self.threads, normals, variation)
        return normals, variation

    def regions(self, points, normals, variation, config):
        labels = np.empty(len(points), dtype=np.int32)
        self.library.qm_regions(points, normals, variation, len(points), config.region_radius,
                                np.cos(np.deg2rad(config.region_angle_deg)), config.region_plane_distance,
                                config.seed_variation, config.grow_variation, labels)
        return labels

    def absorb(self, points, owners, quadrics, config):
        coefficients = np.array([np.r_[q.A.ravel(), q.b, q.c] for q in quadrics])
        assignments = np.empty_like(owners)
        self.library.qm_absorb(points, len(points), owners, coefficients, config.absorb_radius,
                               config.absorb_residual, self.threads, assignments)
        return assignments

    def fit_many(self, points, groups, config):
        if not groups:
            return []
        offsets = np.r_[0, np.cumsum([len(group) for group in groups])].astype(np.int32)
        indices = np.concatenate(groups).astype(np.int32)
        output = np.empty((len(groups), 59))
        self.library.qm_fit(points, indices, offsets, len(groups), config.regularization,
                            config.plane_rmse, config.plane_p95, config.quadric_improvement,
                            self.threads, output)
        return [
            _Fit(row[:3], row[3:12].reshape(3, 3), row[12:18],
                 SurfaceModel.QUADRIC if row[22] else SurfaceModel.PLANE,
                 FitError(*row[18:22], len(group), row[23:].reshape(6, 6)))
            for row, group in zip(output, groups)
        ]

    def edt(self, occupied):
        if occupied.ndim not in (2, 3) or occupied.size == 0:
            raise ValueError("EDT requires a nonempty 2D or 3D mask")
        shape = occupied.shape if occupied.ndim == 3 else (*occupied.shape, 1)
        data = np.ascontiguousarray(occupied, dtype=np.uint8)
        out = np.empty(occupied.shape)
        self.library.qm_edt(data, *shape, self.threads, out)
        return out

    def raycast(self, starts, ends, hits, free):
        self.library.qm_raycast_logodds(starts, ends, hits, len(hits), *free.shape, self.threads, free)

    def domains(self, masks, config):
        shapes = np.asarray([mask.shape for mask in masks], dtype=np.int32)
        offsets = np.r_[0, np.cumsum([mask.size for mask in masks])].astype(np.int32)
        data = np.concatenate([mask.ravel() for mask in masks]).astype(np.uint8)
        signed = np.empty(len(data))
        self.library.qm_domains_batch(data, offsets, shapes, len(masks), config.domain_resolution,
                                      config.close_domain, self.threads, signed)
        return [(data[lo:hi].reshape(shape).astype(bool), signed[lo:hi].reshape(shape))
                for lo, hi, shape in zip(offsets, offsets[1:], shapes)]

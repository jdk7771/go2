import os
from pathlib import Path
import shutil
from time import perf_counter
import unittest

import numpy as np
from scipy.ndimage import distance_transform_edt

from quadric_map import MapConfig, PiecewiseQuadricMap
from quadric_map.accel import NativeKernels
from quadric_map.scenes import sample_scenes, synthetic_scenes
from quadric_map.segmentation import normals_python

ROOT = Path(__file__).resolve().parents[1]
HAS_NATIVE = (shutil.which(os.environ.get("CXX", "g++").split()[0]) is not None and
              (Path(os.environ.get("EIGEN3_INCLUDE_DIR", "/usr/include/eigen3"))/"Eigen/Core").is_file())


@unittest.skipUnless(HAS_NATIVE, "requires a C++17 compiler and Eigen3 headers")
class AccelerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.python = PiecewiseQuadricMap()
        cls.cpp = PiecewiseQuadricMap(backend="cpp", threads=4)

    def test_exact_edt_in_2d_and_3d(self):
        kernels = NativeKernels(4)
        rng = np.random.default_rng(29)
        for shape in ((41, 38), (38, 42, 37), (3, 7, 1)):
            for mask in (rng.uniform(size=shape) < .35, np.ones(shape, bool), np.zeros(shape, bool)):
                np.testing.assert_allclose(kernels.edt(mask), distance_transform_edt(mask), atol=1e-12, rtol=0.)

    def test_geometry_in_all_synthetic_and_pcd_scenes(self):
        for scene in (*synthetic_scenes(), *sample_scenes(ROOT/"data/samples")):
            with self.subTest(scene=scene.name):
                reference = self.python.build(scene.points, center=scene.center)
                actual = self.cpp.build(scene.points, center=scene.center)
                self.assertEqual(len(reference.patches), len(actual.patches))
                np.testing.assert_array_equal(reference.esdf.occupied, actual.esdf.occupied)
                np.testing.assert_allclose(reference.esdf.signed_distance, actual.esdf.signed_distance,
                                           atol=1e-12, rtol=0.)
                np.testing.assert_array_equal(reference.unfitted_points, actual.unfitted_points)
                for first, second in zip(reference.patches, actual.patches):
                    self.assertEqual((first.model, first.role, first.layer_id),
                                     (second.model, second.role, second.layer_id))
                    np.testing.assert_allclose(first.quadric.A, second.quadric.A, atol=1e-10)
                    np.testing.assert_allclose(first.quadric.b, second.quadric.b, atol=1e-10)
                    self.assertAlmostEqual(first.quadric.c, second.quadric.c, delta=1e-10)
                    self.assertAlmostEqual(first.error.rmse_m, second.error.rmse_m, delta=1e-11)
                    np.testing.assert_array_equal(first.point_indices, second.point_indices)
                    np.testing.assert_array_equal(first.domain.occupied, second.domain.occupied)
                    self.assertEqual(len(first.neighbors), len(second.neighbors))
                    for a, b in zip(first.neighbors, second.neighbors):
                        self.assertEqual((a.relation, a.src_id, a.dst_id), (b.relation, b.src_id, b.dst_id))
                        np.testing.assert_allclose(a.src_point, b.src_point, atol=1e-9, rtol=0.)
                        np.testing.assert_allclose(a.dst_point, b.dst_point, atol=1e-9, rtol=0.)

    def test_warmed_normal_kernel_is_faster(self):
        config = MapConfig()
        points = next(synthetic_scenes()).points
        cpp = NativeKernels(1)
        timings = []
        for function in (normals_python, cpp.normals):
            function(points, config)
            samples = []
            for _ in range(3):
                start = perf_counter()
                normals, variation = function(points, config)
                samples.append(perf_counter()-start)
            np.testing.assert_allclose(np.abs(normals[:, 2]), 1., atol=1e-12)
            np.testing.assert_allclose(variation, 0., atol=1e-12)
            timings.append(np.median(samples))
        self.assertLess(timings[1], timings[0])

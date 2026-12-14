from pathlib import Path
import unittest

import numpy as np
try:
    import pytest
except ImportError:
    class _Approx:
        def __init__(self, target, abs=None, rel=1e-6):
            self.target = target
            self.tol = abs if abs is not None else max(1e-12, rel * builtins_abs(target))
        def __eq__(self, other):
            return bool(np.all(np.abs(np.subtract(other, self.target)) <= self.tol))
    builtins_abs = abs
    class _Mark:
        @staticmethod
        def parametrize(*_a, **_kw):
            return lambda fn: fn
    class _PytestShim:
        mark = _Mark()
        approx = staticmethod(lambda x, abs=None, rel=1e-6: _Approx(x, abs=abs, rel=rel))
        fixture = staticmethod(lambda *_a, **_kw: (lambda fn: fn))
    pytest = _PytestShim()

from quadric_map import MapConfig, PiecewiseQuadricMap, SurfaceRole, TrajectoryStatus, VoxelState
from quadric_map.fitting import build_patches, fit_python
from quadric_map.scenes import (
    blind_beam_scene, lone_beam_scene, partially_observed_floor, sample_scenes, sparse_slope_scene,
    synthetic_scenes, xy_grid,
)
from quadric_map.topology import XYIndex, build_topology, support_hits


@pytest.mark.parametrize("origin", [None, (-1.2, 0., .35)])
def test_single_observed_beam_underside(origin):
    scene = blind_beam_scene()
    mapping = PiecewiseQuadricMap().build(scene.points, viewpoints=origin)
    for x, y in xy_grid((-.4, .4, -.3, .3), .15):
        support, = mapping.supports_at(x, y)
        assert support.point[2] == pytest.approx(0.)
    assert {p.role for p in mapping.patches} <= {SurfaceRole.SUPPORT, SurfaceRole.UNCERTAIN, SurfaceRole.CEILING}
    assert abs(mapping.esdf.distance([0., 0., .42])) <= .020000001
    assert mapping.clearance_at(0., 0., 0.) == pytest.approx(.42)
    pose, = mapping.q_geo(0., 0., 0.)
    np.testing.assert_allclose(pose.height_interval, [.22, .33], atol=.005)
    assert mapping.occupancy.state_at([0., 0., .42]) == VoxelState.OCCUPIED
    if origin is None:
        assert any(p.role == SurfaceRole.UNCERTAIN for p in mapping.patches)
        assert mapping.occupancy.state_at([0., 0., .2]) == VoxelState.UNKNOWN
    else:
        assert mapping.occupancy.state_at(origin) == VoxelState.FREE


def test_three_state_backends_agree_on_per_return_rays():
    points = np.array([[0., 0., 0.], [.2, -.12, .3], [.2, .2, .2], [-.4, .2, .2], [.9, .9, .9]])
    origins = np.array([[0., 0., .6], [3., -2., 1.], [.6, .6, .6], [-.4, .2, .2], [.9, .9, 3.]])
    python, native = (PiecewiseQuadricMap(backend=backend).build(points, viewpoints=origins)
                      for backend in ("python", "cpp"))
    np.testing.assert_array_equal(python.occupancy.log_odds, native.occupancy.log_odds)
    assert python.occupancy.state_at([0., 0., .28]) == VoxelState.FREE
    assert python.occupancy.state_at([0., 0., -.3]) == VoxelState.UNKNOWN
    assert (python.occupancy.state_at(points) == VoxelState.OCCUPIED).all()


def test_sparse_slopes_recover_support():
    directory = Path(__file__).resolve().parents[1]/"data/samples"
    quick = next(scene for scene in sample_scenes(directory) if scene.name == "quick")
    for scene in (quick, sparse_slope_scene()):
        mapping = PiecewiseQuadricMap().build(scene.points, center=scene.center)
        assert any(p.role == SurfaceRole.SUPPORT and p.density_confidence < 1. for p in mapping.patches)
        assert not mapping.esdf.occupied.any()
        probes = xy_grid((-1., 1., -1., 1.), 1/3) + np.array(scene.center[:2])
        assert np.mean([bool(mapping.q_geo(*xy, 0.)) for xy in probes]) >= .9


def test_same_layer_blends_only_inside_overlap():
    config = MapConfig()
    parts = []
    for bounds, z in [((-1., .06, -.5, .5), 0.), ((-.06, 1., -.5, .5), .018)]:
        xy = xy_grid(bounds, .02)
        parts.append(np.column_stack((xy, np.full(len(xy), z))))
    points = np.concatenate(parts)
    groups = np.split(np.arange(len(points)), [len(parts[0])])
    patches = build_patches(points, [(ids, fit_python(points[ids], config)) for ids in groups], config)
    index = XYIndex(patches, config.xy_index_size)
    build_topology(patches, index, points, config)
    middle, = support_hits(index, 0., 0.)
    assert middle.point[2] == pytest.approx(.009, abs=.001)
    left = support_hits(index, -.0601, 0.)[0].point[2]
    right = support_hits(index, -.0599, 0.)[0].point[2]
    assert abs(right-left) < .0001
    patches[1].layer_id = 1
    assert len(support_hits(index, 0., 0.)) == 2
    assert support_hits(index, 1.01, 0.) == []


def test_update_reuses_unchanged_geometry_and_rechecks_evidence():
    scene = blind_beam_scene()
    mapping = PiecewiseQuadricMap().build(scene.points)
    center = (.05, 0., 0.)
    mapping.update(scene.points, center)
    assert mapping.reused_fits > 0 and mapping.reused_domains > 0
    cold = PiecewiseQuadricMap().build(scene.points, center=center)
    np.testing.assert_array_equal(cold.esdf.occupied, mapping.esdf.occupied)
    np.testing.assert_array_equal(cold.occupancy.log_odds, mapping.occupancy.log_odds)
    assert cold.q_geo(0., 0., 0.)[0].height_interval == mapping.q_geo(0., 0., 0.)[0].height_interval
    mapping.update(scene.points[scene.points[:, 2] == 0.], center)
    assert np.isinf(mapping.clearance_at(0., 0., 0.))
    assert not mapping.esdf.occupied.any()


def test_mountain_x_shift_fixed_world_poses():
    directory = Path(__file__).resolve().parents[1]/"data/samples"
    scene = next(scene for scene in sample_scenes(directory) if scene.name == "mountain")
    mapping = PiecewiseQuadricMap(backend="cpp").build(scene.points, center=scene.center)
    probes = xy_grid((-1., 1., -1., 1.), 1/3) + np.asarray(scene.center[:2])
    before = [mapping.q_geo(*xy, 0.) for xy in probes]
    mapping.update(scene.points, np.array(scene.center) + (.05, 0., 0.))
    after = [mapping.q_geo(*xy, 0.) for xy in probes]
    assert any(before)
    assert list(map(bool, before)) == list(map(bool, after))
    for a, b in zip(before, after):
        if a and b:
            np.testing.assert_allclose(a[0].height_interval, b[0].height_interval, atol=.005, rtol=0.)


@pytest.fixture(params=("python", "cpp"))
def mapping_v21(request):
    return PiecewiseQuadricMap(backend=request.param, threads=4)


def test_s1_blind_low_beam_preserves_ground(mapping_v21):
    scene = blind_beam_scene(height=.18, floor_bounds=(-1.1, 1.1, -.78, .78))
    mapping = mapping_v21.build(scene.points)
    ground, beam = sorted(mapping.patches, key=lambda patch: patch.origin[2])
    assert ground.role == SurfaceRole.SUPPORT
    assert beam.role == SurfaceRole.UNCERTAIN and beam.support_confidence == 0.
    for xy in xy_grid((-.4, .4, -.3, .3), .15):
        support, = mapping.supports_at(*xy)
        assert support.point[2] == pytest.approx(0.)
    assert abs(mapping.esdf.distance([0., 0., .18])) <= .020000001
    assert mapping.q_geo(0., 0., 0.) == []


@pytest.mark.parametrize("height", [.18, .42])
def test_s2_lone_panel_needs_rays(mapping_v21, height):
    scene = lone_beam_scene(height)
    mapping = mapping_v21.build(scene.points)
    patch, = mapping.patches
    assert patch.role == SurfaceRole.UNCERTAIN
    assert mapping.supports_at(0., 0.) == mapping.q_geo(0., 0., 0.) == []
    assert abs(mapping.esdf.distance([0., 0., height])) <= .020000001

    mapping.build(scene.points, viewpoints=(0., 0., .10))
    patch, = mapping.patches
    assert patch.role == SurfaceRole.CEILING and patch.frame[2, 2] < 0.
    assert mapping.q_geo(0., 0., 0.) == []

    mapping.build(scene.points, viewpoints=(0., 0., .85))
    patch, = mapping.patches
    assert patch.role == SurfaceRole.SUPPORT and patch.support_confidence >= .85
    poses = mapping.q_geo(0., 0., 0., verified_only=True)
    assert poses and all(p.unknown_fraction == 0. for p in poses)
    assert poses[0].height_interval[0] == pytest.approx(height + .22)


def test_s3_unknown_pose_is_candidate_only(mapping_v21):
    scene = partially_observed_floor()
    mapping = mapping_v21.build(scene.points)
    candidate, = mapping.q_geo(0., 0., 0.)
    np.testing.assert_allclose(candidate.height_interval, [.22, .52], atol=1e-10)
    assert candidate.verified_interval is None and candidate.unknown_fraction == 1.
    assert mapping.q_geo(0., 0., 0., verified_only=True) == []
    unverified = mapping.verify_trajectory([[0., 0., 0.]])
    assert unverified.status == TrajectoryStatus.CAUTIOUS_UNKNOWN

    mapping.build(scene.points, viewpoints=(0., 0., .75))
    verified, = mapping.q_geo(0., 0., 0., verified_only=True)
    np.testing.assert_allclose(verified.height_interval, candidate.height_interval, atol=1e-10)
    assert verified.verified_interval == verified.height_interval and verified.unknown_fraction == 0.


def test_s4_trajectory_stops_verified_prefix_at_shadow(mapping_v21):
    scene = partially_observed_floor()
    mapping = mapping_v21.build(scene.points, viewpoints=scene.sensor_origins)
    verified = mapping.verify_trajectory([[-.9, 0., 0.], [-.55, 0., 0.]])
    assert verified.status == TrajectoryStatus.VERIFIED_FREE
    assert verified.safe_distance == verified.total_distance and verified.unknown_fraction == 0.

    cautious = mapping.verify_trajectory([[-.9, 0., 0., .4], [.4, 0., 0., .4]])
    assert cautious.status == TrajectoryStatus.CAUTIOUS_UNKNOWN
    assert cautious.total_distance == pytest.approx(1.3)
    # The high-view rays cover up to x=.04. The body extends .375 m forward.
    assert .545 <= cautious.safe_distance <= .565 + 1e-12
    assert 0. < cautious.unknown_fraction < 1.

    beam = blind_beam_scene(height=.18)
    mapping.build(beam.points)
    blocked = mapping.verify_trajectory([[-1., 0., 0.], [0., 0., 0.]])
    assert blocked.status == TrajectoryStatus.BLOCKED


def test_far_returns_carve_window_but_only_local_endpoints_are_occupied(mapping_v21):
    points = [[3., 0., .2], [-3., .4, .2], [3., 2., .4], [1.56, 0., .2], [np.nan, 0., 0.]]
    origins = [[-3., 0., .2], [3., .4, .2], [-3., 2., .4], [-3., 0., .2], [0., 0., 0.]]
    mapping = mapping_v21.build(points, viewpoints=origins)
    assert not len(mapping.points)
    expected = [VoxelState.FREE, VoxelState.FREE, VoxelState.OCCUPIED, VoxelState.UNKNOWN]
    np.testing.assert_array_equal(mapping.occupancy.state_at([[0., 0., .2], [0., .4, .2],
                                         [1.56, 0., .2], [0., 1.30, .4]]), expected)
    assert np.count_nonzero(mapping.occupancy.log_odds > 0.) == 1


def test_trajectory_detects_leg_occupancy_and_height_only_sweep(mapping_v21):
    scene = partially_observed_floor()
    floor = scene.points
    robot = mapping_v21.robot
    leg = [*robot.wheel_xy[0], .12]
    mapping = mapping_v21.build(np.vstack((floor, leg)))
    assert mapping.q_geo(0., 0., 0.) == []
    origin = (0., 0., 0., .4)
    assert mapping.verify_trajectory([origin]).status == TrajectoryStatus.BLOCKED

    mapping.build(np.vstack((floor, [0., 0., .40])))
    assert mapping.verify_trajectory([(0., 0., 0., .24)]).status == TrajectoryStatus.CAUTIOUS_UNKNOWN
    assert mapping.verify_trajectory([(0., 0., 0., .52)]).status == TrajectoryStatus.CAUTIOUS_UNKNOWN
    assert mapping.verify_trajectory([(0., 0., 0., .24), (0., 0., 0., .52)]).status == TrajectoryStatus.BLOCKED


def test_verified_confidence_requires_ray_provenance_at_lower_threshold():
    config = MapConfig(verified_support_confidence=.70)
    points = partially_observed_floor().points
    mapping = PiecewiseQuadricMap(config).build(points)
    assert mapping.q_geo(0., 0., 0., verified_only=True) == []


def test_v22_grazing_viewpoint_and_cross_layer_step(mapping_v21):
    steps = next(s for s in synthetic_scenes() if s.name == "multi_steps")
    mapping = mapping_v21.build(steps.points, viewpoints=(-1.2, 0., 0.55))
    assert mapping.voxels is mapping.esdf and mapping.voxels is mapping.occupancy
    supports = [p for p in mapping.patches if p.role == SurfaceRole.SUPPORT]
    assert len(supports) == 4 and all(p.support_confidence >= .95 for p in supports)
    assert mapping.q_geo(-0.76, 0., 0., allow_cross_layer=False) == []
    cross = mapping.q_geo(-0.76, 0., 0., allow_cross_layer=True)
    assert cross and len({round(h.point[2], 2) for h in cross[0].wheel_hits}) == 2


def test_v22_3d_preduck_under_low_beam(mapping_v21):
    floor = next(s for s in synthetic_scenes() if s.name == "flat_3m").points
    beam_xy = xy_grid((-0.4, 0.4, -0.5, 0.5), 0.03)
    pts = np.vstack((floor, np.column_stack((beam_xy, np.full(len(beam_xy), 0.42)))))
    mapping = mapping_v21.build(pts, viewpoints=(-1.2, 0., 0.35))
    assert mapping.q_geo(-1.0, 0., 0.)[0].nominal_height == pytest.approx(0.40)
    assert mapping.q_geo(0.0, 0., 0.)[0].nominal_height == pytest.approx(0.33, abs=.005)
    check = mapping.verify_trajectory([[-1.0, 0., 0.], [0., 0., 0.]])
    assert check.status != TrajectoryStatus.BLOCKED


def test_v22_integrate_scan_incremental_log_odds(mapping_v21):
    floor = next(s for s in synthetic_scenes() if s.name == "flat_3m").points
    left_scan = floor[floor[:, 0] <= 0.35]
    right_scan = floor[floor[:, 0] >= -0.35]
    mapping_v21.integrate_scan(left_scan, (-0.5, 0., 0.95), center=(0., 0., 0.))
    assert mapping_v21.q_geo(-0.5, 0., 0., verified_only=True)
    assert mapping_v21.q_geo(0.6, 0., 0., verified_only=True) == []
    mapping_v21.integrate_scan(right_scan, (0.6, 0., 0.95), center=(0.05, 0., 0.))
    assert mapping_v21.q_geo(-0.5, 0., 0., verified_only=True)
    assert mapping_v21.q_geo(0.6, 0., 0., verified_only=True)


class PlanningSafetyUnittestSuite(unittest.TestCase):
    """Ensure python3 -m unittest runs all safety/stability checks when pytest is absent."""

    def test_all_safety_and_v22_gates(self):
        for origin in (None, (-1.2, 0., .35)):
            test_single_observed_beam_underside(origin)
        test_three_state_backends_agree_on_per_return_rays()
        test_sparse_slopes_recover_support()
        test_same_layer_blends_only_inside_overlap()
        test_update_reuses_unchanged_geometry_and_rechecks_evidence()
        test_mountain_x_shift_fixed_world_poses()
        test_verified_confidence_requires_ray_provenance_at_lower_threshold()
        for backend in ("python", "cpp"):
            test_s1_blind_low_beam_preserves_ground(PiecewiseQuadricMap(backend=backend, threads=4))
            for h in (.18, .42):
                test_s2_lone_panel_needs_rays(PiecewiseQuadricMap(backend=backend, threads=4), h)
            test_s3_unknown_pose_is_candidate_only(PiecewiseQuadricMap(backend=backend, threads=4))
            test_s4_trajectory_stops_verified_prefix_at_shadow(PiecewiseQuadricMap(backend=backend, threads=4))
            test_far_returns_carve_window_but_only_local_endpoints_are_occupied(
                PiecewiseQuadricMap(backend=backend, threads=4))
            test_trajectory_detects_leg_occupancy_and_height_only_sweep(
                PiecewiseQuadricMap(backend=backend, threads=4))
            test_v22_grazing_viewpoint_and_cross_layer_step(PiecewiseQuadricMap(backend=backend, threads=4))
            test_v22_3d_preduck_under_low_beam(PiecewiseQuadricMap(backend=backend, threads=4))
            test_v22_integrate_scan_incremental_log_odds(PiecewiseQuadricMap(backend=backend, threads=4))

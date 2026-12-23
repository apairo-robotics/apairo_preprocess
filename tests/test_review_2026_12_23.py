"""Findings of the review of 2026-12-23 (GEO-04 to GEO-08, 10, 11, 14, 15)."""
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from apairo.core.config import CameraIntrinsics
from apairo.core.sample import Sample

from apairo_preprocess import (
    GroundHeightFromLabels,
    GroundSegmentationRANSAC,
    LidarCameraProjection,
    RemoveRobotPoints,
    TrajectoryDistance,
    VoxeliseCoords,
    VoxeliseLabels,
    VoxelisePointCloud,
    reference_poses,
)

# ---------------------------------------------------------------------------
# KISS-ICP deskew (GEO-04)
# ---------------------------------------------------------------------------

_KISS = """
import sys
import numpy as np
from apairo.core.sample import Sample
from apairo_preprocess import KissICPOdometry

rng = np.random.default_rng(0)
cloud = np.c_[rng.uniform(-20, 20, (3000, 3)), rng.uniform(0, 1, 3000), np.linspace(0, 0.1, 3000)]
odometry = KissICPOdometry(deskew=True, time_column=4)
def register(c):
    return odometry(Sample(data={"lidar": c}))
register(cloud)
bad = cloud.copy()
"""


def _run_kiss(body):
    """In a subprocess: the defect kills the interpreter."""
    code = _KISS + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize(
    "spoil",
    ["bad[:, 4] = 0.05", "bad[:, 4] = np.nan", "bad = bad[:1]"],
    ids=["constant", "all_nan", "one_point"],
)
def test_deskew_refuses_a_time_column_with_no_duration(spoil):
    """GEO-04: SIGABRT in the native code, no Python exception."""
    pytest.importorskip("kiss_icp")
    run = _run_kiss(f"""
        {spoil}
        try:
            register(bad)
        except ValueError as exc:
            print("refused:", exc)
    """)
    assert run.returncode == 0, run.stderr[-300:]
    assert "refused:" in run.stdout and "time_column=4" in run.stdout


def test_deskew_ignores_the_points_without_a_position_or_a_time():
    """GEO-04: one NaN time killed the interpreter."""
    pytest.importorskip("kiss_icp")
    run = _run_kiss("""
        bad[:50] = np.nan
        bad[50:60, 4] = np.nan
        a = register(bad)
        odometry.start_sequence()
        register(cloud)
        b = register(cloud[60:])
        np.testing.assert_allclose(a, b, atol=1e-9)
        print("finished")
    """)
    assert run.returncode == 0, run.stderr[-300:]
    assert "finished" in run.stdout


@pytest.mark.parametrize("cloud", ["cloud[:0]", "np.full((5, 5), np.nan)"])
def test_deskew_accepts_an_empty_scan(cloud):
    pytest.importorskip("kiss_icp")
    run = _run_kiss(f"assert np.isfinite(register({cloud})).all(); print('finished')")
    assert run.returncode == 0, run.stderr[-300:]
    assert "finished" in run.stdout


# ---------------------------------------------------------------------------
# reference_poses (GEO-05, 06, 14)
# ---------------------------------------------------------------------------

def _rows(n):
    rows = np.zeros((n, 7))
    rows[:, 0] = np.arange(n)
    rows[:, 6] = 1.0
    return rows


@pytest.mark.parametrize("start", [0.0, 1.7e9])
@pytest.mark.parametrize("period", [0.1, 0.01])
def test_a_gap_of_exactly_max_gap_is_accepted(start, period):
    """GEO-05: rounding of the row times decided which scans were valid."""
    times = start + np.arange(200) * period
    _, valid = reference_poses(_rows(200), times, times[:-1] + period / 2, max_gap=period)
    assert valid.all()


@pytest.mark.parametrize("start", [0.0, 1.7e9])
def test_a_gap_just_above_max_gap_is_still_refused(start):
    """The tolerance covers the rounding of the times, not a looser bound."""
    times = start + np.arange(50) * 0.10001
    _, valid = reference_poses(_rows(50), times, times[:-1] + 0.05, max_gap=0.1)
    assert not valid.any()


def test_max_yaw_rate_applies_without_max_speed():
    """GEO-06: max_yaw_rate was ignored in silence when max_speed was None."""
    rows = np.zeros((20, 7))
    yaw = np.where(np.arange(20) < 10, 0.0, 1.5)  # one jump of 1.5 rad in 0.1 s
    rows[:, 5], rows[:, 6] = np.sin(yaw / 2), np.cos(yaw / 2)
    times = np.arange(20) * 0.1
    poses, valid = reference_poses(rows, times, times, max_yaw_rate=2.0)
    assert np.flatnonzero(~valid).tolist() == [9, 10]
    assert np.isnan(poses[9:11]).all()


def test_a_nan_row_time_does_not_hide_a_backwards_clock():
    """GEO-14: [0, 5, nan, 3, 4] was accepted."""
    with pytest.raises(ValueError, match="backwards"):
        reference_poses(
            _rows(5), np.array([0, 5, np.nan, 3, 4.0]), np.array([3.5]), max_gap=9.0
        )


def test_a_nan_row_time_drops_that_row_only():
    """GEO-14: the row after it was dropped too."""
    times = np.array([0, 1, np.nan, 3, 4.0])
    poses, valid = reference_poses(
        _rows(5), times, np.array([3.0, 3.5]), max_gap=1.0, relative=False
    )
    assert valid.all()
    np.testing.assert_allclose(poses[:, 0, 3], [3.0, 3.5])


# ---------------------------------------------------------------------------
# Camera (GEO-07)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("empty", [None, []], ids=["none", "empty"])
def test_equidistant_without_coefficients_is_still_a_fisheye(empty):
    """GEO-07: an empty D was projected as a pinhole, four zeros as a fisheye."""
    K = np.array([[800.0, 0, 640], [0, 800, 400], [0, 0, 1]])
    sample = Sample(data={"lidar": np.array([[0.6, 0.3, 1.0]])})

    def project(**kw):
        return LidarCameraProjection(extrinsics=np.eye(4), **kw)(sample)[0]

    r = np.hypot(0.6, 0.3)
    expected = [800 * 0.6 * np.arctan(r) / r + 640, 800 * 0.3 * np.arctan(r) / r + 400, 1.0]
    bare = project(
        intrinsics=K, image_size=(800, 1280), distortion=empty, distortion_model="equidistant"
    )
    np.testing.assert_allclose(bare, expected, rtol=1e-6)
    cam = CameraIntrinsics(
        K=K, distortion=np.zeros(0), model="equidistant", width=1280, height=800
    )
    np.testing.assert_allclose(project(intrinsics=cam), expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# Ground (GEO-08, 11)
# ---------------------------------------------------------------------------

def _plane(n, z, seed):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(-10, 10, (n, 2)), rng.normal(z, 0.02, n)]


@pytest.mark.parametrize("up", [1.0, -1.0])
def test_ransac_warns_when_the_ceiling_is_taken_for_the_ground(up):
    """GEO-08: a ceiling denser than the floor was the ground, in silence."""
    cloud = np.r_[_plane(3000, -1.0, 0), _plane(5000, 2.0, 1)] * [1, 1, up]
    with pytest.warns(UserWarning, match="ceiling"):
        GroundSegmentationRANSAC(up_axis=(0, 0, up))(Sample(data={"voxelised": cloud}))


def test_ransac_does_not_warn_on_a_floor():
    """Points below the floor (reflections, a ditch) are not a ceiling."""
    cloud = np.r_[
        _plane(5000, -1.0, 0),
        _plane(3000, 2.0, 1),  # ceiling, sparser than the floor
        _plane(400, -3.0, 2),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        labels = GroundSegmentationRANSAC()(Sample(data={"voxelised": cloud}))
    assert (labels[:5000] == 0).all() and (labels[5000:] == 1).all()


def test_ground_height_with_nan_points():
    """GEO-11: "'x' must be finite" from the KD-tree."""
    cloud = np.array([[0, 0, 1.0], [np.nan] * 3, [0, 0.1, 3.0], [1, np.inf, 0]])
    height = GroundHeightFromLabels("g")
    out = height(Sample(data={"voxelised": cloud, "g": np.array([0, 0, 1, 1])}))
    np.testing.assert_allclose(out, [0, np.nan, 2, np.nan])
    # no ground label at all: one NaN made every height NaN
    out = height(Sample(data={"voxelised": cloud, "g": np.ones(4)}))
    np.testing.assert_allclose(out, [-0.1, np.nan, 1.9, np.nan], atol=1e-6)
    out = height(Sample(data={"voxelised": np.full((2, 3), np.nan), "g": np.zeros(2)}))
    assert np.isnan(out).all()


def test_trajectory_distance_with_nan_points_poses_and_waypoints():
    """GEO-11: the invalid scans of reference_poses are NaN by design."""
    distance = TrajectoryDistance(np.array([[0, 0, 0], [np.nan] * 3, [10, 0, 0.0]]))
    cloud = np.array([[1, 0, 0], [np.nan] * 3, [9, 0, 0.0]])
    out = distance(Sample(data={"voxelised": cloud, "poses": np.eye(4)}))
    np.testing.assert_allclose(out, [1, np.nan, 1])
    out = distance(Sample(data={"voxelised": cloud, "poses": np.full((4, 4), np.nan)}))
    assert np.isnan(out).all()


def test_a_trajectory_without_a_finite_waypoint_is_refused():
    with pytest.raises(ValueError, match="finite"):
        TrajectoryDistance(np.full((3, 3), np.nan))


# ---------------------------------------------------------------------------
# Voxels (GEO-10, 15)
# ---------------------------------------------------------------------------

def test_distant_points_stay_in_their_own_voxel():
    """GEO-10: the voxel index overflowed int32 and the points merged."""
    cloud = np.array([[0, 5.0e6, 0], [0, 5.1e6, 0], [0, 6.0e6, 0]])
    sample = Sample(data={"lidar": cloud, "labels": np.array([3, 1, 2])})
    out = VoxelisePointCloud(voxel_size=0.001)(sample)
    np.testing.assert_array_equal(out, cloud)
    assert VoxeliseLabels(voxel_size=0.001)(sample).tolist() == [3, 1, 2]
    with pytest.raises(ValueError, match="int32"):
        VoxeliseCoords(voxel_size=0.001)(sample)


def test_a_position_past_int64_is_refused():
    with pytest.raises(ValueError, match="voxel_size"):
        VoxelisePointCloud()(Sample(data={"lidar": np.array([[1e30, 0, 0]])}))


@pytest.mark.parametrize(
    "dtype, voxelised", [(np.float32, np.float32), (np.float64, np.float64), (np.int16, np.float64)]
)
def test_clouds_keep_their_dtype(dtype, voxelised):
    """GEO-15: a float32 cloud came out float64."""
    rng = np.random.default_rng(0)
    cloud = rng.uniform(-9, 9, (500, 4)).astype(dtype)
    sample = Sample(data={"lidar": cloud})
    kept = RemoveRobotPoints()(sample)
    assert kept.dtype == dtype
    inside = (np.abs(cloud[:, :3]) <= 1).all(axis=1)
    np.testing.assert_array_equal(kept, cloud[~inside])
    for reduction in ("centroid", "first", "random"):
        assert VoxelisePointCloud(reduction=reduction)(sample).dtype == voxelised
    empty = Sample(data={"lidar": cloud[:0]})
    assert VoxelisePointCloud()(empty).dtype == voxelised


@pytest.mark.parametrize("reduction", ["centroid", "first", "random"])
def test_float32_representatives_stay_in_their_voxel(reduction):
    """GEO-15 must not bring GEO-02 here: rows stay aligned with voxel_coords."""
    rng = np.random.default_rng(0)
    cloud = (rng.integers(-500, 500, (20000, 3)) * 0.02).astype(np.float32)
    sample = Sample(data={"lidar": cloud})
    out = VoxelisePointCloud(voxel_size=0.1, reduction=reduction, seed=0)(sample)
    np.testing.assert_array_equal(
        np.floor(out.astype(np.float64) / 0.1).astype(np.int32),
        VoxeliseCoords(voxel_size=0.1)(sample),
    )

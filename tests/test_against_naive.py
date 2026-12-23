"""The vectorised preprocessors against the loop their docstring describes."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import floor, isfinite

import numpy as np
import pytest
from apairo.core.sample import Sample

from apairo_preprocess import (
    BEVRasterisation,
    ImageMaskFromPointLabels,
    PointFeaturesFromImage,
    VoxeliseCoords,
    VoxeliseLabels,
    VoxelisePointCloud,
)

SEEDS = range(8)


def _nan_rows(rng, array, share=0.05):
    array[rng.random(len(array)) < share, rng.integers(array.shape[1])] = np.nan
    return array


# -- BEV ---------------------------------------------------------------------

def _naive_bev(points, values, bounds, res, reduce, background):
    """Exact arithmetic on the decimal bounds, resolution and coordinates."""
    xmin, xmax, ymin, ymax = (Fraction(str(b)) for b in bounds)
    res = Fraction(str(res))
    w, h = -(-(xmax - xmin) // res), -(-(ymax - ymin) // res)
    cells = defaultdict(list)
    for (x, y), value in zip(points, values, strict=True):
        if not (isfinite(x) and isfinite(y) and isfinite(value)):
            continue
        x, y = Fraction(str(x)), Fraction(str(y))
        if xmin <= x < xmax and ymin < y <= ymax:
            cells[(ymax - y) // res, (x - xmin) // res].append(value)
    grid = np.full((h, w), float(background))
    for (row, col), found in cells.items():
        grid[row, col] = {"max": max, "last": lambda v: v[-1], "mean": np.mean}[reduce](found)
    return grid


@pytest.mark.parametrize("reduce", ["max", "mean", "last"])
@pytest.mark.parametrize("on_edges", [False, True])
def test_bev(reduce, on_edges):
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        res = float(rng.choice([0.1, 0.2, 0.25, 0.3, 0.7]))
        bounds = tuple(np.round([-rng.uniform(1, 4), rng.uniform(1, 4)] * 2, 1).tolist())
        points = _nan_rows(rng, rng.uniform(-5, 5, (1500, 2)))
        if on_edges:
            points = np.round(points, 1)
        values = rng.normal(size=1500) - 2.0
        values[::50] = np.nan
        out = BEVRasterisation(bounds, res, reduce=reduce, background=-9.0)(
            Sample(data={"lidar": points, "values": values})
        )
        expected = _naive_bev(points.tolist(), values.tolist(), bounds, res, reduce, -9.0)
        np.testing.assert_allclose(out, expected, err_msg=f"seed {seed}")


# -- image mask --------------------------------------------------------------

def _projection(rng, n, height, width):
    uv = np.c_[
        rng.uniform(-3, width + 3, n), rng.uniform(-3, height + 3, n), rng.uniform(1, 20, n)
    ]
    return _nan_rows(rng, uv).astype(np.float32)


def _naive_mask(uv, labels, height, width, radius, occ_bin, margin):
    hits = [
        (floor(v), floor(u), float(d), label)
        for (u, v, d), label in zip(uv.tolist(), labels.tolist(), strict=True)
        if isfinite(u) and isfinite(v) and isfinite(d)
        and 0 <= floor(u) < width and 0 <= floor(v) < height
    ]
    if occ_bin is not None:
        nearest = defaultdict(lambda: np.inf)
        for row, col, d, _ in hits:
            key = row // occ_bin, col // occ_bin
            nearest[key] = min(nearest[key], d)
        hits = [p for p in hits if p[2] <= nearest[p[0] // occ_bin, p[1] // occ_bin] + margin]
    mask = np.full((height, width), 255, dtype=np.uint8)
    for row in range(height):
        for col in range(width):
            near = [
                p for p in hits if (p[0] - row) ** 2 + (p[1] - col) ** 2 <= radius**2
            ]
            if near:
                mask[row, col] = min(near, key=lambda p: p[2])[3]
    return mask


@pytest.mark.parametrize("occ_bin", [None, 4])
@pytest.mark.parametrize("radius", [0, 1, 3])
def test_image_mask(radius, occ_bin):
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        uv = _projection(rng, 80, 19, 26)
        labels = rng.integers(0, 5, 80).astype(np.uint8)
        out = ImageMaskFromPointLabels(
            (19, 26), radius=radius, occlusion_bin_px=occ_bin, occlusion_depth_margin=2.0
        )(Sample(data={"trav_traj": labels, "lidar_uv": uv}))
        expected = _naive_mask(uv, labels, 19, 26, radius, occ_bin, 2.0)
        np.testing.assert_array_equal(out, expected, err_msg=f"seed {seed}")


# -- point features ----------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_point_features(dtype, channels):
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        shape = (19, 26) if channels is None else (19, 26, channels)
        image = (rng.random(shape) * 200).astype(dtype)
        uv = _projection(rng, 300, 19, 26)
        outside = (uv[:, 0] < 0) | (uv[:, 0] >= 26) | (uv[:, 1] < 0) | (uv[:, 1] >= 19)
        uv[outside] = np.nan  # as LidarCameraProjection writes them
        out = PointFeaturesFromImage(fill_value=7)(
            Sample(data={"lidar_uv": uv, "image": image})
        )
        assert out.dtype == dtype and out.shape == (300, channels or 1)
        for row, (u, v, _) in zip(out, uv.tolist(), strict=True):
            hit = isfinite(u) and isfinite(v)
            expected = image[floor(v), floor(u)] if hit else 7
            np.testing.assert_array_equal(row, np.broadcast_to(expected, row.shape))


# -- voxelised labels --------------------------------------------------------

@pytest.mark.parametrize("max_range", [None, 1.2])
@pytest.mark.parametrize("dtype", [np.uint8, np.int64, np.uint32])
@pytest.mark.parametrize("aggregation", ["majority", "max"])
def test_voxelised_labels(aggregation, dtype, max_range):
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        xyz = _nan_rows(rng, rng.uniform(-1, 1, (800, 3))).astype(np.float32)
        ids = {np.uint8: [0, 3, 255], np.int64: [-1, 0, 2**40], np.uint32: [0, 7 << 16 | 40]}
        labels = rng.choice(np.array(ids[dtype], dtype=dtype), 800)
        groups = defaultdict(list)
        for point, label in zip(xyz.tolist(), labels.tolist(), strict=True):
            if all(map(isfinite, point)):
                if max_range is None or sum(c * c for c in point) < max_range**2:
                    groups[tuple(floor(c / 0.3) for c in point)].append((label, point))
        sample = Sample(data={"lidar": xyz, "labels": labels})
        grid = {"voxel_size": 0.3, "max_range": max_range}
        coords = VoxeliseCoords(**grid)(sample)
        out = VoxeliseLabels(aggregation=aggregation, **grid)(sample)
        cloud = VoxelisePointCloud(**grid)(sample)
        assert out.dtype == dtype
        assert sorted(groups) == [tuple(c) for c in coords.tolist()]
        for cell, label, centre in zip(coords.tolist(), out.tolist(), cloud, strict=True):
            found = [name for name, _ in groups[tuple(cell)]]
            count = Counter(found)
            best = max(found) if aggregation == "max" else min(count, key=lambda k: (-count[k], k))
            assert label == best
            np.testing.assert_allclose(
                centre, np.mean([p for _, p in groups[tuple(cell)]], axis=0), rtol=1e-5, atol=1e-6
            )


@pytest.mark.parametrize("fill", [-1, 256, np.nan, 0.5])
def test_a_fill_value_the_image_dtype_cannot_hold_is_refused(fill):
    """NaN and 0.5 were written as 0 in a uint8 image, a real value."""
    sample = Sample(
        data={"lidar_uv": np.full((2, 3), np.nan), "image": np.zeros((4, 4), np.uint8)}
    )
    with pytest.raises(ValueError, match="fill_value"):
        PointFeaturesFromImage(fill_value=fill)(sample)


def test_a_nan_fill_value_in_a_float_image():
    sample = Sample(
        data={"lidar_uv": np.full((2, 3), np.nan), "image": np.zeros((4, 4), np.float32)}
    )
    assert np.isnan(PointFeaturesFromImage(fill_value=np.nan)(sample)).all()

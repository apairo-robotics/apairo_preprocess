"""Ground segmentation via RANSAC plane fitting."""

from __future__ import annotations

import warnings
from typing import ClassVar

import numpy as np

from apairo.core.preprocessor import FramePreprocessor
from apairo.core.sample import Sample
from apairo_preprocess._config import Configured


def _ransac_plane(
    xyz: np.ndarray,
    n_iter: int = 200,
    inlier_threshold: float = 0.15,
    seed: int = 0,
    up_axis: np.ndarray | None = None,
    max_angle: float | None = None,
) -> tuple[np.ndarray, float]:
    """Fit a ground plane with RANSAC.

    Returns (normal, d) for the plane equation n · x + d = 0,
    with the normal oriented towards ``up_axis`` (default +z).  Planes whose
    normal leans more than ``max_angle`` degrees from ``up_axis`` are not
    candidates (a wall is not ground); ``None`` accepts any plane.
    """
    up = np.array([0.0, 0.0, 1.0]) if up_axis is None else np.asarray(up_axis, dtype=np.float64)
    min_cos = -1.0 if max_angle is None else float(np.cos(np.radians(max_angle)))
    rng = np.random.default_rng(seed)
    n = len(xyz)
    best_inliers = -1
    best_normal = up
    if n < 3:  # no plane to fit: a horizontal one through what there is
        return best_normal, (float(-np.median(xyz @ up)) if n else 0.0)
    best_d = float(-np.median(xyz @ up))

    for _ in range(n_iter):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = xyz[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal = normal / norm
        if normal @ up < 0:
            normal = -normal
        if normal @ up < min_cos:
            continue
        d = -float(np.dot(normal, p0))

        dist = np.abs(xyz @ normal + d)
        n_inl = int((dist < inlier_threshold).sum())
        if n_inl > best_inliers:
            best_inliers = n_inl
            best_normal = normal
            best_d = d

    if best_inliers < 0 and max_angle is not None:
        warnings.warn(
            f"no plane within max_angle={max_angle} degrees of up_axis="
            f"{tuple(float(u) for u in up)} was found: falling back to a plane "
            "through the median height. Is up_axis the vertical of this cloud "
            "(a camera optical frame is y-down: (0, -1, 0)), or the sensor "
            "pitched by more than max_angle? Pass the right up_axis, or "
            "max_angle=None.",
            stacklevel=3,
        )
    return best_normal, best_d


class GroundSegmentationRANSAC(Configured, FramePreprocessor):
    """Per-point ground/non-ground labels via RANSAC plane fitting.

    Fits a plane to the voxelised point cloud with RANSAC.  Points whose
    distance to the plane is within ``inlier_threshold`` are labelled ground
    (0); all others are labelled non-ground (1).

    Output labels: **0 = ground, 1 = non-ground**.

    The largest plane within ``max_angle`` of horizontal wins, so a ceiling
    seen by more points than the floor is taken for the ground, with a warning:
    crop it first. Ground that is a small part of the cloud (under about 10 %)
    needs a larger ``n_iter`` to be drawn at all.

    Args:
        voxelised_key:     Input channel (voxelised point cloud, shape (N, D≥3)).
        n_iter:            Number of RANSAC iterations.  Default 200.
        inlier_threshold:  Distance threshold (metres) for a point to be ground.
                           Default 0.15 m.
        up_axis:           Direction of "up" in the cloud's frame, ``(x, y, z)``.
                           Default ``(0, 0, 1)``; give ``(0, 0, -1)`` for a
                           sensor whose z axis points down.
        max_angle:         Largest angle (degrees) between the ground normal and
                           ``up_axis``.  Default 30: a wall, the largest plane
                           of many indoor scans, is not taken for the ground.
                           ``None`` accepts any plane.
        output_key:        Override the default channel name ``"ground_ransac"``.
    """

    output_key: ClassVar[str] = "ground_ransac"
    input_keys: ClassVar[list[str]] = ["voxelised"]
    timestamps_from: ClassVar[str] = "voxelised"
    sources: ClassVar[list[str]] = ["voxelised"]

    def __init__(
        self,
        voxelised_key: str = "voxelised",
        n_iter: int = 200,
        inlier_threshold: float = 0.15,
        output_key: str | None = None,
        up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        max_angle: float | None = 30.0,
    ) -> None:
        up = np.asarray(up_axis, dtype=np.float64)
        if up.shape != (3,) or not np.linalg.norm(up) > 0:
            raise ValueError(f"up_axis must be a non-zero (x, y, z) vector, got {up_axis!r}")
        self._up = up / np.linalg.norm(up)
        self._max_angle = max_angle
        self._voxelised_key = voxelised_key
        self._n_iter = n_iter
        self._inlier_threshold = inlier_threshold
        self.input_keys = [voxelised_key]
        self.sources = [voxelised_key]
        self.timestamps_from = voxelised_key
        if output_key is not None:
            self.output_key = output_key

    def __call__(self, sample: Sample) -> np.ndarray:
        xyz = np.asarray(sample.data[self._voxelised_key], dtype=np.float64)[:, :3]
        finite = np.isfinite(xyz).all(axis=1)
        normal, d = _ransac_plane(
            xyz[finite], n_iter=self._n_iter, inlier_threshold=self._inlier_threshold,
            up_axis=self._up, max_angle=self._max_angle,
        )
        with np.errstate(invalid="ignore"):
            height = xyz @ normal + d
        dist = np.abs(height)
        n_below = int((height[finite] < -self._inlier_threshold).sum())
        n_above = int((height[finite] > self._inlier_threshold).sum())
        # The ground has the scene above it. Only a warning: over a bridge or
        # past a crest, points below the right plane are normal.
        if n_below > 0.1 * finite.sum() and n_below > 10 * n_above:
            warnings.warn(
                f"{n_below} of {int(finite.sum())} points lie below the plane taken "
                f"for the ground and {n_above} above it: it may be a ceiling. Crop "
                "the cloud below the ceiling before the segmentation, or use "
                "GroundSegmentationCSF on ground that is not flat.",
                stacklevel=2,
            )
        # a point that is not finite is not ground
        return (~(finite & (dist <= self._inlier_threshold))).astype(np.uint8)

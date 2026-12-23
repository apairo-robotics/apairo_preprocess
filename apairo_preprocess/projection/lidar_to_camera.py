"""Project lidar points onto a camera image plane.

For each scan, every point is mapped through the lidar→camera extrinsic and
the pinhole intrinsics to continuous pixel coordinates.  The output is
**row-aligned** with the input scan: row *i* is ``[u, v, depth]`` for point
*i*, or ``NaN`` when the point does not land in the image (behind the camera
or out of bounds).  Row alignment is what makes the channel composable — any
per-point channel (traversability labels, priors, …) carries into image space
by indexing with the same row (see :class:`ImageMaskFromPointLabels` and
:class:`PointFeaturesFromImage`).

The camera frame must be the **optical** frame (+Z forward, +X right, +Y
down).  Both halves of the projection come from the dataset's calibration —
the extrinsic from the transform graph, the intrinsics from the ``cameras:``
section::

    cal = ds.calibration
    cam = cal.get_intrinsics("camera_left")            # CameraIntrinsics
    T   = cal.get_tf("velodyne_0", "camera_left")      # (4, 4)

Typical usage::

    TartanKittiDataset.run_preprocess(
        LidarCameraProjection(
            intrinsics=cam,              # CameraIntrinsics, or a (3, 3) K
            extrinsics=T,                # (4, 4) T_camera_from_lidar
            lidar_key="velodyne_0",
            output_key="lidar_uv_left",
        ),
        seq_dir,
    )
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from apairo.core.config import CameraIntrinsics
from apairo.core.preprocessor import FramePreprocessor
from apairo.core.sample import Sample
from apairo_preprocess._config import Configured


def _distort_plumb_bob(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> tuple:
    """Apply plumb-bob (radial-tangential) distortion to normalized coords."""
    k1, k2, p1, p2, k3 = d
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def _distort_rational(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> tuple:
    """Apply the OpenCV rational model (8 coefficients) to normalized coords."""
    k1, k2, p1, p2, k3, k4, k5, k6 = d
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6)
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def _distort_equidistant(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> tuple:
    """Apply the OpenCV fisheye (equidistant) model to normalized coords."""
    k1, k2, k3, k4 = d
    r = np.hypot(x, y)
    theta = np.arctan(r)
    t2 = theta * theta
    theta_d = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(r > 1e-12, theta_d / r, 1.0)
    return x * scale, y * scale


_MODELS = ("pinhole", "plumb_bob", "rational_polynomial", "equidistant")


def _monotonic_limit(d: np.ndarray) -> float:
    """The squared radius below which the radial model is one-to-one.

    The distorted radius is ``r * (1 + k1 r^2 + k2 r^4 + k3 r^6)``. Past the
    radius where its derivative first reaches zero the polynomial turns back:
    a point far outside the field of view is folded onto the image, as a
    valid-looking pixel. That limit, as ``r^2``; ``inf`` when the model never
    turns back.
    """
    k1, k2, _, _, k3 = d
    # d/dr [r (1 + k1 s + k2 s^2 + k3 s^3)] with s = r^2
    roots = np.roots([7.0 * k3, 5.0 * k2, 3.0 * k1, 1.0])
    positive = [float(r.real) for r in roots if abs(r.imag) < 1e-12 and r.real > 0]
    return min(positive) if positive else float("inf")


def _grid_limit(radius_of) -> float:
    """Squared normalized radius past which ``radius_of(r)`` stops growing.

    Scans the rays up to 90 degrees off axis (``r = tan(theta)``) for the first
    place where the distorted radius no longer increases, or is not finite:
    beyond it a point is folded back onto the image. ``inf`` if none.
    """
    r = np.tan(np.linspace(0.0, np.pi / 2, 20001)[:-1])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        rd = radius_of(r)
        bad = ~(np.diff(rd) > 0) | ~np.isfinite(rd[1:])
    return float(r[1:][bad][0] ** 2) if bad.any() else float("inf")


def _rational_limit(d: np.ndarray) -> float:
    k1, k2, _, _, k3, k4, k5, k6 = d

    def radius(r):
        s = r * r
        return r * (1 + k1 * s + k2 * s**2 + k3 * s**3) / (1 + k4 * s + k5 * s**2 + k6 * s**3)

    return _grid_limit(radius)


def _equidistant_limit(d: np.ndarray) -> float:
    k1, k2, k3, k4 = d

    def radius(r):
        t = np.arctan(r)
        t2 = t * t
        return t * (1 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)

    return _grid_limit(radius)


class LidarCameraProjection(Configured, FramePreprocessor):
    """Per-point pixel coordinates of a lidar scan in a camera image.

    Output is ``(N, 3)`` float32, row-aligned with the input scan:
    ``[u, v, depth]`` — continuous pixel coordinates (``u`` = column, ``v`` =
    row, origin at the top-left pixel corner) and depth along the camera's
    optical axis (metres).  Points behind the camera or projecting outside
    ``image_size`` are ``NaN`` in all three columns, so validity is
    ``np.isfinite(uv[:, 0])`` and ``int(u)``/``int(v)`` of a valid row always
    index into the image.

    Only the scan itself is streamed (``input_keys`` has a single channel):
    extrinsics, intrinsics and image size are static rig properties, so the
    preprocessor runs on asynchronous datasets as well as profiled ones.

    Args:
        intrinsics:  A :class:`~apairo.core.config.CameraIntrinsics` from
                     ``ds.calibration.get_intrinsics(frame)``, or a bare
                     ``(3, 3)`` pinhole camera matrix K.
        extrinsics:  ``(4, 4)`` rigid transform ``T_camera_from_lidar`` — maps
                     lidar-frame points into the camera *optical* frame
                     (+Z forward).  Typically
                     ``ds.calibration.get_tf(lidar_frame, camera_frame)``.
        image_size:  ``(height, width)`` of the target image, in pixels.
                     Defaults to the ``CameraIntrinsics``' recorded size;
                     required when passing a bare K.
        distortion:  Distortion coefficients, in the OpenCV order of the
                     model: ``(k1, k2, p1, p2[, k3[, k4, k5, k6]])`` for
                     ``plumb_bob`` / ``rational_polynomial`` (8 values =
                     the rational model), ``(k1, k2, k3, k4)`` for
                     ``equidistant``.  Defaults to the ``CameraIntrinsics``'
                     coefficients; ``None`` with a bare K means a rectified
                     image.
        distortion_model:  One of ``"pinhole"`` (no distortion, coefficients
                     empty or all zero), ``"plumb_bob"``,
                     ``"rational_polynomial"``, ``"equidistant"`` (OpenCV
                     fisheye; without coefficients, all four are zero).
                     Defaults to the ``CameraIntrinsics``' model.
                     With a bare K the coefficients alone are ambiguous (four
                     values may be plumb-bob without ``k3`` or fisheye), so the
                     default is ``"plumb_bob"``: pass
                     ``distortion_model="equidistant"`` for a fisheye lens.
        lidar_key:   Input channel for point cloud data.
        output_key:  Override the default output channel name ``"lidar_uv"``.
    """

    output_key: ClassVar[str] = "lidar_uv"
    input_keys: ClassVar[list[str]] = ["lidar"]
    timestamps_from: ClassVar[str] = "lidar"
    sources: ClassVar[list[str]] = ["lidar"]

    def __init__(
        self,
        intrinsics: np.ndarray | CameraIntrinsics,
        extrinsics: np.ndarray,
        image_size: tuple[int, int] | None = None,
        distortion: np.ndarray | None = None,
        distortion_model: str | None = None,
        lidar_key: str = "lidar",
        output_key: str | None = None,
    ) -> None:
        if isinstance(intrinsics, CameraIntrinsics):
            if distortion_model is None:
                distortion_model = intrinsics.model
            if distortion is None and len(intrinsics.distortion):
                distortion = intrinsics.distortion
            if image_size is None:
                if intrinsics.height is None or intrinsics.width is None:
                    raise ValueError(
                        "CameraIntrinsics records no image size — pass image_size="
                    )
                image_size = (intrinsics.height, intrinsics.width)
            intrinsics = intrinsics.K
        elif image_size is None:
            raise ValueError("image_size is required when intrinsics is a bare K")
        K = np.asarray(intrinsics, dtype=np.float64)
        if K.shape != (3, 3):
            raise ValueError(f"intrinsics must be (3, 3), got {K.shape}")
        T = np.asarray(extrinsics, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"extrinsics must be (4, 4), got {T.shape}")
        height, width = image_size
        if height <= 0 or width <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        if distortion_model is None:
            distortion_model = "plumb_bob"
        d = (
            None
            if distortion is None
            else np.asarray(distortion, dtype=np.float64).ravel()
        )
        if distortion_model == "equidistant" and (d is None or d.size == 0):
            # Not rectified: the angle projection is there without coefficients.
            d = np.zeros(4)
        if d is None or not np.any(d != 0.0):
            # no coefficient to apply: a rectified image, whatever the model's name
            if distortion_model not in _MODELS:
                distortion_model, d = "pinhole", None
        elif distortion_model not in _MODELS:
            raise ValueError(
                f"unsupported distortion model {distortion_model!r}; "
                f"supported: {', '.join(_MODELS)}"
            )
        if d is not None and distortion_model == "pinhole":
            if np.any(d != 0.0):
                raise ValueError("pinhole model takes no distortion coefficients")
            d = None
        self._distort = None
        self._dist = None
        self._r2_limit = float("inf")
        if d is not None and d.size:
            if distortion_model == "equidistant":
                if d.size != 4:
                    raise ValueError(
                        f"equidistant distortion must be (k1, k2, k3, k4), got {d.size} values"
                    )
                self._distort = _distort_equidistant
                self._r2_limit = _equidistant_limit(d)
            elif d.size == 8:
                self._distort = _distort_rational
                self._r2_limit = _rational_limit(d)
            elif d.size in (4, 5):
                if d.size == 4:
                    d = np.append(d, 0.0)  # k3 defaults to 0
                self._distort = _distort_plumb_bob
                self._r2_limit = _monotonic_limit(d)
            else:
                raise ValueError(
                    f"distortion must be (k1, k2, p1, p2[, k3[, k4, k5, k6]]), "
                    f"got {d.size} values"
                )
            self._dist = d

        self._K = K
        self._T = T
        self._height = int(height)
        self._width = int(width)
        self._lidar_key = lidar_key

        self.input_keys = [lidar_key]
        self.sources = [lidar_key]
        self.timestamps_from = lidar_key
        if output_key is not None:
            self.output_key = output_key

    def __call__(self, sample: Sample) -> np.ndarray:
        pc = np.asarray(sample.data[self._lidar_key])
        xyz = pc[:, :3].astype(np.float64)
        n = len(xyz)

        cam = xyz @ self._T[:3, :3].T + self._T[:3, 3]
        z = cam[:, 2]

        out = np.full((n, 3), np.nan, dtype=np.float32)
        front = z > 1e-9
        if self._dist is not None:
            # Outside the radius where the distortion model is one-to-one, a
            # point is not in the image, whatever pixel the polynomial gives:
            # far off-axis lidar returns were folded back into the picture.
            with np.errstate(invalid="ignore", divide="ignore"):
                r2 = (cam[:, 0] ** 2 + cam[:, 1] ** 2) / (z * z)
            front &= r2 < self._r2_limit
        if not front.any():
            return out

        x = cam[front, 0] / z[front]
        y = cam[front, 1] / z[front]
        if self._dist is not None:
            x, y = self._distort(x, y, self._dist)

        # The bound test runs on the float32 values actually returned: a u
        # just below the width in float64 can round up to exactly the width
        # in float32, and must then be outside, not one pixel past the edge.
        u = (self._K[0, 0] * x + self._K[0, 1] * y + self._K[0, 2]).astype(np.float32)
        v = (self._K[1, 1] * y + self._K[1, 2]).astype(np.float32)

        in_image = (u >= 0) & (u < self._width) & (v >= 0) & (v < self._height)
        idx = np.flatnonzero(front)[in_image]
        out[idx, 0] = u[in_image]
        out[idx, 1] = v[in_image]
        out[idx, 2] = z[idx]
        return out

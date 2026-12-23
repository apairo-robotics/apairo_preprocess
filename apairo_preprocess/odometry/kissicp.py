"""LiDAR odometry via KISS-ICP.

Produces one (4, 4) float64 world pose per scan using KISS-ICP
(https://github.com/PRBonn/kiss-icp).  Much faster than Open3D GICP (~100x)
and handles motion deskewing natively when per-point timestamps are available.

Output channel: ``kissicp_poses``  (npys — one .npy per scan)

This is an estimate: it returns a pose even where registration has lost
track, with no signal of it, and its drift depends on the terrain (on
TartanDrive 2.0, it drifted in vegetation where the INS did not). When the
dataset ships its own poses, prefer :func:`~apairo_preprocess.reference_poses`.

Typical usage::

    dataset.run_preprocess(
        KissICPOdometry(voxel_size=1.0),
        split_dir,
    )
"""

from __future__ import annotations

import warnings
from typing import ClassVar

import numpy as np

from apairo.core.preprocessor import FramePreprocessor
from apairo.core.sample import Sample
from apairo_preprocess._config import Configured

try:
    from kiss_icp.config import KISSConfig
    from kiss_icp.kiss_icp import KissICP
    _KISS_OK = True
except ImportError:
    _KISS_OK = False


class KissICPOdometry(Configured, FramePreprocessor):
    """Stateful KISS-ICP odometry → one (4, 4) world pose per frame.

    Each call to :meth:`process` registers the current scan and returns
    the accumulated T_world_lidar pose.  The first scan is the world origin.

    Args:
        lidar_key:  Input channel for point cloud data.
        max_range:  Maximum point range kept before registration (metres).
        min_range:  Minimum point range kept (metres).
        voxel_size: Map voxel size (metres).  Controls both resolution and speed.
        deskew:     Enable motion deskewing.  Requires per-point timestamps in
                    the lidar channel, in column ``time_column``.
        time_column: Column of the lidar channel holding the per-point time,
                    required when ``deskew`` is on.  There is no default:
                    a cloud converted field by field (x, y, z, intensity, t)
                    has its time in column 4, and column 3 is then the
                    intensity.
        output_key: Override the default output channel name ``"kissicp_poses"``.
    """

    output_key: ClassVar[str] = "kissicp_poses"
    input_keys: ClassVar[list[str]] = ["lidar"]
    timestamps_from: ClassVar[str] = "lidar"
    sources: ClassVar[list[str]] = ["lidar"]

    def __init__(
        self,
        lidar_key: str = "lidar",
        max_range: float = 50.0,
        min_range: float = 1.0,
        voxel_size: float = 1.0,
        deskew: bool = False,
        time_column: int | None = None,
        output_key: str | None = None,
    ) -> None:
        self._lidar_key = lidar_key
        self.input_keys = [lidar_key]
        self.sources = [lidar_key]
        self.timestamps_from = lidar_key
        if output_key is not None:
            self.output_key = output_key
        if deskew and time_column is None:
            warnings.warn(
                "deskew=True without time_column= reads column 3 as the "
                "per-point time, which is the intensity of an (x, y, z, "
                "intensity, t) cloud. Name the column (time_column=); the "
                "default will be removed in 0.5.",
                FutureWarning,
                stacklevel=3,  # past the recording wrapper of Configured
            )
            time_column = 3
        if not _KISS_OK:
            raise ImportError("kiss-icp is required for KissICPOdometry.  pip install kiss-icp")
        cfg = KISSConfig()
        cfg.data.max_range = max_range
        cfg.data.min_range = min_range
        cfg.data.deskew = deskew
        cfg.mapping.voxel_size = float(voxel_size)
        self._config = cfg
        self._kiss = KissICP(config=cfg)
        self._deskew = deskew
        self._time_column = None if time_column is None else int(time_column)

    def start_sequence(self) -> None:
        """Forget the map and the pose: the next scan is a new world origin.

        Called by apairo's runner (>= 0.11) at the start of each sequence of a
        root. Without it the first scan of a sequence was registered against
        the previous sequence's map and continued its pose.
        """
        self._kiss = KissICP(config=self._config)

    def _timed_points(
        self, xyz: np.ndarray, times: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The points that have a position and a time; refuse times that
        cannot deskew."""
        placed = np.isfinite(xyz).all(axis=1)
        keep = placed & np.isfinite(times)
        if placed.any() and (not keep.any() or np.ptp(times[keep]) == 0):
            found = (
                f"the single value {times[keep][0]}" if keep.any() else "no finite value"
            )
            raise ValueError(
                f"deskew=True needs the time of each point, but "
                f"time_column={self._time_column} of the {self._lidar_key!r} cloud "
                f"holds {found}. Name the right column, store the times relative "
                f"to the scan (float32 has a step of 128 s at an epoch time), or "
                f"pass deskew=False."
            )
        return xyz[keep], times[keep]

    def __call__(self, sample: Sample) -> np.ndarray:
        pc = np.asarray(sample.data[self._lidar_key], dtype=np.float64)
        xyz = pc[:, :3]
        if self._deskew:
            assert self._time_column is not None
            if pc.shape[1] <= self._time_column:
                raise ValueError(
                    f"time_column={self._time_column} is out of range: the "
                    f"{self._lidar_key!r} cloud has {pc.shape[1]} columns."
                )
            # KISS-ICP scales the times to [0, 1] in native code, which aborts
            # the interpreter on a NaN or on a scan that has no duration.
            xyz, timestamps = self._timed_points(xyz, pc[:, self._time_column])
        else:
            timestamps = np.zeros(len(xyz))
        self._kiss.register_frame(xyz, timestamps)
        return self._kiss.last_pose.copy()  # (4, 4) float64

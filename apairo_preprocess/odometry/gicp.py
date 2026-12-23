"""Incremental scan-to-scan GICP pose estimation.

Produces one (4, 4) float64 world pose per scan, accumulated via
point-to-plane ICP.  The first scan is the world origin (identity).

Cross-sequence boundaries (when the dataset mixes multiple recording
sessions) the accumulated drift will jump, but for single-session
splits the poses are consistent.

Output channel: ``gicp_poses``  (npys — one .npy per scan)

This is an estimate: it returns a pose even where registration has lost
track, with no signal of it. When the dataset ships its own poses, prefer
:func:`~apairo_preprocess.reference_poses`.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from apairo.core.preprocessor import FramePreprocessor
from apairo.core.sample import Sample
from apairo_preprocess._config import Configured

try:
    import open3d as o3d
    _O3D_OK = True
except ImportError:
    _O3D_OK = False


class GICPOdometry(Configured, FramePreprocessor):
    """Stateful scan-to-scan GICP → one (4, 4) world pose per frame.

    Uses Open3D Generalized ICP (point-to-plane).  Each call to
    :meth:`process` registers the current scan against the previous one
    and returns the accumulated world pose T_world_sensor as a (4, 4)
    float64 array.

    Args:
        lidar_key:  Input channel for point cloud data.
        voxel_size: Down-sampling voxel size (metres).
        max_range:  Range filter applied before registration (metres).
        max_corr:   Maximum correspondence distance for ICP (metres).
        output_key: Override the default output channel name ``"gicp_poses"``.
    """

    output_key: ClassVar[str] = "gicp_poses"
    input_keys: ClassVar[list[str]] = ["lidar"]
    timestamps_from: ClassVar[str] = "lidar"
    sources: ClassVar[list[str]] = ["lidar"]

    def __init__(
        self,
        lidar_key: str = "lidar",
        voxel_size: float = 0.3,
        max_range: float = 50.0,
        max_corr: float = 1.0,
        output_key: str | None = None,
    ) -> None:
        self._lidar_key = lidar_key
        self.input_keys = [lidar_key]
        self.sources = [lidar_key]
        self.timestamps_from = lidar_key
        if output_key is not None:
            self.output_key = output_key
        if not _O3D_OK:
            raise ImportError("open3d is required for GICPOdometry.")
        self._voxel_size = voxel_size
        self._max_range = max_range
        self._max_corr = max_corr
        self._prev_pcd = None
        self._T_accum = np.eye(4, dtype=np.float64)

    def start_sequence(self) -> None:
        """Forget the previous scan and the pose: the next scan is a new world
        origin. Called by apairo's runner (>= 0.11) at the start of each
        sequence of a root; without it a sequence continued the previous one's
        pose and registered its first scan against an unrelated cloud."""
        self._prev_pcd = None
        self._T_accum = np.eye(4, dtype=np.float64)

    def __call__(self, sample: Sample) -> np.ndarray:
        pc = np.asarray(sample.data[self._lidar_key])
        xyz = pc[:, :3].astype(np.float64)
        xyz = xyz[np.linalg.norm(xyz, axis=1) < self._max_range]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd = pcd.voxel_down_sample(self._voxel_size)
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=self._voxel_size * 3, max_nn=30)
        )

        if self._prev_pcd is not None:
            result = o3d.pipelines.registration.registration_generalized_icp(
                pcd,
                self._prev_pcd,
                self._max_corr,
                np.eye(4),
                o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
            )
            # result.transformation: source → target  (current → prev)
            # T_world_cur = T_world_prev @ T_cur_to_prev
            self._T_accum = self._T_accum @ result.transformation

        self._prev_pcd = pcd
        return self._T_accum.copy()

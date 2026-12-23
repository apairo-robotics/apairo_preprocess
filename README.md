# apairo-preprocess

Preprocessing pipelines for [apairo](https://github.com/apairo-robotics/apairo) datasets — LiDAR odometry, ground segmentation, camera projection, and traversability ground truth generation.

---

## Installation

```bash
pip install apairo-preprocess
```

It brings `apairo` (≥ 0.12) and `apairo-transform` (≥ 0.3).

### Optional dependencies

| Preprocessor | Dependency | Install |
|---|---|---|
| `KissICPOdometry` | KISS-ICP | `pip install kiss-icp` |
| `GICPOdometry` | Open3D | `pip install open3d` |

`cloth-simulation-filter` (imported as `CSF`), used by `GroundSegmentationCSF`,
is a regular dependency and is installed with the package.

Requires Python ≥ 3.11.

---

## Preprocessors

### Poses

Labels computed from a trajectory are only as good as the trajectory. When a
dataset ships its own poses (an INS, a GNSS-INS, the trajectory of its
release), use them: turning them into one pose per scan is interpolation and
composition, with fixed rules and no parameter to tune per sensor.

| Function / class | Output | Source |
|---|---|---|
| `reference_poses` / `ReferencePoses` | `(N, 4, 4)` float64 poses + `(N,)` bool validity, on the scan clock | pose rows delivered with the dataset |
| `pose_validity` | `(N,)` bool | physical bounds: top speed, turn rate |

A scan gets a pose only when two rows bracket its time, at most `max_gap`
apart; nothing is extrapolated; a step faster than `max_speed` (or turning
faster than `max_yaw_rate`) invalidates both of its scans; an invalid scan's pose is NaN. The rows and the scans are on
two clocks, so the function is called directly and its outputs written with
`apairo.ChannelWriter` (see the quickstart).

Lidar odometry estimates a trajectory instead. It returns a pose even where it
has lost track, with no signal of it, and its drift depends on the terrain:

| Class | Output channel | Backend | Output |
|---|---|---|---|
| `KissICPOdometry` | `kissicp_poses` | [KISS-ICP](https://github.com/PRBonn/kiss-icp) | `(4, 4)` float64 pose per scan |
| `GICPOdometry` | `gicp_poses` | Open3D GICP | `(4, 4)` float64 pose per scan |

Measured on two TartanDrive 2.0 recordings against the vehicle's INS and the
release's own SLAM trajectory: the future path seen from a scan agrees within
5-10 cm (median) at 10 m ahead for every source, but sources drift apart with
the look-ahead, to 1.2-1.5 m (p95) at 40 m. In vegetation, KISS-ICP was the one
that drifted. Use lidar odometry for recordings without delivered poses, keep
`forward_distance` short (15 m), and check it against another source when one
exists.

### Ground segmentation

Binary ground/non-ground labels (0 = ground, 1 = non-ground). All three algorithms share the same label convention and can be compared directly.

Indoors, a ceiling seen by more points than the floor is taken for the ground by
`GroundSegmentationRANSAC`, which warns: crop the cloud below the ceiling first.

| Class | Output channel | Method | Extra dep |
|---|---|---|---|
| `GroundSegmentationCSF` | `ground_csf` | Cloth Simulation Filter — accurate on uneven terrain | — (`cloth-simulation-filter`, installed with the package) |
| `GroundSegmentationRANSAC` | `ground_ransac` | RANSAC plane fitting — fast, assumes flat ground | — |
| `GroundSegmentationFromLabels` | `ground_labels` | Maps existing semantic class IDs to ground/non-ground | — |

### Priors

Scalar per-point features used as traversability priors. Depend on previously computed channels.

| Class | Output channel | Input channels | Output |
|---|---|---|---|
| `GroundHeightFromLabels` | `ground_height` | any ground segmentation + `voxelised` | float32 height above nearest ground point (m) |
| `TrajectoryDistance` | `trajectory_distance` | `voxelised` + `poses` | float32 distance to nearest trajectory waypoint (m) |

### Traversability

Binary traversability labels (1 = traversable, 0 = not).

| Class | Output channel | Method |
|---|---|---|
| `TraversabilityFromLabels` | `trav_label` | Maps semantic class IDs to binary traversable/non-traversable |
| `TraversabilityFromTrajectory` | `trav_traj` | Labels points inside the robot's forward footprint along the trajectory |

### Camera projection

Atomic bridges between the point cloud and image spaces.  All outputs are
**row-aligned** with the lidar scan, so any per-point channel composes with
the projection by row index.

| Class | Output channel | Input channels | Output |
|---|---|---|---|
| `LidarCameraProjection` | `lidar_uv` | lidar only (extrinsics/intrinsics are static) | `(N, 3)` float32 `[u, v, depth]`, NaN outside the frustum |
| `PointFeaturesFromImage` | `point_features` | `lidar_uv` + image | `(N, C)` image values per point (e.g. RGB) — image → cloud |
| `ImageMaskFromPointLabels` | `trav_mask` | `trav_traj` + `lidar_uv` | `(H, W)` uint8 label mask, 255 = no data — cloud → image |

Pixel conflicts resolve to the nearest point (depth ordering); an optional
occlusion filter (`occlusion_bin_px`) drops points hidden behind nearer
returns so ground behind an obstacle does not bleed onto its pixels.
Both halves of the projection come from the dataset calibration: the
extrinsic via `ds.calibration.get_tf(lidar_frame, camera_frame)`, the
intrinsics via `ds.calibration.get_intrinsics(camera_frame)`.

**Asynchronous datasets:** `LidarCameraProjection` streams a single channel
and runs anywhere.  `ImageMaskFromPointLabels` reads two channels that are both
on the lidar clock (`trav_traj`, `lidar_uv`), so `run_preprocess` assembles
them even on an asynchronous dataset such as TartanDrive.
`PointFeaturesFromImage` reads one channel on the image clock and one on the
lidar clock, which `run_preprocess` refuses: run it over a `synchronize()`
view and persist with `ChannelWriter` — see
[`examples/traversability_image_mask.py`](examples/traversability_image_mask.py).

---

## Quickstart

### Ground segmentation

```python
from apairo.dataset.rellis import Rellis3DDataset
from apairo_preprocess import (
    GroundSegmentationCSF,
    GroundSegmentationFromLabels,
    GroundSegmentationRANSAC,
    VoxelisePointCloud,
)

# The dataset root: the folder that contains Rellis-3D/, not a sequence folder.
dataset_dir = "/data/rellis"

# RANSAC and CSF read the voxelised cloud; compute it first.
Rellis3DDataset.run_preprocess(VoxelisePointCloud(voxel_size=0.1), dataset_dir)
Rellis3DDataset.run_preprocess(GroundSegmentationRANSAC(), dataset_dir)
Rellis3DDataset.run_preprocess(GroundSegmentationCSF(), dataset_dir)

# From existing semantic labels (default ground IDs are for RELLIS-3D).
# Reads the raw labels, so it needs no voxelisation: one label per raw point.
Rellis3DDataset.run_preprocess(GroundSegmentationFromLabels(), dataset_dir)

# writes voxelised/, ground_ransac/, ground_csf/, ground_labels/
# (ground_*: uint8, 0=ground, 1=non-ground)
```

`voxelised/` holds `(N', 4)` float32 rows (centroid xyz + intensity), so
`ground_ransac` and `ground_csf` have `N'` rows per scan.  `ground_labels` has
one row per raw point and is **not** interchangeable with them: to use it as
`ground_key` of `GroundHeightFromLabels`, voxelise the labels first
(`VoxeliseLabels`, with the same `voxel_size`) and point
`GroundSegmentationFromLabels(labels_key="voxelised_labels")` at them.

### Height above ground (prior)

Ground segmentation must be computed first.

```python
from apairo_preprocess import GroundSegmentationCSF, GroundHeightFromLabels

Rellis3DDataset.run_preprocess(GroundSegmentationCSF(), dataset_dir)
Rellis3DDataset.run_preprocess(
    GroundHeightFromLabels(ground_key="ground_csf"),
    dataset_dir,
)
# writes ground_height/  (float32, metres above nearest ground point)
```

`GroundHeightFromLabels` accepts any ground key aligned with `voxelised` — swap `"ground_csf"` for `"ground_ransac"` to change the backend without re-running CSF.  `ground_labels` has one row per raw point and does not match `voxelised` (see above).

### Traversability from semantic labels

```python
from apairo_preprocess import TraversabilityFromLabels

# Default traversable IDs for RELLIS-3D: {dirt, grass, asphalt, concrete, puddle, mud}
Rellis3DDataset.run_preprocess(TraversabilityFromLabels(), dataset_dir)
# writes trav_label/  (uint8: 1=traversable, 0=not)
```

Custom IDs for SemanticKITTI:

```python
from apairo.dataset.semantic_kitti import SemanticKittiDataset
from apairo_preprocess import TraversabilityFromLabels

SemanticKittiDataset.run_preprocess(
    TraversabilityFromLabels(traversable_ids=frozenset({40, 44, 48, 49, 60, 72})),
    "/data/semantic_kitti",   # the root that contains sequences/
)
```

### Poses delivered with a dataset

```python
import numpy as np
from apairo import ChannelWriter
from apairo_preprocess import ReferencePoses

rows = np.load(f"{seq}/gps_odom/odometry.npy")        # [x y z qx qy qz qw, twist]
row_times = np.loadtxt(f"{seq}/gps_odom/timestamps.txt")
scan_times = np.loadtxt(f"{seq}/velodyne_0/timestamps.txt")

ins = ReferencePoses(clock_offset=-0.05, max_gap=0.1, max_speed=20.0)
poses, valid = ins(rows, row_times, scan_times)        # relative to the first scan

with ChannelWriter(seq, "ins_poses", timestamps_from="velodyne_0", sources=["gps_odom"]) as w:
    for i, t in enumerate(scan_times):
        w.add(poses[i], stem=f"{i:06d}", timestamp=t)
with ChannelWriter(seq, "ins_valid", timestamps_from="velodyne_0", sources=["gps_odom"]) as w:
    for i, t in enumerate(scan_times):
        w.add(np.asarray(valid[i]), stem=f"{i:06d}", timestamp=t)
```

`clock_offset` is the pose clock minus the lidar's, measured once per rig;
`max_speed` is the robot's top speed. Pass the validity to the labeller as
`valid_key`: an invalid scan then cuts the look-ahead, and with
`unknown_label=255` its points read "unknown" rather than "not traversable".

### Traversability ground truth from trajectory

Requires poses first: delivered ones (above), or lidar odometry
(`KissICPOdometry`) for a recording without any.

Lidar odometry gives the pose of the *sensor*, not of the ground under the
robot: pass the lidar's mounting height as `pose_height`, or every ground point
lies below the height window and nothing is labelled traversable.

```python
from apairo.dataset.goose import Goose3DDataset
from apairo_preprocess import KissICPOdometry, TraversabilityFromTrajectory

Goose3DDataset.run_preprocess(KissICPOdometry(voxel_size=1.0), "/data/GOOSE_3D", split="train")
Goose3DDataset.run_preprocess(
    TraversabilityFromTrajectory(
        poses_key="kissicp_poses", robot_radius=0.75, pose_height=1.2
    ),
    "/data/GOOSE_3D",
    split="train",
)
# writes trav_traj/  (uint8: 1=traversable, 0=not)
```

With delivered poses and their validity:

```python
TraversabilityFromTrajectory(
    poses_key="ins_poses", valid_key="ins_valid", unknown_label=255,
    robot_radius=0.8, pose_height=1.77, forward_distance=15.0,
)
# uint8: 1=traversable, 0=not, 255=unknown (scan without a trusted pose)
```

### Traversability mask in image space

Projects the trajectory ground truth into the camera: `trav_traj` labels the
points, `lidar_uv` places them in the image, `ImageMaskFromPointLabels`
paints the mask.

```python
from apairo_preprocess import ImageMaskFromPointLabels, LidarCameraProjection

from apairo.dataset.tartan_kitti import TartanKittiDataset

seq = "/data/tartan/seq"                         # a calibrated sequence, trav_traj already written
cal = TartanKittiDataset(seq, keys=["velodyne_0"]).calibration
cam = cal.get_intrinsics("multisense_left")      # K, distortion, image size
T = cal.get_tf("velodyne", "multisense_left")    # lidar -> camera optical frame

TartanKittiDataset.run_preprocess(
    LidarCameraProjection(intrinsics=cam, extrinsics=T, lidar_key="velodyne_0"),
    seq,
)
TartanKittiDataset.run_preprocess(
    ImageMaskFromPointLabels(image_size=(cam.height, cam.width), radius=2, occlusion_bin_px=8),
    seq,
)
# writes lidar_uv/  (float32 [u, v, depth] per point)
#    and trav_mask/ (uint8 per pixel: 1=traversable, 0=not, 255=no data)
```

The calibration must hold the camera's intrinsics and its transform to the
lidar (Rellis-3D ships none).  To sanity-check them first, colour the cloud
with camera RGB and inspect it in a 3-D viewer (projector, or `apairo_visu.rerun`
from `pip install "apairo-visu[rerun]"`): pass `--rgb` to
[`examples/traversability_image_mask.py`](examples/traversability_image_mask.py),
which runs `PointFeaturesFromImage` over a `synchronize()` view and writes
`lidar_rgb`, then:

```python
import apairo_visu.rerun as vr

ds = TartanKittiDataset(seq, keys=["velodyne_0", "lidar_rgb"]).synchronize(reference="velodyne_0")
vr.view(ds, pipelines=[
    vr.Pipeline("RGB", point_key="velodyne_0", label_key=None,
                colormap_fn=lambda pts, sample: sample.data["lidar_rgb"]),
])
```

---

## Examples

Ready-to-run scripts in [`examples/`](examples/):

```bash
python examples/kissicp_odometry.py /data/rellis --dataset rellis
python examples/traversability_from_labels.py /data/rellis
python examples/traversability_from_trajectory.py /data/GOOSE_3D --split train --pose-height 1.2
python examples/traversability_image_mask.py /data/tartan/seq --pose-height 1.2 --lidar-frame velodyne --camera-frame multisense_left --rgb

# no dataset needed — synthetic scene, renders every pipeline stage (needs matplotlib)
python examples/projection_pipeline_demo.py --out-dir /tmp/projection_demo
```

---

## License

MIT

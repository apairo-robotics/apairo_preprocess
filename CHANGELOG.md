# Changelog

## Unreleased

### Fixed

- Every preprocessor has a `get_config()`, its constructor arguments, so that
  `run_preprocess(reuse=True)` recomputes after any of them changes: a voxel
  size, label ids, a calibration or a trajectory were not seen, and the old
  output was kept. This takes an apairo whose recipe reads `get_config()`,
  newer than 0.11.0. The first `reuse=True` run after the upgrade recomputes
  every output once. A `near_exclusion_norm` that has no name to record (a
  lambda, a closure) recomputes at every run.

Found by the review of 2026-12-23, each with a test built from its
reproduction:

- `KissICPOdometry(deskew=True)` no longer kills the interpreter on a time
  column that holds a NaN or a single value: points without a position or a
  time are left out, and a column with no duration raises a `ValueError`
  naming it.
- `reference_poses` accepts rows exactly `max_gap` apart whatever the rounding
  of their times: with 10 Hz rows and the default 0.1 s, about 40 % of the
  scans were invalid. `max_yaw_rate` applies without `max_speed` too. A row
  without a finite time is dropped, alone, and no longer hides a clock going
  backwards.
- `LidarCameraProjection` projects an `equidistant` camera without
  coefficients as a fisheye with four zeros, not as a pinhole.
- `GroundSegmentationRANSAC` warns when almost the whole scene lies below the
  plane it found, as with a ceiling denser than the floor or a z-down sensor without
  `up_axis`. The labels are unchanged.
- `VoxelisePointCloud`, `VoxeliseLabels` and `VoxeliseCoords` index voxels in
  int64: distant points with a small `voxel_size` no longer merge.
  `VoxeliseCoords` raises when an index does not fit its int32 output.
- `GroundHeightFromLabels` and `TrajectoryDistance` give NaN for a point that
  is not finite (or a scan without a pose) instead of raising; waypoints that
  are not finite are left out of the trajectory.
- `ImageMaskFromPointLabels` leaves out a projection row with a NaN depth (it
  emptied its occlusion bin) and `PointFeaturesFromImage` one with a NaN `v`
  (it raised). `PointFeaturesFromImage` refuses a `fill_value` that an integer
  image cannot hold: NaN was written as 0.

### Changed

- `VoxelisePointCloud` and `RemoveRobotPoints` keep a float32 scan in float32
  instead of returning float64, and `RemoveRobotPoints` returns any scan in its
  own dtype. An integer scan is still voxelised to float64.

## 0.4.1

### Fixed

- Requires `apairo>=0.11`. 0.3 and 0.4 declared `apairo>=0.9`, but the reset
  of the odometry state between sequences relies on the
  `Preprocessor.start_sequence()` hook of apairo 0.11: with apairo 0.10,
  KISS-ICP and GICP carried the pose and the map of one sequence into the
  next without a word.
- CI installs KISS-ICP and Open3D (`dev` extra), so the odometry tests run
  instead of being skipped.

Found by the review of 2026-12-09, each with a test built from its
reproduction:

- `reference_poses` no longer marks a scan valid when a pose row it touches
  has a non-finite position: the scan is invalid with a NaN pose, and
  `relative=True` no longer turns every pose NaN.
- `reference_poses` no longer raises on a pose row with a null or NaN
  quaternion: the scans on or between such rows are invalid (NaN pose), the
  others are unaffected.
- `to_uint8_image` takes its range over the finite cells only and draws
  NaN/inf cells black, instead of returning an all-black image.
- `GroundSegmentationCSF` no longer crashes the interpreter on a NaN point,
  and `GroundSegmentationRANSAC` no longer labels NaN points as ground: both
  fit on finite points and label the others non-ground (1).
- `timestamps_from` now follows the input key when it is renamed (odometry,
  voxelisation, robot filter, ground, priors, traversability, camera
  projection); `apairo check` no longer fails on a provenance to a missing
  channel. Label-based preprocessors now declare their `labels_key` as the
  clock, instead of `lidar`.
- `TraversabilityFromTrajectory` tests the footprint and the height window in
  each future pose's own frame (R^T of the delta) instead of the world axes,
  so `pose_height` is measured along the pose's own z on a slope or a banked
  road; the KD-tree search radius grows with the lean of the future poses.

From running on public datasets (2026-12-09):

- Fixed: GroundSegmentationRANSAC no longer takes a wall for the ground: the
  plane normal must lean at most max_angle (default 30 degrees, None disables)
  from up_axis (default +z; (0, 0, -1) for a z-down sensor).
  **Default changed:** a cloud whose vertical is not z (a depth camera's
  optical frame, y-down) or a lidar pitched by more than 30 degrees has no
  plane within the cone; it now warns, naming `up_axis` and `max_angle`, and
  falls back to the median-height plane. Pass `up_axis=(0, -1, 0)` or
  `max_angle=None`.
- Fixed: TraversabilityFromTrajectory warns when no point of any scan falls in
  the height window (typically a z-down world), suggesting the z-up
  convention.
- `KissICPOdometry(deskew=True)` should name `time_column=`, the column
  holding the per-point time; without it column 3 is still read, with a
  `FutureWarning` (it is the intensity of an (x, y, z, intensity, t) cloud),
  and the default goes away in 0.5. A column out of range is refused instead
  of giving zero times.
- `LidarCameraProjection` accepts the `pinhole` model (empty or all-zero
  coefficients), the 8-coefficient OpenCV rational model (`plumb_bob` /
  `rational_polynomial`) and the `equidistant` fisheye model, and takes a
  `distortion_model` argument. A bare K and D still defaults to `plumb_bob`;
  an unknown model is refused with the list of supported ones when there are
  non-zero coefficients (without any, the camera is taken as rectified). The
  rational and equidistant models, like plumb-bob, project nothing past the
  radius where they fold back.

## 0.4.0

### Added

- `reference_poses()` / `ReferencePoses`: poses delivered with a dataset (INS,
  GNSS-INS, a released trajectory) as one `(4, 4)` float64 pose per scan, with
  its validity. Interpolation between the two bracketing rows, a fixed clock
  offset, an optional extrinsic; no extrapolation, no pose across a gap
  larger than `max_gap`; relative to the first scan in float64, so global
  coordinates keep their millimetres.
- `pose_validity()`: a step faster than the robot's top speed (or turn rate)
  invalidates both of its scans.
- `TraversabilityFromTrajectory(valid_key=...)`: an invalid scan cuts the
  look-ahead and has no traversable point. `unknown_label=` labels its points
  (e.g. 255) instead of 0. A non-finite pose without `valid_key` is an error.

### Changed

- The README and the odometry docstrings present delivered poses first.
  `KissICPOdometry` and `GICPOdometry` are estimates that return a pose even
  where they have lost track; the numbers measured on TartanDrive 2.0 are in
  the README.

## 0.3.0

### Added

- `TraversabilityFromTrajectory`: oriented footprint (`robot_length`,
  `robot_width`), heading read from each pose.
- `TraversabilityFromTrajectory(pose_height=...)`: height of the pose frame
  above the ground. With lidar odometry the pose is the sensor's; without this
  the height window sat around the sensor and no ground point was ever
  labelled traversable.
- `VoxelisePointCloud(seed=...)` makes `reduction="random"` reproducible.
- `KissICPOdometry.start_sequence()` and `GICPOdometry.start_sequence()` reset
  the estimator, so that each sequence of a root starts at its own origin
  (called by apairo's runner from 0.11).

### Fixed

- `VoxelisePointCloud(reduction="first")` kept an arbitrary point of the voxel,
  not the first in input order.
- `VoxeliseLabels`: negative labels (`-1` for "unlabelled") raised or were
  aggregated wrongly; large ids (panoptic) allocated a table of their size.
- Voxelisers: NaN points produced a voxel at an arbitrary integer coordinate;
  they are dropped.
- `TraversabilityFromTrajectory`:
  - the circular footprint tested the height against the XY-nearest future
    pose only, so a later passage above the same spot (bridge, switchback)
    cancelled a real one; every future pose is tested, as the oriented
    footprint did;
  - `near_exclusion_radius > 0` raised with the documented norms;
  - one NaN point aborted the sequence; it is labelled 0;
  - an empty sequence raised.
- `LidarCameraProjection`: with lens distortion, points far outside the field
  of view folded back into the image (the radial polynomial is not monotonic)
  and could overwrite visible points in a mask. They are NaN.
- Projected pixels are bound-tested on the values that are stored.
- `BEVRasterisation`: bounds that are not a multiple of the resolution lost
  their last cells; points outside the bounds could land in the grid;
  `reduce="max"` kept the background for a cell of negative values and a NaN
  value poisoned its cell.
- `ImageMaskFromPointLabels` truncated fractional labels; it refuses them.
- `GroundSegmentationRANSAC`, `GroundSegmentationCSF`, `GroundHeightFromLabels`
  raised (CSF: crashed the interpreter) on an empty or tiny cloud.

## 0.2.0

First release on PyPI.

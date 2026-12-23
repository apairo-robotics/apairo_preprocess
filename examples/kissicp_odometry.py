"""Compute LiDAR odometry with KISS-ICP on any dataset that has a ``lidar`` channel.

Produces a ``kissicp_poses`` channel: one (4, 4) float64 pose per scan,
in the local odometry frame (first scan = identity).

Usage::

    python examples/kissicp_odometry.py /data/rellis
    python examples/kissicp_odometry.py /data/semantic_kitti --dataset semantic_kitti
    python examples/kissicp_odometry.py /data/rellis --voxel-size 0.5 --max-range 80

Tip: if you have per-point timestamps in the lidar channel (column 3), pass
``--deskew <time column>`` to compensate for motion distortion during each spin.
"""

import argparse

from apairo.dataset.goose.dataset import Goose3DDataset
from apairo.dataset.rellis.dataset import Rellis3DDataset
from apairo.dataset.semantic_kitti.dataset import SemanticKittiDataset

from apairo_preprocess import KissICPOdometry

DATASETS = {
    "goose": Goose3DDataset,
    "rellis": Rellis3DDataset,
    "semantic_kitti": SemanticKittiDataset,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="Dataset root (the folder that contains Rellis-3D/ or sequences/).")
    p.add_argument("--dataset", choices=DATASETS, default="rellis")
    p.add_argument("--voxel-size", type=float, default=1.0,
                   help="Map voxel size in metres (default: 1.0).")
    p.add_argument("--max-range", type=float, default=50.0,
                   help="Maximum point range kept before registration (default: 50.0 m).")
    p.add_argument("--min-range", type=float, default=1.0,
                   help="Minimum point range kept (default: 1.0 m).")
    p.add_argument("--deskew", type=int, default=None, metavar="TIME_COLUMN",
                   help="Enable motion deskewing, reading the per-point time in this "
                        "column of the cloud (e.g. 4 for x, y, z, intensity, t).")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    preprocessor = KissICPOdometry(
        max_range=args.max_range,
        min_range=args.min_range,
        voxel_size=args.voxel_size,
        deskew=args.deskew is not None,
        time_column=args.deskew,
    )
    dataset_cls = DATASETS[args.dataset]

    print(f"Dataset  : {dataset_cls.__name__}")
    print(f"Sequence : {args.root}")
    print(f"Config   : voxel_size={args.voxel_size} m, range=[{args.min_range}, {args.max_range}] m, deskew={args.deskew}")

    dataset_cls.run_preprocess(preprocessor, args.root, overwrite=args.overwrite)
    print(f"Done — channel '{preprocessor.output_key}' written.")


if __name__ == "__main__":
    main()

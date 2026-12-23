"""Every constructor parameter of a preprocessor is part of its recipe.

``run_preprocess(reuse=True)`` keeps an output whose recorded recipe matches.
apairo hashes ``get_config()``; without one it sees only the public scalar
attributes, so a change to anything else kept a stale output.

The classes and their parameters are read from the package: a new preprocessor,
or a new parameter, fails here until it is covered.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from apairo.core.config import CameraIntrinsics
from apairo.core.preprocessor import Preprocessor
from apairo.preprocess.runner import _recipe_key

import apairo_preprocess


def _classes() -> list[type]:
    for info in pkgutil.walk_packages(apairo_preprocess.__path__, "apairo_preprocess."):
        importlib.import_module(info.name)
    found: set[type] = set()

    def visit(cls: type) -> None:
        for sub in cls.__subclasses__():
            visit(sub)
            if sub.__module__.startswith("apairo_preprocess.") and not inspect.isabstract(sub):
                found.add(sub)

    visit(Preprocessor)
    return sorted(found, key=lambda c: c.__name__)


CLASSES = _classes()
_K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])

# What a class cannot be built without, or what makes a parameter meaningful.
BASE: dict[str, dict] = {
    "BEVRasterisation": {"bounds": (0.0, 10.0, -5.0, 5.0), "resolution": 0.5},
    "ImageMaskFromPointLabels": {"image_size": (48, 64)},
    "LidarCameraProjection": {
        "intrinsics": _K,
        "extrinsics": np.eye(4),
        "image_size": (48, 64),
    },
    "GroundHeightFromLabels": {"ground_key": "ground"},
    "TrajectoryDistance": {"trajectory": np.zeros((3, 3))},
    "TraversabilityFromTrajectory": {"near_exclusion_radius": 1.0},
}
# Parameters that only go together: what the pair starts from.
PAIRS = {
    "robot_length": {"robot_length": 1.0, "robot_width": 1.0},
    "robot_width": {"robot_length": 1.0, "robot_width": 1.0},
}


def _linf(points: np.ndarray) -> np.ndarray:
    return np.abs(points).max(axis=1)


# One value other than the base one for every parameter.
OTHER = {
    "aggregation": "max",
    "background": 1.0,
    "bounds": (0.0, 20.0, -5.0, 5.0),
    "class_threshold": 0.7,
    "cloth_resolution": 0.8,
    "deskew": True,
    "distortion": np.array([0.1, 0.0, 0.0, 0.0, 0.0]),
    "distortion_model": "equidistant",
    "extrinsics": np.diag([1.0, -1.0, -1.0, 1.0]),
    "fill_value": 7,
    "forward_distance": 4.0,
    "forward_window": 3,
    "ground_ids": frozenset({np.int64(2), np.int64(5)}),
    "height_max": 0.9,
    "height_min": -0.9,
    "image_size": (96, 128),
    "inlier_threshold": 0.4,
    "intrinsics": CameraIntrinsics(K=_K * 2, distortion=np.zeros(0), model="plumb_bob"),
    "max_angle": None,
    "max_corr": 2.0,
    "max_range": 20.0,
    "min_range": 0.5,
    "n_iter": 10,
    "near_exclusion_norm": _linf,
    "near_exclusion_radius": 2.0,
    "occlusion_bin_px": 4,
    "occlusion_depth_margin": 1.0,
    "pose_height": 1.2,
    "radius": 3,
    "reduce": "mean",
    "reduction": "first",
    "resolution": 0.25,
    "rigidness": 1,
    "robot_length": 2.0,
    "robot_radius": 1.5,
    "robot_width": 2.0,
    "seed": 3,
    "sequence_gap": 9.0,
    "shape": "cylinder",
    "time_column": 4,
    "trajectory": np.ones((3, 3)),
    "traversable_ids": {np.int64(1), np.int64(2)},
    "unknown_label": 255,
    "unknown_value": 9,
    "up_axis": (0.0, 1.0, 0.0),
    "voxel_size": 0.7,
    "x_range": (-2.0, 2.0),
    "y_range": (-2.0, 2.0),
    "z_range": (-2.0, 2.0),
}


def _parameters(cls: type) -> list[str]:
    return list(inspect.signature(cls).parameters)


def _build(cls: type, **changes):
    try:
        return cls(**{**BASE.get(cls.__name__, {}), **changes})
    except ImportError as exc:  # an odometry backend that is not installed
        pytest.skip(str(exc))


def test_the_package_has_preprocessors():
    exported = {
        obj
        for obj in (getattr(apairo_preprocess, n) for n in apairo_preprocess.__all__)
        if inspect.isclass(obj) and issubclass(obj, Preprocessor)
    }
    assert exported and exported <= set(CLASSES)


@pytest.mark.parametrize(
    "cls, name",
    [(cls, name) for cls in CLASSES for name in _parameters(cls)],
    ids=lambda v: v if isinstance(v, str) else v.__name__,
)
def test_changing_a_parameter_changes_the_recipe(cls, name):
    if name.endswith("_key"):
        value = "something_else"
    else:
        assert name in OTHER, f"give a second value for {cls.__name__}({name}=) in OTHER"
        value = OTHER[name]
    partners = PAIRS.get(name, {})
    before = _build(cls, **partners)
    after = _build(cls, **{**partners, name: value})
    assert _recipe_key(before) != _recipe_key(after)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_the_config_rebuilds_the_same_recipe(cls):
    built = _build(cls)
    assert _recipe_key(cls(**built.get_config())) == _recipe_key(built)


def _recipes() -> dict[str, str]:
    """Every class with its base values, and with every parameter changed."""
    out = {}
    for cls in CLASSES:
        for name in [None, *_parameters(cls)]:
            changes = dict(PAIRS.get(name, {}))
            if name is not None:
                changes[name] = "something_else" if name.endswith("_key") else OTHER[name]
            try:
                out[f"{cls.__name__}:{name}"] = _recipe_key(
                    cls(**{**BASE.get(cls.__name__, {}), **changes})
                )
            except ImportError:
                pass
    return out


def test_an_unchanged_configuration_has_the_same_recipe_in_another_process():
    tests = Path(__file__).resolve().parent
    code = "import json, test_recipe_config as t; print(json.dumps(t._recipes()))"
    env = {**os.environ, "PYTHONHASHSEED": "1", "PYTHONPATH": str(tests)}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tests,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert json.loads(out.splitlines()[-1]) == _recipes()


def test_a_norm_that_cannot_be_declared_is_never_reused():
    # A lambda has no name to record: its code could change unseen.
    from apairo_preprocess import TraversabilityFromTrajectory

    def build():
        return TraversabilityFromTrajectory(
            near_exclusion_radius=1.0,
            near_exclusion_norm=lambda p: np.abs(p).max(axis=1),
        )

    assert _recipe_key(build()) != _recipe_key(build())


def test_reuse_recomputes_after_a_private_parameter_changed(tmp_path):
    import apairo

    from apairo_preprocess import TraversabilityFromLabels

    seq = tmp_path / "seq"
    (seq / "labels").mkdir(parents=True)
    for i in range(2):
        np.save(seq / "labels" / f"{i:06d}.npy", np.array([1, 3, 99], dtype=np.int32))
    np.savetxt(seq / "labels" / "timestamps.txt", [0.0, 0.1])
    apairo.RawDataset.register_channel(seq, "labels", loader="npys")

    def run(ids):
        apairo.RawDataset.run_preprocess(
            TraversabilityFromLabels(traversable_ids=ids), seq, reuse=True
        )
        return np.load(seq / "trav_label" / "000000.npy").tolist()

    assert run(frozenset({1})) == [1, 0, 0]
    assert run(frozenset({3})) == [0, 1, 0]

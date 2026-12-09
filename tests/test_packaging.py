"""What the package declares matches what it needs.

Review 2026-12-09: apairo-preprocess 0.3 and 0.4 accepted apairo 0.10, whose
runner never calls start_sequence(); odometry then ran across sequences.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from apairo.core.preprocessor import Preprocessor

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _floor(requirement: str) -> tuple[int, ...]:
    match = re.search(r">=\s*([\d.]+)", requirement)
    assert match, requirement
    return tuple(int(x) for x in match.group(1).split("."))


def test_the_apairo_floor_has_start_sequence():
    deps = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    core = next(d for d in deps["dependencies"] if re.match(r"apairo\s*[>=<]", d))
    assert _floor(core) >= (0, 11)
    assert "start_sequence" in vars(Preprocessor)


def test_the_odometry_preprocessors_reset_between_sequences():
    from apairo_preprocess.odometry.gicp import GICPOdometry
    from apairo_preprocess.odometry.kissicp import KissICPOdometry

    for cls in (KissICPOdometry, GICPOdometry):
        assert "start_sequence" in vars(cls), cls

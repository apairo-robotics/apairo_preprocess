"""``get_config()`` for the preprocessors: the arguments they were built with.

apairo hashes it into the recipe that ``run_preprocess(reuse=True)`` compares,
and writes it into a chain declaration, which rebuilds the step as
``cls(**get_config())``. Without it only the public scalar attributes are seen,
and a change to anything else keeps a stale output.
"""

from __future__ import annotations

import functools
import inspect
import os
import uuid
from typing import Any

import numpy as np
from apairo.core.chain_io import ChainDeclarationError, _encode


def _plain(value: Any) -> Any:
    """Numpy scalars and paths as Python values: a set of ``np.int64`` label ids
    cannot be written to JSON."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_plain(v) for v in value)
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(v) for v in value)
    return value


class Configured:
    """Records the arguments of the constructor, defaults included.

    A subclass with a constructor of its own is recorded under that signature,
    not under the one of the class it extends.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is None:
            return
        signature = inspect.signature(init)

        @functools.wraps(init)
        def recorded(self: Any, *args: Any, **kw: Any) -> None:
            if "_init_args" in vars(self):  # a super().__init__() call
                init(self, *args, **kw)
                return
            bound = signature.bind(self, *args, **kw)
            bound.apply_defaults()
            config: dict[str, Any] = {}
            for name, value in list(bound.arguments.items())[1:]:
                kind = signature.parameters[name].kind
                if kind is inspect.Parameter.VAR_KEYWORD:
                    config.update(value)
                elif kind is not inspect.Parameter.VAR_POSITIONAL:
                    config[name] = value
            self._init_args = config
            init(self, *args, **kw)
            try:
                _encode(self.get_config(), "get_config()")
            except ChainDeclarationError:
                # A lambda, a closure: nothing to record it by. apairo then
                # hashes the public attributes, so this one makes sure that
                # an output computed with it is never taken as up to date.
                self.undeclared_config = uuid.uuid4().hex

        cls.__init__ = recorded  # type: ignore[misc]

    def get_config(self) -> dict[str, Any]:
        """The constructor arguments: ``type(self)(**self.get_config())``
        builds the same preprocessor."""
        return {k: _plain(v) for k, v in self._init_args.items()}  # type: ignore[attr-defined]

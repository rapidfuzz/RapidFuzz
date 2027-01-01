# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann

from __future__ import annotations

import importlib
import sys
from math import isnan
from typing import Any

pandas_NA = None
numpy_floating: type | None = None


def setupPandas() -> None:
    global pandas_NA, numpy_floating  # noqa: PLW0603
    if pandas_NA is None:
        pandas = sys.modules.get("pandas")
        if hasattr(pandas, "NA"):
            pandas_NA = pandas.NA
    if numpy_floating is None:
        numpy_floating = getattr(sys.modules.get("numpy"), "floating", None)


setupPandas()


class ScorerFlag:
    RESULT_F64 = 1 << 5
    RESULT_I64 = 1 << 6
    RESULT_SIZE_T = 1 << 7
    SYMMETRIC = 1 << 11
    NONE_IS_WORST_SCORE = 1 << 13


_DISTANCE_FLAGS: dict[str, Any] = {
    "optimal_score": 0,
    "worst_score": 2**63 - 1,
    "flags": ScorerFlag.RESULT_SIZE_T | ScorerFlag.SYMMETRIC,
}
_SIMILARITY_FLAGS: dict[str, Any] = {
    "optimal_score": 2**63 - 1,
    "worst_score": 0,
    "flags": ScorerFlag.RESULT_SIZE_T | ScorerFlag.SYMMETRIC,
}
_NORMALIZED_DISTANCE_FLAGS: dict[str, Any] = {
    "optimal_score": 0,
    "worst_score": 1,
    "flags": ScorerFlag.RESULT_F64 | ScorerFlag.SYMMETRIC | ScorerFlag.NONE_IS_WORST_SCORE,
}
_NORMALIZED_SIMILARITY_FLAGS: dict[str, Any] = {
    "optimal_score": 1,
    "worst_score": 0,
    "flags": ScorerFlag.RESULT_F64 | ScorerFlag.SYMMETRIC | ScorerFlag.NONE_IS_WORST_SCORE,
}


def get_scorer_flags_py(scorer: Any, scorer_kwargs: dict[str, Any]) -> dict[str, Any] | None:
    """
    flags of a scorer described by its ``_RF_ScorerPy`` attribute, which provides either a static ``scorer_flags``
    dict or a ``get_scorer_flags`` function for scorers whose flags depend on the keyword arguments.
    None for scorers without description.
    """
    params = getattr(scorer, "_RF_ScorerPy", None)
    if params is None or getattr(scorer, "_RF_OriginalScorer", None) is not scorer:
        return None
    get_scorer_flags = params.get("get_scorer_flags")
    if get_scorer_flags is not None:
        return get_scorer_flags(**scorer_kwargs)
    return params["scorer_flags"]


def is_none(s: Any) -> bool:
    if s is None or s is pandas_NA:
        return True

    if isinstance(s, float):
        return isnan(s)

    return numpy_floating is not None and isinstance(s, numpy_floating) and bool(s != s)


def set_public_module(*objs: Any) -> None:
    """
    Report the public module (e.g. rapidfuzz.fuzz instead of rapidfuzz.fuzz_py), like the C++ implementation
    does. The objects are then pickled by reference to the public module, which resolves to whichever
    implementation is available when unpickling.
    """
    for obj in objs:
        module = obj.__module__
        for suffix in ("_py", "_cpp"):
            if module.endswith(suffix):
                obj.__module__ = module[: -len(suffix)].removesuffix("._initialize")


def rebuild(module: str, name: str, args: tuple[Any, ...], kwargs: dict[str, Any] | None = None) -> Any:
    """
    Used to unpickle objects independent of the implementation that created them: ``name`` is looked up in the
    public ``module``, which provides the implementation that is available in the loading interpreter.
    """
    return getattr(importlib.import_module(module), name)(*args, **(kwargs or {}))


def set_scorer_attrs(func: Any, cached_scorer_call: dict[str, Any]) -> None:
    set_public_module(func)
    func._RF_ScorerPy = cached_scorer_call
    # used to detect the function hasn't been wrapped afterwards
    func._RF_OriginalScorer = func


default_distance_attribute: dict[str, Any] = {"scorer_flags": _DISTANCE_FLAGS}
default_similarity_attribute: dict[str, Any] = {"scorer_flags": _SIMILARITY_FLAGS}
default_normalized_distance_attribute: dict[str, Any] = {"scorer_flags": _NORMALIZED_DISTANCE_FLAGS}
default_normalized_similarity_attribute: dict[str, Any] = {"scorer_flags": _NORMALIZED_SIMILARITY_FLAGS}

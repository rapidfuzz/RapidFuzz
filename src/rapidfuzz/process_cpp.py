# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann
from __future__ import annotations

from rapidfuzz import process_py
from rapidfuzz._utils import rebuild, set_public_module
from rapidfuzz.fuzz import ratio
from rapidfuzz.process_cpp_impl import (
    FLOAT32 as _FLOAT32,
    FLOAT64 as _FLOAT64,
    INT8 as _INT8,
    INT16 as _INT16,
    INT32 as _INT32,
    INT64 as _INT64,
    UINT8 as _UINT8,
    UINT16 as _UINT16,
    UINT32 as _UINT32,
    UINT64 as _UINT64,
    Matcher as _Matcher,
    _supports_capi,
    cdist as _cdist,
    cpdist as _cpdist,
    extract,
    extract_iter,
    extractOne,
    make_native_scorer,
)
from rapidfuzz.process_py import TopKResult, WithinResult, make_scorer

__all__ = ["Matcher", "cdist", "cpdist", "extract", "extractOne", "extract_iter", "make_native_scorer", "make_scorer"]


def _dtype_to_type_num(dtype):
    import numpy as np

    if dtype is None:
        return None

    dtype = np.dtype(dtype)
    if dtype == np.int32:
        return _INT32
    if dtype == np.int8:
        return _INT8
    if dtype == np.int16:
        return _INT16
    if dtype == np.int64:
        return _INT64
    if dtype == np.uint8:
        return _UINT8
    if dtype == np.uint16:
        return _UINT16
    if dtype == np.uint32:
        return _UINT32
    if dtype == np.uint64:
        return _UINT64
    if dtype == np.float32:
        return _FLOAT32
    if dtype == np.float64:
        return _FLOAT64

    msg = f"unsupported dtype: {dtype}"
    raise TypeError(msg)


def _result_to_array(result, dtype):
    import numpy as np

    if isinstance(result, np.ndarray):
        return result

    array = np.asarray(result)
    return array if dtype is None else array.view(dtype)


def cdist(
    queries,
    choices,
    *,
    scorer=ratio,
    processor=None,
    score_cutoff=None,
    score_hint=None,
    score_multiplier=1,
    dtype=None,
    workers=1,
    scorer_kwargs=None,
    out=None,
):
    if not _supports_capi(scorer):
        return process_py.cdist(
            queries,
            choices,
            scorer=scorer,
            processor=processor,
            score_cutoff=score_cutoff,
            score_hint=score_hint,
            score_multiplier=score_multiplier,
            dtype=dtype,
            workers=workers,
            scorer_kwargs=scorer_kwargs,
            out=out,
        )

    result = _cdist(
        queries,
        choices,
        scorer=scorer,
        processor=processor,
        score_cutoff=score_cutoff,
        score_hint=score_hint,
        score_multiplier=score_multiplier,
        dtype=_dtype_to_type_num(dtype),
        workers=workers,
        scorer_kwargs=scorer_kwargs,
        out=out,
    )

    return _result_to_array(result, dtype)


cdist.__doc__ = _cdist.__doc__


def cpdist(
    queries,
    choices,
    *,
    scorer=ratio,
    processor=None,
    score_cutoff=None,
    score_hint=None,
    score_multiplier=1,
    dtype=None,
    workers=1,
    scorer_kwargs=None,
):
    if not _supports_capi(scorer):
        return process_py.cpdist(
            queries,
            choices,
            scorer=scorer,
            processor=processor,
            score_cutoff=score_cutoff,
            score_hint=score_hint,
            score_multiplier=score_multiplier,
            dtype=dtype,
            workers=workers,
            scorer_kwargs=scorer_kwargs,
        )

    distance_matrix = _cpdist(
        queries,
        choices,
        scorer=scorer,
        processor=processor,
        score_cutoff=score_cutoff,
        score_hint=score_hint,
        score_multiplier=score_multiplier,
        dtype=_dtype_to_type_num(dtype),
        workers=workers,
        scorer_kwargs=scorer_kwargs,
    )
    return _result_to_array(distance_matrix, dtype)


cpdist.__doc__ = _cpdist.__doc__


def _rebuild_matcher(choices, scorer, processor, scorer_kwargs):
    return Matcher(choices, scorer, processor=processor, scorer_kwargs=scorer_kwargs)


class Matcher:
    __slots__ = ("_impl", "_processor", "_scorer", "_scorer_kwargs", "_uses_capi")

    def __init__(self, choices, scorer, *, processor=None, scorer_kwargs=None):
        self._scorer = scorer
        self._processor = processor
        self._scorer_kwargs = dict(scorer_kwargs) if scorer_kwargs else None
        # scorers without the RapidFuzz C-API are called through Python anyway
        self._uses_capi = _supports_capi(scorer)
        impl = _Matcher if self._uses_capi else process_py.Matcher
        self._impl = impl(choices, scorer, processor=processor, scorer_kwargs=scorer_kwargs)

    def __reduce__(self):
        # the preprocessed choices are not picklable, so the Matcher is recreated from its arguments
        keys = self.keys
        choices = self.choices if keys is None else process_py._KeyedChoices(keys, self.choices)
        kwargs = {"processor": self._processor, "scorer_kwargs": self._scorer_kwargs}
        return (rebuild, ("rapidfuzz.process", "Matcher", (choices, self._scorer), kwargs))

    def __len__(self):
        return len(self._impl)

    @property
    def choices(self):
        return self._impl.choices

    @property
    def keys(self):
        return self._impl.keys

    def all(
        self, queries=None, *, score_cutoff=None, score_hint=None, score_multiplier=1, dtype=None, workers=1, out=None
    ):
        if not self._uses_capi:
            return self._impl.all(
                queries,
                score_cutoff=score_cutoff,
                score_hint=score_hint,
                score_multiplier=score_multiplier,
                dtype=dtype,
                workers=workers,
                out=out,
            )

        result = self._impl.all(
            queries,
            score_cutoff=score_cutoff,
            score_hint=score_hint,
            score_multiplier=score_multiplier,
            dtype=_dtype_to_type_num(dtype),
            workers=workers,
            out=out,
        )

        return _result_to_array(result, dtype)

    def topk(self, queries=None, k=1, *, score_cutoff=None, score_hint=None, exclude_self=False, workers=1):
        import numpy as np

        if not self._uses_capi:
            return self._impl.topk(
                queries, k, score_cutoff=score_cutoff, score_hint=score_hint, exclude_self=exclude_self, workers=workers
            )

        indices, scores = self._impl.topk(
            queries, k, score_cutoff=score_cutoff, score_hint=score_hint, exclude_self=exclude_self, workers=workers
        )
        return TopKResult(np.asarray(indices), np.asarray(scores))

    def best(self, queries=None, *, score_cutoff=None, score_hint=None, exclude_self=False, workers=1):
        import numpy as np

        if not self._uses_capi:
            return self._impl.best(
                queries, score_cutoff=score_cutoff, score_hint=score_hint, exclude_self=exclude_self, workers=workers
            )

        indptr, indices, scores = self._impl.best(
            queries, score_cutoff=score_cutoff, score_hint=score_hint, exclude_self=exclude_self, workers=workers
        )
        return WithinResult(
            np.asarray(indptr).reshape(-1), np.asarray(indices).reshape(-1), np.asarray(scores).reshape(-1)
        )

    def within(self, queries=None, *, score_cutoff, score_hint=None, exclude_self=False, workers=1):
        import numpy as np

        if not self._uses_capi:
            return self._impl.within(
                queries, score_cutoff=score_cutoff, score_hint=score_hint, exclude_self=exclude_self, workers=workers
            )

        indptr, indices, scores = self._impl.within(
            queries, score_cutoff=score_cutoff, score_hint=score_hint, exclude_self=exclude_self, workers=workers
        )
        return WithinResult(
            np.asarray(indptr).reshape(-1), np.asarray(indices).reshape(-1), np.asarray(scores).reshape(-1)
        )


Matcher.__doc__ = process_py.Matcher.__doc__
Matcher.all.__doc__ = process_py.Matcher.all.__doc__
Matcher.topk.__doc__ = process_py.Matcher.topk.__doc__
Matcher.within.__doc__ = process_py.Matcher.within.__doc__
Matcher.best.__doc__ = process_py.Matcher.best.__doc__
Matcher.choices.__doc__ = process_py.Matcher.choices.__doc__
Matcher.keys.__doc__ = process_py.Matcher.keys.__doc__

set_public_module(cdist, cpdist, Matcher)

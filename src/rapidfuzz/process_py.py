# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann
from __future__ import annotations

import heapq
import operator
import warnings
from functools import partial
from itertools import islice
from operator import itemgetter

from rapidfuzz._utils import (
    ScorerFlag,
    get_scorer_flags_py,
    is_none,
    rebuild,
    set_public_module,
    setupPandas,
)
from rapidfuzz.fuzz import WRatio, ratio

__all__ = ["Matcher", "cdist", "cpdist", "extract", "extractOne", "extract_iter", "make_native_scorer", "make_scorer"]


def _get_scorer_flags_py(scorer, scorer_kwargs):
    flags = get_scorer_flags_py(scorer, scorer_kwargs)
    if flags is not None:
        return (flags["worst_score"], flags["optimal_score"])
    return (0, 100)


def _check_scorer_kwargs(scorer, scorer_kwargs):
    """
    The keyword arguments of the scorers provided by rapidfuzz are validated consistently with the C++
    implementation. Custom scorers can accept arbitrary keyword arguments.
    """
    if getattr(scorer, "_RF_ScorerPy", None) is None:
        return
    unexpected = [key for key in scorer_kwargs if key in ("processor", "score_cutoff", "score_hint")]
    if unexpected:
        # the processor is applied by the process functions, use their processor argument
        msg = "Got unexpected keyword arguments: "
        raise TypeError(msg, ", ".join(map(str, unexpected)))


def _reject_none(scorer, scorer_kwargs, *collections):
    """
    Reject None elements for scorers without a worst score for them, like the C++
    implementation does when preprocessing. Scorers without a description are called
    with the None element, so they can handle it themselves.
    """
    flags = get_scorer_flags_py(scorer, scorer_kwargs)
    if flags is None or flags["flags"] & ScorerFlag.NONE_IS_WORST_SCORE:
        return
    for collection in collections:
        if collection is None:
            continue
        for elem in collection:
            if is_none(elem):
                msg = f"passed unsupported element {elem}"
                raise ValueError(msg)


def make_scorer(
    scorer,
    *,
    optimal_score=None,
    worst_score=None,
    result_type=float,
    symmetric=False,
    name=None,
    doc=None,
):
    """
    Describe a scorer implemented in Python to the functions in :mod:`rapidfuzz.process`

    Without this description the process functions treat a custom scorer as a similarity returning floats
    between 0 and 100. This can be used as a decorator in combination with :func:`functools.partial`.

    Parameters
    ----------
    scorer : Callable
        called as ``scorer(s1, s2, *, score_cutoff=None, **scorer_kwargs)``
    optimal_score : float | int
        score of a perfect match. A higher score is better when it is larger than ``worst_score``
    worst_score : float | int
        worst possible score. For a distance without upper bound use ``float("inf")`` or ``2**63 - 1``
    result_type : type, optional
        type of the scores, either ``float`` (default) or ``int``
    symmetric : bool, optional
        whether ``scorer(s1, s2) == scorer(s2, s1)``. ``cdist`` then only computes half of the matrix when
        ``queries`` is ``choices``. Default is False
    name, doc : str, optional
        deprecated, only used together with a capsule

    Returns
    -------
    scorer : Callable
        the function passed in, which is annotated with the description

    Raises
    ------
    TypeError
        when the scorer can not be annotated, or is already described

    Notes
    -----
    Passing the capsule of a compiled scorer is deprecated, use :func:`make_native_scorer`.
    """
    description = (optimal_score, worst_score)

    if type(scorer).__name__ == "PyCapsule":
        if description != (None, None) or result_type is not float or symmetric:
            msg = "a capsule already describes its scorer, only name and doc can be passed with it"
            raise TypeError(msg)
        msg = "passing a capsule to make_scorer is deprecated, use make_native_scorer"
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        # the public module provides the implementation which is available
        from rapidfuzz.process import make_native_scorer as _make_native_scorer

        return _make_native_scorer(scorer, name=name, doc=doc)

    if not callable(scorer):
        msg = "scorer has to be callable"
        raise TypeError(msg)
    if name is not None or doc is not None:
        msg = "name and doc are only supported for capsules"
        raise TypeError(msg)
    if None in description:
        msg = "optimal_score and worst_score are required"
        raise TypeError(msg)

    if result_type is int:
        optimal_score, worst_score = operator.index(optimal_score), operator.index(worst_score)
        if not all(-(2**63) <= x < 2**63 for x in (optimal_score, worst_score)):
            msg = "optimal_score and worst_score have to fit into int64"
            raise OverflowError(msg)
        flags = ScorerFlag.RESULT_I64
    elif result_type is float:
        optimal_score, worst_score = float(optimal_score), float(worst_score)
        flags = ScorerFlag.RESULT_F64
    else:
        msg = "result_type has to be float or int"
        raise TypeError(msg)

    # this is False for NaN as well
    if not (optimal_score > worst_score or optimal_score < worst_score):
        msg = "optimal_score and worst_score have to be different numbers"
        raise ValueError(msg)
    if symmetric:
        flags |= ScorerFlag.SYMMETRIC

    if getattr(scorer, "_RF_OriginalScorer", None) is scorer:
        msg = "scorer is already described"
        raise TypeError(msg)
    # functools.wraps copies the capsule of the wrapped scorer onto the wrapper so drop it
    getattr(scorer, "__dict__", {}).pop("_RF_Scorer", None)

    try:
        scorer._RF_ScorerPy = {
            "scorer_flags": {"optimal_score": optimal_score, "worst_score": worst_score, "flags": flags}
        }
        scorer._RF_OriginalScorer = scorer
    except AttributeError as e:
        msg = f"can not set attributes on {scorer!r}, wrap it in a function"
        raise TypeError(msg) from e
    return scorer


def make_native_scorer(capsule, *, name=None, doc=None):
    """
    Create a scorer from the RapidFuzz C-API of a scorer implemented in a compiled extension

    The C++ implementation of :mod:`rapidfuzz.process` calls the scorer through the C-API. Without it the
    functions are called using :mod:`ctypes`, which requires CPython. The scorer can be called directly as
    ``scorer(s1, s2, *, score_cutoff=None, score_hint=None, **scorer_kwargs)``, where ``scorer_kwargs`` are
    passed to the scorer like the ``scorer_kwargs`` of the process functions. See :doc:`the guide
    <../guides/custom_scorer>` for how to write one.

    Parameters
    ----------
    capsule : PyCapsule
        unnamed capsule holding a pointer to a ``RF_Scorer`` struct, which has to stay valid as long as the
        scorer is used
    name : str, optional
        ``__name__`` of the scorer. Defaults to ``"scorer"``
    doc : str, optional
        ``__doc__`` of the scorer

    Returns
    -------
    scorer : Callable
        callable that can be used as ``scorer`` of the process functions

    Raises
    ------
    TypeError
        when ``capsule`` is not a capsule without a name
    ValueError
        when the scorer was built for an incompatible version of the C-API
    ImportError
        when neither the C++ implementation of RapidFuzz nor :data:`ctypes.pythonapi` is available
    """
    from rapidfuzz._native_scorer import NativeScorer

    return NativeScorer(capsule, "scorer" if name is None else name, doc)


def extract_iter(
    query,
    choices,
    *,
    scorer=WRatio,
    processor=None,
    score_cutoff=None,
    score_hint=None,
    scorer_kwargs=None,
):
    """
    Find the best match in a list of choices

    Parameters
    ----------
    query : Sequence[Hashable]
        string we want to find
    choices : Iterable[Sequence[Hashable]] | Mapping[Sequence[Hashable]]
        list of all strings the query should be compared with or dict with a mapping
        {<result>: <string to compare>}
    scorer : Callable, optional
        Optional callable that calculates a distance or similarity score between
        the query and each choice. This can be any of the scorers included in RapidFuzz,
        or a custom similarity scorer. fuzz.WRatio is used by default.
    processor : Callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
        When it returns None, the element is treated like a None element.
    score_cutoff : Any, optional
        Optional threshold in the units of the scorer. For a distance (including a normalized
        distance) it is the maximum accepted distance. For a similarity it is the minimum
        accepted similarity. For example, ``fuzz.ratio`` uses scores from 0 to 100, whereas
        ``Levenshtein.normalized_similarity`` uses scores from 0 to 1.
        Default is None, which deactivates this behaviour.
    score_hint : Any, optional
        Optional argument for an expected score to be passed to the scorer.
        This is used to select a faster implementation. Default is None,
        which deactivates this behaviour.
    scorer_kwargs : dict[str, Any], optional
        keyword arguments passed to the scorer, e.g. ``{"weights": (1, 2, 1)}`` to pass
        weights to `Levenshtein.distance`

    Yields
    -------
    tuple[Sequence[Hashable], Any, Any]
        Yields similarity between the query and each choice in form of a Tuple with 3 elements.
        The values stored in the tuple depend on the types of the input arguments.

        * The first element is always the current `choice`, which is the value that's compared to the query.

        * The second value is the score calculated by the scorer. This can be:

          * A distance (lower is better), such as ``Levenshtein.distance`` or
            ``Levenshtein.normalized_distance``. Only choices with
            ``distance <= score_cutoff`` are yielded.
          * A similarity (higher is better), such as ``fuzz.ratio`` (0 to 100) or
            ``Levenshtein.normalized_similarity`` (0 to 1). Only choices with
            ``similarity >= score_cutoff`` are yielded.

          Custom Python scorers without RapidFuzz scorer metadata are treated as
          similarity scorers with scores from 0 to 100. See :doc:`the custom scorer guide
          <../guides/custom_scorer>` for Python callables and scorers registered through the C-API.

        * The third parameter depends on the type of the `choices` argument it is:

          * The `index of choice` when choices is a simple iterable like a list
          * The `key of choice` when choices is a mapping like a dict, or a pandas Series

    """
    _ = score_hint
    scorer_kwargs = scorer_kwargs or {}
    _check_scorer_kwargs(scorer, scorer_kwargs)
    worst_score, optimal_score = _get_scorer_flags_py(scorer, scorer_kwargs)
    lowest_score_worst = optimal_score > worst_score

    setupPandas()

    if is_none(query):
        return

    if score_cutoff is None:
        score_cutoff = worst_score

    # preprocess the query
    if processor is not None:
        query = processor(query)
        if is_none(query):
            return

    score_func = partial(scorer, query, score_cutoff=score_cutoff, **scorer_kwargs)

    choices_iter = choices.items() if hasattr(choices, "items") else enumerate(choices)
    if lowest_score_worst:
        for key, choice in choices_iter:
            if choice is None or (type(choice) is not str and is_none(choice)):
                continue

            if processor is None:
                proc_choice = choice
            else:
                proc_choice = processor(choice)
                if type(proc_choice) is not str and is_none(proc_choice):
                    continue

            score = score_func(proc_choice)
            if score >= score_cutoff:
                yield (choice, score, key)
    else:
        for key, choice in choices_iter:
            if choice is None or (type(choice) is not str and is_none(choice)):
                continue

            if processor is None:
                proc_choice = choice
            else:
                proc_choice = processor(choice)
                if type(proc_choice) is not str and is_none(proc_choice):
                    continue

            score = score_func(proc_choice)
            if score <= score_cutoff:
                yield (choice, score, key)


def extractOne(
    query,
    choices,
    *,
    scorer=WRatio,
    processor=None,
    score_cutoff=None,
    score_hint=None,
    workers=1,
    scorer_kwargs=None,
):
    """
    Find the best match in a list of choices. When multiple elements have the same similarity,
    the first element is returned.

    Parameters
    ----------
    query : Sequence[Hashable]
        string we want to find
    choices : Iterable[Sequence[Hashable]] | Mapping[Sequence[Hashable]]
        list of all strings the query should be compared with or dict with a mapping
        {<result>: <string to compare>}
    scorer : Callable, optional
        Optional callable that calculates a distance or similarity score between
        the query and each choice. This can be any of the scorers included in RapidFuzz,
        or a custom similarity scorer. fuzz.WRatio is used by default.
    processor : Callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
        When it returns None, the element is treated like a None element.
    score_cutoff : Any, optional
        Optional threshold in the units of the scorer. For a distance (including a normalized
        distance) it is the maximum accepted distance. For a similarity it is the minimum
        accepted similarity. For example, ``fuzz.ratio`` uses scores from 0 to 100, whereas
        ``Levenshtein.normalized_similarity`` uses scores from 0 to 1.
        Default is None, which deactivates this behaviour.
    score_hint : Any, optional
        Optional argument for an expected score to be passed to the scorer.
        This is used to select a faster implementation. Default is None,
        which deactivates this behaviour.
    workers : int, optional
        The calculation is subdivided into workers sections and evaluated in parallel.
        Supply -1 to use all available CPU cores. Larger values are capped to the number of CPU cores.
        This only has an effect for scorers using the RapidFuzz C-API, since they can run
        without the Python GIL. Other scorers ignore it and run on a single thread.
    scorer_kwargs : dict[str, Any], optional
        keyword arguments passed to the scorer, e.g. ``{"weights": (1, 2, 1)}`` to pass
        weights to `Levenshtein.distance`

    Returns
    -------
    tuple[Sequence[Hashable], Any, Any]
        Returns the best match in form of a Tuple with 3 elements. The values stored in the
        tuple depend on the types of the input arguments.

        * The first element is always the `choice`, which is the value that's compared to the query.

        * The second value is the score calculated by the scorer. This can be:

          * A distance (lower is better), such as ``Levenshtein.distance`` or
            ``Levenshtein.normalized_distance``. Only choices with
            ``distance <= score_cutoff`` are returned.
          * A similarity (higher is better), such as ``fuzz.ratio`` (0 to 100) or
            ``Levenshtein.normalized_similarity`` (0 to 1). Only choices with
            ``similarity >= score_cutoff`` are returned.

          Custom Python scorers without RapidFuzz scorer metadata are treated as
          similarity scorers with scores from 0 to 100. See :doc:`the custom scorer guide
          <../guides/custom_scorer>` for Python callables and scorers registered through the C-API.

        * The third parameter depends on the type of the `choices` argument it is:

          * The `index of choice` when choices is a simple iterable like a list
          * The `key of choice` when choices is a mapping like a dict, or a pandas Series

    None
        When no choice has a `similarity >= score_cutoff`/`distance <= score_cutoff` None is returned
        This includes calls without a score_cutoff when there is nothing to compare, e.g. because choices is empty

    Examples
    --------

    >>> from rapidfuzz.process import extractOne
    >>> from rapidfuzz.distance import Levenshtein
    >>> from rapidfuzz.fuzz import ratio
    >>> from rapidfuzz import utils

    extractOne can be used with similarity scorers; their score ranges depend on the scorer.

    >>> extractOne("abcd", ["abce"], scorer=ratio)
    ('abce', 75.0, 0)
    >>> extractOne("abcd", ["abce"], scorer=Levenshtein.normalized_similarity)
    ('abce', 0.75, 0)

    extractOne can also be used with distance scorers.

    >>> extractOne("abcd", ["abce"], scorer=Levenshtein.distance)
    ('abce', 1, 0)

    additional settings of the scorer can be passed via the scorer_kwargs argument to extractOne

    >>> extractOne("abcd", ["abce"], scorer=Levenshtein.distance, scorer_kwargs={"weights":(1,1,2)})
    ('abce', 2, 0)

    when a mapping is used for the choices the key of the choice is returned instead of the List index

    >>> extractOne("abcd", {"key": "abce"}, scorer=ratio)
    ('abce', 75.0, 'key')

    It is possible to specify a processor function which is used to preprocess the strings before comparing them.

    >>> extractOne("abcd", ["abcD"], scorer=ratio)
    ('abcD', 75.0, 0)
    >>> extractOne("abcd", ["abcD"], scorer=ratio, processor=utils.default_process)
    ('abcD', 100.0, 0)
    >>> extractOne("abcd", ["abcD"], scorer=ratio, processor=lambda s: s.upper())
    ('abcD', 100.0, 0)

    When only results with a similarity above a certain threshold are relevant, the parameter score_cutoff can be
    used to filter out results with a lower similarity. This threshold is used by some of the scorers to exit early,
    when they are sure, that the similarity is below the threshold.
    Similarities below score_cutoff are filtered out. Use the threshold in the scorer's own
    range: use 75 for a 75 percent cutoff with ``ratio``, or 0.75 with ``Levenshtein.normalized_similarity``.

    >>> extractOne("abcd", ["abce"], scorer=ratio, score_cutoff=75)
    ('abce', 75.0, 0)
    >>> print(extractOne("abcd", ["abce"], scorer=ratio, score_cutoff=80))
    None
    >>> extractOne("abcd", ["abce"], scorer=Levenshtein.normalized_similarity, score_cutoff=0.75)
    ('abce', 0.75, 0)
    >>> print(extractOne("abcd", ["abce"], scorer=Levenshtein.normalized_similarity, score_cutoff=0.8))
    None

    For distances (including normalized distances), results above score_cutoff are filtered out.

    >>> extractOne("abcd", ["abce"], scorer=Levenshtein.normalized_distance, score_cutoff=0.25)
    ('abce', 0.25, 0)
    >>> print(extractOne("abcd", ["abce"], scorer=Levenshtein.normalized_distance, score_cutoff=0.2))
    None

    >>> extractOne("abcd", ["abce"], scorer=Levenshtein.distance, scorer_kwargs={"weights":(1,1,2)})
    ('abce', 2, 0)
    >>> print(extractOne("abcd", ["abce"], scorer=Levenshtein.distance, scorer_kwargs={"weights":(1,1,2)}, score_cutoff=1))
    None

    """
    operator.index(workers)
    _ = score_hint
    scorer_kwargs = scorer_kwargs or {}
    _check_scorer_kwargs(scorer, scorer_kwargs)
    worst_score, optimal_score = _get_scorer_flags_py(scorer, scorer_kwargs)
    lowest_score_worst = optimal_score > worst_score

    setupPandas()

    if is_none(query):
        return None

    if score_cutoff is None:
        score_cutoff = worst_score

    # preprocess the query
    if processor is not None:
        query = processor(query)
        if is_none(query):
            return None

    if scorer_kwargs:
        scorer = partial(scorer, **scorer_kwargs)

    result = None

    choices_iter = choices.items() if hasattr(choices, "items") else enumerate(choices)
    if lowest_score_worst:
        for key, choice in choices_iter:
            if choice is None or (type(choice) is not str and is_none(choice)):
                continue

            if processor is None:
                proc_choice = choice
            else:
                proc_choice = processor(choice)
                if type(proc_choice) is not str and is_none(proc_choice):
                    continue

            score = scorer(query, proc_choice, score_cutoff=score_cutoff)
            if score >= score_cutoff and (result is None or score > result[1]):
                score_cutoff = score
                result = (choice, score, key)
                if score == optimal_score:
                    break
    else:
        for key, choice in choices_iter:
            if choice is None or (type(choice) is not str and is_none(choice)):
                continue

            if processor is None:
                proc_choice = choice
            else:
                proc_choice = processor(choice)
                if type(proc_choice) is not str and is_none(proc_choice):
                    continue

            score = scorer(query, proc_choice, score_cutoff=score_cutoff)
            if score <= score_cutoff and (result is None or score < result[1]):
                score_cutoff = score
                result = (choice, score, key)
                if score == optimal_score:
                    break

    return result


def extract(
    query,
    choices,
    *,
    scorer=WRatio,
    processor=None,
    limit=5,
    score_cutoff=None,
    score_hint=None,
    workers=1,
    scorer_kwargs=None,
):
    """
    Find the best matches in a list of choices. The list is sorted from best score to worst score.
    When multiple choices have the same score, they are sorted by their index

    Parameters
    ----------
    query : Sequence[Hashable]
        string we want to find
    choices : Iterable[Sequence[Hashable]] | Mapping[Sequence[Hashable]]
        list of all strings the query should be compared with or dict with a mapping
        {<result>: <string to compare>}
    scorer : Callable, optional
        Optional callable that calculates a distance or similarity score between
        the query and each choice. This can be any of the scorers included in RapidFuzz,
        or a custom similarity scorer. fuzz.WRatio is used by default.
    processor : Callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
        When it returns None, the element is treated like a None element.
    limit : int, optional
        maximum amount of results to return. None can be passed to disable this behavior.
        Negative values raise a ValueError. Default is 5.
    score_cutoff : Any, optional
        Optional threshold in the units of the scorer. For a distance (including a normalized
        distance) it is the maximum accepted distance. For a similarity it is the minimum
        accepted similarity. For example, ``fuzz.ratio`` uses scores from 0 to 100, whereas
        ``Levenshtein.normalized_similarity`` uses scores from 0 to 1.
        Default is None, which deactivates this behaviour.
    score_hint : Any, optional
        Optional argument for an expected score to be passed to the scorer.
        This is used to select a faster implementation. Default is None,
        which deactivates this behaviour.
    workers : int, optional
        The calculation is subdivided into workers sections and evaluated in parallel.
        Supply -1 to use all available CPU cores. Larger values are capped to the number of CPU cores.
        This only has an effect for scorers using the RapidFuzz C-API, since they can run
        without the Python GIL. Other scorers ignore it and run on a single thread.
    scorer_kwargs : dict[str, Any], optional
        keyword arguments passed to the scorer, e.g. ``{"weights": (1, 2, 1)}`` to pass
        weights to `Levenshtein.distance`

    Returns
    -------
    list[tuple[Sequence[Hashable], Any, Any]]
        The return type is always a List of Tuples with 3 elements. However the values stored in the
        tuple depend on the types of the input arguments.

        * The first element is always the `choice`, which is the value that's compared to the query.

        * The second value is the score calculated by the scorer. This can be:

          * A distance (lower is better), such as ``Levenshtein.distance`` or
            ``Levenshtein.normalized_distance``. Only choices with
            ``distance <= score_cutoff`` are returned.
          * A similarity (higher is better), such as ``fuzz.ratio`` (0 to 100) or
            ``Levenshtein.normalized_similarity`` (0 to 1). Only choices with
            ``similarity >= score_cutoff`` are returned.

          Custom Python scorers without RapidFuzz scorer metadata are treated as
          similarity scorers with scores from 0 to 100. See :doc:`the custom scorer guide
          <../guides/custom_scorer>` for Python callables and scorers registered through the C-API.

        * The third parameter depends on the type of the `choices` argument it is:

          * The `index of choice` when choices is a simple iterable like a list
          * The `key of choice` when choices is a mapping like a dict, or a pandas Series

        The list is sorted by similarity or distance depending on the scorer used. The first element in the list
        has the `highest similarity`/`smallest distance`.

    """
    operator.index(workers)
    scorer_kwargs = scorer_kwargs or {}
    _check_scorer_kwargs(scorer, scorer_kwargs)
    worst_score, optimal_score = _get_scorer_flags_py(scorer, scorer_kwargs)
    lowest_score_worst = optimal_score > worst_score

    if limit is not None:
        limit = operator.index(limit)
        if limit < 0:
            msg = "limit must be None or a non-negative integer"
            raise ValueError(msg)

    if limit == 1:
        res = extractOne(
            query,
            choices,
            processor=processor,
            scorer=scorer,
            score_cutoff=score_cutoff,
            score_hint=score_hint,
            scorer_kwargs=scorer_kwargs,
        )
        if res is None:
            return []
        return [res]

    result_iter = extract_iter(
        query,
        choices,
        processor=processor,
        scorer=scorer,
        score_cutoff=score_cutoff,
        score_hint=score_hint,
        scorer_kwargs=scorer_kwargs,
    )

    if limit is None:
        return sorted(result_iter, key=itemgetter(1), reverse=lowest_score_worst)

    if lowest_score_worst:
        return heapq.nlargest(limit, result_iter, key=itemgetter(1))
    return heapq.nsmallest(limit, result_iter, key=itemgetter(1))


def _dtype_to_type_num(
    dtype,
    scorer,
    scorer_kwargs,
):
    import numpy as np

    if dtype is not None:
        dtype = np.dtype(dtype)
        # the same dtypes as in the C++ implementation
        if dtype.kind not in "iuf" or dtype.itemsize > 8 or (dtype.kind == "f" and dtype.itemsize < 4):
            msg = f"unsupported dtype: {dtype}"
            raise TypeError(msg)
        return dtype

    flags = get_scorer_flags_py(scorer, scorer_kwargs)
    if flags is not None:
        if flags["flags"] & ScorerFlag.RESULT_I64:
            return np.int32
        if flags["flags"] & ScorerFlag.RESULT_SIZE_T:
            return np.uint32
        return np.float32

    return np.float32


def _result_type_and_multiplier(score_multiplier, scorer, scorer_kwargs):
    """
    type scores are computed in and score_multiplier converted to it. Scorers without scorer flags are floats
    """
    import numpy as np

    scorer_flags = get_scorer_flags_py(scorer, scorer_kwargs)
    flags = scorer_flags["flags"] if scorer_flags is not None else 0
    if flags & ScorerFlag.RESULT_SIZE_T:
        score_multiplier = int(score_multiplier)
        if score_multiplier < 0:
            msg = "can't convert negative value to size_t"
            raise OverflowError(msg)
        if score_multiplier >= 2**64:
            msg = "score_multiplier too large to convert to size_t"
            raise OverflowError(msg)
        return np.uint64, score_multiplier
    if flags & ScorerFlag.RESULT_I64:
        score_multiplier = int(score_multiplier)
        if not -(2**63) <= score_multiplier < 2**63:
            msg = "score_multiplier too large to convert to int64"
            raise OverflowError(msg)
        return np.int64, score_multiplier
    return np.float64, float(score_multiplier)


def _is_symmetric(scorer, scorer_kwargs):
    flags = get_scorer_flags_py(scorer, scorer_kwargs)
    return flags is not None and bool(flags["flags"] & ScorerFlag.SYMMETRIC)


def _score_row(scores, work_type, score_multiplier, dtype):
    """
    scores in work_type multiplied with score_multiplier and converted to dtype like the C++ implementation
    """
    import numpy as np

    scores = list(scores)
    if scores and isinstance(scores[0], (int, float)):
        # Python numbers convert fastest when read one by onew
        row = np.fromiter(scores, dtype=work_type, count=len(scores))
    else:
        # other NumPy scalars are converted much faster after numpy inferred their dtype
        row = np.asarray(scores).astype(work_type, copy=False)
    if score_multiplier != 1:
        row = row * score_multiplier

    if row.dtype.kind == "f" and np.issubdtype(dtype, np.integer):
        if np.isnan(row).any():
            msg = "cannot convert float NaN to integer"
            raise ValueError(msg)
        if np.isinf(row).any():
            msg = "cannot convert float infinity to integer"
            raise OverflowError(msg)
        # trunc and the doubled fraction are exact, so halfway values are rounded away from zero like in C++
        rounded = np.trunc(row)
        doubled_fraction = 2 * (row - rounded)
        row = rounded + (doubled_fraction >= 1) - (doubled_fraction <= -1)
        # casting from int64 wraps around like a C cast
        return row.astype(np.int64).astype(dtype)
    return row.astype(dtype)


def _preprocess_list(strings, processor):
    if processor is None:
        return list(strings)
    return [x if is_none(x) else processor(x) for x in strings]


def _prepare_out(out, dtype):
    import numpy as np

    if out is None:
        return None, dtype

    if isinstance(out, np.ndarray):
        array = out
    else:
        try:
            array = np.asarray(memoryview(out))
        except (TypeError, ValueError) as e:
            msg = f"out has to support the buffer protocol, got {type(out).__name__}"
            raise TypeError(msg) from e

    if not array.dtype.isnative:
        msg = f"unsupported dtype: {array.dtype} (only the native byte order is supported)"
        raise TypeError(msg)
    if dtype is not None and np.dtype(dtype) != array.dtype:
        msg = f"dtype ({np.dtype(dtype)}) does not match the dtype of out ({array.dtype})"
        raise ValueError(msg)
    if array.ndim != 2:
        msg = f"out has to be a 2-dimensional matrix, got {array.ndim} dimension(s)"
        raise ValueError(msg)
    if not array.flags.writeable:
        msg = "out has to be writable"
        raise ValueError(msg)
    if not array.flags.c_contiguous:
        msg = "out has to be C-contiguous"
        raise ValueError(msg)
    return array, array.dtype


def _check_out_shape(out, rows, cols):
    if out.shape != (rows, cols):
        msg = f"out has shape {out.shape}, but the result has shape ({rows}, {cols})"
        raise ValueError(msg)


def _cdist_impl(proc_queries, proc_choices, scorer, score_cutoff, score_multiplier, dtype, scorer_kwargs, out=None):
    """
    compares the preprocessed queries with the preprocessed choices. When proc_choices is None
    the queries are compared with themselves, which requires a symmetric scorer
    """
    import numpy as np

    _reject_none(scorer, scorer_kwargs, proc_queries, proc_choices)
    dtype = _dtype_to_type_num(dtype, scorer, scorer_kwargs)
    rows = len(proc_queries)
    cols = len(proc_queries if proc_choices is None else proc_choices)
    if out is not None:
        _check_out_shape(out, rows, cols)
    work_type, score_multiplier = _result_type_and_multiplier(score_multiplier, scorer, scorer_kwargs)

    if out is None:
        results = out = np.empty((rows, cols), dtype=dtype)
    else:
        results = np.asarray(out)

    if proc_choices is None:
        for i, proc_query in enumerate(proc_queries):
            score_func = partial(scorer, proc_query, score_cutoff=score_cutoff, **scorer_kwargs)
            row = _score_row(map(score_func, islice(proc_queries, i, None)), work_type, score_multiplier, dtype)
            results[i, i:] = row
            results[i:, i] = row
        return out

    for i, proc_query in enumerate(proc_queries):
        score_func = partial(scorer, proc_query, score_cutoff=score_cutoff, **scorer_kwargs)
        results[i] = _score_row(map(score_func, proc_choices), work_type, score_multiplier, dtype)
    return out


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
    """
    Compute distance/similarity between each pair of the two collections of inputs.

    Parameters
    ----------
    queries : Iterable[Sequence[Hashable]]
        list of all strings the queries
    choices : Iterable[Sequence[Hashable]]
        list of all strings the query should be compared
    scorer : Callable, optional
        Optional callable that is used to calculate the matching score between
        the query and each choice. This can be any of the scorers included in RapidFuzz
        (both scorers that calculate the edit distance or the normalized edit distance), or
        a custom function, which returns a normalized edit distance.
        fuzz.ratio is used by default.
    processor : Callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
        When it returns None, the element is treated like a None element.
    score_cutoff : Any, optional
        Optional argument for a score threshold to be passed to the scorer.
        Default is None, which deactivates this behaviour.
    score_hint : Any, optional
        Optional argument for an expected score to be passed to the scorer.
        This is used to select a faster implementation. Default is None,
        which deactivates this behaviour.
    score_multiplier: Any, optional
        Optional argument to multiply the calculated score with. This is applied as the final step,
        so e.g. score_cutoff is applied on the unmodified score. This is mostly useful to map from
        a floating point range to an integer to reduce the memory usage. Default is 1,
        which deactivates this behaviour.
    dtype : data-type, optional
        The desired data-type for the result array: np.float32, np.float64 or any fixed size
        integer type (np.int8 to np.int64, np.uint8 to np.uint64). Floating point scores are
        rounded when stored as integers, so e.g. ``fuzz.ratio`` with ``score_multiplier=2.55``
        and ``np.uint8`` stores the similarity in the range 0-255.
        If not given, then the type will be np.float32 for scorers returning floating point
        scores (e.g. ``fuzz.ratio``) and np.uint32 for scorers returning integers
        (e.g. ``Levenshtein.distance``).
    workers : int, optional
        The calculation is subdivided into workers sections and evaluated in parallel.
        Supply -1 to use all available CPU cores. Larger values are capped to the number of CPU cores.
        This only has an effect for scorers using the RapidFuzz C-API, since they can run
        without the Python GIL. Other scorers ignore it and run on a single thread.
    scorer_kwargs : dict[str, Any], optional
        keyword arguments passed to the scorer, e.g. ``{"weights": (1, 2, 1)}`` to pass
        weights to `Levenshtein.distance`
    out : writable buffer, optional
        Matrix the result is written to instead of allocating a new one, e.g. a ``numpy.memmap``
        for results which do not fit into memory. It has to support the buffer protocol, be C-contiguous
        and have the shape ``(len(queries), len(choices))``. The data-type of ``out`` is used for the
        result, so ``dtype`` can be omitted. When both are given they have to match.

    Returns
    -------
    ndarray
        Returns a matrix of dtype with the distance/similarity between each pair
        of the two collections of inputs. When ``out`` is given this is a view of it, so nothing is copied.
    """
    operator.index(workers)
    _ = score_hint
    scorer_kwargs = scorer_kwargs or {}
    _check_scorer_kwargs(scorer, scorer_kwargs)
    out_array, dtype = _prepare_out(out, dtype)

    setupPandas()

    proc_choices = _preprocess_list(choices, processor)
    if queries is choices and _is_symmetric(scorer, scorer_kwargs):
        return _cdist_impl(proc_choices, None, scorer, score_cutoff, score_multiplier, dtype, scorer_kwargs, out_array)

    proc_queries = proc_choices if queries is choices else _preprocess_list(queries, processor)
    return _cdist_impl(
        proc_queries, proc_choices, scorer, score_cutoff, score_multiplier, dtype, scorer_kwargs, out_array
    )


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
    """
    Compute the pairwise distance/similarity between corresponding elements of the queries & choices.

    Parameters
    ----------
    queries : Iterable[Sequence[Hashable]]
        list of strings used to compute the distance/similarity.
    choices : Iterable[Sequence[Hashable]]
        list of strings the queries should be compared with. Must be the same length as the queries.
    scorer : Callable, optional
        Optional callable that is used to calculate the matching score between
        the query and each choice. This can be any of the scorers included in RapidFuzz
        (both scorers that calculate the edit distance or the normalized edit distance), or
        a custom function, which returns a normalized edit distance.
        fuzz.ratio is used by default.
    processor : Callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
        When it returns None, the element is treated like a None element.
    score_cutoff : Any, optional
        Optional argument for a score threshold to be passed to the scorer.
        Default is None, which deactivates this behaviour.
    score_hint : Any, optional
        Optional argument for an expected score to be passed to the scorer.
        This is used to select a faster implementation. Default is None,
        which deactivates this behaviour.
    score_multiplier: Any, optional
        Optional argument to multiply the calculated score with. This is applied as the final step,
        so e.g. score_cutoff is applied on the unmodified score. This is mostly useful to map from
        a floating point range to an integer to reduce the memory usage. Default is 1,
        which deactivates this behaviour.
    dtype : data-type, optional
        The desired data-type for the result array: np.float32, np.float64 or any fixed size
        integer type (np.int8 to np.int64, np.uint8 to np.uint64). Floating point scores are
        rounded when stored as integers, so e.g. ``fuzz.ratio`` with ``score_multiplier=2.55``
        and ``np.uint8`` stores the similarity in the range 0-255.
        If not given, then the type will be np.float32 for scorers returning floating point
        scores (e.g. ``fuzz.ratio``) and np.uint32 for scorers returning integers
        (e.g. ``Levenshtein.distance``).
    workers : int, optional
        The calculation is subdivided into workers sections and evaluated in parallel.
        Supply -1 to use all available CPU cores. Larger values are capped to the number of CPU cores.
        This only has an effect for scorers using the RapidFuzz C-API, since they can run
        without the Python GIL. Other scorers ignore it and run on a single thread.
    scorer_kwargs : dict[str, Any], optional
        keyword arguments passed to the scorer, e.g. ``{"weights": (1, 2, 1)}`` to pass
        weights to `Levenshtein.distance`

    Returns
    -------
    ndarray
        A one-dimensional array of shape ``(n,)``, where ``n`` is the number of pairs.
        Element ``i`` is the distance or similarity between ``queries[i]`` and ``choices[i]``.
    """
    import numpy as np

    setupPandas()

    proc_queries = _preprocess_list(queries, processor)
    proc_choices = proc_queries if queries is choices else _preprocess_list(choices, processor)
    len_queries = len(proc_queries)

    if len_queries != len(proc_choices):
        error_message = "Length of queries and choices must be the same!"
        raise ValueError(error_message)

    operator.index(workers)
    _ = score_hint
    scorer_kwargs = scorer_kwargs or {}
    _check_scorer_kwargs(scorer, scorer_kwargs)
    _reject_none(scorer, scorer_kwargs, proc_queries, proc_choices)
    dtype = _dtype_to_type_num(dtype, scorer, scorer_kwargs)
    work_type, score_multiplier = _result_type_and_multiplier(score_multiplier, scorer, scorer_kwargs)
    results = np.empty((len_queries,), dtype=dtype)

    score_func = partial(scorer, score_cutoff=score_cutoff, **scorer_kwargs)
    scores = map(score_func, proc_queries, proc_choices)
    results[:] = _score_row(scores, work_type, score_multiplier, dtype)
    return results


class TopKResult:
    """
    Result of :meth:`Matcher.topk`.

    Both arrays have the shape ``(len(queries), min(k, len(choices)))``. Row ``i`` holds the matches of query
    ``i`` sorted from the best to the worst match, so ``indices[i, 0]`` is the best match of query ``i``.
    When a query has less than k matches, the remaining entries have the index -1 and the worst score
    of the scorer. For distances without an upper bound this is the maximum value of the dtype.

    The result can be unpacked with ``indices, scores = matcher.topk(...)``.
    """

    __slots__ = {
        "indices": "indices of the matched choices in :attr:`Matcher.choices` (np.int64)",
        "scores": "scores of the matches (np.float64, np.int64 or np.uint64 depending on the result type of the scorer)",
    }

    def __init__(self, indices, scores):
        self.indices = indices
        self.scores = scores

    def __iter__(self):
        return iter((self.indices, self.scores))

    def __repr__(self):
        return f"TopKResult(indices={self.indices!r}, scores={self.scores!r})"


class WithinResult:
    """
    Result of :meth:`Matcher.within` and :meth:`Matcher.best`.

    The matches of all queries are stored one after another in ``indices`` and ``scores``. ``indptr`` marks
    where the matches of each query start: the matches of query ``i`` are ``indices[indptr[i]:indptr[i + 1]]``
    with the scores ``scores[indptr[i]:indptr[i + 1]]``, ordered by their index. A query without matches has
    ``indptr[i] == indptr[i + 1]``. :meth:`matches` returns the matches of a single query.

    This is a sparse matrix of shape ``(len(queries), len(choices))`` in CSR format, which can be converted into a
    scipy sparse array with ``scipy.sparse.csr_array((scores, indices, indptr), shape=(len(queries), len(matcher)))``.

    The result can be unpacked with ``indptr, indices, scores = matcher.within(...)``.
    """

    __slots__ = {
        "indices": "indices of the matched choices in :attr:`Matcher.choices` (np.int64)",
        "indptr": "offsets of the matches of each query in ``indices`` and ``scores`` with ``len(queries) + 1`` elements (np.int64)",
        "scores": "scores of the matches (np.float64, np.int64 or np.uint64 depending on the result type of the scorer)",
    }

    def __init__(self, indptr, indices, scores):
        self.indptr = indptr
        self.indices = indices
        self.scores = scores

    def __iter__(self):
        return iter((self.indptr, self.indices, self.scores))

    def __repr__(self):
        return f"WithinResult(indptr={self.indptr!r}, indices={self.indices!r}, scores={self.scores!r})"

    def matches(self, query):
        """
        Matches of a single query.

        Parameters
        ----------
        query : int
            index of the query. Negative values count from the end.

        Returns
        -------
        tuple[ndarray, ndarray]
            indices of the matched choices and their scores, ordered by the index
        """
        query = operator.index(query)
        query_count = len(self.indptr) - 1
        if query < 0:
            query += query_count
        if not 0 <= query < query_count:
            msg = "query index out of range"
            raise IndexError(msg)
        start = int(self.indptr[query])
        end = int(self.indptr[query + 1])
        return self.indices[start:end], self.scores[start:end]

    @property
    def query_indices(self):
        """
        index of the query of each match (np.int64), so ``zip(query_indices, indices, scores)``
        iterates over all matches as ``(query, choice, score)``
        """
        import numpy as np

        query_count = len(self.indptr) - 1
        return np.repeat(np.arange(query_count, dtype=np.int64), np.diff(self.indptr).astype(np.intp))


def _match_score_dtype(scorer, scorer_kwargs):
    """dtype representing all results of the scorer, which is used for the scores of topk and within"""
    import numpy as np

    scorer_flags = get_scorer_flags_py(scorer, scorer_kwargs)
    if scorer_flags is not None:
        flags = scorer_flags["flags"]
        if flags & ScorerFlag.RESULT_SIZE_T:
            return np.uint64
        if flags & ScorerFlag.RESULT_I64:
            return np.int64
    return np.float64


class _KeyedChoices:
    """Keep duplicate keys (e.g. a pandas Series index) when pickling a Matcher."""

    def __init__(self, keys, choices):
        self.keys = keys
        self.choices = choices

    def items(self):
        return zip(self.keys, self.choices, strict=True)


class Matcher:
    """
    Compares queries with a fixed collection of choices.

    The choices are preprocessed once when the object is created, so they can be compared with
    multiple batches of queries without preprocessing them again.

    Parameters
    ----------
    choices : Iterable[Sequence[Hashable]] | Mapping[Any, Sequence[Hashable]]
        strings the queries are compared with. For mappings (e.g. dict or pandas.Series)
        the values are compared in the order of ``choices.items()``.
    scorer : Callable
        callable that is used to calculate the matching score between a query and a choice.
        This can be any of the scorers included in RapidFuzz (both scorers that calculate the
        edit distance or the normalized edit distance), or a custom function, which returns
        a normalized edit distance.
    processor : Callable, optional
        Optional callable that is used to preprocess the choices and the queries before
        comparing them. Default is None, which deactivates this behaviour.
        When it returns None, the element is treated like a None element.
    scorer_kwargs : dict[str, Any], optional
        keyword arguments passed to the scorer, e.g. ``{"weights": (1, 2, 1)}`` to pass
        weights to `Levenshtein.distance`
    """

    def __init__(self, choices, scorer, *, processor=None, scorer_kwargs=None):
        setupPandas()

        keys = None
        if hasattr(choices, "items"):
            keys = []
            values = []
            for key, value in choices.items():
                keys.append(key)
                values.append(value)
            keys = tuple(keys)
            choices = values

        self._keys = keys
        self._choices = tuple(choices)
        self._scorer = scorer
        self._processor = processor
        self._scorer_kwargs = dict(scorer_kwargs) if scorer_kwargs else {}
        _check_scorer_kwargs(scorer, self._scorer_kwargs)
        self._proc_choices = _preprocess_list(self._choices, processor)

    def __reduce__(self):
        choices = self._choices if self._keys is None else _KeyedChoices(self._keys, self._choices)
        kwargs = {"processor": self._processor, "scorer_kwargs": self._scorer_kwargs or None}
        return (rebuild, ("rapidfuzz.process", "Matcher", (choices, self._scorer), kwargs))

    def __len__(self):
        return len(self._proc_choices)

    @property
    def choices(self):
        """
        tuple of the choices (the values for mappings) in the order of the columns and of the indices
        returned by :meth:`topk` and :meth:`within`. Note that the index -1 for missing matches of topk would
        select the last choice.
        """
        return self._choices

    @property
    def keys(self):
        """tuple of the keys of the choices in the same order as :attr:`choices` for mappings, otherwise None"""
        return self._keys

    def all(
        self, queries=None, *, score_cutoff=None, score_hint=None, score_multiplier=1, dtype=None, workers=1, out=None
    ):
        """
        Compute the distance/similarity between each query and each choice.

        Parameters
        ----------
        queries : Iterable[Sequence[Hashable]], optional
            strings to compare with the choices. When not given, the choices are compared
            with themselves.
        score_cutoff : Any, optional
            Optional argument for a score threshold to be passed to the scorer.
            Default is None, which deactivates this behaviour.
        score_hint : Any, optional
            Optional argument for an expected score to be passed to the scorer.
            This is used to select a faster implementation. Default is None,
            which deactivates this behaviour.
        score_multiplier: Any, optional
            Optional argument to multiply the calculated score with. This is applied as the final step,
            so e.g. score_cutoff is applied on the unmodified score. This is mostly useful to map from
            a floating point range to an integer to reduce the memory usage. Default is 1,
            which deactivates this behaviour.
        dtype : data-type, optional
            The desired data-type for the result array: np.float32, np.float64 or any fixed size
            integer type (np.int8 to np.int64, np.uint8 to np.uint64). Floating point scores are
            rounded when stored as integers, so e.g. ``fuzz.ratio`` with ``score_multiplier=2.55``
            and ``np.uint8`` stores the similarity in the range 0-255.
            If not given, then the type will be np.float32 for scorers returning floating point
            scores (e.g. ``fuzz.ratio``) and np.uint32 for scorers returning integers
            (e.g. ``Levenshtein.distance``).
        workers : int, optional
            The calculation is subdivided into workers sections and evaluated in parallel.
            Supply -1 to use all available CPU cores. Larger values are capped to the number of CPU cores.
            This only has an effect for scorers using the RapidFuzz C-API, since they can run
            without the Python GIL. Other scorers ignore it and run on a single thread.
        out : writable buffer, optional
            Matrix the result is written to instead of allocating a new one, e.g. a ``numpy.memmap``
            for results which do not fit into memory. It has to support the buffer protocol, be C-contiguous
            and have the shape ``(len(queries), len(choices))``. The data-type of ``out`` is used for the
            result, so ``dtype`` can be omitted. When both are given they have to match.

        Returns
        -------
        ndarray
            Returns a matrix of dtype with shape ``(len(queries), len(choices))``, which contains
            the distance/similarity between each query and each choice. When ``out`` is given this is a view of it,
            so nothing is copied.
        """
        operator.index(workers)
        _ = score_hint
        out_array, dtype = _prepare_out(out, dtype)
        setupPandas()

        if queries is None:
            proc_choices = None if _is_symmetric(self._scorer, self._scorer_kwargs) else self._proc_choices
            return _cdist_impl(
                self._proc_choices,
                proc_choices,
                self._scorer,
                score_cutoff,
                score_multiplier,
                dtype,
                self._scorer_kwargs,
                out_array,
            )

        return _cdist_impl(
            _preprocess_list(queries, self._processor),
            self._proc_choices,
            self._scorer,
            score_cutoff,
            score_multiplier,
            dtype,
            self._scorer_kwargs,
            out_array,
        )

    def topk(self, queries=None, k=1, *, score_cutoff=None, score_hint=None, exclude_self=False, workers=1):
        """
        Find the k best matches of each query.

        Matches with the same score are ordered by their index, so the result is deterministic. ``None``
        choices are never matched and ``None`` queries have no matches.

        Parameters
        ----------
        queries : Iterable[Sequence[Hashable]], optional
            strings to find the best matches for. When not given, the choices are compared
            with themselves.
        k : int, optional
            number of matches returned for each query. Default is 1. There are at most ``len(choices)``
            matches, so larger values return ``len(choices)`` columns. A zero value skips scoring.
        score_cutoff : Any, optional
            Optional argument for a score threshold. Matches with a worse score are not returned. When an
            edit distance is used this represents the maximum edit distance, otherwise the minimum similarity.
            Default is None, which deactivates this behaviour.
        score_hint : Any, optional
            Optional argument for an expected score to be passed to the scorer.
            This is used to select a faster implementation. Default is None,
            which deactivates this behaviour.
        exclude_self : bool, optional
            Do not match a choice with itself. Only supported when comparing the choices with themselves.
            Default is False.
        workers : int, optional
            The calculation is subdivided into workers sections and evaluated in parallel.
            Supply -1 to use all available CPU cores. Larger values are capped to the number of CPU cores.
            This only has an effect for scorers using the RapidFuzz C-API, since they can run
            without the Python GIL. Other scorers ignore it and run on a single thread.

        Returns
        -------
        TopKResult
            object holding the arrays ``indices`` and ``scores`` (it can be unpacked like a tuple) with shape ``(len(queries), min(k, len(choices)))``.
            Use :attr:`keys` to look up the keys of the matches, when the choices are a mapping.
        """
        import numpy as np

        operator.index(workers)
        _ = score_hint
        setupPandas()

        k = operator.index(k)
        if k < 0:
            msg = "k must be a non-negative integer"
            raise ValueError(msg)

        if queries is None:
            proc_queries = self._proc_choices
        else:
            if exclude_self:
                msg = "exclude_self is only supported when comparing the choices with themselves"
                raise ValueError(msg)
            proc_queries = _preprocess_list(queries, self._processor)

        worst_score, optimal_score = _get_scorer_flags_py(self._scorer, self._scorer_kwargs)
        lowest_score_worst = optimal_score > worst_score
        if score_cutoff is None:
            score_cutoff = worst_score

        # scores keep the result type of the scorer
        dtype = _match_score_dtype(self._scorer, self._scorer_kwargs)
        # distances without an upper bound (the worst score is the maximum of the scorer's result type)
        # are padded with the maximum of the dtype
        padding = worst_score
        if dtype != np.float64 and worst_score >= np.iinfo(np.int64).max:
            padding = np.iinfo(dtype).max

        # there can not be more matches than choices
        k = min(k, len(self._proc_choices))
        scores = np.full((len(proc_queries), k), padding, dtype=dtype)
        indices = np.full((len(proc_queries), k), -1, dtype=np.int64)
        if k == 0:
            return TopKResult(indices, scores)

        for i, proc_query in enumerate(proc_queries):
            if is_none(proc_query):
                continue

            matches = []
            for j, proc_choice in enumerate(self._proc_choices):
                if is_none(proc_choice) or (exclude_self and i == j):
                    continue
                score = self._scorer(proc_query, proc_choice, score_cutoff=score_cutoff, **self._scorer_kwargs)
                if score >= score_cutoff if lowest_score_worst else score <= score_cutoff:
                    matches.append((score, j))

            # both are stable, so matches with the same score stay ordered by their index
            select = heapq.nlargest if lowest_score_worst else heapq.nsmallest
            for n, (score, j) in enumerate(select(k, matches, key=lambda match: match[0])):
                scores[i, n] = score
                indices[i, n] = j

        return TopKResult(indices, scores)

    def best(self, queries=None, *, score_cutoff=None, score_hint=None, exclude_self=False, workers=1):
        """
        Find all matches of each query with the best score.

        In contrast to :meth:`topk` with ``k=1`` all choices with the same best score are returned.
        ``None`` choices are never matched and ``None`` queries have no matches.

        Parameters
        ----------
        queries : Iterable[Sequence[Hashable]], optional
            strings to find the best matches for. When not given, the choices are compared
            with themselves.
        score_cutoff : Any, optional
            Optional argument for a score threshold. Queries without a match reaching it have no matches.
            When an edit distance is used this represents the maximum edit distance, otherwise the minimum
            similarity. Default is None, which deactivates this behaviour. Note that without it a query, which
            is not similar to any choice, matches all choices, since they share the worst score.
        score_hint : Any, optional
            Optional argument for an expected score to be passed to the scorer.
            This is used to select a faster implementation. Default is None,
            which deactivates this behaviour.
        exclude_self : bool, optional
            Do not match a choice with itself. Only supported when comparing the choices with themselves.
            Default is False.
        workers : int, optional
            The calculation is subdivided into workers sections and evaluated in parallel.
            Supply -1 to use all available CPU cores. Larger values are capped to the number of CPU cores.
            This only has an effect for scorers using the RapidFuzz C-API, since they can run
            without the Python GIL. Other scorers ignore it and run on a single thread.

        Returns
        -------
        WithinResult
            the matches in the same format as :meth:`within`, so all matches of a query have the same score.
            Use :attr:`keys` to look up the keys of the matches, when the choices are a mapping.
        """
        import numpy as np

        operator.index(workers)
        _ = score_hint
        setupPandas()

        if queries is None:
            proc_queries = self._proc_choices
        else:
            if exclude_self:
                msg = "exclude_self is only supported when comparing the choices with themselves"
                raise ValueError(msg)
            proc_queries = _preprocess_list(queries, self._processor)

        worst_score, optimal_score = _get_scorer_flags_py(self._scorer, self._scorer_kwargs)
        lowest_score_worst = optimal_score > worst_score
        if score_cutoff is None:
            score_cutoff = worst_score

        indptr = [0]
        indices = []
        scores = []
        for i, proc_query in enumerate(proc_queries):
            if not is_none(proc_query):
                best_score = score_cutoff
                best_indices = []
                for j, proc_choice in enumerate(self._proc_choices):
                    if is_none(proc_choice) or (exclude_self and i == j):
                        continue
                    score = self._scorer(proc_query, proc_choice, score_cutoff=best_score, **self._scorer_kwargs)
                    if score > best_score if lowest_score_worst else score < best_score:
                        best_score = score
                        best_indices = [j]
                    elif score == best_score:
                        best_indices.append(j)
                indices.extend(best_indices)
                scores.extend([best_score] * len(best_indices))
            indptr.append(len(indices))

        return WithinResult(
            np.array(indptr, dtype=np.int64),
            np.array(indices, dtype=np.int64),
            np.array(scores, dtype=_match_score_dtype(self._scorer, self._scorer_kwargs)),
        )

    def within(self, queries=None, *, score_cutoff, score_hint=None, exclude_self=False, workers=1):
        """
        Find all matches of each query, which reach the score_cutoff.

        ``None`` choices are never matched and ``None`` queries have no matches.

        Parameters
        ----------
        queries : Iterable[Sequence[Hashable]], optional
            strings to find the matches for. When not given, the choices are compared
            with themselves.
        score_cutoff : Any
            score threshold matches have to reach. When an edit distance is used this represents the maximum
            edit distance, otherwise the minimum similarity.
        score_hint : Any, optional
            Optional argument for an expected score to be passed to the scorer.
            This is used to select a faster implementation. Default is None,
            which deactivates this behaviour.
        exclude_self : bool, optional
            Do not match a choice with itself. Only supported when comparing the choices with themselves.
            Default is False.
        workers : int, optional
            The calculation is subdivided into workers sections and evaluated in parallel.
            Supply -1 to use all available CPU cores. Larger values are capped to the number of CPU cores.
            This only has an effect for scorers using the RapidFuzz C-API, since they can run
            without the Python GIL. Other scorers ignore it and run on a single thread.

        Returns
        -------
        WithinResult
            object holding the arrays ``indptr``, ``indices`` and ``scores`` (it can be unpacked like a tuple), which describe the matches as a
            sparse matrix of shape ``(len(queries), len(choices))`` in CSR format.
            Use :attr:`keys` to look up the keys of the matches, when the choices are a mapping.
        """
        import numpy as np

        operator.index(workers)
        _ = score_hint
        setupPandas()

        if queries is None:
            proc_queries = self._proc_choices
        else:
            if exclude_self:
                msg = "exclude_self is only supported when comparing the choices with themselves"
                raise ValueError(msg)
            proc_queries = _preprocess_list(queries, self._processor)

        worst_score, optimal_score = _get_scorer_flags_py(self._scorer, self._scorer_kwargs)
        lowest_score_worst = optimal_score > worst_score
        if score_cutoff is None:
            score_cutoff = worst_score

        indptr = [0]
        indices = []
        scores = []
        for i, proc_query in enumerate(proc_queries):
            if not is_none(proc_query):
                for j, proc_choice in enumerate(self._proc_choices):
                    if is_none(proc_choice) or (exclude_self and i == j):
                        continue
                    score = self._scorer(proc_query, proc_choice, score_cutoff=score_cutoff, **self._scorer_kwargs)
                    if score >= score_cutoff if lowest_score_worst else score <= score_cutoff:
                        indices.append(j)
                        scores.append(score)
            indptr.append(len(indices))

        return WithinResult(
            np.array(indptr, dtype=np.int64),
            np.array(indices, dtype=np.int64),
            np.array(scores, dtype=_match_score_dtype(self._scorer, self._scorer_kwargs)),
        )


set_public_module(
    extract_iter,
    extractOne,
    extract,
    cdist,
    cpdist,
    make_scorer,
    make_native_scorer,
    Matcher,
    TopKResult,
    WithinResult,
)

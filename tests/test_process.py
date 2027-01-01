from __future__ import annotations

import gc
import os
import platform
import random
from collections import OrderedDict, defaultdict, deque
import sys
import weakref

import pytest

from rapidfuzz import fuzz, process_cpp, process_py
from rapidfuzz.distance import (
    OSA,
    DamerauLevenshtein,
    Hamming,
    Indel,
    Jaro,
    JaroWinkler,
    LCSseq,
    Levenshtein,
    Levenshtein_py,
    Postfix,
    Prefix,
)
from rapidfuzz.utils import default_process


def wrapped(func):
    from functools import wraps

    @wraps(func)
    def decorator(*args, **kwargs):
        return 100

    return decorator


class process:
    @staticmethod
    def extract_iter(*args, **kwargs):
        res1 = process_cpp.extract_iter(*args, **kwargs)
        res2 = process_py.extract_iter(*args, **kwargs)

        for elem1, elem2 in zip(res1, res2, strict=True):
            assert elem1 == elem2
            yield elem1

    @staticmethod
    def extractOne(*args, **kwargs):
        res1 = process_cpp.extractOne(*args, **kwargs)
        res2 = process_py.extractOne(*args, **kwargs)
        assert res1 == res2
        return res1

    @staticmethod
    def extract(*args, **kwargs):
        res1 = process_cpp.extract(*args, **kwargs)
        res2 = process_py.extract(*args, **kwargs)
        assert res1 == res2
        return res1

    @staticmethod
    def cdist(*args, **kwargs):
        import numpy as np

        res1 = process_cpp.cdist(*args, **kwargs)
        res2 = process_py.cdist(*args, **kwargs)
        assert res1.dtype == res2.dtype
        assert res1.shape == res2.shape
        if res1.size and res2.size:
            assert np.array_equal(res1, res2)
        return res1

    @staticmethod
    def cpdist(*args, **kwargs):
        import numpy as np

        res1 = process_cpp.cpdist(*args, **kwargs)
        res2 = process_py.cpdist(*args, **kwargs)
        assert res1.dtype == res2.dtype
        assert res1.shape == res2.shape
        if res1.size and res2.size:
            assert np.array_equal(res1, res2)
        return res1


baseball_strings = [
    "new york mets vs chicago cubs",
    "chicago cubs vs chicago white sox",
    "philladelphia phillies vs atlanta braves",
    "braves vs mets",
]


def test_extractOne_exceptions():
    with pytest.raises(TypeError):
        process_cpp.extractOne()
    with pytest.raises(TypeError):
        process_py.extractOne()
    with pytest.raises(TypeError):
        process_cpp.extractOne(1)
    with pytest.raises(TypeError):
        process_py.extractOne(1)
    with pytest.raises(TypeError):
        process_cpp.extractOne(1, [""])
    with pytest.raises(TypeError):
        process_py.extractOne(1, [""])
    with pytest.raises(TypeError):
        process_cpp.extractOne("", [1])
    with pytest.raises(TypeError):
        process_py.extractOne("", [1])
    with pytest.raises(TypeError):
        process_cpp.extractOne("", {1: 1})
    with pytest.raises(TypeError):
        process_py.extractOne("", {1: 1})


def test_extract_exceptions():
    with pytest.raises(TypeError):
        process_cpp.extract()
    with pytest.raises(TypeError):
        process_py.extract()
    with pytest.raises(TypeError):
        process_cpp.extract(1)
    with pytest.raises(TypeError):
        process_py.extract(1)
    with pytest.raises(TypeError):
        process_cpp.extract(1, [""])
    with pytest.raises(TypeError):
        process_py.extract(1, [""])
    with pytest.raises(TypeError):
        process_cpp.extract("", [1])
    with pytest.raises(TypeError):
        process_py.extract("", [1])
    with pytest.raises(TypeError):
        process_cpp.extract("", {1: 1})
    with pytest.raises(TypeError):
        process_py.extract("", {1: 1})


def test_extract_iter_exceptions():
    with pytest.raises(TypeError):
        process_cpp.extract_iter()
    with pytest.raises(TypeError):
        process_py.extract_iter()
    with pytest.raises(TypeError):
        process_cpp.extract_iter(1)
    with pytest.raises(TypeError):
        process_py.extract_iter(1)
    with pytest.raises(TypeError):
        next(process_cpp.extract_iter(1, [""]))
    with pytest.raises(TypeError):
        next(process_py.extract_iter(1, [""]))
    with pytest.raises(TypeError):
        next(process_cpp.extract_iter("", [1]))
    with pytest.raises(TypeError):
        next(process_py.extract_iter("", [1]))
    with pytest.raises(TypeError):
        next(process_cpp.extract_iter("", {1: 1}))
    with pytest.raises(TypeError):
        next(process_py.extract_iter("", {1: 1}))


@pytest.mark.skipif(platform.python_implementation() != "CPython", reason="requires reference counting")
@pytest.mark.parametrize("impl", [process_cpp, process_py])
@pytest.mark.parametrize("scorer", [fuzz.ratio, Levenshtein.distance, Levenshtein_py.distance])
@pytest.mark.parametrize("container", [list, dict])
@pytest.mark.parametrize("query", ["a", None])
@pytest.mark.parametrize("consume", [list, lambda matches: next(matches, None)])
def test_extract_iter_releases_choices(impl, scorer, container, query, consume):
    """
    once the iterator is gone its arguments are freed by reference counting alone, without a garbage collection
    """

    class Choices(container):
        pass

    choices = Choices({"a": "a", "b": "b"})
    ref = weakref.ref(choices)
    gc.disable()
    try:
        consume(impl.extract_iter(query, choices, scorer=scorer))
        del choices
        assert ref() is None
    finally:
        gc.enable()


def test_get_best_choice1():
    query = "new york mets at atlanta braves"
    best = process.extractOne(query, baseball_strings)
    assert best[0] == "braves vs mets"
    best = process.extractOne(query, set(baseball_strings))
    assert best[0] == "braves vs mets"

    best = process.extract(query, baseball_strings)[0]
    assert best[0] == "braves vs mets"
    best = process.extract(query, set(baseball_strings))[0]
    assert best[0] == "braves vs mets"


def test_get_best_choice2():
    query = "philadelphia phillies at atlanta braves"
    best = process.extractOne(query, baseball_strings)
    assert best[0] == baseball_strings[2]
    best = process.extractOne(query, set(baseball_strings))
    assert best[0] == baseball_strings[2]

    best = process.extract(query, baseball_strings)[0]
    assert best[0] == baseball_strings[2]
    best = process.extract(query, set(baseball_strings))[0]
    assert best[0] == baseball_strings[2]


def test_get_best_choice3():
    query = "atlanta braves at philadelphia phillies"
    best = process.extractOne(query, baseball_strings)
    assert best[0] == baseball_strings[2]
    best = process.extractOne(query, set(baseball_strings))
    assert best[0] == baseball_strings[2]

    best = process.extract(query, baseball_strings)[0]
    assert best[0] == baseball_strings[2]
    best = process.extract(query, set(baseball_strings))[0]
    assert best[0] == baseball_strings[2]


def test_get_best_choice4():
    query = "chicago cubs vs new york mets"
    best = process.extractOne(query, baseball_strings)
    assert best[0] == baseball_strings[0]
    best = process.extractOne(query, set(baseball_strings))
    assert best[0] == baseball_strings[0]


def test_with_processor():
    """
    extractOne should accept any type as long as it is a string
    after preprocessing
    """
    events = [
        ["chicago cubs vs new york mets", "CitiField", "2011-05-11", "8pm"],
        ["new york yankees vs boston red sox", "Fenway Park", "2011-05-11", "8pm"],
        ["atlanta braves vs pittsburgh pirates", "PNC Park", "2011-05-11", "8pm"],
    ]
    query = events[0]

    best = process.extractOne(query, events, processor=lambda event: event[0])
    assert best[0] == events[0]

    best = process.extract(query, events, processor=lambda event: event[0])[0]
    assert best[0] == events[0]

    eventsDict = dict(enumerate(events))
    best = process.extractOne(query, eventsDict, processor=lambda event: event[0])
    assert best[0] == events[0]

    best = process.extract(query, eventsDict, processor=lambda event: event[0])[0]
    assert best[0] == events[0]

    best = process.extractOne("new york mets", ["new YORK mets"])
    assert 72 < best[1] < 73

    best = process.extract("new york mets", ["new YORK mets"])[0]
    assert 72 < best[1] < 73

    best = process.extractOne("new york mets", ["new YORK mets"], processor=default_process)
    assert best[1] == 100

    best = process.extract("new york mets", ["new YORK mets"], processor=default_process)[0]
    assert best[1] == 100


def test_with_scorer():
    choices = [
        "new york mets vs chicago cubs",
        "chicago cubs at new york mets",
        "atlanta braves vs pittsbugh pirates",
        "new york yankees vs boston red sox",
    ]

    choices_mapping = {
        1: "new york mets vs chicago cubs",
        2: "chicago cubs at new york mets",
        3: "atlanta braves vs pittsbugh pirates",
        4: "new york yankees vs boston red sox",
    }

    # in this hypothetical example we care about ordering, so we use quick ratio
    query = "new york mets at chicago cubs"

    # first, as an example, the normal way would select the "more 'complete' match of choices[1]"
    best = process.extractOne(query, choices)
    assert best[0] == choices[1]
    best = process.extract(query, choices)[0]
    assert best[0] == choices[1]
    # dict
    best = process.extractOne(query, choices_mapping)
    assert best[0] == choices_mapping[2]
    best = process.extract(query, choices_mapping)[0]
    assert best[0] == choices_mapping[2]

    # now, use the custom scorer
    best = process.extractOne(query, choices, scorer=fuzz.QRatio)
    assert best[0] == choices[0]
    best = process.extract(query, choices, scorer=fuzz.QRatio)[0]
    assert best[0] == choices[0]
    # dict
    best = process.extractOne(query, choices_mapping, scorer=fuzz.QRatio)
    assert best[0] == choices_mapping[1]
    best = process.extract(query, choices_mapping, scorer=fuzz.QRatio)[0]
    assert best[0] == choices_mapping[1]


def test_with_cutoff():
    choices = [
        "new york mets vs chicago cubs",
        "chicago cubs at new york mets",
        "atlanta braves vs pittsbugh pirates",
        "new york yankees vs boston red sox",
    ]

    query = "los angeles dodgers vs san francisco giants"

    # in this situation, this is an event that does not exist in the list
    # we don't want to randomly match to something, so we use a reasonable cutoff
    best = process.extractOne(query, choices, score_cutoff=50)
    assert best is None

    # however if we had no cutoff, something would get returned
    best = process.extractOne(query, choices)
    assert best is not None


def test_with_cutoff_edge_cases():
    choices = [
        "new york mets vs chicago cubs",
        "chicago cubs at new york mets",
        "atlanta braves vs pittsbugh pirates",
        "new york yankees vs boston red sox",
    ]

    query = "new york mets vs chicago cubs"
    # Only find 100-score cases
    best = process.extractOne(query, choices, score_cutoff=100)
    assert best is not None
    assert best[0] == choices[0]

    # 0-score cases do not return None
    best = process.extractOne("", choices)
    assert best is not None
    assert best[1] == 0


def test_none_elements():
    """
    when a None element is used, it is skipped and the index is still correct
    """
    # no processor
    best = process.extractOne("test", [None, "tes"])
    assert best[2] == 1
    best = process.extractOne(None, [None, "tes"])
    assert best is None
    best = process.extractOne("test", {0: None, 1: "tes"})
    assert best[2] == 1
    best = process.extractOne(None, {0: None, 1: "tes"})
    assert best is None

    # C++ processor
    best = process.extractOne("test", [None, "tes"], processor=default_process)
    assert best[2] == 1
    best = process.extractOne(None, [None, "tes"], processor=default_process)
    assert best is None
    best = process.extractOne("test", {0: None, 1: "tes"}, processor=default_process)
    assert best[2] == 1
    best = process.extractOne(None, {0: None, 1: "tes"}, processor=default_process)
    assert best is None

    # python processor
    best = process.extractOne("test", [None, "tes"], processor=lambda s: s)
    assert best[2] == 1
    best = process.extractOne(None, [None, "tes"], processor=lambda s: s)
    assert best is None
    best = process.extractOne("test", {0: None, 1: "tes"}, processor=lambda s: s)
    assert best[2] == 1
    best = process.extractOne(None, {0: None, 1: "tes"}, processor=lambda s: s)
    assert best is None

    # no processor
    best = process.extract("test", [None, "tes"])
    assert best[0][2] == 1
    best = process.extract(None, [None, "tes"])
    assert best == []
    best = process.extract("test", {0: None, 1: "tes"})
    assert best[0][2] == 1
    best = process.extract(None, {0: None, 1: "tes"})
    assert best == []

    # C++ processor
    best = process.extract("test", [None, "tes"], processor=default_process)
    assert best[0][2] == 1
    best = process.extract(None, [None, "tes"], processor=default_process)
    assert best == []
    best = process.extract("test", {0: None, 1: "tes"}, processor=default_process)
    assert best[0][2] == 1
    best = process.extract(None, {0: None, 1: "tes"}, processor=default_process)
    assert best == []

    # python processor
    best = process.extract("test", [None, "tes"], processor=lambda s: s)
    assert best[0][2] == 1
    best = process.extract(None, [None, "tes"], processor=lambda s: s)
    assert best == []
    best = process.extract("test", {0: None, 1: "tes"}, processor=lambda s: s)
    assert best[0][2] == 1
    best = process.extract(None, {0: None, 1: "tes"}, processor=lambda s: s)
    assert best == []


def test_numpy_nan_elements():
    """
    when a np.nan element is used, it is skipped and the index is still correct
    """
    np = pytest.importorskip("numpy")
    # no processor
    best = process.extractOne("test", [np.nan, "tes"])
    assert best[2] == 1
    best = process.extractOne(np.nan, [np.nan, "tes"])
    assert best is None
    best = process.extractOne("test", {0: np.nan, 1: "tes"})
    assert best[2] == 1
    best = process.extractOne(np.nan, {0: np.nan, 1: "tes"})
    assert best is None

    # C++ processor
    best = process.extractOne("test", [np.nan, "tes"], processor=default_process)
    assert best[2] == 1
    best = process.extractOne(np.nan, [np.nan, "tes"], processor=default_process)
    assert best is None
    best = process.extractOne("test", {0: np.nan, 1: "tes"}, processor=default_process)
    assert best[2] == 1
    best = process.extractOne(np.nan, {0: np.nan, 1: "tes"}, processor=default_process)
    assert best is None

    # python processor
    best = process.extractOne("test", [np.nan, "tes"], processor=lambda s: s)
    assert best[2] == 1
    best = process.extractOne(np.nan, [np.nan, "tes"], processor=lambda s: s)
    assert best is None
    best = process.extractOne("test", {0: np.nan, 1: "tes"}, processor=lambda s: s)
    assert best[2] == 1
    best = process.extractOne(np.nan, {0: np.nan, 1: "tes"}, processor=lambda s: s)
    assert best is None

    # no processor
    best = process.extract("test", [np.nan, "tes"])
    assert best[0][2] == 1
    best = process.extract(np.nan, [np.nan, "tes"])
    assert best == []
    best = process.extract("test", {0: np.nan, 1: "tes"})
    assert best[0][2] == 1
    best = process.extract(np.nan, {0: np.nan, 1: "tes"})
    assert best == []

    # C++ processor
    best = process.extract("test", [np.nan, "tes"], processor=default_process)
    assert best[0][2] == 1
    best = process.extract(np.nan, [np.nan, "tes"], processor=default_process)
    assert best == []
    best = process.extract("test", {0: np.nan, 1: "tes"}, processor=default_process)
    assert best[0][2] == 1
    best = process.extract(np.nan, {0: np.nan, 1: "tes"}, processor=default_process)
    assert best == []

    # python processor
    best = process.extract("test", [np.nan, "tes"], processor=lambda s: s)
    assert best[0][2] == 1
    best = process.extract(np.nan, [np.nan, "tes"], processor=lambda s: s)
    assert best == []
    best = process.extract("test", {0: np.nan, 1: "tes"}, processor=lambda s: s)
    assert best[0][2] == 1
    best = process.extract(np.nan, {0: np.nan, 1: "tes"}, processor=lambda s: s)
    assert best == []


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "longdouble"])
@pytest.mark.parametrize("processor", [None, default_process])
def test_numpy_scalar_nan_in_extraction(dtype, processor):
    np = pytest.importorskip("numpy")
    missing = np.dtype(dtype).type(np.nan)
    choices = [missing, "test"]
    match = ("test", 100, 1)

    assert process.extractOne("test", choices, processor=processor) == match
    assert process.extract("test", choices, processor=processor) == [match]
    assert list(process.extract_iter("test", choices, processor=processor)) == [match]
    assert process.extractOne(missing, choices, processor=processor) is None


def test_pandas_nan_elements():
    """
    when a pd.NA element is used, it is skipped and the index is still correct
    """
    pd = pytest.importorskip("pandas")
    # no processor
    best = process.extractOne("test", [pd.NA, "tes"])
    assert best[2] == 1
    best = process.extractOne(pd.NA, [pd.NA, "tes"])
    assert best is None
    best = process.extractOne("test", {0: pd.NA, 1: "tes"})
    assert best[2] == 1
    best = process.extractOne(pd.NA, {0: pd.NA, 1: "tes"})
    assert best is None

    # C++ processor
    best = process.extractOne("test", [pd.NA, "tes"], processor=default_process)
    assert best[2] == 1
    best = process.extractOne(pd.NA, [pd.NA, "tes"], processor=default_process)
    assert best is None
    best = process.extractOne("test", {0: pd.NA, 1: "tes"}, processor=default_process)
    assert best[2] == 1
    best = process.extractOne(pd.NA, {0: pd.NA, 1: "tes"}, processor=default_process)
    assert best is None

    # python processor
    best = process.extractOne("test", [pd.NA, "tes"], processor=lambda s: s)
    assert best[2] == 1
    best = process.extractOne(pd.NA, [pd.NA, "tes"], processor=lambda s: s)
    assert best is None
    best = process.extractOne("test", {0: pd.NA, 1: "tes"}, processor=lambda s: s)
    assert best[2] == 1
    best = process.extractOne(pd.NA, {0: pd.NA, 1: "tes"}, processor=lambda s: s)
    assert best is None

    # no processor
    best = process.extract("test", [pd.NA, "tes"])
    assert best[0][2] == 1
    best = process.extract(pd.NA, [pd.NA, "tes"])
    assert best == []
    best = process.extract("test", {0: pd.NA, 1: "tes"})
    assert best[0][2] == 1
    best = process.extract(pd.NA, {0: pd.NA, 1: "tes"})
    assert best == []

    # C++ processor
    best = process.extract("test", [pd.NA, "tes"], processor=default_process)
    assert best[0][2] == 1
    best = process.extract(pd.NA, [pd.NA, "tes"], processor=default_process)
    assert best == []
    best = process.extract("test", {0: pd.NA, 1: "tes"}, processor=default_process)
    assert best[0][2] == 1
    best = process.extract(pd.NA, {0: pd.NA, 1: "tes"}, processor=default_process)
    assert best == []

    # python processor
    best = process.extract("test", [pd.NA, "tes"], processor=lambda s: s)
    assert best[0][2] == 1
    best = process.extract(pd.NA, [pd.NA, "tes"], processor=lambda s: s)
    assert best == []
    best = process.extract("test", {0: pd.NA, 1: "tes"}, processor=lambda s: s)
    assert best[0][2] == 1
    best = process.extract(pd.NA, {0: pd.NA, 1: "tes"}, processor=lambda s: s)
    assert best == []


def test_result_order():
    """
    when multiple elements have the same score, the first one should be returned
    """
    best = process.extractOne("test", ["tes", "tes"])
    assert best[2] == 0

    best = process.extract("test", ["tes", "tes"], limit=1)
    assert best[0][2] == 0


def test_extract_limits():
    """
    test process.extract with special limits
    """
    bests = process.extract("test", ["tes", "tes"], limit=1, score_cutoff=100)
    assert bests == []

    bests = process.extract("test", ["te", "test"], limit=None, scorer=Levenshtein.distance)
    assert bests == [("test", 0, 1), ("te", 2, 0)]

    assert process.extract("test", ["te", "test"], limit=0) == []


@pytest.mark.parametrize("limit", [-1, -5])
def test_extract_negative_limit(limit):
    """
    a negative limit is invalid and should raise the same error in both backends
    """
    for impl in (process_cpp, process_py):
        with pytest.raises(ValueError, match="limit must be"):
            impl.extract("test", ["te", "test"], limit=limit)
        with pytest.raises(ValueError, match="limit must be"):
            impl.extract("test", {"a": "te", "b": "test"}, limit=limit)


def test_empty_strings():
    choices = [
        "",
        "new york mets vs chicago cubs",
        "new york yankees vs boston red sox",
        "",
        "",
    ]

    query = "new york mets at chicago cubs"

    best = process.extractOne(query, choices)
    assert best[0] == choices[1]


@pytest.mark.parametrize("process_impl", [process_cpp, process_py])
@pytest.mark.parametrize("choices", [[], {}, [None], [float("nan")], {"key": None}])
def test_extractOne_nothing_to_compare(process_impl, choices):
    """
    without a choice to compare there is no best match, even when no score_cutoff is used
    """
    assert process_impl.extractOne("test", choices) is None
    assert process_impl.extractOne("test", choices, scorer=Levenshtein.distance) is None


def test_none_strings():
    choices = [
        None,
        "new york mets vs chicago cubs",
        "new york yankees vs boston red sox",
        None,
        None,
    ]

    query = "new york mets at chicago cubs"

    best = process.extractOne(query, choices)
    assert best[0] == choices[1]

    bests = process.extract(query, choices)
    assert bests[0][0] == choices[1]
    assert bests[1][0] == choices[2]

    bests = list(process.extract_iter(query, choices))
    assert bests[0][0] == choices[1]
    assert bests[1][0] == choices[2]

    try:
        import numpy as np
    except Exception:
        np = None

    if np is not None:
        scores = process.cdist([query], choices)
        assert scores[0, 0] == 0
        assert scores[0, 3] == 0
        assert scores[0, 4] == 0

        scores = process.cdist(["", None], ["", None], scorer=DamerauLevenshtein.normalized_similarity)
        assert scores[0, 0] == 1
        assert scores[0, 1] == 0
        assert scores[1, 0] == 0
        assert scores[1, 1] == 0

        scores = process.cpdist(choices, choices)
        assert scores[0] == 0
        assert scores[3] == 0
        assert scores[4] == 0


def test_issue81():
    # this mostly tests whether this segfaults due to incorrect ref counting
    pd = pytest.importorskip("pandas")
    choices = pd.Series(
        ["test color brightness", "test lemon", "test lavender"],
        index=[67478, 67479, 67480],
    )
    matches = process.extract("test", choices)
    assert matches == [
        ("test color brightness", 90.0, 67478),
        ("test lemon", 90.0, 67479),
        ("test lavender", 90.0, 67480),
    ]


def custom_scorer(s1, s2, score_cutoff=0):
    return fuzz.ratio(s1, s2, score_cutoff=score_cutoff)


@pytest.mark.parametrize("processor", [None, lambda s: s])
@pytest.mark.parametrize("scorer", [fuzz.ratio, custom_scorer])
def test_extractOne_case_sensitive(processor, scorer):
    assert (
        process.extractOne(
            "new york mets",
            ["new", "new YORK mets"],
            processor=processor,
            scorer=scorer,
        )[1]
        != 100
    )


@pytest.mark.parametrize("scorer", [fuzz.ratio, custom_scorer])
def test_extractOne_use_first_match(scorer):
    assert process.extractOne("new york mets", ["new york mets", "new york mets"], scorer=scorer)[2] == 0


@pytest.mark.parametrize("scorer", [fuzz.ratio, fuzz.WRatio, custom_scorer])
def test_cdist_empty_seq(scorer):
    pytest.importorskip("numpy")
    assert process.cdist([], ["a", "b"], scorer=scorer).shape == (0, 2)
    assert process.cdist(["a", "b"], [], scorer=scorer).shape == (2, 0)


@pytest.mark.parametrize("scorer", [fuzz.ratio, fuzz.WRatio, custom_scorer])
def test_cpdist_empty_seq(scorer):
    pytest.importorskip("numpy")
    assert process.cpdist([], [], scorer=scorer).shape == (0,)


@pytest.mark.parametrize("scorer", [fuzz.ratio])
def test_wrapped_function(scorer):
    pytest.importorskip("numpy")
    scorer = wrapped(scorer)
    assert process.cdist(["test"], [float("nan")], scorer=scorer)[0, 0] == 100
    assert process.cdist(["test"], [None], scorer=scorer)[0, 0] == 100
    assert process.cdist(["test"], ["tes"], scorer=scorer)[0, 0] == 100
    assert process.cpdist(["test"], [float("nan")], scorer=scorer)[0] == 100
    assert process.cpdist(["test"], [None], scorer=scorer)[0] == 100
    assert process.cpdist(["test"], ["tes"], scorer=scorer)[0] == 100

    try:
        import pandas as pd
    except Exception:
        pd = None

    if pd is not None:
        assert process.cdist(["test"], [pd.NA], scorer=scorer)[0, 0] == 100
        assert process.cpdist(["test"], [pd.NA], scorer=scorer)[0] == 100


def test_cdist_wrapped_scorer_not_symmetric():
    from functools import wraps

    np = pytest.importorskip("numpy")

    @wraps(fuzz.ratio)
    def prefix_ratio(query, choice, **kwargs):
        return fuzz.ratio(query, choice[: len(query)], **kwargs)

    strings = ["ab", "abcdef"]
    assert np.array_equal(process.cdist(strings, strings, scorer=prefix_ratio), [[100, 100], [50, 100]])


@pytest.mark.parametrize("module", [Levenshtein, Levenshtein_py])
def test_extractOne_wrapped_scorer_score_range(module):
    from functools import wraps

    @wraps(module.normalized_similarity)
    def percent(query, choice, **kwargs):
        return round(100 * module.normalized_similarity(query, choice))

    query = "a" * 100
    assert percent(query, "a") == 1
    assert process.extractOne(query, ["a", query], scorer=percent) == (query, 100, 1)
    assert process.extract(query, ["a", query], scorer=percent, limit=1) == [(query, 100, 1)]


def test_cdist_not_symmetric():
    np = pytest.importorskip("numpy")
    strings = ["test", "test2"]
    expected_res = np.array([[0, 1], [2, 0]])
    assert np.array_equal(
        process.cdist(strings, strings, scorer=Levenshtein.distance, scorer_kwargs={"weights": (1, 2, 1)}),
        expected_res,
    )


@pytest.mark.parametrize(
    ("module", "scorer", "scorer_kwargs"),
    [
        (process_cpp, custom_scorer, None),
        (process_py, custom_scorer, None),
        (process_py, Levenshtein.distance, {"weights": (1, 2, 1)}),
    ],
)
@pytest.mark.parametrize("processor", [None, default_process])
def test_cdist_self_compare_iterator(module, scorer, scorer_kwargs, processor):
    """
    an iterator used for both queries and choices was read a second time when the scorer is not symmetric
    """
    np = pytest.importorskip("numpy")
    strings = ["Test", "test2", "tes"]
    kwargs = {"scorer": scorer, "processor": processor, "scorer_kwargs": scorer_kwargs}
    it = iter(strings)
    assert np.array_equal(module.cdist(it, it, **kwargs), module.cdist(strings, list(strings), **kwargs))


@pytest.mark.parametrize("processor", [None, default_process])
@pytest.mark.parametrize("workers", [1, -1])
def test_cdist_none_queries(processor, workers):
    """
    rows of None queries have to be filled with the worst score. These rows used to contain
    uninitialized memory for scorers supporting SIMD, so check this repeatedly to make it likely
    that dirty memory is reused
    """
    np = pytest.importorskip("numpy")
    queries = ["abc", None, float("nan"), "x y", "abd"] * 20
    choices = ["abc", "abd", None, "xy"]
    expected = np.array(
        [[0 if q is None or c is None or q != q else fuzz.ratio(q, c) for c in choices] for q in queries],
        dtype=np.float32,
    )
    for _ in range(20):
        res = process_cpp.cdist(queries, choices, scorer=fuzz.ratio, processor=processor, workers=workers)
        assert np.array_equal(res, expected)


@pytest.mark.parametrize("scorer", [fuzz.ratio, fuzz.WRatio, Levenshtein.normalized_similarity])
@pytest.mark.parametrize("workers", [1, -1])
def test_cdist_self_compare(scorer, workers):
    """
    comparing a list with itself only computes the upper triangle. None has to be the worst score
    there as well (it used to be compared like an empty string)
    """
    pytest.importorskip("numpy")

    rng = random.Random(0)
    # different lengths, so the strings end up in different simd blocks
    strings = ["".join(rng.choices("abcd ", k=rng.randint(0, 80))) for _ in range(300)]
    strings[::17] = [None] * len(strings[::17])
    strings[5] = ""
    # the process.cdist test wrapper also checks the result against process_py.cdist
    res = process.cdist(strings, strings, scorer=scorer, workers=workers)
    assert (res == res.T).all()
    assert res[0, 5] == res[5, 0] == 0


@pytest.mark.parametrize(
    "scorer",
    [
        Levenshtein.distance,
        Levenshtein.similarity,
        Levenshtein.normalized_distance,
        Levenshtein.normalized_similarity,
    ],
)
@pytest.mark.parametrize("alphabet", ["ACGT", "abcdefghijklmnopqrstuvwxyz", "".join(chr(0x100 + i) for i in range(40))])
@pytest.mark.parametrize("workers", [1, 4])
def test_cdist_levenshtein_long_strings(scorer, alphabet, workers):
    """
    strings longer than 64 characters use the long simd implementation. Mixes lengths around the 64
    character limit, counts which do not fill whole vectors and strings of very different length
    """
    pytest.importorskip("numpy")

    rng = random.Random(1)
    base = "".join(rng.choices(alphabet, k=400))

    def mutate(length):
        chars = list(base[:length])
        for _ in range(length // 10):
            chars[rng.randrange(length)] = rng.choice(alphabet)
        return "".join(chars)

    queries = [mutate(rng.choice([30, 64, 65, 66, 100, 128, 129, 200, 399])) for _ in range(45)]
    queries[7] = ""
    choices = [mutate(rng.randint(60, 400)) for _ in range(9)] + [""]
    # None is only supported by the normalized scorers
    if scorer in (Levenshtein.normalized_distance, Levenshtein.normalized_similarity):
        queries[3] = None
        choices.append(None)

    # the process.cdist test wrapper also checks the result against process_py.cdist
    process.cdist(queries, choices, scorer=scorer, workers=workers, dtype="float64")
    process.cdist(queries, queries, scorer=scorer, workers=workers, dtype="float64")
    # a single long string, and fewer strings than fit into a vector
    for count in (1, 2, 3, 5):
        process.cdist(queries[10 : 10 + count], choices, scorer=scorer, workers=workers, dtype="float64")


@pytest.mark.parametrize("score_cutoff", [0, 1, 3, 4, 7, 8, 15, 16, 40])
@pytest.mark.parametrize("weights", [(1, 1, 1), (2, 2, 2)])
@pytest.mark.parametrize("alphabet", ["ACGT", "abcdefghijklmnopqrstuvwxyz"])
@pytest.mark.parametrize("workers", [1, 4])
def test_cdist_levenshtein_small_cutoff(score_cutoff, weights, alphabet, workers):
    """
    small cutoffs use simd implementations, which only depend on the cutoff. They are used for strings
    longer than 8 / 16 / 32 characters, so mix lengths around these limits and the limit of the short simd scorers
    """
    pytest.importorskip("numpy")

    rng = random.Random(2)
    base = "".join(rng.choices(alphabet, k=300))

    def mutate(length):
        chars = list(base[:length])
        for _ in range(rng.randint(0, 8)):
            if chars:
                chars[rng.randrange(len(chars))] = rng.choice(alphabet)
        return "".join(chars)

    lengths = [0, 5, 8, 9, 16, 17, 32, 33, 64, 65, 100, 250]
    queries = [mutate(rng.choice(lengths) + rng.randint(0, 2)) for _ in range(70)]
    choices = [mutate(rng.choice(lengths) + rng.randint(0, 2)) for _ in range(40)]
    kwargs = {
        "scorer_kwargs": {"weights": weights},
        "score_cutoff": score_cutoff * weights[0],
        "workers": workers,
    }

    # the process.cdist test wrapper also checks the result against process_py.cdist
    process.cdist(queries, choices, scorer=Levenshtein.distance, **kwargs)
    process.cdist(queries, queries, scorer=Levenshtein.distance, **kwargs)
    for count in (1, 3, 31, 33):
        process.cdist(queries[:count], choices, scorer=Levenshtein.distance, **kwargs)


@pytest.mark.parametrize(
    ("scorer", "dtype"),
    [(fuzz.ratio, None), (fuzz.ratio, "uint8"), (Levenshtein.distance, None), (fuzz.WRatio, None)],
)
@pytest.mark.parametrize("workers", [1, 8])
def test_cdist_self_compare_large(scorer, dtype, workers):
    """
    large enough to split the columns between workers and to complete the symmetric matrix on
    multiple threads. A copy of the list is compared using the full matrix, so it can be used as
    reference for the triangle path
    """
    pytest.importorskip("numpy")

    rng = random.Random(1)
    # mostly short strings, so there are only a few blocks
    strings = ["".join(rng.choices("abcd ", k=rng.randint(0, 40))) for _ in range(1500)]
    strings[3::197] = ["".join(rng.choices("abcd ", k=100)) for _ in strings[3::197]]
    # distances do not support None
    strings[::89] = [None if scorer != Levenshtein.distance else ""] * len(strings[::89])

    res = process_cpp.cdist(strings, strings, scorer=scorer, dtype=dtype, workers=workers)
    expected = process_cpp.cdist(strings, list(strings), scorer=scorer, dtype=dtype, workers=workers)
    assert res.dtype == expected.dtype
    assert (res == expected).all()


@pytest.mark.parametrize("workers", [1, -1])
def test_cdist_default_process_parallel(workers):
    """
    with default_process strings are preprocessed without the GIL in parallel, while all other
    elements go through the Python C-API. Both have to give the same result as calling
    default_process manually
    """
    np = pytest.importorskip("numpy")
    base = ["Hello World!", "  İstanbul  ", "ΣΑΣ σ", "", "  ", "ẞtraße", "a,b.c"]  # noqa: RUF001
    # large enough to use multiple threads for the preprocessing
    queries = [base[i % len(base)] + str(i) for i in range(10000)]
    queries[::7] = [x.encode() for x in base * (len(queries[::7]) // len(base) + 1)][: len(queries[::7])]
    queries[3::11] = [None] * len(queries[3::11])
    choices = ["hello world", "istanbul", "σας σ", b"strasse"]  # noqa: RUF001

    res = process_cpp.cdist(queries, choices, scorer=fuzz.ratio, processor=default_process, workers=workers)
    expected = process_cpp.cdist(
        [x if x is None else default_process(x) for x in queries],
        [default_process(x) for x in choices],
        scorer=fuzz.ratio,
        workers=workers,
    )
    assert np.array_equal(res, expected)


def test_cpdist_not_same_length():
    pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="Length of queries and choices must be the same!"):
        process.cpdist(["a", "b"], [])
    with pytest.raises(ValueError, match="Length of queries and choices must be the same!"):
        process.cpdist(["a", "b"], ["f"])


def test_cpdist_multiplier():
    np = pytest.importorskip("numpy")
    string1 = ["test"]
    string2 = ["test2"]
    expected_res = np.array([204])
    assert np.array_equal(
        process.cpdist(
            string1, string2, scorer=Levenshtein.normalized_similarity, score_multiplier=255, dtype=np.uint8
        ),
        expected_res,
    )
    expected_res = np.array([51])
    assert np.array_equal(
        process.cpdist(string1, string2, scorer=Levenshtein.normalized_distance, score_multiplier=255, dtype=np.uint8),
        expected_res,
    )


def test_cdist_multiplier():
    np = pytest.importorskip("numpy")
    strings = ["test", "test2"]
    expected_res = np.array([[255, 204], [204, 255]])
    assert np.array_equal(
        process.cdist(strings, strings, scorer=Levenshtein.normalized_similarity, score_multiplier=255, dtype=np.uint8),
        expected_res,
    )
    expected_res = np.array([[0, 51], [51, 0]])
    assert np.array_equal(
        process.cdist(strings, strings, scorer=Levenshtein.normalized_distance, score_multiplier=255, dtype=np.uint8),
        expected_res,
    )
    # less useful, but test it is working
    expected_res = np.array([[8, 8], [8, 10]])
    assert np.array_equal(
        process.cdist(strings, strings, scorer=Levenshtein.similarity, score_multiplier=2),
        expected_res,
    )
    expected_res = np.array([[0, 2], [2, 0]])
    assert np.array_equal(
        process.cdist(strings, strings, scorer=Levenshtein.distance, score_multiplier=2),
        expected_res,
    )


def test_str_dtype():
    np = pytest.importorskip("numpy")
    assert process.cdist(["test"], ["test"], scorer=fuzz.ratio, dtype="uint8").dtype == np.uint8
    assert process.cpdist(["test"], ["test"], scorer=fuzz.ratio, dtype="uint8").dtype == np.uint8


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize(
    "dtype", ["int32", "int64", "uint32", "uint64", "intc", "uintc", "l", "L", "longlong", "ulonglong", int]
)
def test_matrix_scalar_type(module, dtype):
    """equally sized dtypes compare equal, only the scalar type tells them apart"""
    np = pytest.importorskip("numpy")
    expected = np.dtype(dtype).type
    assert module.cdist(["a"], ["b"], dtype=dtype).dtype.type is expected
    assert module.cpdist(["a"], ["b"], dtype=dtype).dtype.type is expected
    assert module.Matcher(["b"], fuzz.ratio).all(["a"], dtype=dtype).dtype.type is expected


@pytest.mark.parametrize("module", [process_cpp, process_py])
def test_default_scalar_type(module):
    np = pytest.importorskip("numpy")
    assert module.cdist(["a"], ["b"], scorer=Levenshtein.distance).dtype.type is np.uint32
    assert module.cpdist(["a"], ["b"], scorer=Levenshtein.distance).dtype.type is np.uint32

    matcher = module.Matcher(["b"], Levenshtein.distance)
    assert matcher.all(["a"]).dtype.type is np.uint32
    for res in (matcher.topk(["a"]), matcher.best(["a"]), matcher.within(["a"], score_cutoff=1)):
        assert res.indices.dtype.type is np.int64
        assert res.scores.dtype.type is np.uint64
    for res in (matcher.best(["a"]), matcher.within(["a"], score_cutoff=1)):
        assert res.indptr.dtype.type is np.int64


def test_generators():
    """
    We should be able to use a generators as choices in process.extract
    as long as they are finite.
    """

    def generate_choices():
        choices = ["a", "Bb", "CcC"]
        yield from choices

    search = "aaa"
    # do not call process.extract, since the first call would consume the generator
    res1 = process_cpp.extract(search, generate_choices())
    res2 = process_py.extract(search, generate_choices())
    assert res1 == res2
    assert len(res1) > 0


def test_cdist_pure_python_dtype():
    np = pytest.importorskip("numpy")
    assert process.cdist(["test"], ["test"], scorer=Levenshtein_py.distance).dtype == np.uint32
    assert process.cdist(["test"], ["test"], scorer=Levenshtein_py.similarity).dtype == np.uint32
    assert process.cdist(["test"], ["test"], scorer=Levenshtein_py.normalized_distance).dtype == np.float32
    assert process.cdist(["test"], ["test"], scorer=Levenshtein_py.normalized_similarity).dtype == np.float32


def test_cpdist_pure_python_dtype():
    np = pytest.importorskip("numpy")
    assert process.cpdist(["test"], ["test"], scorer=Levenshtein_py.distance).dtype == np.uint32
    assert process.cpdist(["test"], ["test"], scorer=Levenshtein_py.similarity).dtype == np.uint32
    assert process.cpdist(["test"], ["test"], scorer=Levenshtein_py.normalized_distance).dtype == np.float32
    assert process.cpdist(["test"], ["test"], scorer=Levenshtein_py.normalized_similarity).dtype == np.float32


def test_cpdist_integral_dtype_rounding():
    np = pytest.importorskip("numpy")
    str1 = ["1 2 33 5"]
    str2 = ["1 22 33 55"]
    float_result = process.cpdist(str1, str2, dtype=np.float32)[0]
    int_result = process.cpdist(str1, str2, dtype=np.uint32)[0]
    # Check that the float result should be rounded up when in integer format
    assert float_result % 1 >= 0.5
    # Check if the rounded float result is equal to the integer result
    assert round(float_result) == int_result


@pytest.mark.parametrize("func", [process.cdist, process.cpdist])
@pytest.mark.parametrize("score_multiplier", [1, 5, -1, -5])
def test_matrix_integral_dtype_half_rounding(func, score_multiplier):
    np = pytest.importorskip("numpy")
    result = func(
        ["ab"],
        ["ac"],
        scorer=Levenshtein.normalized_similarity,
        score_multiplier=score_multiplier,
        dtype=np.int32,
    )
    expected = {1: 1, 5: 3, -1: -1, -5: -3}[score_multiplier]
    assert result.item() == expected


@pytest.mark.parametrize(("score_multiplier", "expected"), [(1, [[1, 1], [1, 1]]), (0.5, [[1, 0], [0, 1]])])
def test_cdist_symmetric_integral_dtype_half_rounding(score_multiplier, expected):
    np = pytest.importorskip("numpy")
    strings = ["ab", "ac"]
    result = process.cdist(
        strings,
        strings,
        scorer=Levenshtein.normalized_similarity,
        score_multiplier=score_multiplier,
        dtype=np.uint8,
    )
    assert np.array_equal(result, expected)


@pytest.mark.parametrize("func", [process.cdist, process.cpdist])
@pytest.mark.parametrize("scalar_type", ["float32", "float64", "Decimal", "Fraction"])
@pytest.mark.parametrize("score", [0.5, 2.5, 0.49, 0.51])
def test_matrix_custom_scorer_integral_dtype_rounding(func, scalar_type, score):
    from decimal import Decimal
    from fractions import Fraction

    np = pytest.importorskip("numpy")
    scalar = {"float32": np.float32, "float64": np.float64, "Decimal": Decimal, "Fraction": Fraction}[scalar_type]

    def scorer(*args, **kwargs):
        return scalar(score)

    result = func(["ab"], ["ac"], scorer=scorer, dtype=np.uint8)
    expected = {0.5: 1, 2.5: 3, 0.49: 0, 0.51: 1}[score]
    assert result.item() == expected


@pytest.mark.parametrize("func", [process_py.cdist, process_py.cpdist])
def test_python_matrix_integral_scorer_precision(func):
    """integer results of scorers with scorer flags are computed as int64, so no precision is lost"""
    np = pytest.importorskip("numpy")
    multiplier = 2**53 + 1

    result = func(["ab"], ["cd"], scorer=Levenshtein.distance, dtype=np.int64, score_multiplier=multiplier)
    assert result.item() == 2 * multiplier


@pytest.mark.parametrize("func", [process.cdist, process.cpdist])
@pytest.mark.parametrize(("score", "expected"), [("2.5", 3), ("-2.5", -3)])
def test_matrix_decimal_scorer_float_operation_trap(func, score, expected):
    from decimal import Decimal, FloatOperation, localcontext

    np = pytest.importorskip("numpy")

    def scorer(*args, **kwargs):
        return Decimal(score)

    with localcontext() as context:
        context.traps[FloatOperation] = True
        result = func(["ab"], ["ac"], scorer=scorer, dtype=np.int32)

    assert result.item() == expected


@pytest.mark.parametrize("func", [process_py.cdist, process_py.cpdist])
@pytest.mark.parametrize(
    ("score", "error"), [(float("inf"), OverflowError), (float("-inf"), OverflowError), (float("nan"), ValueError)]
)
def test_python_matrix_nonfinite_integral_scorer(func, score, error):
    np = pytest.importorskip("numpy")

    def scorer(*args, **kwargs):
        return score

    with pytest.raises(error):
        func(["ab"], ["ac"], scorer=scorer, dtype=np.int32)


def _matcher_all(queries, choices, **kwargs):
    import numpy as np

    scorer = kwargs.pop("scorer")
    res1 = process_cpp.Matcher(choices, scorer=scorer).all(queries, **kwargs)
    res2 = process_py.Matcher(choices, scorer=scorer).all(queries, **kwargs)
    assert res1.dtype == res2.dtype
    assert np.array_equal(res1, res2)
    return res1


def _constant_scorer(score):
    def scorer(*args, **kwargs):
        return score

    return scorer


@pytest.mark.parametrize("func", [process.cdist, process.cpdist, _matcher_all])
@pytest.mark.parametrize(("scalar", "dtype", "multiplier"), [("int8", "int32", 2), ("uint8", "float64", 3)])
def test_matrix_narrow_scorer_multiplier(func, scalar, dtype, multiplier):
    np = pytest.importorskip("numpy")
    scorer = _constant_scorer(np.dtype(scalar).type(100))
    result = func(["a"], ["a"], scorer=scorer, dtype=dtype, score_multiplier=multiplier)
    assert result.item() == 100 * multiplier


@pytest.mark.parametrize("func", [process.cdist, process.cpdist, _matcher_all])
@pytest.mark.parametrize(
    ("scalar", "score", "dtype", "multiplier", "expected"),
    [
        ("float16", 0.1, "uint8", 255, 25),
        ("float32", 0.145, "uint8", 100, 14),
        ("float16", 100, "float64", 1000, 100000),
        ("float16", 100, "int32", 1000, 100000),
        ("float16", 1, "float64", 1e20, 1e20),
    ],
)
def test_matrix_narrow_float_scorer_multiplier(func, scalar, score, dtype, multiplier, expected):
    np = pytest.importorskip("numpy")
    scorer = _constant_scorer(np.dtype(scalar).type(score))
    result = func(["a"], ["a"], scorer=scorer, dtype=dtype, score_multiplier=multiplier)
    assert result.item() == expected


@pytest.mark.parametrize("func", [process.cdist, process.cpdist, _matcher_all])
@pytest.mark.parametrize(
    ("scalar", "score", "other_scalar", "other_score", "dtype", "multiplier", "expected"),
    [
        ("float16", 1, "float64", 2, "float64", 1e20, [1e20, 2e20]),
        ("float32", 0.145, "float64", 1e16, "int64", 100, [14, 10**18]),
        ("float16", 100, "int64", 2**57, "float64", 1000, [100000, 2**57 * 1000]),
    ],
)
def test_matrix_narrow_float_scorer_mixed_rows(
    func, scalar, score, other_scalar, other_score, dtype, multiplier, expected
):
    np = pytest.importorskip("numpy")
    other = other_score if other_scalar is None else np.dtype(other_scalar).type(other_score)
    scores = [np.dtype(scalar).type(score), other]

    def scorer(_query, choice, **kwargs):
        return scores[int(choice)]

    result = func(["a", "b"], ["0", "1"], scorer=scorer, dtype=dtype, score_multiplier=multiplier)
    assert np.array_equal(result, np.broadcast_to(expected, result.shape))


@pytest.mark.parametrize("func", [process.cdist, process.cpdist, _matcher_all])
@pytest.mark.parametrize(
    ("scorer", "dtype", "score_multiplier", "expected"),
    [
        # fuzz.ratio("abc", "abc") == 100
        (fuzz.ratio, "int8", 2.55, -1),
        (fuzz.ratio, "uint8", 3, 44),
        (fuzz.ratio, "uint8", -1, 156),
        (fuzz.ratio, "uint64", -1, 2**64 - 100),
        (Levenshtein.normalized_similarity, "int8", -255, 1),
        (_constant_scorer(300), "uint8", 1, 44),
        (_constant_scorer(300.5), "int8", 1, 45),
    ],
)
def test_matrix_integral_dtype_wraps_like_cpp(func, scorer, dtype, score_multiplier, expected):
    """
    Scores out of the range of an integer dtype wrap around like a C cast in the C++ implementation,
    for scorers with and without the RapidFuzz C-API
    """
    np = pytest.importorskip("numpy")
    result = func(["abc"], ["abc"], scorer=scorer, dtype=np.dtype(dtype), score_multiplier=score_multiplier)
    assert result.dtype == np.dtype(dtype)
    assert result.item() == expected


@pytest.mark.parametrize("func", [process.cdist, process.cpdist, _matcher_all])
@pytest.mark.parametrize(
    ("scorer", "score_multiplier", "expected"),
    [
        # Levenshtein.distance("abcd", "x") == 4 has the result type size_t
        (Levenshtein.distance, 2.55, 8),
        (Levenshtein.distance, 2.99, 8),
        (Levenshtein.distance, -0.5, 0),
        (Levenshtein.distance, True, 4),
        (Levenshtein_py.distance, 2.55, 8),
        # Levenshtein.normalized_distance("abcd", "x") == 1.0 has the result type double
        (Levenshtein.normalized_distance, 2.55, 2.55),
    ],
)
def test_matrix_multiplier_converted_to_result_type(func, scorer, score_multiplier, expected):
    """
    score_multiplier has the result type of the scorer. Multipliers of another type are converted to it
    like in the C++ implementation, so float multipliers are truncated for scorers with integer results
    """
    np = pytest.importorskip("numpy")
    result = func(["abcd"], ["x"], scorer=scorer, dtype=np.float64, score_multiplier=score_multiplier)
    assert result.item() == pytest.approx(expected)


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("method", ["cdist", "cpdist", "Matcher.all"])
@pytest.mark.parametrize("score_multiplier", [-1, 2**64])
def test_matrix_multiplier_out_of_range_for_result_type(module, method, score_multiplier):
    """the multiplier has to fit into size_t for Levenshtein.distance, like in the C++ implementation"""
    pytest.importorskip("numpy")
    kwargs = {"scorer": Levenshtein.distance, "score_multiplier": score_multiplier}
    if method == "Matcher.all":
        call = module.Matcher(["x"], scorer=kwargs.pop("scorer")).all
        args = (["abcd"],)
    else:
        call = getattr(module, method)
        args = (["abcd"], ["x"])
    with pytest.raises(OverflowError):
        call(*args, **kwargs)


def test_wrapped_integer_scorer_returning_floats():
    """
    functools.wraps copies the integer result type of the scorer, which may not hold the scores of the wrapper
    """
    from functools import wraps

    np = pytest.importorskip("numpy")

    @wraps(Levenshtein.distance)
    def edits_per_char(s1, s2, **kwargs):
        return Levenshtein.distance(s1, s2) / max(len(s1), len(s2))

    result = process.cdist(["abcd"], ["abcd", "abcx", "axyz"], scorer=edits_per_char, dtype=np.float64)
    assert result.tolist() == [[0, 0.25, 0.75]]


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("scorer", [fuzz.ratio, _constant_scorer(50)])
@pytest.mark.parametrize("dtype", ["bool", "float16", "longdouble", "complex64", "object", "S"])
def test_matrix_unsupported_dtype(module, scorer, dtype):
    """unsupported dtypes are rejected for scorers with and without the RapidFuzz C-API"""
    np = pytest.importorskip("numpy")
    dtype = np.dtype(dtype)
    if dtype == np.dtype("float64"):
        pytest.skip("longdouble is an alias of float64 on this platform (e.g. MSVC)")
    with pytest.raises(TypeError, match="unsupported dtype"):
        module.cdist(["a"], ["b"], scorer=scorer, dtype=dtype)
    with pytest.raises(TypeError, match="unsupported dtype"):
        module.cpdist(["a"], ["b"], scorer=scorer, dtype=dtype)
    with pytest.raises(TypeError, match="unsupported dtype"):
        module.Matcher(["b"], scorer=scorer).all(["a"], dtype=dtype)


class _FalseBoolProcessor:
    def __call__(self, value):
        return value.lower()

    def __bool__(self):
        return False


class _EmptyProcessor:
    def __call__(self, value):
        return value.lower()

    def __len__(self):
        return 0


class _NoTruthTestProcessor:
    def __call__(self, value):
        return value.lower()

    def __bool__(self):
        message = "processor truth value must not be tested"
        raise AssertionError(message)


@pytest.mark.parametrize("module", [process_py, process_cpp])
@pytest.mark.parametrize("method", ["cdist", "cpdist"])
@pytest.mark.parametrize("processor_type", [_FalseBoolProcessor, _EmptyProcessor, _NoTruthTestProcessor])
@pytest.mark.parametrize("custom_scorer", [False, True])
def test_pairwise_processor_truth_value(module, method, processor_type, custom_scorer):
    pytest.importorskip("numpy")

    def scorer(first, second, **kwargs):
        return fuzz.ratio(first, second, **kwargs)

    result = getattr(module, method)(
        ["A"], ["a"], processor=processor_type(), scorer=scorer if custom_scorer else fuzz.ratio
    )
    assert result.item() == 100


@pytest.mark.parametrize("module", [process_py, process_cpp])
@pytest.mark.parametrize("processor_type", [_FalseBoolProcessor, _EmptyProcessor, _NoTruthTestProcessor])
def test_cdist_symmetric_processor_truth_value(module, processor_type):
    np = pytest.importorskip("numpy")

    values = ["A", "a", None]
    result = module.cdist(values, values, processor=processor_type())
    np.testing.assert_array_equal(result, [[100, 100, 0], [100, 100, 0], [0, 0, 0]])


@pytest.mark.parametrize("module", [process_py, process_cpp])
@pytest.mark.parametrize("method", ["cdist", "cpdist"])
@pytest.mark.parametrize("processor", [None, str.lower])
@pytest.mark.parametrize("custom_scorer", [False, True])
def test_pairwise_processor_compatibility(module, method, processor, custom_scorer):
    pytest.importorskip("numpy")

    def scorer(first, second, **kwargs):
        return fuzz.ratio(first, second, **kwargs)

    result = getattr(module, method)(["A"], ["a"], processor=processor, scorer=scorer if custom_scorer else fuzz.ratio)
    assert result.item() == (100 if processor is str.lower else 0)


@pytest.mark.parametrize("module", [process_py, process_cpp])
@pytest.mark.parametrize("processor_type", [_FalseBoolProcessor, _EmptyProcessor, _NoTruthTestProcessor])
@pytest.mark.parametrize("mapping", [False, True])
def test_extract_processor_truth_value(module, processor_type, mapping):
    choices = {"x": "A", "y": "b"} if mapping else ["A", "b"]
    result = module.extract("a", choices, scorer=fuzz.ratio, processor=processor_type())
    assert result[0][:2] == ("A", 100)


@pytest.mark.parametrize("processor", [None, str.lower])
@pytest.mark.parametrize("mapping", [False, True])
def test_extract_processor_compatibility(processor, mapping):
    choices = {"x": "A", "y": "b"} if mapping else ["A", "b"]
    result = process_cpp.extract("a", choices, scorer=fuzz.ratio, processor=processor)
    assert result[0][:2] == ("A", 100 if processor is str.lower else 0)


def _ratio_without_capi(s1, s2, **kwargs):
    return fuzz.ratio(s1, s2, **kwargs)


def _random_strings(rng, count, max_len):
    return ["".join(rng.choices("abcD ,.", k=rng.randint(0, max_len))) for _ in range(count)]


@pytest.mark.parametrize(
    ("scorer", "scorer_kwargs"),
    [
        (fuzz.ratio, None),
        (fuzz.WRatio, None),
        (Levenshtein.normalized_similarity, None),
        (Levenshtein.distance, None),
        # not symmetric, so comparing the choices with themselves computes the full matrix
        (Levenshtein.distance, {"weights": (1, 2, 1)}),
        # scorer without C-API support
        (_ratio_without_capi, None),
    ],
)
@pytest.mark.parametrize("processor", [None, default_process])
@pytest.mark.parametrize("workers", [1, -1])
def test_matcher_all(scorer, scorer_kwargs, processor, workers):
    """
    Matcher.all has to give the same result as cdist, including when the object is reused
    and when the choices are compared with themselves
    """
    np = pytest.importorskip("numpy")
    rng = random.Random(2)
    choices = _random_strings(rng, 150, 70)
    queries = _random_strings(rng, 40, 70)
    if scorer not in {Levenshtein.distance}:
        choices[::13] = [None] * len(choices[::13])
        queries[1::7] = [None] * len(queries[1::7])

    kwargs = {"scorer": scorer, "processor": processor, "scorer_kwargs": scorer_kwargs}
    results = []
    for impl in (process_cpp, process_py):
        matcher = impl.Matcher(choices, scorer, processor=processor, scorer_kwargs=scorer_kwargs)
        assert len(matcher) == len(choices)

        res = matcher.all(queries, workers=workers)
        assert np.array_equal(res, impl.cdist(queries, choices, workers=workers, **kwargs))
        # the preprocessed choices are reused
        assert np.array_equal(
            matcher.all(queries[:5], workers=workers), impl.cdist(queries[:5], choices, workers=workers, **kwargs)
        )
        res_self = matcher.all(workers=workers)
        assert np.array_equal(res_self, impl.cdist(choices, choices, workers=workers, **kwargs))
        results.append((res, res_self))

    assert np.array_equal(results[0][0], results[1][0])
    assert np.array_equal(results[0][1], results[1][1])


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_all_arguments(impl):
    """
    score_cutoff, score_multiplier and dtype are applied the same way as in cdist
    """
    np = pytest.importorskip("numpy")
    rng = random.Random(3)
    choices = _random_strings(rng, 60, 20)
    queries = _random_strings(rng, 20, 20)

    for scorer, args in [
        (Levenshtein.distance, {"score_cutoff": 5, "dtype": np.int8}),
        (fuzz.ratio, {"score_cutoff": 50, "score_multiplier": 2, "dtype": np.uint8}),
        (fuzz.ratio, {"score_hint": 80, "dtype": np.float64}),
    ]:
        matcher = impl.Matcher(choices, scorer=scorer)
        res = matcher.all(queries, **args)
        expected = impl.cdist(queries, choices, scorer=scorer, **args)
        assert res.dtype == expected.dtype
        assert np.array_equal(res, expected)

        res = matcher.all(**args)
        expected = impl.cdist(choices, choices, scorer=scorer, **args)
        assert res.dtype == expected.dtype
        assert np.array_equal(res, expected)


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_mapping(impl):
    """
    for mappings the values are compared, like in extract
    """
    np = pytest.importorskip("numpy")
    choices = {"a": "apple", "b": "banana", "c": None}
    expected = impl.cdist(["appel", "banan"], list(choices.values()))
    assert np.array_equal(impl.Matcher(choices, fuzz.ratio).all(["appel", "banan"]), expected)

    pd = pytest.importorskip("pandas")
    series = pd.Series(["apple", "banana", None], index=[10, 20, 30])
    assert np.array_equal(impl.Matcher(series, fuzz.ratio).all(["appel", "banan"]), expected)


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_empty(impl):
    pytest.importorskip("numpy")
    assert impl.Matcher([], fuzz.ratio).all(["a", "b"]).shape == (2, 0)
    assert impl.Matcher([], fuzz.ratio).all().shape == (0, 0)
    assert impl.Matcher(["a", "b"], fuzz.ratio).all([]).shape == (0, 2)


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_requires_scorer(impl):
    """
    there is no default scorer, since cdist and extract use different defaults
    """
    with pytest.raises(TypeError):
        impl.Matcher(["a", "b"])
    assert len(impl.Matcher(["a", "b"], fuzz.ratio)) == 2


def _topk_reference(np, queries, choices, scorer, k, score_cutoff=None, exclude_self=False, scorer_kwargs=None):
    """top k computed from the full cdist matrix"""
    k = min(k, len(choices))
    matrix = process_cpp.cdist(queries, choices, scorer=scorer, dtype=np.float64, scorer_kwargs=scorer_kwargs)
    worst_score, optimal_score = process_py._get_scorer_flags_py(scorer, scorer_kwargs or {})
    higher_is_better = optimal_score > worst_score
    cutoff = worst_score if score_cutoff is None else score_cutoff

    # distances without an upper bound are padded with the maximum of the dtype
    padding = np.iinfo(np.uint64).max if worst_score == 2**63 - 1 else worst_score
    indices = []
    scores = []
    for i, query in enumerate(queries):
        row = []
        if query is not None:
            for j, choice in enumerate(choices):
                if choice is None or (exclude_self and i == j):
                    continue
                score = matrix[i, j]
                if (score >= cutoff) if higher_is_better else (score <= cutoff):
                    row.append((-score if higher_is_better else score, j))
        row.sort()
        row = row[:k]
        indices.append([j for _, j in row] + [-1] * (k - len(row)))
        scores.append([abs(s) if higher_is_better else s for s, _ in row] + [padding] * (k - len(row)))
    return indices, scores


@pytest.mark.parametrize(
    "scorer",
    [fuzz.ratio, fuzz.WRatio, Levenshtein.distance, Levenshtein.normalized_similarity, Levenshtein.similarity],
)
@pytest.mark.parametrize("k", [1, 3, 500])
@pytest.mark.parametrize("workers", [1, -1])
def test_matcher_topk(scorer, k, workers):
    """
    topk has to return the k best matches ordered by score and then by index in both implementations
    """
    np = pytest.importorskip("numpy")
    rng = random.Random(4)
    # few distinct strings, so there are many matches with the same score
    pool = _random_strings(rng, 40, 12)
    choices = [rng.choice(pool) for _ in range(300)]
    queries = [rng.choice(pool) for _ in range(30)]
    if scorer not in {Levenshtein.distance, Levenshtein.similarity}:
        choices[::11] = [None] * len(choices[::11])
        queries[2::9] = [None] * len(queries[2::9])

    exp_indices, exp_scores = _topk_reference(np, queries, choices, scorer, k)
    for impl in (process_cpp, process_py):
        res = impl.Matcher(choices, scorer).topk(queries, k, workers=workers)
        assert res.indices.shape == res.scores.shape == (len(queries), min(k, len(choices)))
        assert res.indices.tolist() == exp_indices
        assert np.array_equal(res.scores, np.array(exp_scores, dtype=res.scores.dtype))
        assert res.indices.dtype == np.int64


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_topk_score_cutoff_and_self(impl):
    np = pytest.importorskip("numpy")
    rng = random.Random(5)
    pool = _random_strings(rng, 20, 10)
    choices = [rng.choice(pool) for _ in range(200)]
    choices[7] = None

    for scorer, cutoff in [(fuzz.ratio, 70), (Levenshtein.distance, 2)]:
        strings = choices if scorer is fuzz.ratio else [x or "" for x in choices]
        matcher = impl.Matcher(strings, scorer)
        for exclude_self in (False, True):
            exp_indices, exp_scores = _topk_reference(
                np, strings, strings, scorer, 4, score_cutoff=cutoff, exclude_self=exclude_self
            )
            res = matcher.topk(k=4, score_cutoff=cutoff, exclude_self=exclude_self)
            assert res.indices.tolist() == exp_indices
            assert np.array_equal(res.scores, np.array(exp_scores, dtype=res.scores.dtype))

    with pytest.raises(ValueError, match="exclude_self"):
        impl.Matcher(choices, fuzz.ratio).topk(["a"], exclude_self=True)
    with pytest.raises(ValueError, match="k must be"):
        impl.Matcher(choices, fuzz.ratio).topk(["a"], k=-1)


@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize("workers", [1, 8])
def test_matcher_topk_split_columns(k, workers):
    """
    few queries with many choices split the columns of a row between multiple tiles, which share their
    cutoffs and are merged afterwards. Many equal scores check that ties are still ordered by index
    """
    np = pytest.importorskip("numpy")
    rng = random.Random(6)
    pool = _random_strings(rng, 50, 15)
    choices = [rng.choice(pool) for _ in range(20000)]
    queries = [rng.choice(pool) for _ in range(3)] + ["zzzzzzzz"]

    for scorer in (fuzz.ratio, Levenshtein.distance):
        exp_indices, exp_scores = _topk_reference(np, queries, choices, scorer, k)
        res = process_cpp.Matcher(choices, scorer).topk(queries, k, workers=workers)
        assert res.indices.tolist() == exp_indices
        assert np.array_equal(res.scores, np.array(exp_scores, dtype=res.scores.dtype))


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_topk_edge_cases(impl):
    np = pytest.importorskip("numpy")
    res = impl.Matcher(["a", "b"], fuzz.ratio).topk(["a"], k=0)
    assert res.indices.shape == res.scores.shape == (1, 0)

    res = impl.Matcher([], fuzz.ratio).topk(["a", None], k=2)
    assert res.indices.shape == res.scores.shape == (2, 0)
    assert res.scores.dtype == np.float64

    # there can not be more matches than choices, so k is limited to len(choices)
    res = impl.Matcher(["a", "b", None], fuzz.ratio).topk(["a", None], k=10**12)
    assert res.indices.tolist() == [[0, 1, -1], [-1, -1, -1]]
    assert res.scores.tolist() == [[100, 0, 0], [0, 0, 0]]

    res = impl.Matcher(["a", "b"], Levenshtein.distance).topk([], k=2)
    assert res.indices.shape == (0, 2)
    assert res.scores.dtype == np.uint64

    res = impl.Matcher(["a", "bcd"], Levenshtein.distance).topk(["a"], k=2, score_cutoff=1)
    assert res.indices.tolist() == [[0, -1]]
    assert res.scores.tolist() == [[0, np.iinfo(np.uint64).max]]
    assert impl.Matcher(["a"], Levenshtein.similarity).topk(["b"], k=1).scores.dtype == np.uint64


@pytest.mark.skipif(sys.maxsize > 2**32, reason="size_t has to be 32 bit wide")
def test_result_matrix_size_overflow():
    """
    a result matrix with more bytes than size_t can count is refused
    """
    pytest.importorskip("numpy")
    names = ["a"] * 2**15
    with pytest.raises(MemoryError):
        process_cpp.cdist(names, names)
    with pytest.raises(MemoryError):
        process_cpp.Matcher(names, fuzz.ratio).all()
    with pytest.raises(MemoryError):
        process_cpp.Matcher(names, fuzz.ratio).topk(k=len(names))


@pytest.mark.parametrize("impl", [process_cpp, process_py])
@pytest.mark.parametrize("processor", [None, default_process, str.upper])
def test_matcher_choices_and_keys(impl, processor):
    """
    choices and keys map the indices of topk back to the original choices, independent of the processor
    """
    pytest.importorskip("numpy")
    matcher = impl.Matcher(["Apple", "Banana"], fuzz.ratio, processor=processor)
    assert matcher.choices == ("Apple", "Banana")
    assert matcher.keys is None

    matcher = impl.Matcher({"x": "Apple", "y": "Banana"}, fuzz.ratio, processor=processor)
    assert matcher.choices == ("Apple", "Banana")
    assert matcher.keys == ("x", "y")
    res = matcher.topk(["banan"])
    assert matcher.choices[res.indices[0, 0]] == "Banana"
    assert matcher.keys[res.indices[0, 0]] == "y"


@pytest.mark.parametrize("impl", [process_cpp, process_py])
@pytest.mark.parametrize("queries", [None, ["apples", "bananas"]])
def test_matcher_topk_zero_skips_scoring(impl, queries):
    np = pytest.importorskip("numpy")

    def scorer(*_args, **_kwargs):
        pytest.fail("topk should not score matches when k is zero")

    matcher = impl.Matcher(["apple", "banana"], scorer)
    result = matcher.topk(queries, k=0)
    assert result.indices.shape == result.scores.shape == (2, 0)
    assert result.indices.dtype == np.int64
    assert result.scores.dtype == np.float64


def test_matcher_topk_python_scorer():
    """scorers without the C-API use the pure Python implementation"""
    np = pytest.importorskip("numpy")
    choices = ["apple", "apply", None, "banana"]
    res = process_cpp.Matcher(choices, _ratio_without_capi).topk(["appel", "banan"], k=2)
    exp = process_py.Matcher(choices, fuzz.ratio).topk(["appel", "banan"], k=2)
    assert res.indices.tolist() == exp.indices.tolist()
    assert np.array_equal(res.scores, exp.scores)


def _cdist_in_child(expected):
    import sys

    import numpy as np

    res = process_cpp.cdist(["abc", "abd", "xyz"] * 300, ["abc", "xyz"] * 300, workers=4)
    # report via exit code, since multiprocessing queues need to start a thread, which can be restricted
    sys.exit(0 if int(np.asarray(res).sum()) == expected else 2)


def _fork_with_shared_pool():
    import multiprocessing

    import numpy as np
    queries = ["abc", "abd", "xyz"] * 300
    choices = ["abc", "xyz"] * 300
    # create the pool in the parent
    expected = int(np.asarray(process_cpp.cdist(queries, choices, workers=4)).sum())

    ctx = multiprocessing.get_context("fork")
    child = ctx.Process(target=_cdist_in_child, args=(expected,))
    child.start()
    child.join(timeout=60)
    if child.is_alive():
        child.kill()
        pytest.fail("cdist hangs in a forked child")
    assert child.exitcode == 0


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_shared_pool_after_fork():
    """
    a forked child inherits the shared thread pool without its threads and has to create a new one
    instead of hanging
    """
    import multiprocessing

    pytest.importorskip("numpy")
    if "PYTEST_XDIST_WORKER" not in os.environ:
        _fork_with_shared_pool()
        return

    # pytest-xdist workers have threads of their own, which cause the multi-threaded warning on fork
    process = multiprocessing.get_context("spawn").Process(target=_fork_with_shared_pool)
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.kill()
        pytest.fail("forking with the shared pool hangs")
    assert process.exitcode == 0


def test_shared_pool_concurrent_calls():
    """multiple Python threads share the thread pool, which must not mix up their work"""
    import threading

    np = pytest.importorskip("numpy")
    rng = random.Random(8)
    choices = _random_strings(rng, 3000, 20)
    queries = [_random_strings(rng, 50, 20) for _ in range(8)]
    matcher = process_cpp.Matcher(choices, fuzz.ratio)
    expected = [(matcher.all(q), matcher.topk(q, 3).indices) for q in queries]

    results = [None] * len(queries)
    errors = []

    def run(i):
        try:
            for _ in range(5):
                res = (matcher.all(queries[i], workers=4), matcher.topk(queries[i], 3, workers=4).indices)
                assert np.array_equal(res[0], expected[i][0])
                assert np.array_equal(res[1], expected[i][1])
            results[i] = True
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(queries))]
    started = []
    try:
        for t in threads:
            t.start()
            started.append(t)
    except RuntimeError:
        # the environment limits the number of threads
        for t in started:
            t.join()
        pytest.skip("can not start enough Python threads")
    for t in started:
        t.join()
    assert not errors
    assert all(results)


@pytest.mark.parametrize("impl", [process_cpp, process_py])
@pytest.mark.parametrize("scorer", [fuzz.ratio, Levenshtein.distance, JaroWinkler.similarity, Hamming.distance])
@pytest.mark.parametrize("key", ["processor", "score_cutoff", "score_hint"])
def test_scorer_kwargs_reject_reserved_keys(impl, scorer, key):
    """keys that are handled by the process functions themselves can not be passed as scorer_kwargs"""
    kwargs = {key: None}
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        impl.extractOne("abc", ["abd"], scorer=scorer, scorer_kwargs=kwargs)
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        impl.extract("abc", ["abd"], scorer=scorer, scorer_kwargs=kwargs)
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        list(impl.extract_iter("abc", ["abd"], scorer=scorer, scorer_kwargs=kwargs))
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        impl.Matcher(["abd"], scorer, scorer_kwargs=kwargs)


@pytest.mark.parametrize("impl", [process_cpp, process_py])
@pytest.mark.parametrize("kwargs", [OrderedDict(weights=(1, 1, 2)), defaultdict(list, weights=(1, 1, 2))])
def test_scorer_kwargs_dict_subclass(impl, kwargs):
    """scorer_kwargs can be a dict subclass, even one whose copy() keeps the subclass type"""
    scorer = Levenshtein.distance
    assert impl.extractOne("abcd", ["abce"], scorer=scorer, scorer_kwargs=kwargs) == ("abce", 2, 0)
    assert impl.extract("abcd", ["abce"], scorer=scorer, scorer_kwargs=kwargs) == [("abce", 2, 0)]
    assert list(impl.extract_iter("abcd", ["abce"], scorer=scorer, scorer_kwargs=kwargs)) == [("abce", 2, 0)]

    pytest.importorskip("numpy")
    assert impl.cdist(["abcd"], ["abce"], scorer=scorer, scorer_kwargs=kwargs).tolist() == [[2]]
    assert impl.cpdist(["abcd"], ["abce"], scorer=scorer, scorer_kwargs=kwargs).tolist() == [2]
    assert impl.Matcher(["abce"], scorer, scorer_kwargs=kwargs).all(["abcd"]).tolist() == [[2]]


def test_custom_scorer_accepts_any_kwargs():
    def scorer(s1, s2, *, processor=None, score_cutoff=None, **kwargs):  # noqa: ARG001
        return 100 if processor is None else 50

    kwargs = {"processor": str.lower}
    assert process_py.extractOne("abc", ["abd"], scorer=scorer, scorer_kwargs=kwargs)[1] == 50


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_scorer_exception_in_workers(workers):
    """exceptions raised by the scorer keep their type and message, no matter which thread hits them"""
    pytest.importorskip("numpy")
    choices = ["abc"] * 5000 + ["ab"] + ["abc"] * 5000
    kwargs = {"scorer": Hamming.distance, "scorer_kwargs": {"pad": False}, "workers": workers}
    # which thread processes the invalid element is not deterministic
    for _ in range(20):
        with pytest.raises(ValueError, match="Sequences are not the same length"):
            process_cpp.extract("abc", choices, limit=None, **kwargs)
        with pytest.raises(ValueError, match="Sequences are not the same length"):
            process_cpp.cdist(["abc"], choices, **kwargs)


def test_more_workers_than_cores():
    """more workers than cores are capped to the number of cores"""
    np = pytest.importorskip("numpy")
    strings = _random_strings(random.Random(9), 2000, 20)
    expected = process_cpp.cdist(strings, strings, workers=1)
    workers = (os.cpu_count() or 1) * 2 + 1
    assert np.array_equal(process_cpp.cdist(strings, strings, workers=workers), expected)


def _within_reference(np, queries, choices, scorer, score_cutoff, exclude_self=False, scorer_kwargs=None):
    """matches of within computed from the full cdist matrix as (indptr, indices, scores)"""
    matrix = process_cpp.cdist(queries, choices, scorer=scorer, dtype=np.float64, scorer_kwargs=scorer_kwargs)
    worst_score, optimal_score = process_py._get_scorer_flags_py(scorer, scorer_kwargs or {})
    higher_is_better = optimal_score > worst_score

    indptr = [0]
    indices = []
    scores = []
    for i, query in enumerate(queries):
        if query is not None:
            for j, choice in enumerate(choices):
                if choice is None or (exclude_self and i == j):
                    continue
                score = matrix[i, j]
                if (score >= score_cutoff) if higher_is_better else (score <= score_cutoff):
                    indices.append(j)
                    scores.append(score)
        indptr.append(len(indices))
    return indptr, indices, scores


def _assert_within(np, res, expected, n_queries):
    indptr, indices, scores = expected
    assert res.indptr.dtype == res.indices.dtype == np.int64
    assert res.indptr.shape == (n_queries + 1,)
    assert res.indptr.tolist() == indptr
    assert res.indices.tolist() == indices
    assert np.array_equal(res.scores, np.array(scores, dtype=res.scores.dtype))


@pytest.mark.parametrize(
    ("scorer", "scorer_kwargs", "score_cutoff"),
    [
        (fuzz.ratio, None, 60),
        (fuzz.WRatio, None, 70),
        (Levenshtein.normalized_similarity, None, 0.5),
        (Levenshtein.distance, None, 3),
        # not symmetric, so comparing the choices with themselves scores all pairs
        (Levenshtein.distance, {"weights": (1, 2, 1)}, 4),
        # scorer without C-API support
        (_ratio_without_capi, None, 60),
    ],
)
@pytest.mark.parametrize("workers", [1, -1])
def test_matcher_within(scorer, scorer_kwargs, score_cutoff, workers):
    """
    within has to return all matches reaching score_cutoff ordered by index in both implementations,
    both for separate queries and when comparing the choices with themselves
    """
    np = pytest.importorskip("numpy")
    rng = random.Random(10)
    # few distinct strings, so there are many matches
    pool = _random_strings(rng, 40, 12)
    choices = [rng.choice(pool) for _ in range(300)]
    queries = [rng.choice(pool) for _ in range(30)]
    if scorer not in {Levenshtein.distance}:
        choices[::11] = [None] * len(choices[::11])
        queries[2::9] = [None] * len(queries[2::9])

    for impl in (process_cpp, process_py):
        matcher = impl.Matcher(choices, scorer, scorer_kwargs=scorer_kwargs)
        res = matcher.within(queries, score_cutoff=score_cutoff, workers=workers)
        _assert_within(np, res, _within_reference(np, queries, choices, scorer, score_cutoff, False, scorer_kwargs), 30)

        for exclude_self in (False, True):
            res = matcher.within(score_cutoff=score_cutoff, exclude_self=exclude_self, workers=workers)
            expected = _within_reference(np, choices, choices, scorer, score_cutoff, exclude_self, scorer_kwargs)
            _assert_within(np, res, expected, len(choices))


@pytest.mark.parametrize("workers", [1, 8])
def test_matcher_within_split_columns(workers):
    """few queries with many choices split the columns of a row between multiple tiles, which are merged"""
    np = pytest.importorskip("numpy")
    rng = random.Random(11)
    pool = _random_strings(rng, 50, 15)
    choices = [rng.choice(pool) for _ in range(20000)]
    queries = [rng.choice(pool) for _ in range(3)] + ["zzzzzzzz"]

    for scorer, cutoff in ((fuzz.ratio, 80), (Levenshtein.distance, 2)):
        res = process_cpp.Matcher(choices, scorer).within(queries, score_cutoff=cutoff, workers=workers)
        _assert_within(np, res, _within_reference(np, queries, choices, scorer, cutoff), len(queries))


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_within_edge_cases(impl):
    np = pytest.importorskip("numpy")
    res = impl.Matcher([], fuzz.ratio).within(["a", None], score_cutoff=50)
    assert res.indptr.tolist() == [0, 0, 0]
    assert res.indices.shape == res.scores.shape == (0,)
    assert res.scores.dtype == np.float64

    res = impl.Matcher(["a", "b"], Levenshtein.distance).within([], score_cutoff=1)
    assert res.indptr.tolist() == [0]
    assert res.scores.dtype == np.uint64

    res = impl.Matcher([], fuzz.ratio).within(score_cutoff=50)
    assert res.indptr.tolist() == [0]

    # None is never matched, even when the worst score is accepted
    res = impl.Matcher(["a", None, "b"], fuzz.ratio).within(["a", None], score_cutoff=0)
    assert res.indptr.tolist() == [0, 2, 2]
    assert res.indices.tolist() == [0, 2]
    assert res.scores.tolist() == [100, 0]

    res = impl.Matcher(["abc", "abd", "xyz"], Levenshtein.distance).within(score_cutoff=1, exclude_self=True)
    assert res.indptr.tolist() == [0, 1, 2, 2]
    assert res.indices.tolist() == [1, 0]
    assert res.scores.tolist() == [1, 1]

    with pytest.raises(TypeError):
        impl.Matcher(["a"], fuzz.ratio).within(["a"])
    with pytest.raises(ValueError, match="exclude_self"):
        impl.Matcher(["a"], fuzz.ratio).within(["a"], score_cutoff=50, exclude_self=True)


def test_matcher_within_scipy():
    """the result can be used to construct a scipy sparse array"""
    np = pytest.importorskip("numpy")
    sparse = pytest.importorskip("scipy.sparse")
    matcher = process_cpp.Matcher(["apple", "apples", "banana"], fuzz.ratio)
    queries = ["apple", "bananas"]
    res = matcher.within(queries, score_cutoff=80)
    array = sparse.csr_array((res.scores, res.indices, res.indptr), shape=(len(queries), len(matcher)))
    dense = matcher.all(queries, dtype=np.float64)
    assert np.array_equal(array.toarray(), np.where(dense >= 80, dense, 0))


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_result_helpers(impl):
    """the results unpack like tuples and WithinResult gives access to the matches of each query"""
    np = pytest.importorskip("numpy")
    matcher = impl.Matcher(["apple", "apples", "banana", "appel"], fuzz.ratio)
    queries = ["apple", "zzz", "banan"]

    indices, scores = matcher.topk(queries, k=2)
    assert indices.shape == scores.shape == (3, 2)

    res = matcher.within(queries, score_cutoff=80)
    indptr, indices, scores = res
    assert indptr is res.indptr
    assert indices is res.indices
    assert scores is res.scores
    assert res.indptr.tolist() == [0, 3, 3, 4]

    match_indices, match_scores = res.matches(0)
    assert match_indices.tolist() == [0, 1, 3]
    assert np.array_equal(match_scores, res.scores[:3])
    assert res.matches(1)[0].tolist() == []
    assert res.matches(-1)[0].tolist() == [2]
    with pytest.raises(IndexError):
        res.matches(3)
    with pytest.raises(IndexError):
        res.matches(-4)

    assert res.query_indices.tolist() == [0, 0, 0, 2]
    assert res.query_indices.dtype == np.int64
    triples = [(int(q), int(c)) for q, c, _ in zip(res.query_indices, res.indices, res.scores, strict=True)]
    assert triples == [(0, 0), (0, 1), (0, 3), (2, 2)]
    assert impl.Matcher([], fuzz.ratio).within([], score_cutoff=0).query_indices.tolist() == []
    assert repr(res).startswith("WithinResult(indptr=")


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_within_result_matches_numpy_index(impl):
    """a numpy integer index returns the row of the equal int, also at the limits of a narrow dtype"""
    np = pytest.importorskip("numpy")
    res = impl.Matcher([f"name {i}" for i in range(300)], fuzz.ratio).within(score_cutoff=100)

    assert res.matches(np.int8(127))[0].tolist() == [127]
    assert res.matches(np.uint8(255))[0].tolist() == [255]
    assert res.matches(np.int8(-1))[0].tolist() == [299]
    with pytest.raises(TypeError):
        res.matches(1.0)


def _best_reference(np, queries, choices, scorer, score_cutoff=None, exclude_self=False, scorer_kwargs=None):
    """matches of best computed from the full cdist matrix as (indptr, indices, scores)"""
    matrix = process_cpp.cdist(queries, choices, scorer=scorer, dtype=np.float64, scorer_kwargs=scorer_kwargs)
    worst_score, optimal_score = process_py._get_scorer_flags_py(scorer, scorer_kwargs or {})
    higher_is_better = optimal_score > worst_score
    cutoff = worst_score if score_cutoff is None else score_cutoff

    indptr = [0]
    indices = []
    scores = []
    for i, query in enumerate(queries):
        if query is not None:
            row = [
                (matrix[i, j], j)
                for j, choice in enumerate(choices)
                if choice is not None
                and not (exclude_self and i == j)
                and ((matrix[i, j] >= cutoff) if higher_is_better else (matrix[i, j] <= cutoff))
            ]
            if row:
                best_score = max(s for s, _ in row) if higher_is_better else min(s for s, _ in row)
                matches = [j for s, j in row if s == best_score]
                indices.extend(matches)
                scores.extend([best_score] * len(matches))
        indptr.append(len(indices))
    return indptr, indices, scores


@pytest.mark.parametrize(
    ("scorer", "scorer_kwargs", "score_cutoff"),
    [
        (fuzz.ratio, None, None),
        (fuzz.ratio, None, 60),
        (fuzz.WRatio, None, None),
        (Levenshtein.normalized_similarity, None, 0.5),
        (Levenshtein.distance, None, None),
        (Levenshtein.distance, None, 2),
        (Levenshtein.distance, {"weights": (1, 2, 1)}, None),
        (_ratio_without_capi, None, None),
    ],
)
@pytest.mark.parametrize("workers", [1, -1])
def test_matcher_best(scorer, scorer_kwargs, score_cutoff, workers):
    """
    best has to return all matches with the best score ordered by index in both implementations,
    both for separate queries and when comparing the choices with themselves
    """
    np = pytest.importorskip("numpy")
    rng = random.Random(13)
    # few distinct strings, so many matches share the best score
    pool = _random_strings(rng, 40, 12)
    choices = [rng.choice(pool) for _ in range(300)]
    queries = [rng.choice(pool) for _ in range(30)] + ["zzzzzzzzzzzzzzzzzz"]
    if scorer not in {Levenshtein.distance}:
        choices[::11] = [None] * len(choices[::11])
        queries[2::9] = [None] * len(queries[2::9])

    for impl in (process_cpp, process_py):
        matcher = impl.Matcher(choices, scorer, scorer_kwargs=scorer_kwargs)
        res = matcher.best(queries, score_cutoff=score_cutoff, workers=workers)
        expected = _best_reference(np, queries, choices, scorer, score_cutoff, False, scorer_kwargs)
        _assert_within(np, res, expected, len(queries))

        for exclude_self in (False, True):
            res = matcher.best(score_cutoff=score_cutoff, exclude_self=exclude_self, workers=workers)
            expected = _best_reference(np, choices, choices, scorer, score_cutoff, exclude_self, scorer_kwargs)
            _assert_within(np, res, expected, len(choices))


@pytest.mark.parametrize("workers", [1, 8])
def test_matcher_best_split_columns(workers):
    """
    few queries with many choices split the columns of a row between multiple tiles, which share their best
    scores and are merged afterwards
    """
    np = pytest.importorskip("numpy")
    rng = random.Random(14)
    pool = _random_strings(rng, 50, 15)
    choices = [rng.choice(pool) for _ in range(20000)]
    queries = [rng.choice(pool) for _ in range(3)] + ["zzzzzzzz"]

    for scorer in (fuzz.ratio, Levenshtein.distance):
        res = process_cpp.Matcher(choices, scorer).best(queries, workers=workers)
        _assert_within(np, res, _best_reference(np, queries, choices, scorer), len(queries))


@pytest.mark.parametrize(
    ("scorer", "scorer_kwargs", "score_cutoff"),
    [
        (fuzz.ratio, None, 80),
        (fuzz.QRatio, None, 70),
        (Levenshtein.distance, None, 2),
        (Levenshtein.distance, {"weights": (1, 3, 2)}, 4),
        (Levenshtein.similarity, {"weights": (3, 1, 1)}, 30),
        (Levenshtein.normalized_distance, {"weights": (2, 1, 3)}, 0.2),
        (Indel.normalized_similarity, None, 0.8),
        (LCSseq.distance, None, 3),
        (OSA.similarity, None, 20),
        (DamerauLevenshtein.normalized_distance, None, 0.15),
        (Jaro.similarity, None, 0.9),
        (JaroWinkler.distance, {"prefix_weight": 0.2}, 0.05),
        (Prefix.similarity, None, 6),
        (Postfix.normalized_similarity, None, 0.5),
    ],
)
def test_matcher_length_bound(scorer, scorer_kwargs, score_cutoff):
    """
    Scorers with SIMD support skip choices whose length can not reach the cutoff. The results have to match
    the reference results, which score every pair, for queries of all lengths, both with a fixed cutoff
    (within) and with a cutoff that gets stricter while searching (best and topk)
    """
    np = pytest.importorskip("numpy")
    rng = random.Random(17)
    # lengths covering the simd lane widths and strings too long for simd
    lengths = [*range(12), 15, 16, 17, 31, 32, 33, 40, 63, 64, 65, 90]
    pool = ["".join(rng.choices("abc", k=rng.choice(lengths))) for _ in range(150)]
    choices = pool + [s[: len(s) // 2] + "a" + s[len(s) // 2 :] for s in pool[:50]]
    queries = [*pool[::3], *(s[1:] for s in pool[1::7])]

    matcher = process_cpp.Matcher(choices, scorer, scorer_kwargs=scorer_kwargs)
    for workers in (1, 4):
        res = matcher.within(queries, score_cutoff=score_cutoff, workers=workers)
        expected = _within_reference(np, queries, choices, scorer, score_cutoff, False, scorer_kwargs)
        _assert_within(np, res, expected, len(queries))

        for cutoff in (None, score_cutoff):
            res = matcher.best(queries, score_cutoff=cutoff, workers=workers)
            expected = _best_reference(np, queries, choices, scorer, cutoff, False, scorer_kwargs)
            _assert_within(np, res, expected, len(queries))

            res = matcher.topk(queries, k=3, score_cutoff=cutoff, workers=workers)
            exp_indices, exp_scores = _topk_reference(np, queries, choices, scorer, 3, cutoff, False, scorer_kwargs)
            assert res.indices.tolist() == exp_indices
            assert np.array_equal(res.scores, np.array(exp_scores, dtype=res.scores.dtype))

        res = matcher.within(score_cutoff=score_cutoff, exclude_self=True, workers=workers)
        expected = _within_reference(np, choices, choices, scorer, score_cutoff, True, scorer_kwargs)
        _assert_within(np, res, expected, len(choices))


@pytest.mark.parametrize(
    ("scorer", "scorer_kwargs"),
    [
        (fuzz.ratio, None),
        (Levenshtein.normalized_similarity, {"weights": (1, 3, 2)}),
        (Indel.normalized_distance, None),
        (OSA.distance, None),
        (LCSseq.similarity, None),
        (Jaro.similarity, None),
        (Jaro.normalized_distance, None),
        (JaroWinkler.similarity, {"prefix_weight": 0.25}),
        (JaroWinkler.distance, {"prefix_weight": 0.2}),
    ],
)
def test_cdist_length_skip_at_cutoff(scorer, scorer_kwargs):
    """
    Strings of a single repeated character reach the best score their lengths allow, which is the bound the
    length skip compares with the cutoff. With a cutoff exactly at such a score, no string reaching it may be
    skipped because the bound was rounded differently than the score
    """
    np = pytest.importorskip("numpy")
    scorer_kwargs = scorer_kwargs or {}
    queries = ["a" * n for n in range(41)]
    choices = ["a" * n for n in range(71)]
    scores = {scorer(q, c, **scorer_kwargs) for q in queries for c in choices}
    for cutoff in random.Random(5).sample(sorted(scores), min(len(scores), 25)):
        expected = [[scorer(q, c, score_cutoff=cutoff, **scorer_kwargs) for c in choices] for q in queries]
        res = process_cpp.cdist(
            queries, choices, scorer=scorer, scorer_kwargs=scorer_kwargs, score_cutoff=cutoff, dtype=np.float64
        )
        assert np.array_equal(res, np.array(expected, dtype=np.float64))


@pytest.mark.parametrize("impl", [process_cpp, process_py])
@pytest.mark.parametrize("processor", [None, default_process, str.lower])
@pytest.mark.parametrize("missing", [None, float("nan")])
def test_matcher_none_integer_scorers(impl, processor, missing):
    """
    None is never matched by scorers returning integers either, which have no worst score for it
    """
    np = pytest.importorskip("numpy")
    worst = np.iinfo(np.uint64).max
    choices = ["apple", missing, "apply"]
    queries = ["apple", missing]

    matcher = impl.Matcher(choices, Levenshtein.distance, processor=processor)
    res = matcher.topk(queries, k=3)
    assert res.indices.tolist() == [[0, 2, -1], [-1, -1, -1]]
    assert res.scores.tolist() == [[0, 1, worst], [worst, worst, worst]]
    assert matcher.topk(exclude_self=True).indices.tolist() == [[2], [-1], [0]]

    res = matcher.within(queries, score_cutoff=10)
    assert res.indptr.tolist() == [0, 2, 2]
    assert res.indices.tolist() == [0, 2]
    assert res.scores.tolist() == [0, 1]
    assert matcher.within(score_cutoff=10, exclude_self=True).indptr.tolist() == [0, 1, 1, 2]

    res = matcher.best(queries)
    assert res.indptr.tolist() == [0, 1, 1]
    assert res.indices.tolist() == [0]
    assert matcher.best(exclude_self=True).indices.tolist() == [2, 0]

    res = impl.Matcher(choices, Levenshtein.similarity, processor=processor).topk(queries, k=3)
    assert res.indices.tolist() == [[0, 2, -1], [-1, -1, -1]]
    assert res.scores.tolist() == [[5, 4, 0], [0, 0, 0]]

    # a matrix has no place for a missing score
    with pytest.raises((TypeError, ValueError)):
        matcher.all(["apple"])
    with pytest.raises((TypeError, ValueError)):
        matcher.all()
    with pytest.raises((TypeError, ValueError)):
        impl.Matcher(["apple"], Levenshtein.distance, processor=processor).all([missing])


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_matcher_best_edge_cases(impl):
    np = pytest.importorskip("numpy")
    res = impl.Matcher([], fuzz.ratio).best(["a", None])
    assert res.indptr.tolist() == [0, 0, 0]
    assert res.scores.dtype == np.float64

    matcher = impl.Matcher(["apple", "apple", None, "apples"], fuzz.ratio)
    res = matcher.best(["apple", None, "xyz"])
    assert res.indptr.tolist() == [0, 2, 2, 5]
    assert res.indices.tolist() == [0, 1, 0, 1, 3]
    assert res.scores.tolist() == [100, 100, 0, 0, 0]

    # no match reaches the cutoff
    res = matcher.best(["xyz"], score_cutoff=50)
    assert res.indptr.tolist() == [0, 0]

    res = matcher.best(exclude_self=True)
    assert res.indptr.tolist() == [0, 1, 2, 2, 4]
    assert res.indices.tolist() == [1, 0, 0, 1]

    res = impl.Matcher(["abc", "abd"], Levenshtein.distance).best(["abx"])
    assert res.indices.tolist() == [0, 1]
    assert res.scores.dtype == np.uint64

    with pytest.raises(ValueError, match="exclude_self"):
        matcher.best(["a"], exclude_self=True)


def _integer_argument_calls():
    choices = ["abcd", "abxy", "abcf"]
    return {
        "extractOne workers": lambda m, v: m.extractOne("abcd", choices, workers=v),
        "extract workers": lambda m, v: m.extract("abcd", choices, workers=v),
        "extract limit": lambda m, v: m.extract("abcd", choices, limit=v),
        "cdist workers": lambda m, v: m.cdist(choices, choices, workers=v),
        "cpdist workers": lambda m, v: m.cpdist(choices, choices, workers=v),
        "Matcher.all workers": lambda m, v: m.Matcher(choices, scorer=fuzz.ratio).all(workers=v),
        "Matcher.topk workers": lambda m, v: m.Matcher(choices, scorer=fuzz.ratio).topk(workers=v),
        "Matcher.topk k": lambda m, v: m.Matcher(choices, scorer=fuzz.ratio).topk(k=v),
        "Matcher.within workers": lambda m, v: m.Matcher(choices, scorer=fuzz.ratio).within(score_cutoff=50, workers=v),
        "Matcher.best workers": lambda m, v: m.Matcher(choices, scorer=fuzz.ratio).best(workers=v),
    }


@pytest.mark.parametrize("call", list(_integer_argument_calls()))
@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("value", [1.1, 2.0])
def test_non_integer_arguments(call, module, value):
    pytest.importorskip("numpy")
    with pytest.raises(TypeError):
        _integer_argument_calls()[call](module, value)


@pytest.mark.parametrize("call", list(_integer_argument_calls()))
@pytest.mark.parametrize("module", [process_cpp, process_py])
def test_integer_like_arguments(call, module):
    np = pytest.importorskip("numpy")
    func = _integer_argument_calls()[call]
    assert _to_comparable(func(module, np.int64(2))) == _to_comparable(func(module, 2))


def _to_comparable(value):
    if hasattr(value, "toarray"):
        return value.toarray().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "_asdict"):
        return {key: _to_comparable(item) for key, item in value._asdict().items()}
    if hasattr(value, "__slots__"):
        return {key: _to_comparable(getattr(value, key)) for key in value.__slots__}
    if isinstance(value, (list, tuple)):
        return [_to_comparable(item) for item in value]
    return value


@pytest.mark.parametrize("func", [process.cdist, process.cpdist, _matcher_all])
@pytest.mark.parametrize(
    ("make_score", "dtype", "multiplier", "expected"),
    [
        (lambda: __import__("decimal").Decimal("0.1"), "uint8", 255, 26),
        (lambda: __import__("fractions").Fraction(1, 10), "uint8", 255, 26),
        (lambda: __import__("fractions").Fraction(1, 2), "float64", 1000, 500.0),
    ],
)
def test_matrix_non_builtin_number_scores(func, make_score, dtype, multiplier, expected):
    pytest.importorskip("numpy")
    score = make_score()
    result = func(["a"], ["a"], scorer=_constant_scorer(score), dtype=dtype, score_multiplier=multiplier)
    assert result.item() == expected


def _call_cdist(module, queries, choices, **kwargs):
    return module.cdist(queries, choices, **kwargs)


def _call_matcher_all(module, queries, choices, **kwargs):
    scorer = kwargs.pop("scorer", fuzz.ratio)
    # Matcher.all compares the choices with themselves when no queries are given
    return module.Matcher(choices, scorer=scorer).all(None if queries is choices else queries, **kwargs)


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("func", [_call_cdist, _call_matcher_all])
@pytest.mark.parametrize("scorer", [fuzz.ratio, fuzz.partial_ratio, Levenshtein.distance, _constant_scorer(50)])
@pytest.mark.parametrize("shape", ["square", "self", "one_choice", "few_choices", "one_query"])
def test_matrix_out(module, func, scorer, shape):
    """out receives the same result as without it. Narrow shapes use a transposed computation in cpp"""
    np = pytest.importorskip("numpy")
    queries = ["", "a", "abc", "abcd", "xyz", "kitten", "sitting", "abcdefghijkl"] * 3
    choices = {
        "square": queries[::-1],
        "self": queries,
        "one_choice": queries[:1],
        "few_choices": queries[:3],
        "one_query": queries[:1],
    }[shape]
    if shape == "one_query":
        queries, choices = choices, queries

    expected = module.cdist(queries, choices, scorer=scorer)
    out = np.full(expected.shape, 7, dtype=expected.dtype)
    res = func(module, queries, choices, scorer=scorer, out=out, workers=2)
    assert res is out
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("func", [_call_cdist, _call_matcher_all])
def test_matrix_out_buffers(module, func, tmp_path):
    """numpy.memmap and other buffers than numpy arrays work"""
    np = pytest.importorskip("numpy")
    queries = ["", "a", "abc", "abcd", "xyz", "kitten", "sitting", "abcdefghijkl"] * 3
    expected = module.cdist(queries, queries[:5], dtype=np.float64)

    path = tmp_path / "result.dat"
    out = np.memmap(path, dtype=np.float64, mode="w+", shape=expected.shape)
    assert func(module, queries, queries[:5], out=out) is out
    out.flush()
    np.testing.assert_array_equal(np.memmap(path, dtype=np.float64, mode="r", shape=expected.shape), expected)

    buffer = bytearray(4)
    res = func(module, ["a", "b"], ["a", "c"], out=memoryview(buffer).cast("B", (2, 2)))
    assert list(buffer) == [100, 0, 0, 0]
    # the returned array is a view of the buffer
    assert np.shares_memory(res, np.frombuffer(buffer, dtype=np.uint8))


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("func", [_call_cdist, _call_matcher_all])
@pytest.mark.parametrize("scorer", [fuzz.ratio, _constant_scorer(50)])
@pytest.mark.parametrize("self_comparison", [True, False])
@pytest.mark.parametrize(
    "make_out",
    [
        lambda np: np.full((3, 3), 7.0).view(np.matrix),
        lambda np: np.ma.array(np.full((3, 3), 7.0), mask=np.eye(3, dtype=bool)),
        lambda np: np.ma.array(np.full((3, 3), 7.0), mask=np.eye(3, dtype=bool), hard_mask=True),
    ],
)
def test_matrix_out_subclass(module, func, scorer, self_comparison, make_out):
    np = pytest.importorskip("numpy")
    queries = ["new york", "new york city", "boston"]
    choices = queries if self_comparison else queries[::-1]
    expected = module.cdist(queries, choices, scorer=scorer, dtype=np.float64)

    out = make_out(np)
    mask = np.ma.getmaskarray(out).copy()
    assert func(module, queries, choices, scorer=scorer, out=out) is out
    np.testing.assert_array_equal(np.asarray(out), expected)
    np.testing.assert_array_equal(np.ma.getmaskarray(out), mask)


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("func", [_call_cdist, _call_matcher_all])
def test_matrix_out_byte_order(module, func):
    """ctypes spells the native byte order in its format (e.g. "<f"), other byte orders are unsupported"""
    np = pytest.importorskip("numpy")
    ctypes = pytest.importorskip("ctypes")
    expected = module.cdist(["a", "b", "c"], ["a", "c"])

    out = ((ctypes.c_float * 2) * 3)()
    func(module, ["a", "b", "c"], ["a", "c"], out=out)
    np.testing.assert_array_equal(np.asarray(out), expected)

    swapped = np.zeros((3, 2), dtype=np.dtype("f4").newbyteorder())
    with pytest.raises(TypeError, match="unsupported dtype"):
        func(module, ["a", "b", "c"], ["a", "c"], out=swapped)
    assert not swapped.any()


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("func", [_call_cdist, _call_matcher_all])
@pytest.mark.parametrize("scorer", [fuzz.ratio, _constant_scorer(50)])
def test_matrix_out_dtype(module, func, scorer):
    """the dtype is taken from out, and has to match dtype when both are given"""
    np = pytest.importorskip("numpy")
    out = np.zeros((2, 2), dtype=np.uint8)
    func(module, ["a", "b"], ["a", "c"], scorer=scorer, score_multiplier=2, out=out)
    func(module, ["a", "b"], ["a", "c"], scorer=scorer, score_multiplier=2, dtype="uint8", out=out)

    out[:] = 7
    with pytest.raises(ValueError, match="does not match the dtype of out"):
        func(module, ["a", "b"], ["a", "c"], scorer=scorer, dtype=np.float32, out=out)
    assert (out == 7).all()


def _readonly(array):
    array.flags.writeable = False
    return array


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("func", [_call_cdist, _call_matcher_all])
@pytest.mark.parametrize(
    ("make_out", "error", "match"),
    [
        (lambda np: np.full((3, 3), 7, "f4"), ValueError, "out has shape"),
        (lambda np: np.full((2, 3), 7, "f4"), ValueError, "out has shape"),
        (lambda np: np.full(6, 7, "f4"), ValueError, "2-dimensional"),
        (lambda np: _readonly(np.full((3, 2), 7, "f4")), ValueError, "writable"),
        (lambda np: np.full((3, 4), 7, "f4")[:, ::2], ValueError, "C-contiguous"),
        (lambda np: np.full((2, 3), 7, "f4").T, ValueError, "C-contiguous"),
        (lambda np: np.full((3, 2), 7, "f2"), TypeError, "unsupported dtype"),
        (lambda _: [[0.0, 0.0]] * 3, TypeError, "buffer protocol"),
    ],
)
def test_matrix_out_invalid(module, func, make_out, error, match):
    """an invalid out raises before anything is written"""
    np = pytest.importorskip("numpy")
    out = make_out(np)
    with pytest.raises(error, match=match):
        func(module, ["a", "b", "c"], ["a", "b"], out=out)
    if isinstance(out, np.ndarray):
        assert (out == 7).all()


def test_matrix_out_unsupported_element_keeps_out():
    """the cpp implementation preprocesses all strings first, so an unsupported element leaves out untouched"""
    np = pytest.importorskip("numpy")
    out = np.full((2, 1), 7, dtype=np.float32)
    with pytest.raises((TypeError, ValueError)):
        process_cpp.cdist(["a", 1], ["b"], out=out)
    assert (out == 7).all()


@pytest.mark.parametrize("module", [process_cpp, process_py])
def test_matrix_none_with_integer_scorer(module):
    """None has no worst score for integer scorers, so cdist/cpdist/Matcher.all reject it like the cpp implementation"""
    np = pytest.importorskip("numpy")
    out = np.full((2, 2), 7, dtype=np.uint32)
    with pytest.raises(ValueError, match="passed unsupported element None"):
        module.cdist(["hello", None], ["hello", "world"], scorer=Levenshtein.distance, out=out)
    assert (out == 7).all()
    with pytest.raises(ValueError, match="passed unsupported element None"):
        module.cpdist([None], ["hello"], scorer=Levenshtein.distance)
    with pytest.raises(ValueError, match="passed unsupported element None"):
        module.Matcher(["hello", None], Levenshtein.distance).all()
    # normalized scorers assign the worst score to None instead
    assert module.cdist([None], ["hello"], scorer=Levenshtein.normalized_distance).tolist() == [[1.0]]


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("processor", [None, default_process, str.lower])
def test_iterators(module, processor):
    pytest.importorskip("numpy")
    queries = ["new york", "boston"] * 1000
    choices = ["new york mets", "boston red sox"] * 1000
    kwargs = {"processor": processor, "workers": 2}

    def gen(values):
        return (value for value in values)

    expected = module.cpdist(queries, choices, **kwargs)
    assert (module.cpdist(gen(queries), gen(choices), **kwargs) == expected).all()

    expected = module.cdist(queries[:4], choices[:4], **kwargs)
    assert (module.cdist(gen(queries[:4]), gen(choices[:4]), **kwargs) == expected).all()

    matcher = module.Matcher(choices[:4], fuzz.ratio, processor=processor)
    assert (matcher.all(gen(queries)) == matcher.all(queries)).all()
    for result, expected in zip(matcher.topk(gen(queries), 2), matcher.topk(queries, 2), strict=True):
        assert (result == expected).all()
    assert (matcher.best(gen(queries)).indices == matcher.best(queries).indices).all()
    result = matcher.within(gen(queries), score_cutoff=50)
    assert (result.indices == matcher.within(queries, score_cutoff=50).indices).all()


@pytest.mark.parametrize("module", [process_cpp, process_py])
@pytest.mark.parametrize("scorer", [fuzz.ratio, fuzz.partial_token_ratio, lambda s1, s2, **_: len(s1) * 10 + len(s2)])
def test_same_iterator_as_queries_and_choices(module, scorer):
    pytest.importorskip("numpy")
    strings = ["a", "bb", "abc"]

    values = iter(strings)
    assert (
        module.cdist(values, values, scorer=scorer).tolist() == module.cdist(strings, strings, scorer=scorer).tolist()
    )

    values = iter(strings)
    assert (
        module.cpdist(values, values, scorer=scorer).tolist() == module.cpdist(strings, strings, scorer=scorer).tolist()
    )


def _none_processor(s):
    return None if s == "skip" else s


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_processor_returning_none(impl):
    choices = ["skip", "abcd", None]
    assert list(impl.extract_iter("abcd", choices, processor=_none_processor)) == [("abcd", 100, 1)]
    assert list(impl.extract_iter("abcd", dict(enumerate(choices)), processor=_none_processor)) == [("abcd", 100, 1)]
    assert impl.extractOne("abcd", choices, processor=_none_processor) == ("abcd", 100, 1)
    assert impl.extract("abcd", choices, processor=_none_processor, limit=None) == [("abcd", 100, 1)]

    assert list(impl.extract_iter("skip", choices, processor=_none_processor)) == []
    assert impl.extractOne("skip", choices, processor=_none_processor) is None
    assert impl.extract("skip", choices, processor=_none_processor) == []

    pytest.importorskip("numpy")
    queries = ["skip", "abcd"]
    assert impl.cdist(queries, choices, processor=_none_processor, scorer=fuzz.ratio).tolist() == [
        [0, 0, 0],
        [0, 100, 0],
    ]
    assert impl.cpdist(queries, choices[:2], processor=_none_processor, scorer=fuzz.ratio).tolist() == [0, 100]

    matcher = impl.Matcher(choices, fuzz.ratio, processor=_none_processor)
    assert matcher.all(queries).tolist() == [[0, 0, 0], [0, 100, 0]]
    assert matcher.topk(queries, k=3).indices.tolist() == [[-1, -1, -1], [1, -1, -1]]
    assert list(matcher.within(queries, score_cutoff=0).indices) == [1]
    assert list(matcher.best(queries).indices) == [1]


@pytest.mark.parametrize("impl", [process_cpp, process_py])
def test_processor_returning_none_integer_scorer(impl):
    """None is never matched by scorers without a worst score for it either"""
    choices = ["skip", "abcd"]
    scorer = Levenshtein.distance
    assert impl.extractOne("abcd", choices, scorer=scorer, processor=_none_processor) == ("abcd", 0, 1)

    pytest.importorskip("numpy")
    matcher = impl.Matcher(choices, scorer, processor=_none_processor)
    assert matcher.best(["skip", "abcd"]).indices.tolist() == [1]


def test_deque_and_reordered_sequence():
    class Labeled(list):
        def __getitem__(self, key):
            return super().__getitem__(len(self) - 1 - key)

    assert Levenshtein.distance(Labeled([1, 2, 3]), [1, 2, 3]) == 0

    pytest.importorskip("numpy")
    for impl in (process_cpp, process_py):
        assert impl.cdist([deque("abc")], ["abc"], scorer=Levenshtein.distance)[0, 0] == 0

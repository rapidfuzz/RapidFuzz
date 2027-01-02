from __future__ import annotations

import ctypes
import functools
import warnings
from array import array

import pytest

from rapidfuzz import fuzz, process, process_py
from rapidfuzz._native_scorer import (
    SCORER_STRUCT_VERSION,
    RF_Error,
    RF_Kwargs,
    RF_Scorer,
    RF_ScorerFlags,
    RF_String,
)
from rapidfuzz._utils import get_scorer_flags_py
from rapidfuzz.distance import Indel, Levenshtein

process_cpp = pytest.importorskip("rapidfuzz.process_cpp", reason="requires the C++ implementation")
IMPLEMENTATIONS = [process_cpp, process_py]
requires_pythonapi = pytest.mark.skipif(not hasattr(ctypes, "pythonapi"), reason="requires ctypes.pythonapi")


@pytest.fixture(params=[process_cpp, pytest.param(process_py, marks=requires_pythonapi)], ids=["cpp", "py"])
def make_native_scorer(request):
    return request.param.make_native_scorer


STRINGS = ["", "a", "kitten", "sitting", "saturday", "sunday", "ünïcode", "😀 smile"]
# scorers with all three types of results (f64, i64/size_t) and with and without support for None
SCORERS = [Levenshtein.distance, Levenshtein.similarity, Indel.normalized_similarity, fuzz.ratio]


def new_capsule(address, name=None):
    if not hasattr(ctypes, "pythonapi"):
        pytest.skip("ctypes.pythonapi is not available (e.g. on PyPy)")
    new = ctypes.pythonapi.PyCapsule_New
    new.restype = ctypes.py_object
    new.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)
    return new(address, name, None)


@pytest.mark.parametrize("scorer", SCORERS)
def test_matches_scorer_of_capsule(make_native_scorer, scorer):
    made = make_native_scorer(scorer._RF_Scorer)
    for s1 in STRINGS:
        for s2 in STRINGS:
            assert made(s1, s2) == scorer(s1, s2)
            assert made(s1, s2, score_cutoff=1) == scorer(s1, s2, score_cutoff=1)
            # a hint does not change the result
            assert made(s1, s2, score_hint=1) == made(s1, s2)


@pytest.mark.parametrize("scorer", SCORERS)
def test_scorer_flags_for_python_implementation(make_native_scorer, scorer):
    """the pure Python implementation reads the same flags that the C-API reports"""
    made = make_native_scorer(scorer._RF_Scorer)
    from_made = get_scorer_flags_py(made, {})
    from_scorer = get_scorer_flags_py(scorer, {})
    assert from_made["optimal_score"] == from_scorer["optimal_score"]
    assert from_made["worst_score"] == from_scorer["worst_score"]
    mask = 1 << 5 | 1 << 6 | 1 << 7 | 1 << 11  # RESULT_F64, RESULT_I64, RESULT_SIZE_T, SYMMETRIC
    assert from_made["flags"] & mask == from_scorer["flags"] & mask


def test_attributes(make_native_scorer):
    capsule = Levenshtein.distance._RF_Scorer
    made = make_native_scorer(capsule, name="my_scorer", doc="my doc")
    assert made.__name__ == "my_scorer"
    assert made.__qualname__ == "my_scorer"
    assert made.__doc__ == "my doc"
    assert made._RF_Scorer is capsule
    assert made._RF_OriginalScorer is made
    assert make_native_scorer(capsule).__name__ == "scorer"


def check_missing_is_worst_score(make_native_scorer, missing):
    assert make_native_scorer(fuzz.ratio._RF_Scorer)(missing, "a") == 0
    assert make_native_scorer(fuzz.ratio._RF_Scorer)("a", missing) == 0
    assert make_native_scorer(Indel.normalized_distance._RF_Scorer)("a", missing) == 1
    with pytest.raises(TypeError):
        make_native_scorer(Levenshtein.distance._RF_Scorer)(missing, "a")


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_none_is_worst_score(make_native_scorer, missing):
    check_missing_is_worst_score(make_native_scorer, missing)


def test_pandas_na_is_worst_score(make_native_scorer):
    pd = pytest.importorskip("pandas")
    check_missing_is_worst_score(make_native_scorer, pd.NA)


def test_unexpected_scorer_kwargs(make_native_scorer):
    made = make_native_scorer(Levenshtein.distance._RF_Scorer)
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        made("a", "b", unknown=1)
    with pytest.raises(ValueError, match="score_cutoff"):
        make_native_scorer(fuzz.ratio._RF_Scorer)("a", "b", score_cutoff=101)


def test_process_functions(make_native_scorer):
    """process functions use the C-API of a made scorer like the one of the scorer itself"""
    np = pytest.importorskip("numpy")
    scorer = make_native_scorer(Levenshtein.distance._RF_Scorer)
    choices = ["kitten", "sitting", "mitten", "bitten", ""]

    assert process_cpp._supports_capi(scorer)
    assert process_cpp.extractOne("kitten", choices, scorer=scorer) == process_cpp.extractOne(
        "kitten", choices, scorer=Levenshtein.distance
    )
    assert process_cpp.extract("sitten", choices, scorer=scorer, limit=3) == process_cpp.extract(
        "sitten", choices, scorer=Levenshtein.distance, limit=3
    )
    np.testing.assert_array_equal(
        process_cpp.cdist(choices, choices, scorer=scorer, workers=2),
        process_cpp.cdist(choices, choices, scorer=Levenshtein.distance),
    )


def test_wrapped_scorer_is_called_through_python(make_native_scorer):
    made = make_native_scorer(Levenshtein.distance._RF_Scorer)
    assert not process_cpp._supports_capi(functools.partial(made))

    # the wrapper is not registered, so it is a similarity
    @functools.wraps(made)
    def wrapper(*args, **kwargs):
        return made(*args, **kwargs)

    assert not process_cpp._supports_capi(wrapper)
    assert process_cpp.extractOne("kitten", ["sitting", "kitten"], scorer=wrapper) == ("sitting", 1, 0)
    assert process_py.extractOne("kitten", ["sitting", "kitten"], scorer=made) == ("kitten", 0, 1)

    process.make_scorer(wrapper, optimal_score=0, worst_score=2**63 - 1, result_type=int)
    assert process_cpp.extractOne("kitten", ["sitting", "kitten"], scorer=wrapper) == ("kitten", 0, 1)


def test_invalid_capsules(make_native_scorer):
    with pytest.raises(TypeError, match="capsule"):
        make_native_scorer("not a capsule")
    with pytest.raises(TypeError, match="capsule"):
        make_native_scorer(new_capsule(ctypes.addressof(ctypes.c_uint32(0)), b"named"))

    # a struct that starts with a version RapidFuzz does not know
    unknown = (ctypes.c_uint32 * 16)(0xFFFF)
    with pytest.raises(ValueError, match="version"):
        make_native_scorer(new_capsule(ctypes.addressof(unknown)))


STRINGS_AND_SEQUENCES = [b"kitten", ["k", "i", -1, -2], array("i", [1, -1, -2]), (1.5, None), None]


def outcome(scorer, s1, s2, **kwargs):
    try:
        return scorer(s1, s2, **kwargs)
    except Exception as e:
        return type(e)


@requires_pythonapi
@pytest.mark.parametrize(
    ("scorer", "kwargs"),
    [(Levenshtein.distance, {"weights": (1, 2, 3)}), (Levenshtein.distance, {"unknown": 1}), (fuzz.ratio, {})],
)
def test_native_implementations_agree(scorer, kwargs):
    """the ctypes implementation accepts the same arguments and returns the same results"""
    cpp = process_cpp.make_native_scorer(scorer._RF_Scorer)
    py = process_py.make_native_scorer(scorer._RF_Scorer)
    values = STRINGS + STRINGS_AND_SEQUENCES
    for s1 in values:
        for s2 in values:
            for score_cutoff in (None, 1, 101, -1, 1.5, 2**64, float("nan")):
                call = functools.partial(outcome, s1=s1, s2=s2, score_cutoff=score_cutoff, **kwargs)
                assert call(py) == call(cpp)


@requires_pythonapi
def test_native_kwargs_do_not_affect_later_calls():
    """the ctypes implementation keeps the setup of calls without scorer_kwargs"""
    scorer = process_py.make_native_scorer(Levenshtein.distance._RF_Scorer)
    for _ in range(2):
        assert scorer("kitten", "sitting") == 3
        assert scorer("kitten", "sitting", weights=(1, 1, 2)) == 5
        with pytest.raises(TypeError, match="unexpected keyword arguments"):
            scorer("kitten", "sitting", unknown=1)


def test_ctypes_layout():
    from rapidfuzz.process_cpp_impl import _capi_layout

    layout = _capi_layout()
    assert layout.pop("SCORER_STRUCT_VERSION") == SCORER_STRUCT_VERSION
    for struct in (RF_String, RF_Kwargs, RF_Error, RF_ScorerFlags, RF_Scorer):
        assert ctypes.sizeof(struct) == layout.pop(struct.__name__)
    assert not layout


@pytest.mark.parametrize("impl", IMPLEMENTATIONS, ids=["cpp", "py"])
def test_make_scorer_as_decorator(impl):
    @impl.make_scorer(optimal_score=0, worst_score=2**63 - 1, result_type=int)
    def length_difference(s1, s2, *, score_cutoff=None):  # noqa: ARG001
        return abs(len(s1) - len(s2))

    assert length_difference("a", "aaa") == 2
    assert impl.extractOne("a", ["aaaa", "a", "aa"], scorer=length_difference) == ("a", 0, 1)


@pytest.mark.parametrize("impl", IMPLEMENTATIONS, ids=["cpp", "py"])
def test_capsule_passed_to_make_scorer_is_deprecated(impl):
    capsule = Levenshtein.distance._RF_Scorer
    with pytest.warns(DeprecationWarning, match="make_native_scorer") as record:
        made = impl.make_scorer(capsule, name="my_scorer")
    assert record[0].filename == __file__
    assert made.__name__ == "my_scorer"
    assert made("kitten", "sitting") == 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(TypeError, match="already describes"):
            impl.make_scorer(capsule, optimal_score=0, worst_score=1)


def length_difference_scorer():
    def length_difference(s1, s2, *, score_cutoff=None):  # noqa: ARG001
        return abs(len(s1) - len(s2))

    return length_difference


@pytest.mark.parametrize("impl", IMPLEMENTATIONS, ids=["cpp", "py"])
def test_python_distance(impl):
    pytest.importorskip("numpy")
    func = length_difference_scorer()
    scorer = impl.make_scorer(func, optimal_score=0, worst_score=2**63 - 1, result_type=int, symmetric=True)
    assert scorer is func

    choices = ["aaaa", "a", "aa"]
    assert impl.extractOne("a", choices, scorer=scorer) == ("a", 0, 1)
    assert impl.extract("a", choices, scorer=scorer, limit=2) == [("a", 0, 1), ("aa", 1, 2)]
    matrix = impl.cdist(choices, choices, scorer=scorer)
    assert matrix.dtype.kind == "i"
    assert matrix.tolist() == [[0, 3, 2], [3, 0, 1], [2, 1, 0]]


@pytest.mark.parametrize("impl", IMPLEMENTATIONS, ids=["cpp", "py"])
def test_python_wrapper_of_native_scorer(impl):
    """the capsule copied by functools.wraps must not be used instead of the wrapper"""

    @functools.wraps(Levenshtein.distance)
    def constant(s1, s2, *, score_cutoff=None):  # noqa: ARG001
        return 7.0

    scorer = impl.make_scorer(constant, optimal_score=0, worst_score=10)
    assert not process_cpp._supports_capi(scorer)
    assert impl.extractOne("a", ["b"], scorer=scorer) == ("b", 7.0, 0)


@pytest.mark.parametrize("impl", IMPLEMENTATIONS, ids=["cpp", "py"])
def test_invalid_python_scorer(impl):
    with pytest.raises(TypeError, match="callable"):
        impl.make_scorer("not callable", optimal_score=0, worst_score=1)
    with pytest.raises(TypeError, match="required"):
        impl.make_scorer(length_difference_scorer())
    with pytest.raises(TypeError, match="result_type"):
        impl.make_scorer(length_difference_scorer(), optimal_score=0, worst_score=1, result_type=str)
    for optimal, worst in [(1, 1), (float("nan"), 1)]:
        with pytest.raises(ValueError, match="different"):
            impl.make_scorer(length_difference_scorer(), optimal_score=optimal, worst_score=worst)
    with pytest.raises(TypeError, match="wrap it"):
        impl.make_scorer("".startswith, optimal_score=1, worst_score=0)
    with pytest.raises(TypeError, match="already described"):
        impl.make_scorer(Levenshtein.distance, optimal_score=0, worst_score=1)

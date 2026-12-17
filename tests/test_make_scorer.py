from __future__ import annotations

import ctypes
import functools

import pytest

from rapidfuzz import fuzz, process_py
from rapidfuzz._utils import get_scorer_flags_py
from rapidfuzz.distance import Indel, Levenshtein

process_cpp = pytest.importorskip("rapidfuzz.process_cpp", reason="requires the C++ implementation")
make_scorer = process_cpp.make_scorer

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
def test_matches_scorer_of_capsule(scorer):
    made = make_scorer(scorer._RF_Scorer)
    for s1 in STRINGS:
        for s2 in STRINGS:
            assert made(s1, s2) == scorer(s1, s2)
            assert made(s1, s2, score_cutoff=1) == scorer(s1, s2, score_cutoff=1)
            # a hint does not change the result
            assert made(s1, s2, score_hint=1) == made(s1, s2)


@pytest.mark.parametrize("scorer", SCORERS)
def test_scorer_flags_for_python_implementation(scorer):
    """the pure Python implementation reads the same flags that the C-API reports"""
    made = make_scorer(scorer._RF_Scorer)
    from_made = get_scorer_flags_py(made, {})
    from_scorer = get_scorer_flags_py(scorer, {})
    assert from_made["optimal_score"] == from_scorer["optimal_score"]
    assert from_made["worst_score"] == from_scorer["worst_score"]
    mask = 1 << 5 | 1 << 6 | 1 << 7 | 1 << 11  # RESULT_F64, RESULT_I64, RESULT_SIZE_T, SYMMETRIC
    assert from_made["flags"] & mask == from_scorer["flags"] & mask


def test_attributes():
    capsule = Levenshtein.distance._RF_Scorer
    made = make_scorer(capsule, name="my_scorer", doc="my doc")
    assert made.__name__ == "my_scorer"
    assert made.__qualname__ == "my_scorer"
    assert made.__doc__ == "my doc"
    assert made._RF_Scorer is capsule
    assert made._RF_OriginalScorer is made
    assert make_scorer(capsule).__name__ == "scorer"


def test_none_is_worst_score():
    assert make_scorer(fuzz.ratio._RF_Scorer)(None, "a") == 0
    with pytest.raises(TypeError):
        make_scorer(Levenshtein.distance._RF_Scorer)(None, "a")


def test_unexpected_scorer_kwargs():
    made = make_scorer(Levenshtein.distance._RF_Scorer)
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        made("a", "b", unknown=1)
    with pytest.raises(ValueError, match="score_cutoff"):
        make_scorer(fuzz.ratio._RF_Scorer)("a", "b", score_cutoff=101)


def test_process_functions():
    """process functions use the C-API of a made scorer like the one of the scorer itself"""
    np = pytest.importorskip("numpy")
    scorer = make_scorer(Levenshtein.distance._RF_Scorer)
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


def test_wrapped_scorer_is_called_through_python():
    made = make_scorer(Levenshtein.distance._RF_Scorer)
    assert not process_cpp._supports_capi(functools.partial(made))

    # functools.wraps copies the attributes, so the pure Python implementation still knows the scorer flags,
    # e.g. that a lower distance is better
    @functools.wraps(made)
    def wrapper(*args, **kwargs):
        return made(*args, **kwargs)

    assert not process_cpp._supports_capi(wrapper)
    assert process_cpp.extractOne("kitten", ["sitting", "kitten"], scorer=wrapper) == ("kitten", 0, 1)
    assert process_py.extractOne("kitten", ["sitting", "kitten"], scorer=made) == ("kitten", 0, 1)


def test_invalid_capsules():
    with pytest.raises(TypeError, match="capsule"):
        make_scorer("not a capsule")
    with pytest.raises(TypeError, match="capsule"):
        make_scorer(new_capsule(ctypes.addressof(ctypes.c_uint32(0)), b"named"))

    # a struct that starts with a version RapidFuzz does not know
    unknown = (ctypes.c_uint32 * 16)(0xFFFF)
    with pytest.raises(ValueError, match="version"):
        make_scorer(new_capsule(ctypes.addressof(unknown)))


def test_python_implementation_requires_cpp():
    with pytest.raises(ImportError, match="C\\+\\+"):
        process_py.make_scorer(Levenshtein.distance._RF_Scorer)

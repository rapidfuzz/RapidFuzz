# Arrays are converted directly from their buffer. Negative values must
# neither crash nor collide, and elements must compare equal to the same values
# in an array of a different type or in a list.
from __future__ import annotations

from array import array, typecodes

import pytest

from rapidfuzz._feature_detector import X86_64_V3, supports
from rapidfuzz.distance import metrics_cpp, metrics_py

metrics_modules = [metrics_py, metrics_cpp]
try:
    if supports(X86_64_V3):
        from rapidfuzz.distance import metrics_cpp_x86_64_v3

        metrics_modules.append(metrics_cpp_x86_64_v3)
except ImportError:
    pass

SCORERS = [
    getattr(mod, name)
    for mod in metrics_modules
    for name in ("levenshtein_distance", "hamming_distance", "indel_distance")
]

SIGNED = ["b", "h", "i", "l", "q"]
UNSIGNED = ["B", "H", "I", "L", "Q"]


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("typecode", SIGNED)
def test_signed_array_negative_values(scorer, typecode):
    # used to raise OverflowError in the C++ implementation
    assert scorer(array(typecode, [-1, -2, -3]), array(typecode, [-1, -2, -3])) == 0
    assert scorer(array(typecode, [-1, -2, -3]), array(typecode, [-1, -2, -4])) > 0
    assert scorer(array(typecode, [-1]), array(typecode, [-2])) > 0


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("typecode", UNSIGNED)
def test_unsigned_array(scorer, typecode):
    max_val = (1 << (8 * array(typecode).itemsize)) - 1
    assert (
        scorer(array(typecode, [0, 1, max_val]), array(typecode, [0, 1, max_val])) == 0
    )
    assert scorer(array(typecode, [max_val]), array(typecode, [max_val - 1])) > 0


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("typecode", SIGNED)
def test_signed_array_matches_list(scorer, typecode):
    values = [-3, -2, -1, 0, 1, 5, 100]
    assert scorer(array(typecode, values), values) == 0
    assert scorer(values, array(typecode, values)) == 0
    assert scorer(array(typecode, values), array("q", values)) == 0


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize(
    "typecode", [c for c in typecodes if len(c) == 1 and c not in "uw"]
)
def test_empty_array(scorer, typecode):
    assert scorer(array(typecode), array(typecode)) == 0


FLOATS = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    -2.5,
    0.1,
    1 / 3,
    5e-324,
    1e-320,
    1e300,
    -1e300,
    2.0**61,
    2.0**-61,
    2.0**100,
    float("inf"),
    float("-inf"),
]


@pytest.mark.parametrize("scorer", SCORERS)
def test_double_array_matches_list(scorer):
    # floats are hashed like Python does it
    assert scorer(array("d", FLOATS), FLOATS) == 0
    assert scorer(FLOATS, array("d", FLOATS)) == 0
    assert scorer(array("d", FLOATS[:-1]), array("d", FLOATS[1:])) > 0


@pytest.mark.parametrize("scorer", SCORERS)
def test_float_array_matches_list(scorer):
    arr = array(
        "f", [0.5, -1.0, -2.5, 1e-30, 1e30, 3.4e38, float("inf"), float("-inf")]
    )
    assert scorer(arr, arr.tolist()) == 0


@pytest.mark.parametrize("scorer", SCORERS)
def test_float_array_equals_equal_ints(scorer):
    # hash(1.0) == hash(1)
    assert scorer(array("d", [0.0, 1.0, 2.0, -3.0, 2.0**40]), [0, 1, 2, -3, 2**40]) == 0
    assert scorer(array("f", [1.0, 2.0, -3.0]), array("q", [1, 2, -3])) == 0


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("typecode", [c for c in "uw" if c in typecodes])
def test_character_array(scorer, typecode):
    text = "hello \u00e9\u00fc\u20ac"
    assert scorer(array(typecode, text), text) == 0
    assert scorer(array(typecode, text), list(text)) == 0
    assert scorer(array(typecode, text), array(typecode, text[:-1])) == 1
    if array(typecode).itemsize == 4:
        # not representable in a single UTF-16 code unit
        assert scorer(array(typecode, "a\U0001f600b"), "a\U0001f600b") == 0


@pytest.mark.skipif("Zd" not in typecodes, reason="complex arrays require Python 3.15")
@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("typecode", ["Zf", "Zd"])
def test_complex_array(scorer, typecode):
    values = [1 + 2j, -1j, 0j, 3.5 + 0j]
    assert scorer(array(typecode, values), array(typecode, values)) == 0
    assert scorer(array(typecode, values), array(typecode, values[:-1])) > 0
    assert (
        scorer(array(typecode, values), array(typecode, [1 + 2j, -1j, 0j, 4.5 + 0j]))
        > 0
    )
    assert scorer(array(typecode), array(typecode)) == 0


@pytest.mark.skipif("Zd" not in typecodes, reason="complex arrays require Python 3.15")
@pytest.mark.parametrize(
    "scorer",
    [
        metrics_cpp.levenshtein_distance,
        metrics_cpp.hamming_distance,
        metrics_cpp.indel_distance,
    ],
)
def test_complex_array_matches_list(scorer):
    values = [1 + 2j, -1j, 0j, 3.5 + 0j]
    assert scorer(array("Zd", values), values) == 0
    assert scorer(values, array("Zd", values)) == 0

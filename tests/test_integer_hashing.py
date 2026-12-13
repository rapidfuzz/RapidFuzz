# Elements of non-string sequences are mapped to uint64 keys. Equal values must
# get equal keys independent of the container / numeric type, and negative
# values must neither crash nor collide with each other.
from __future__ import annotations

from array import array
from fractions import Fraction

import pytest

from rapidfuzz.distance import metrics_cpp, metrics_py

try:
    import numpy as np
except ImportError:
    np = None

needs_numpy = pytest.mark.skipif(np is None, reason="numpy is not installed")

MODULES = [metrics_py, metrics_cpp]

SCORERS = [
    getattr(mod, name)
    for mod in MODULES
    for name in ("levenshtein_distance", "hamming_distance", "indel_distance")
]


@pytest.mark.parametrize("scorer", SCORERS)
def test_minus_one_and_minus_two_do_not_collide(scorer):
    # hash(-1) == hash(-2) in CPython
    assert scorer([-1], [-2]) > 0
    assert scorer([0, -1], [0, -2]) > 0
    assert scorer(array("q", [-1]), [-2]) > 0
    assert scorer([-1.0], [-2]) > 0


INT_VALUES = [
    -1,
    -2,
    -3,
    0,
    1,
    255,
    2**31,
    -(2**31),
    2**61 - 2,
    -(2**61) + 2,
    -(2**61),
    -(2**61) - (2**61 - 1),
    2**62,
    2**63 - 1,
    -(2**63),
]


def _assert_all_equal(scorer, seq, candidates):
    for other in candidates:
        assert scorer(seq, other) == 0, other
        assert scorer(other, seq) == 0, other


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("value", INT_VALUES)
def test_equal_values_across_types(scorer, value):
    seq = [value, 5]
    candidates = [
        [float(value), 5] if abs(value) < 2**53 else [value, 5],
        (value, 5),
        array("q", seq),
    ]
    if 0 <= value < 2**64:
        candidates.append(array("Q", seq))
    if abs(value) < 2**31:
        candidates.append(array("i", seq))
        candidates.append([Fraction(value), 5])
    _assert_all_equal(scorer, seq, candidates)


@needs_numpy
@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("value", INT_VALUES)
def test_equal_values_across_numpy_types(scorer, value):
    candidates = [[np.int64(value), 5]]
    if abs(value) < 2**31:
        candidates.append([np.int32(value), 5])
    _assert_all_equal(scorer, [value, 5], candidates)


@pytest.mark.parametrize("scorer", SCORERS)
def test_large_python_ints_do_not_crash(scorer):
    assert scorer([2**64 - 1, -(2**64), 2**100], [2**64 - 1, -(2**64), 2**100]) == 0
    assert scorer([2**64], [2**64 + 1]) >= 0


@pytest.mark.parametrize("scorer", SCORERS)
def test_float_arrays(scorer):
    assert scorer(array("d", [-1.0, -2.5, 3.0]), array("d", [-1.0, -2.5, 3.0])) == 0
    assert scorer(array("d", [-1.0, -2.5]), array("d", [-1.0, -2.0])) > 0
    assert scorer(array("d", [-1.0, 2.0]), array("q", [-1, 2])) == 0


@needs_numpy
@pytest.mark.parametrize("scorer", SCORERS)
def test_numpy_minus_one_and_minus_two_do_not_collide(scorer):
    assert scorer([np.int64(-1)], [-2]) > 0
    assert scorer([np.float64(-1.0)], [-2]) > 0


@needs_numpy
@pytest.mark.parametrize("scorer", SCORERS)
def test_numpy_arrays(scorer):
    a = np.array([-1, -2, 3], dtype=np.int64)
    assert scorer(a, [-1, -2, 3]) == 0
    assert scorer(a, np.array([-1, -2, 3], dtype=np.int8)) == 0
    assert scorer(a, np.array([-2, -2, 3], dtype=np.int64)) > 0


class _HashesToMinusOne:
    """hash(-1) is reserved in CPython, so this ends up with the hash -2 like int -1"""

    def __init__(self, eq):
        self.eq = eq

    def __hash__(self):
        return -1

    def __eq__(self, other):
        return self.eq(other)


@pytest.mark.parametrize("scorer", SCORERS)
def test_unreliable_eq_does_not_fail(scorer):
    def raises(_other):
        raise RuntimeError

    class NoTruthValue:
        def __bool__(self):
            raise TypeError

    for eq in (raises, lambda _other: NoTruthValue()):
        elem = _HashesToMinusOne(eq)
        # the element is not provably equal to -1, so it keeps the hash -2
        assert scorer([elem], [-2]) == 0
        assert scorer([elem], [-1]) > 0


@pytest.mark.parametrize("scorer", SCORERS)
def test_custom_type_equal_to_minus_one(scorer):
    elem = _HashesToMinusOne(lambda other: other == -1)
    assert scorer([elem], [-1]) == 0
    assert scorer([elem], [-2]) > 0

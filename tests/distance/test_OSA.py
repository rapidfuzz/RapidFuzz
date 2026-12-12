from __future__ import annotations

import random

import pytest

from rapidfuzz import utils_cpp, utils_py
from rapidfuzz.distance import metrics_cpp
from tests.distance.common import OSA


def isclose(a, b, rel_tol=1e-09, abs_tol=0.0):
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


class CustomHashable:
    def __init__(self, string):
        self._string = string

    def __eq__(self, other):
        raise NotImplementedError

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self._string)


def test_empty_string():
    """
    when both strings are empty this is a perfect match
    """
    assert OSA.distance("", "") == 0


def test_cross_type_matching():
    """
    strings should always be interpreted in the same way
    """
    assert OSA.distance("aaaa", "aaaa") == 0
    assert OSA.distance("aaaa", ["a", "a", "a", "a"]) == 0
    # todo add support in pure python
    assert metrics_cpp.osa_distance("aaaa", [ord("a"), ord("a"), "a", "a"]) == 0
    assert metrics_cpp.osa_distance([0, -1], [0, -2]) == 1
    assert (
        metrics_cpp.osa_distance(
            [CustomHashable("aa"), CustomHashable("aa")],
            [CustomHashable("aa"), CustomHashable("bb")],
        )
        == 1
    )


def test_word_error_rate():
    """
    it should be possible to use levenshtein to implement a word error rate
    """
    assert OSA.distance(["aaaaa", "bbbb"], ["aaaaa", "bbbb"]) == 0
    assert OSA.distance(["aaaaa", "bbbb"], ["aaaaa", "cccc"]) == 1


def test_simple():
    """
    some simple OSA specific tests
    """
    assert OSA.distance("CA", "ABC") == 3
    assert OSA.distance("CA", "AC") == 1
    assert OSA.distance("a" * 65 + "CA" + "a" * 65, "b" + "a" * 64 + "AC" + "a" * 64 + "b") == 3


def test_simple_unicode_tests():
    """
    some very simple tests using unicode with scorers
    to catch relatively obvious implementation errors
    """
    s1 = "ÁÄ"
    s2 = "ABCD"
    assert OSA.distance(s1, s2) == 4
    assert OSA.distance(s1, s1) == 0


def testCaseInsensitive():
    assert OSA.distance("new york mets", "new YORK mets", processor=utils_cpp.default_process) == 0
    assert OSA.distance("new york mets", "new YORK mets", processor=utils_py.default_process) == 0


@pytest.mark.parametrize(
    ("left", "right", "ops"),
    [
        ("", "", []),
        ("a", "", [("delete", 0, 0)]),
        ("", "ab", [("insert", 0, 0), ("insert", 0, 1)]),
        ("ab", "ba", [("transpose", 0, 0, 1, 1)]),
        ("abcd", "acbd", [("transpose", 1, 1, 2, 2)]),
        ("qabxcd", "aqbxcdf", [("transpose", 0, 0, 1, 1), ("insert", 6, 6)]),
        # OSA does not edit a transposed substring again, so this costs 3 operations
        ("CA", "ABC", [("insert", 0, 0), ("insert", 0, 1), ("delete", 1, 3)]),
    ],
)
def test_editops(left, right, ops):
    assert OSA.editops(left, right).as_list() == ops
    assert OSA.editops(left, right).apply(left, right) == right


def test_opcodes():
    assert OSA.opcodes("abcd", "acbd").as_list() == [
        ("equal", 0, 1, 0, 1),
        ("transpose", 1, 3, 1, 3),
        ("equal", 3, 4, 3, 4),
    ]


@pytest.mark.parametrize("seed", range(5))
def test_editops_random(seed):
    rng = random.Random(seed)
    for _ in range(300):
        alphabet = "abcde"[: rng.randint(2, 5)]
        # longer strings use the blockwise implementation in C++
        s1 = "".join(rng.choice(alphabet) for _ in range(rng.choice([rng.randint(0, 40), rng.randint(60, 300)])))
        s2 = list(s1)
        for _ in range(rng.randint(0, 12)):
            if len(s2) < 2:
                break
            pos = rng.randrange(len(s2) - 1)
            kind = rng.randrange(4)
            if kind == 0:
                s2[pos], s2[pos + 1] = s2[pos + 1], s2[pos]
            elif kind == 1:
                del s2[pos]
            elif kind == 2:
                s2.insert(pos, rng.choice(alphabet))
            else:
                s2[pos] = rng.choice(alphabet)
        s2 = "".join(s2) if rng.random() < 0.8 else "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))

        ops = OSA.editops(s1, s2)
        opcodes = OSA.opcodes(s1, s2)
        assert len(ops) == OSA.distance(s1, s2)
        # score_hint is only a hint, so it has to work when it is wrong in either direction
        for score_hint in (0, len(ops), len(ops) + 17, 64):
            assert OSA.editops(s1, s2, score_hint=score_hint) == ops
            assert OSA.opcodes(s1, s2, score_hint=score_hint) == opcodes
        assert ops.apply(s1, s2) == s2
        assert ops.inverse().apply(s2, s1) == s1
        assert opcodes.apply(s1, s2) == s2
        assert opcodes.as_editops() == ops
        assert ops.as_opcodes() == opcodes
        # OSA only transposes adjacent characters
        for op in ops:
            if op.tag == "transpose":
                assert op.src_pos2 == op.src_pos + 1
                assert op.dest_pos2 == op.dest_pos + 1

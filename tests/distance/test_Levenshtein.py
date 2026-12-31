from __future__ import annotations

import pytest

from rapidfuzz import utils_cpp, utils_py
from tests.distance.common import Levenshtein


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
    assert Levenshtein.distance("", "") == 0
    assert Levenshtein.distance("", "", weights=(1, 1, 0)) == 0
    assert Levenshtein.distance("", "", weights=(1, 1, 2)) == 0
    assert Levenshtein.distance("", "", weights=(1, 1, 5)) == 0
    assert Levenshtein.distance("", "", weights=(3, 7, 5)) == 0


def test_score_cutoff_overflow():
    """
    when score_cutoff was out of bounds for size_t we had an overflow error
    """
    assert Levenshtein.distance("", "") == 0
    assert Levenshtein.distance("", "", score_cutoff=2**63) == 0


def test_cross_type_matching():
    """
    strings should always be interpreted in the same way
    """
    assert Levenshtein.distance("aaaa", "aaaa") == 0
    assert Levenshtein.distance("aaaa", ["a", "a", "a", "a"]) == 0
    assert Levenshtein.distance(b"aaaa", b"aaaa") == 0
    assert Levenshtein.distance("aaaa", b"aaaa") == 0
    # todo add support in pure python
    assert Levenshtein.distance("aaaa", [ord("a"), ord("a"), "a", "a"]) == 0
    assert Levenshtein.distance([0, -1], [0, -2]) == 1
    assert (
        Levenshtein.distance(
            [CustomHashable("aa"), CustomHashable("aa")],
            [CustomHashable("aa"), CustomHashable("bb")],
        )
        == 1
    )


def test_word_error_rate():
    """
    it should be possible to use levenshtein to implement a word error rate
    """
    assert Levenshtein.distance(["aaaaa", "bbbb"], ["aaaaa", "bbbb"]) == 0
    assert Levenshtein.distance(["aaaaa", "bbbb"], ["aaaaa", "cccc"]) == 1


def test_simple_unicode_tests():
    """
    some very simple tests using unicode with scorers
    to catch relatively obvious implementation errors
    """
    s1 = "ÁÄ"
    s2 = "ABCD"
    assert Levenshtein.distance(s1, s2) == 4  # 2 sub + 2 ins
    assert Levenshtein.distance(s1, s2, weights=(1, 1, 0)) == 2  # 2 sub + 2 ins
    assert Levenshtein.distance(s1, s2, weights=(1, 1, 2)) == 6  # 2 del + 4 ins / 2 sub + 2 ins
    assert Levenshtein.distance(s1, s2, weights=(1, 1, 5)) == 6  # 2 del + 4 ins
    assert Levenshtein.distance(s1, s2, weights=(1, 7, 5)) == 12  # 2 sub + 2 ins
    assert Levenshtein.distance(s2, s1, weights=(1, 7, 5)) == 24  # 2 sub + 2 del

    assert Levenshtein.distance(s1, s1) == 0
    assert Levenshtein.distance(s1, s1, weights=(1, 1, 0)) == 0
    assert Levenshtein.distance(s1, s1, weights=(1, 1, 2)) == 0
    assert Levenshtein.distance(s1, s1, weights=(1, 1, 5)) == 0
    assert Levenshtein.distance(s1, s1, weights=(3, 7, 5)) == 0


def test_weights_none():
    """
    weights=None behaves like the default weights, for direct calls and for scorer_kwargs
    """
    assert Levenshtein.distance("lewenstein", "levenshtein", weights=None) == 2


def test_Editops():
    """
    basic test for Levenshtein.editops
    """
    assert Levenshtein.editops("0", "").as_list() == [("delete", 0, 0)]
    assert Levenshtein.editops("", "0").as_list() == [("insert", 0, 0)]

    assert Levenshtein.editops("00", "0").as_list() == [("delete", 1, 1)]
    assert Levenshtein.editops("0", "00").as_list() == [("insert", 1, 1)]

    assert Levenshtein.editops("qabxcd", "abycdf").as_list() == [
        ("delete", 0, 0),
        ("replace", 3, 2),
        ("insert", 6, 5),
    ]
    assert Levenshtein.editops("Lorem ipsum.", "XYZLorem ABC iPsum").as_list() == [
        ("insert", 0, 0),
        ("insert", 0, 1),
        ("insert", 0, 2),
        ("insert", 6, 9),
        ("insert", 6, 10),
        ("insert", 6, 11),
        ("insert", 6, 12),
        ("replace", 7, 14),
        ("delete", 11, 18),
    ]

    ops = Levenshtein.editops("aaabaaa", "abbaaabba")
    assert ops.src_len == 7
    assert ops.dest_len == 9


def test_Editops_weights():
    """
    editops with arbitrary weights have to cost exactly the weighted distance
    and have to turn s1 into s2
    """
    import random

    rng = random.Random(42)
    for _ in range(500):
        s1 = "".join(rng.choice("abcd") for _ in range(rng.randint(0, 10)))
        s2 = "".join(rng.choice("abcd") for _ in range(rng.randint(0, 10)))
        weights = (rng.randint(0, 5), rng.randint(0, 5), rng.randint(0, 5))
        ins, dele, rep = weights

        ops = Levenshtein.editops(s1, s2, weights=weights)
        cost = {"insert": ins, "delete": dele, "replace": rep}
        assert sum(cost[tag] for tag, _, _ in ops.as_list()) == Levenshtein.distance(s1, s2, weights=weights)
        assert ops.apply(s1, s2) == s2
        assert Levenshtein.opcodes(s1, s2, weights=weights).as_editops().as_list() == ops.as_list()

    # a replacement is cheaper than delete + insert, but not free
    assert Levenshtein.editops("ab", "ac", weights=(2, 2, 1)).as_list() == [("replace", 1, 1)]
    # replacing is more expensive than delete + insert
    ops = Levenshtein.editops("ab", "ac", weights=(1, 1, 3))
    assert sorted(tag for tag, _, _ in ops.as_list()) == ["delete", "insert"]
    # free insertions
    assert Levenshtein.editops("", "abc", weights=(0, 1, 1)).apply("", "abc") == "abc"


def test_Editops_weights_are_not_rehashed():
    """
    the uint64 key of -1 must not be hashed a second time, since it would then equal another element
    """
    ops = Levenshtein.editops([-1], [hash((1 << 64) - 1)], weights=(1, 1, 2))
    assert sorted(tag for tag, _, _ in ops.as_list()) == ["delete", "insert"]


def test_Opcodes():
    """
    basic test for Levenshtein.opcodes
    """
    assert Levenshtein.opcodes("", "abc").as_list() == [("insert", 0, 0, 0, 3)]


def test_mbleven():
    """
    test for regressions to previous bugs in the cached Levenshtein implementation
    """
    assert Levenshtein.distance("0", "101", score_cutoff=1) == 2
    assert Levenshtein.distance("0", "101", score_cutoff=2) == 2
    assert Levenshtein.distance("0", "101", score_cutoff=3) == 2


def testCaseInsensitive():
    assert Levenshtein.distance("new york mets", "new YORK mets", processor=utils_cpp.default_process) == 0
    assert Levenshtein.distance("new york mets", "new YORK mets", processor=utils_py.default_process) == 0


def test_non_integer_weights():
    with pytest.raises(TypeError):
        Levenshtein.distance("a", "b", weights=(0.5, 0.5, 1))

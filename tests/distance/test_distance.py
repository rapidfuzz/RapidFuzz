from __future__ import annotations

import random
import sys
from array import array

import pytest

from tests.common import FalseyProcessor, requires_double_precision
from rapidfuzz.distance import LCSseq_py, Levenshtein_py, OSA_py, metrics_cpp, metrics_py
from tests.distance.common import all_scorer_modules


class CustomHashable:
    def __init__(self, string):
        self._string = string

    def __eq__(self, other):
        raise NotImplementedError

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self._string)


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_none(scorer):
    """
    All normalized scorers should be able to handle None values
    """
    assert scorer.normalized_distance(None, "test") == 1.0
    assert scorer.normalized_similarity(None, "test") == 0.0
    assert scorer.normalized_distance("test", None) == 1.0
    assert scorer.normalized_similarity("test", None) == 0.0


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_nan(scorer):
    """
    All normalized scorers should be able to handle float("nan")
    """
    assert scorer.normalized_distance(float("nan"), "test") == 1.0
    assert scorer.normalized_similarity(float("nan"), "test") == 0.0
    assert scorer.normalized_distance("test", float("nan")) == 1.0
    assert scorer.normalized_similarity("test", float("nan")) == 0.0


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_empty_strings(scorer):
    """
    Test behavior when comparing two empty strings
    """
    assert scorer.normalized_distance("", "") == 0.0
    assert scorer.normalized_similarity("", "") == 1.0


def unicodeArray(text):
    if sys.version_info >= (3, 13, 0):
        return array("w", list(text))
    return array("u", text)


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_similar_array(scorer):
    """
    arrays should be supported and treated in a compatible way to strings
    """
    assert (
        scorer.normalized_similarity(
            unicodeArray("the wonderful new york mets"),
            unicodeArray("the wonderful new york mets"),
        )
        == 1.0
    )
    assert (
        scorer.normalized_similarity("the wonderful new york mets", unicodeArray("the wonderful new york mets")) == 1.0
    )
    assert (
        scorer.normalized_similarity(unicodeArray("the wonderful new york mets"), "the wonderful new york mets") == 1.0
    )


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_similar_bytes(scorer):
    """
    bytes should be supported and treated in a compatible way to strings
    """
    assert scorer.normalized_similarity(b"the wonderful new york mets", b"the wonderful new york mets") == 1.0
    assert scorer.normalized_similarity("the wonderful new york mets", b"the wonderful new york mets") == 1.0
    assert scorer.normalized_similarity(b"the wonderful new york mets", "the wonderful new york mets") == 1.0


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_similar_ord_array(scorer):
    """
    elements in string should behave similar to their underlying unicode number
    """
    assert (
        scorer.normalized_similarity(
            [ord("a"), ord("a"), "a", "a"],
            [ord("a"), ord("a"), "a", "a"],
        )
        == 1.0
    )
    assert scorer.normalized_similarity("aaaa", [ord("a"), ord("a"), "a", "a"]) == 1.0
    assert scorer.normalized_similarity([ord("a"), ord("a"), "a", "a"], "aaaa") == 1.0


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_integer_array(scorer):
    """
    the numbers -1 and -2 should be treated differently (these are hash collisions in the standard has)
    """
    assert scorer.normalized_similarity([0, -1], [0, -2]) != 1.0


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_custom_hashable(scorer):
    """
    custom types should be compared using their hash
    """
    assert (
        scorer.normalized_similarity(
            [CustomHashable("aa"), CustomHashable("aa")],
            [CustomHashable("aa"), CustomHashable("aa")],
        )
        == 1.0
    )

    assert (
        scorer.normalized_similarity(
            [CustomHashable("aa"), CustomHashable("aa")],
            [CustomHashable("aa"), CustomHashable("bb")],
        )
        != 1.0
    )


@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_falsey_processor(scorer):
    """
    a processor is applied whatever its truth value is, preprocessing is only skipped for None
    """
    assert scorer.normalized_similarity("new york mets", "new YORK mets", processor=FalseyProcessor()) == 1.0


@requires_double_precision
@pytest.mark.parametrize("scorer", all_scorer_modules)
def test_score_cutoff_equal_to_score(scorer):
    """
    A normalized score equal to score_cutoff passes the cutoff: the cutoff
    keeps double precision (0.8 would round up to 0.800000011920929 in a
    single-precision float, and reject a similarity of exactly 0.8)
    """
    for s1, s2 in [("abcde", "abcdZ"), ("abcdefghijklmnopqrstuvwxy", "abcdefghijklmnopqrstVWXYZ")]:
        sim = scorer.normalized_similarity(s1, s2)
        assert scorer.normalized_similarity(s1, s2, score_cutoff=sim) == sim
        dist = scorer.normalized_distance(s1, s2)
        assert scorer.normalized_distance(s1, s2, score_cutoff=dist) == dist


def _mutate(rng, s, edits, alphabet):
    s = list(s)
    for _ in range(edits):
        i = rng.randrange(len(s) + 1)
        op = rng.randrange(4)
        if op == 0 and i < len(s):
            s[i] = rng.choice(alphabet)
        elif op == 1 and i < len(s):
            del s[i]
        elif op == 2 and i + 1 < len(s):
            s[i], s[i + 1] = s[i + 1], s[i]
        else:
            s.insert(i, rng.choice(alphabet))
    return "".join(s)


def _long_editops_pairs():
    # long strings with many optimal alignments, and random ones
    for length in (1100, 3500, 9000):
        half = "a" * (length // 2)
        for mid1, mid2 in (("", "a"), ("fg", "gf"), ("fga", "gfaa")):
            yield "b" + half + mid1 + half + "d", "c" + half + mid2 + half + "e"
    yield "\u0101" + "a" * 3500 + "d", "\U00010101" + "a" * 3501 + "e"
    rng = random.Random(1)
    for alphabet in ("ab", "acgt", "abcdefghijklmnopqrstuvwxyz"):
        s1 = "".join(rng.choices(alphabet, k=3000))
        yield s1, "".join(rng.choices(alphabet, k=3100))
        # similar strings, so only a band of the matrix is calculated after splitting
        yield s1, _mutate(rng, s1, 60, alphabet)
        yield s1, s1[300:] + s1[:300]


@pytest.mark.parametrize(
    ("scorer", "kwargs"),
    [("Levenshtein", {}), ("Levenshtein", {"weights": (1, 1, 2)}), ("OSA", {}), ("Indel", {}), ("LCSseq", {})],
)
def test_long_editops_match_between_implementations(scorer, kwargs):
    """
    long strings are split by Hirschbergs algorithm, which selects one of several optimal alignments
    """
    name = f"{scorer.lower() if scorer != 'LCSseq' else 'lcs_seq'}_editops"
    for s1, s2 in _long_editops_pairs():
        ops = getattr(metrics_py, name)(s1, s2, **kwargs)
        assert ops.as_list() == getattr(metrics_cpp, name)(s1, s2, **kwargs).as_list()
        assert ops.apply(s1, s2) == s2


@pytest.mark.parametrize(("name", "module"), [("levenshtein", Levenshtein_py), ("osa", OSA_py), ("lcs_seq", LCSseq_py)])
def test_banded_editops(name, module):
    """
    after splitting the matrix is only calculated within the known distance of the diagonal
    """
    distance = getattr(metrics_cpp, "indel_distance" if name == "lcs_seq" else f"{name}_distance")
    rng = random.Random(1)
    for _ in range(2000):
        s1 = "".join(rng.choices("abc", k=rng.randrange(2, 90)))
        s2 = _mutate(rng, s1, rng.randrange(8), "abc")
        ops = []
        module._align(ops, s1, s2, 0, 0, distance(s1, s2))
        expected = getattr(metrics_cpp, f"{name}_editops")(s1, s2)
        assert module.Editops(ops, len(s1), len(s2)).as_list() == expected.as_list()

from __future__ import annotations

import random

import pytest

from rapidfuzz import utils_cpp, utils_py
from tests.distance.common import DamerauLevenshtein


@pytest.mark.parametrize(
    ("left", "right", "distance"),
    [
        ("test", "text", 1),
        ("test", "tset", 1),
        ("test", "qwy", 4),
        ("test", "testit", 2),
        ("test", "tesst", 1),
        ("test", "tet", 1),
        ("cat", "hat", 1),
        ("Niall", "Neil", 3),
        ("aluminum", "Catalan", 7),
        ("ATCG", "TAGC", 2),
        ("ab", "ba", 1),
        ("ab", "cde", 3),
        ("ab", "ac", 1),
        ("ab", "bc", 2),
        ("ca", "abc", 2),
    ],
)
def test_distance(left, right, distance):
    assert DamerauLevenshtein.distance(left, right) == distance


def testCaseInsensitive():
    assert DamerauLevenshtein.distance("new york mets", "new YORK mets", processor=utils_cpp.default_process) == 0
    assert DamerauLevenshtein.distance("new york mets", "new YORK mets", processor=utils_py.default_process) == 0


@pytest.mark.parametrize(
    ("left", "right", "ops"),
    [
        ("", "", []),
        ("a", "", [("delete", 0, 0)]),
        ("", "ab", [("insert", 0, 0), ("insert", 0, 1)]),
        ("ab", "ba", [("transpose", 0, 0, 1, 1)]),
        ("abcd", "acbd", [("transpose", 1, 1, 2, 2)]),
        ("axb", "ba", [("transpose", 0, 0, 2, 1), ("delete", 1, 1)]),
        ("ab", "bxa", [("transpose", 0, 0, 1, 2), ("insert", 1, 1)]),
    ],
)
def test_editops(left, right, ops):
    assert DamerauLevenshtein.editops(left, right).as_list() == ops
    assert DamerauLevenshtein.editops(left, right).apply(left, right) == right


def test_opcodes():
    assert DamerauLevenshtein.opcodes("abcd", "acbd").as_list() == [
        ("equal", 0, 1, 0, 1),
        ("transpose", 1, 3, 1, 3),
        ("equal", 3, 4, 3, 4),
    ]
    assert DamerauLevenshtein.opcodes("axb", "ba").as_list() == [("transpose", 0, 3, 0, 2)]


@pytest.mark.parametrize("seed", range(5))
def test_editops_random(seed):
    rng = random.Random(seed)
    for _ in range(300):
        alphabet = "abcde"[: rng.randint(2, 5)]
        s1 = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        s2 = list(s1)
        for _ in range(rng.randint(0, 6)):
            if len(s2) < 2:
                break
            pos = rng.randrange(len(s2) - 1)
            other = min(len(s2) - 1, pos + 1 + rng.randrange(5))
            kind = rng.randrange(3)
            if kind == 0:
                s2[pos], s2[other] = s2[other], s2[pos]
            elif kind == 1:
                del s2[pos]
            else:
                s2.insert(pos, rng.choice(alphabet))
        s2 = "".join(s2) if rng.random() < 0.8 else "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))

        ops = DamerauLevenshtein.editops(s1, s2)
        opcodes = DamerauLevenshtein.opcodes(s1, s2)
        assert len(ops) == DamerauLevenshtein.distance(s1, s2)
        assert ops.apply(s1, s2) == s2
        assert ops.inverse().apply(s2, s1) == s1
        assert opcodes.apply(s1, s2) == s2
        assert opcodes.as_editops() == ops
        assert ops.as_opcodes() == opcodes

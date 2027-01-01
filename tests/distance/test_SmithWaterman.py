from __future__ import annotations

import importlib.util
import random

import pytest

from rapidfuzz import process_cpp, utils_cpp, utils_py
from rapidfuzz.distance import ScoreAlignment, metrics_py
from tests.distance.common import SmithWaterman, cpp_scorer_modules

alignment_funcs = [metrics_py.smith_waterman_alignment] + [
    module.smith_waterman_alignment for module in cpp_scorer_modules
]


def smith_waterman_alignment(s1, s2, **kwargs):
    """
    all implementations have to return the same alignment, also when multiple alignments have the best score,
    and None when the score is below score_cutoff
    """
    results = [func(s1, s2, **kwargs) for func in alignment_funcs]
    for res in results:
        assert res == results[0]

    if results[0] is None:
        assert SmithWaterman.similarity(s1, s2, **kwargs) == 0
    else:
        assert results[0].score == SmithWaterman.similarity(s1, s2, **kwargs)
    return results[0]


def check_invalid_weights(weights, exception, msg):
    """
    every implementation of every function has to reject the weights, also when there is nothing to calculate,
    and process.cdist has to reject them as scorer_kwargs of the C++ scorers
    """
    names = ["distance", "similarity", "normalized_distance", "normalized_similarity"]
    for module in [metrics_py, *cpp_scorer_modules]:
        for name in [*names, "alignment"]:
            for s1, s2 in [("ab", "ba"), ("", ""), ("", "ab")]:
                with pytest.raises(exception, match=msg):
                    getattr(module, "smith_waterman_" + name)(s1, s2, weights=weights)

    # cdist requires numpy
    if importlib.util.find_spec("numpy") is None:
        return

    for module in cpp_scorer_modules:
        for name in names:
            scorer = getattr(module, "smith_waterman_" + name)
            with pytest.raises(exception, match=msg):
                process_cpp.cdist(["ab"], ["ba"], scorer=scorer, scorer_kwargs={"weights": weights})


def test_simple():
    team = "new york mets"
    game = "the new york mets vs atlanta"
    typo = "the nev york mets vs atlanta"

    assert SmithWaterman.similarity("", "") == 0
    assert SmithWaterman.distance("", "") == 0
    assert SmithWaterman.normalized_similarity("", "") == 1.0
    assert SmithWaterman.normalized_distance("", "") == 0.0
    # the distance is 0 as well, but the normalized values treat the strings as completely different
    assert SmithWaterman.similarity("", "abc") == 0
    assert SmithWaterman.distance("", "abc") == 0
    assert SmithWaterman.normalized_similarity("", "abc") == 0.0
    assert SmithWaterman.normalized_distance("", "abc") == 1.0
    assert SmithWaterman.similarity("abc", "xyz") == 0

    # the shorter string is part of the longer one
    assert SmithWaterman.similarity(team, game) == len(team)
    assert SmithWaterman.distance(team, game) == 0
    assert SmithWaterman.normalized_similarity(team, game) == 1.0
    assert SmithWaterman.normalized_distance(team, game) == 0.0

    # 12 matches and one mismatch
    assert SmithWaterman.similarity(team, typo) == 11
    assert SmithWaterman.normalized_similarity(team, typo) == pytest.approx(11 / 13)
    assert SmithWaterman.normalized_distance(team, typo) == pytest.approx(2 / 13)
    assert SmithWaterman.similarity(team, typo, weights=(2, -1, -1)) == 23
    # with a higher penalty, it's better to leave out the part before the mismatch
    assert SmithWaterman.similarity(team, typo, weights=(1, -5, -5)) == 10


def test_cutoff_reachable_on_last_row():
    # A new alignment can still reach the cutoff exactly after a bad prefix.
    weights = (3, -2, -1)
    assert smith_waterman_alignment("abxy", "zzab", weights=weights, score_cutoff=6) == ScoreAlignment(6, 0, 2, 2, 4)
    assert smith_waterman_alignment("abxy", "zzab", weights=weights, score_cutoff=7) is None


def test_score_cutoff():
    team = "new york mets"
    typo = "the nev york mets vs atlanta"

    assert SmithWaterman.similarity(team, typo, score_cutoff=11) == 11
    assert SmithWaterman.similarity(team, typo, score_cutoff=12) == 0
    assert SmithWaterman.similarity(team, typo, score_cutoff=14) == 0
    assert SmithWaterman.distance(team, typo, score_cutoff=2) == 2
    assert SmithWaterman.distance(team, typo, score_cutoff=1) == 2
    assert SmithWaterman.distance(team, typo, score_cutoff=0) == 1

    assert SmithWaterman.normalized_similarity(team, typo, score_cutoff=0.8) == pytest.approx(11 / 13)
    assert SmithWaterman.normalized_similarity(team, typo, score_cutoff=0.9) == 0.0
    assert SmithWaterman.normalized_distance(team, typo, score_cutoff=0.2) == pytest.approx(2 / 13)
    assert SmithWaterman.normalized_distance(team, typo, score_cutoff=0.1) == 1.0

    # with a score_cutoff too, exactly one empty string gives a distance of 0 but the worst normalized values,
    # and two empty strings are equal
    assert SmithWaterman.distance("", team, score_cutoff=0) == 0
    assert SmithWaterman.normalized_similarity("", team, score_cutoff=0.5) == 0.0
    assert SmithWaterman.normalized_distance("", team, score_cutoff=1.0) == 1.0
    assert SmithWaterman.normalized_similarity("", "", score_cutoff=1.0) == 1.0
    assert SmithWaterman.normalized_distance("", "", score_cutoff=0.0) == 0.0


def test_words():
    """
    the strings can be lists of words
    """
    assert SmithWaterman.similarity(["new", "york", "mets"], ["the", "new", "york", "mets", "vs", "atlanta"]) == 3


def testCaseInsensitive():
    assert SmithWaterman.distance("new york mets", "new YORK mets", processor=utils_cpp.default_process) == 0
    assert SmithWaterman.distance("new york mets", "new YORK mets", processor=utils_py.default_process) == 0


def test_alignment():
    team = "new york mets"
    game = "the new york mets vs atlanta"

    assert smith_waterman_alignment(team, game) == ScoreAlignment(13, 0, 13, 4, 17)
    assert smith_waterman_alignment(game, team) == ScoreAlignment(13, 4, 17, 0, 13)
    assert smith_waterman_alignment(team, game, score_cutoff=13) == ScoreAlignment(13, 0, 13, 4, 17)
    assert smith_waterman_alignment(team, game, score_cutoff=14) is None
    assert smith_waterman_alignment(team, "the nev york mets vs atlanta") == ScoreAlignment(11, 0, 13, 4, 17)
    assert smith_waterman_alignment("ab", "xy") == ScoreAlignment(0, 0, 0, 0, 0)
    assert smith_waterman_alignment("", "ab") == ScoreAlignment(0, 0, 0, 0, 0)
    # "ab" occurs twice, and the first one is returned
    assert smith_waterman_alignment("ab", "ab ab") == ScoreAlignment(2, 0, 2, 0, 2)
    # the positions refer to the processed strings
    assert smith_waterman_alignment(team, "The New York Mets!", processor=utils_py.default_process) == ScoreAlignment(
        13, 0, 13, 4, 17
    )


@pytest.mark.parametrize(
    ("s1", "s2", "weights", "res"),
    [
        # both occurrences of "ab" end at the same position of s2, and the first one of s1 is returned
        ("ab ab", "ab", (1, -1, -1), (2, 0, 2, 0, 2)),
        # "b" ends first in "ba" and "a" ends first in "ab", so swapping the strings doesn't swap the parts
        ("ab", "ba", (1, -1, -1), (1, 1, 2, 0, 1)),
        ("ba", "ab", (1, -1, -1), (1, 1, 2, 0, 1)),
        # a mismatch is preferred over skipping a character of s2, which would align "aba" and "abba"
        ("aaba", "abba", (2, -1, -1), (5, 0, 4, 0, 4)),
        # and over skipping a character of s1, which would align "abba" and "aba"
        ("abba", "aaba", (2, -1, -1), (5, 0, 4, 0, 4)),
        # skipping a character of s1 is preferred over skipping one of s2, which would align "bab" and "baab"
        ("abab", "baab", (2, -1, -1), (5, 0, 4, 1, 4)),
        # the mismatch at the start scores 0, so it is not part of the alignment
        ("xab", "yab", (1, 0, -1), (2, 1, 3, 1, 3)),
    ],
)
def test_alignment_ties(s1, s2, weights, res):
    assert smith_waterman_alignment(s1, s2, weights=weights) == ScoreAlignment(*res)


@pytest.mark.parametrize(
    ("s1", "s2", "weights", "expected"),
    [
        ("cat", "cat and cat", (1, -1, -1), (3, 0, 3, 0, 3)),
        ("cat and cat", "cat", (1, -1, -1), (3, 0, 3, 0, 3)),
        ("cat", "dog; cat; cat", (2, -1, -1), (6, 0, 3, 5, 8)),
        # A zero gap penalty permits a maximum-scoring noncontiguous alignment,
        # even when the shorter string is not a substring of the longer one.
        ("ab", "aXb and ab", (2, -1, 0), (4, 0, 2, 0, 3)),
        ("aXb and ab", "ab", (2, -1, 0), (4, 0, 3, 0, 2)),
        ("猫", "猫和猫", (1, -1, -1), (1, 0, 1, 0, 1)),
        ("", "cat", (2, -1, -1), (0, 0, 0, 0, 0)),
    ],
)
def test_maximum_score_alignment(s1, s2, weights, expected):
    score = expected[0]
    assert SmithWaterman.similarity(s1, s2, weights=weights, score_cutoff=score) == score
    assert SmithWaterman.similarity(s1, s2, weights=weights, score_cutoff=score + 1) == 0
    assert smith_waterman_alignment(s1, s2, weights=weights, score_cutoff=score) == ScoreAlignment(*expected)
    assert smith_waterman_alignment(s1, s2, weights=weights, score_cutoff=score + 1) is None
    assert SmithWaterman.distance(s1, s2, weights=weights, score_cutoff=0) == 0


@pytest.mark.parametrize("seed", range(5))
def test_alignment_random(seed):
    rng = random.Random(seed)
    for _ in range(100):
        alphabet = "abcd"[: rng.randint(1, 4)]
        s1 = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 20)))
        s2 = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 20)))
        weights = (rng.randint(1, 4), rng.randint(-4, 0), rng.randint(-4, 0))

        res = smith_waterman_alignment(s1, s2, weights=weights)
        part1 = s1[res.src_start : res.src_end]
        part2 = s2[res.dest_start : res.dest_end]
        assert SmithWaterman.similarity(part1, part2, weights=weights) == res.score
        if res.score:
            # characters at the start or the end that do not match only lower the score
            assert part1[0] == part2[0]
            assert part1[-1] == part2[-1]
        else:
            assert res == ScoreAlignment(0, 0, 0, 0, 0)


@pytest.mark.parametrize(
    "weights",
    [
        # the default weights of the Levenshtein distance are costs, which are not valid as scores
        (1, 1, 1),
        (0, -1, -1),
        (-1, -1, -1),
        (1, 1, -1),
        (1, -1, 1),
    ],
)
def test_invalid_weights(weights):
    check_invalid_weights(weights, ValueError, "match has to be positive, while mismatch and gap can't be")


@pytest.mark.parametrize("weights", [(2**31, -1, -1), (1, -(2**31) - 1, -1), (1, -1, -(2**31) - 1)])
def test_weights_out_of_range(weights):
    check_invalid_weights(weights, ValueError, "weights have to fit into 32 bit")


@pytest.mark.parametrize("weights", [(1.5, -1, -1), (1, -1.0, -1)])
def test_weights_have_to_be_integers(weights):
    check_invalid_weights(weights, TypeError, "'float' object cannot be interpreted as an integer")


def test_largest_weights():
    """
    the scores are calculated as 64 bit integers, so the largest weights do not overflow during the calculation.
    The strings are short enough for the results to fit into size_t on 32 bit platforms as well
    """
    largest = (2**31 - 1, -(2**31), -(2**31))
    assert SmithWaterman.similarity("ab", "ab", weights=largest) == 2 * (2**31 - 1)
    assert SmithWaterman.similarity("ab", "ba", weights=largest) == 2**31 - 1
    assert SmithWaterman.similarity("ab", "cb", weights=largest) == 2**31 - 1
    assert SmithWaterman.similarity("ab", "acb", weights=largest) == 2**31 - 1
    assert SmithWaterman.distance("ab", "ba", weights=largest) == 2**31 - 1
    assert SmithWaterman.normalized_similarity("ab", "ba", weights=largest) == 0.5
    assert smith_waterman_alignment("ab", "acb", weights=largest) == ScoreAlignment(2**31 - 1, 0, 1, 0, 1)

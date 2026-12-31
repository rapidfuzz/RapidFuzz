from __future__ import annotations

import random
from math import nextafter

import pytest

from rapidfuzz import process_cpp, utils_cpp, utils_py
from tests.common import requires_double_precision
from tests.distance.common import JaroWinkler


def test_hash_special_case():
    assert pytest.approx(JaroWinkler.similarity([0, -1], [0, -2])) == 0.666666


def test_large_prefix_weight():
    assert pytest.approx(JaroWinkler.similarity("milyarder", "milyarderlik", prefix_weight=0.5)) == 1.0
    assert pytest.approx(JaroWinkler.similarity("milyarder", "milyarderlik", prefix_weight=1.0)) == 1.0


def test_invalid_prefix_weight():
    with pytest.raises(ValueError, match=r"prefix_weight has to be in the range 0\.0 - 1\.0"):
        JaroWinkler.similarity("milyarder", "milyarderlik", prefix_weight=-0.1)

    with pytest.raises(ValueError, match=r"prefix_weight has to be in the range 0\.0 - 1\.0"):
        JaroWinkler.similarity("milyarder", "milyarderlik", prefix_weight=1.1)


@pytest.mark.parametrize("scorer", JaroWinkler.scorers)
@pytest.mark.parametrize("func", ["distance", "similarity", "normalized_distance", "normalized_similarity"])
def test_nan_prefix_weight(scorer, func):
    scorer = getattr(scorer, func)
    kwargs = {"prefix_weight": float("nan")}

    with pytest.raises(ValueError, match=r"prefix_weight has to be in the range 0\.0 - 1\.0"):
        scorer("milyarder", "milyarderlik", **kwargs)

    with pytest.raises(ValueError, match=r"prefix_weight has to be in the range 0\.0 - 1\.0"):
        process_cpp.extractOne("milyarder", ["milyarderlik"], scorer=scorer, scorer_kwargs=kwargs)


def test_edge_case_lengths():
    """
    these are largely found by fuzz tests and implemented here as regression tests
    """
    assert pytest.approx(JaroWinkler.similarity("", "")) == 1.0
    assert pytest.approx(JaroWinkler.similarity("0", "0")) == 1
    assert pytest.approx(JaroWinkler.similarity("00", "00")) == 1
    assert pytest.approx(JaroWinkler.similarity("0", "00")) == 0.85

    assert pytest.approx(JaroWinkler.similarity("0" * 65, "0" * 65)) == 1
    assert pytest.approx(JaroWinkler.similarity("0" * 64, "0" * 65)) == 0.996923
    assert pytest.approx(JaroWinkler.similarity("0" * 63, "0" * 65)) == 0.993846

    s1 = "000000001"
    s2 = "0000010"
    assert pytest.approx(JaroWinkler.similarity(s1, s2)) == 0.926984

    s1 = "10000000000000000000000000000000000000000000000000000000000000020"
    s2 = "00000000000000000000000000000000000000000000000000000000000000000"
    assert pytest.approx(JaroWinkler.similarity(s1, s2)) == 0.979487

    s1 = "00000000000000100000000000000000000000010000000000000000000000000"
    s2 = "0000000000000000000000000000000000000000000000000000000000000000000000000000001"
    assert pytest.approx(JaroWinkler.similarity(s2, s1)) == 0.95334

    s1 = "00000000000000000000000000000000000000000000000000000000000000000"
    s2 = (
        "010000000000000000000000000000000000000000000000000000000000000000"
        "00000000000000000000000000000000000000000000000000000000000000"
    )
    assert pytest.approx(JaroWinkler.similarity(s2, s1)) == 0.852344


def testCaseInsensitive():
    assert (
        pytest.approx(JaroWinkler.similarity("new york mets", "new YORK mets", processor=utils_cpp.default_process))
        == 1.0
    )
    assert (
        pytest.approx(JaroWinkler.similarity("new york mets", "new YORK mets", processor=utils_py.default_process))
        == 1.0
    )


@requires_double_precision
@pytest.mark.parametrize("prefix_weight", [0.1, 0.2, 0.25])
def test_at_exact_score_cutoff(prefix_weight):
    rng = random.Random(42)
    for _ in range(300):
        s1 = "".join(rng.choice("abc ") for _ in range(rng.randint(1, 14)))
        s2 = "".join(rng.choice("abc ") for _ in range(rng.randint(1, 30)))
        sim = JaroWinkler.similarity(s1, s2, prefix_weight=prefix_weight)
        if 0 < sim < 1:
            assert JaroWinkler.similarity(s1, s2, prefix_weight=prefix_weight, score_cutoff=sim) == sim
            assert JaroWinkler.similarity(s1, s2, prefix_weight=prefix_weight, score_cutoff=nextafter(sim, 1)) == 0
        dist = JaroWinkler.normalized_distance(s1, s2, prefix_weight=prefix_weight)
        if 0 < dist < 1:
            assert JaroWinkler.normalized_distance(s1, s2, prefix_weight=prefix_weight, score_cutoff=dist) == dist


@pytest.mark.parametrize(("s1", "s2"), [("martin", "marco"), ("abcdefghijk" + "y" * 4, "abcdefghijk" + "x" * 19)])
def test_no_prefix_bonus_at_threshold(s1, s2):
    """
    both pairs have a Jaro similarity of exactly 0.7, which is rounded to different sides of it
    """
    assert JaroWinkler.similarity(s1, s2) == pytest.approx(0.7)

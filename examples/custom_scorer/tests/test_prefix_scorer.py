from __future__ import annotations

import functools

import pytest
from prefix_scorer import prefix_similarity

from rapidfuzz import process_cpp, process_py


def reference(s1: str, s2: str, ignore_case: bool = False) -> float:
    if ignore_case:
        s1, s2 = s1.lower(), s2.lower()
    longest = max(len(s1), len(s2))
    if longest == 0:
        return 100.0
    prefix = 0
    for a, b in zip(s1, s2, strict=False):
        if a != b:
            break
        prefix += 1
    return 100.0 * prefix / longest


CHOICES = [
    "apple",
    "application",
    "apply",
    "Apple pie",
    "banana",
    "",
    "ünïcode",
    "😀 smile",
    "😀 smirk",
]


@pytest.mark.parametrize("ignore_case", [False, True])
@pytest.mark.parametrize("s1", ["apple", "APP", "", "ünï", "😀 smi"])
@pytest.mark.parametrize("s2", CHOICES)
def test_direct_call(s1, s2, ignore_case):
    assert prefix_similarity(s1, s2, ignore_case=ignore_case) == pytest.approx(reference(s1, s2, ignore_case))


def test_score_cutoff():
    assert prefix_similarity("apple", "apply", score_cutoff=90) == 0
    assert prefix_similarity("apple", "apply", score_cutoff=80) == 80


def test_scorer_object():
    assert prefix_similarity._RF_OriginalScorer is prefix_similarity
    assert prefix_similarity.__name__ == "prefix_similarity"
    assert "common prefix" in prefix_similarity.__doc__


def test_invalid_type():
    with pytest.raises(TypeError):
        prefix_similarity("apple", 5)  # type: ignore[arg-type]


# the C++ implementation of rapidfuzz calls the scorer through the C-API, the Python implementation calls
# the Python function. Both have to agree.
@pytest.mark.parametrize("process", [process_cpp, process_py], ids=["cpp", "py"])
class TestProcess:
    def test_extract_one(self, process):
        assert process.extractOne("appl", CHOICES, scorer=prefix_similarity) == (
            "apple",
            80,
            0,
        )

    def test_extract(self, process):
        result = process.extract("appl", CHOICES, scorer=prefix_similarity, limit=3)
        assert result == [
            ("apple", 80, 0),
            ("apply", 80, 2),
            ("application", pytest.approx(400 / 11), 1),
        ]

    @pytest.mark.parametrize("workers", [1, 2])
    def test_cdist(self, process, workers):
        pytest.importorskip("numpy")
        queries = ["app", "Apple", "😀 sm"]
        matrix = process.cdist(queries, CHOICES, scorer=prefix_similarity, workers=workers)
        for i, query in enumerate(queries):
            for j, choice in enumerate(CHOICES):
                assert matrix[i][j] == pytest.approx(reference(query, choice))

    def test_scorer_kwargs(self, process):
        assert process.extractOne("APPLE", CHOICES, scorer=prefix_similarity)[1] < 100
        result = process.extractOne(
            "APPLE",
            CHOICES,
            scorer=prefix_similarity,
            scorer_kwargs={"ignore_case": True},
        )
        assert result == ("apple", 100, 0)

    def test_score_cutoff(self, process):
        assert process.extractOne("appl", CHOICES, scorer=prefix_similarity, score_cutoff=90) is None

    def test_processor(self, process):
        result = process.extractOne("APPL", CHOICES, scorer=prefix_similarity, processor=str.lower)
        assert result == ("apple", 80, 0)


def test_c_api_is_used():
    assert process_cpp._supports_capi(prefix_similarity)
    assert not process_cpp._supports_capi(functools.partial(prefix_similarity, ignore_case=True))


def test_unknown_scorer_kwarg_is_rejected():
    with pytest.raises(TypeError, match="Got unexpected keyword argument"):
        process_cpp.extractOne("a", CHOICES, scorer=prefix_similarity, scorer_kwargs={"unknown": 1})
    with pytest.raises(TypeError, match="Got unexpected keyword argument"):
        prefix_similarity("a", "b", unknown=1)

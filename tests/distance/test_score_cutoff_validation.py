from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest

from rapidfuzz.distance import (
    DamerauLevenshtein_py,
    Hamming_py,
    Indel_py,
    Jaro_py,
    JaroWinkler_py,
    LCSseq_py,
    Levenshtein_py,
    OSA_py,
    Postfix_py,
    Prefix_py,
    SmithWaterman_py,
)

int_metrics = [
    DamerauLevenshtein_py,
    Hamming_py,
    Indel_py,
    LCSseq_py,
    Levenshtein_py,
    OSA_py,
    Postfix_py,
    Prefix_py,
    SmithWaterman_py,
]

float_metrics = [Jaro_py, JaroWinkler_py]

all_metrics = int_metrics + float_metrics


@pytest.mark.parametrize("metric", int_metrics)
def test_int_negative_cutoff_raises(metric):
    with pytest.raises(ValueError, match="score_cutoff has to be in the range"):
        metric.distance("aaaa", "b", score_cutoff=-1)
    with pytest.raises(ValueError, match="score_cutoff has to be in the range"):
        metric.similarity("aaaa", "b", score_cutoff=-1)


@pytest.mark.parametrize("metric", all_metrics)
def test_normalized_distance_out_of_range_raises(metric):
    with pytest.raises(ValueError, match="score_cutoff has to be in the range"):
        metric.normalized_distance("aaaa", "b", score_cutoff=1.2)
    with pytest.raises(ValueError, match="score_cutoff has to be in the range"):
        metric.normalized_distance("aaaa", "b", score_cutoff=-0.1)
    with pytest.raises(ValueError, match="score_cutoff has to be in the range"):
        metric.normalized_similarity("aaaa", "b", score_cutoff=1.2)
    with pytest.raises(ValueError, match="score_cutoff has to be in the range"):
        metric.normalized_similarity("aaaa", "b", score_cutoff=-0.1)


@pytest.mark.parametrize("metric", float_metrics)
def test_float_metric_out_of_range_raises(metric):
    with pytest.raises(ValueError, match="score_cutoff has to be in the range"):
        metric.distance("aaaa", "b", score_cutoff=1.2)
    with pytest.raises(ValueError, match="score_cutoff has to be in the range"):
        metric.similarity("aaaa", "b", score_cutoff=1.2)


@pytest.mark.parametrize("metric", all_metrics)
def test_valid_cutoffs_unchanged(metric):
    assert metric.distance("aaaa", "b", score_cutoff=None) is not None
    metric.normalized_distance("aaaa", "b", score_cutoff=1.0)
    metric.normalized_similarity("aaaa", "b", score_cutoff=0.0)


@pytest.mark.parametrize("metric", all_metrics)
def test_none_input_skips_cutoff_validation(metric):
    assert metric.normalized_similarity(None, "b", score_cutoff=1.2) == 0.0
    assert metric.normalized_similarity("b", None, score_cutoff=-0.1) == 0.0
    assert metric.normalized_distance(None, "b", score_cutoff=1.2) == 1.0
    assert metric.normalized_distance("b", None, score_cutoff=-0.1) == 1.0


@pytest.mark.parametrize("metric", float_metrics)
def test_float_metric_none_input_skips_cutoff_validation(metric):
    assert metric.similarity(None, "b", score_cutoff=1.2) == 0.0
    assert metric.distance(None, "b", score_cutoff=1.2) == 1.0


int_metric_names = [
    "damerau_levenshtein",
    "hamming",
    "indel",
    "lcs_seq",
    "levenshtein",
    "osa",
    "postfix",
    "prefix",
    "smith_waterman",
]


def int_metric_funcs():
    from rapidfuzz.distance import metrics_cpp, metrics_py

    return [
        getattr(module, f"{name}_{kind}")
        for module in (metrics_cpp, metrics_py)
        for name in int_metric_names
        for kind in ("distance", "similarity")
    ]


@pytest.mark.parametrize("func", int_metric_funcs())
@pytest.mark.parametrize("score_cutoff", [2.5, 2.0, Fraction(5, 2), Decimal(2)])
def test_int_metric_rejects_non_integer_cutoff(func, score_cutoff):
    with pytest.raises(TypeError):
        func("abcd", "abxy", score_cutoff=score_cutoff)


@pytest.mark.parametrize("func", int_metric_funcs())
def test_int_metric_accepts_integer_like_cutoff(func):
    np = pytest.importorskip("numpy")
    assert func("abcd", "abxy", score_cutoff=np.int64(2)) == func("abcd", "abxy", score_cutoff=2)
    assert func("abcd", "abxy", score_cutoff=True) == func("abcd", "abxy", score_cutoff=1)


@pytest.mark.parametrize(
    "func_name", ["levenshtein_distance", "levenshtein_similarity", "levenshtein_editops", "osa_editops"]
)
def test_int_metric_rejects_non_integer_hint(func_name):
    from rapidfuzz.distance import metrics_cpp, metrics_py

    for module in (metrics_cpp, metrics_py):
        with pytest.raises(TypeError):
            getattr(module, func_name)("abcd", "abxy", score_hint=2.5)


@pytest.mark.parametrize("module_name", ["process_cpp", "process_py"])
def test_process_rejects_non_integer_cutoff(module_name):
    pytest.importorskip("numpy")
    import importlib

    from rapidfuzz.distance import Levenshtein

    process = importlib.import_module(f"rapidfuzz.{module_name}")
    with pytest.raises(TypeError):
        process.extractOne("abcd", ["abxy"], scorer=Levenshtein.distance, score_cutoff=2.5)
    with pytest.raises(TypeError):
        process.extract("abcd", ["abxy"], scorer=Levenshtein.distance, score_cutoff=2.5)
    with pytest.raises(TypeError):
        process.cdist(["abcd"], ["abxy"], scorer=Levenshtein.distance, score_cutoff=2.5)
    with pytest.raises(TypeError):
        process.cpdist(["abcd"], ["abxy"], scorer=Levenshtein.distance, score_cutoff=2.5)

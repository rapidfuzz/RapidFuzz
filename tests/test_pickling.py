from __future__ import annotations

import pickle

import pytest

from rapidfuzz import fuzz, fuzz_py, process
from rapidfuzz.distance import (
    OSA,
    DamerauLevenshtein,
    Hamming,
    Indel,
    Jaro,
    JaroWinkler,
    LCSseq,
    Levenshtein,
    Levenshtein_py,
    Postfix,
    Prefix,
    SmithWaterman,
    _initialize_cpp,
    _initialize_py,
)

PUBLIC_SCORERS = [
    fuzz.ratio,
    fuzz.partial_ratio,
    fuzz.token_set_ratio,
    fuzz.WRatio,
    fuzz.QRatio,
    *(
        getattr(module, name)
        for module in (OSA, DamerauLevenshtein, Hamming, Indel, Jaro, JaroWinkler, LCSseq, Levenshtein, Postfix, Prefix)
        for name in ("distance", "similarity", "normalized_distance", "normalized_similarity")
    ),
    SmithWaterman.similarity,
]


@pytest.mark.parametrize("scorer", PUBLIC_SCORERS, ids=lambda s: f"{s.__module__}.{s.__qualname__}")
def test_public_scorer_roundtrip(scorer):
    """public scorers are pickled by reference, so they can be sent to e.g. multiprocessing workers"""
    assert pickle.loads(pickle.dumps(scorer)) is scorer


def test_extract_with_unpickled_scorer():
    scorer = pickle.loads(pickle.dumps(Levenshtein.distance))
    assert process.extractOne("abc", ["abd", "xyz"], scorer=scorer)[:2] == ("abd", 1)


@pytest.mark.parametrize("scorer", [fuzz_py.ratio, Levenshtein_py.distance])
def test_python_scorer_roundtrip(scorer):
    assert pickle.loads(pickle.dumps(scorer)) is scorer


@pytest.mark.parametrize("module", [_initialize_py, _initialize_cpp])
def test_edit_operations_roundtrip(module):
    editop = module.Editop("replace", 1, 2)
    opcode = module.Opcode("equal", 0, 1, 2, 3)
    assert pickle.loads(pickle.dumps(editop)) == editop
    assert pickle.loads(pickle.dumps(opcode)) == opcode


@pytest.mark.parametrize("module", [_initialize_py, _initialize_cpp])
def test_score_alignment_roundtrip(module):
    alignment = module.ScoreAlignment(100.0, 0, 3, 1, 4)
    restored = pickle.loads(pickle.dumps(alignment))
    assert restored == alignment
    assert isinstance(restored.score, float)

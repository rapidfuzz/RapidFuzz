from __future__ import annotations

import importlib.util
import os
import pickle
import subprocess
import sys

import pytest

from rapidfuzz import fuzz, process
from rapidfuzz.distance import (
    OSA,
    DamerauLevenshtein,
    Hamming,
    Indel,
    Jaro,
    JaroWinkler,
    LCSseq,
    Levenshtein,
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
        for module in (
            OSA,
            DamerauLevenshtein,
            Hamming,
            Indel,
            Jaro,
            JaroWinkler,
            LCSseq,
            Levenshtein,
            Postfix,
            Prefix,
            SmithWaterman,
        )
        for name in (
            "distance",
            "similarity",
            "normalized_distance",
            "normalized_similarity",
        )
    ),
    SmithWaterman.alignment,
]


@pytest.mark.parametrize("scorer", PUBLIC_SCORERS, ids=lambda s: f"{s.__module__}.{s.__qualname__}")
def test_public_scorer_roundtrip(scorer):
    """public scorers are pickled by reference, so they can be sent to e.g. multiprocessing workers"""
    assert pickle.loads(pickle.dumps(scorer)) is scorer


def test_matcher_duplicate_keys_roundtrip():
    pd = pytest.importorskip("pandas")
    choices = pd.Series(["apple", "banana", "pear"], index=["x", "y", "x"])
    matcher = process.Matcher(choices, fuzz.ratio)
    restored = pickle.loads(pickle.dumps(matcher))
    assert restored.keys == matcher.keys
    assert restored.choices == matcher.choices
    assert restored.topk(["apple", "pear"]).indices.tolist() == [[0], [2]]


def test_extract_with_unpickled_scorer():
    scorer = pickle.loads(pickle.dumps(Levenshtein.distance))
    assert process.extractOne("abc", ["abd", "xyz"], scorer=scorer)[:2] == ("abd", 1)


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


@pytest.mark.parametrize("module", [_initialize_py, _initialize_cpp])
def test_containers_roundtrip(module):
    ops = Levenshtein.editops("kitten", "sitting")
    editops = module.Editops(ops.as_list(), ops.src_len, ops.dest_len)
    opcodes = editops.as_opcodes()
    partial_opcodes = editops[:-1].as_opcodes()
    block = module.MatchingBlock(1, 2, 3)
    for obj in (editops, opcodes, partial_opcodes, module.Opcodes([], 0, 3), block):
        restored = pickle.loads(pickle.dumps(obj))
        # unpickling uses the implementation available in the loading interpreter,
        # which can differ from the one that created the object
        if obj is block:
            assert tuple(restored) == tuple(obj)
        else:
            assert restored.as_list() == obj.as_list()
            assert (restored.src_len, restored.dest_len) == (obj.src_len, obj.dest_len)


# Script run in a subprocess with RAPIDFUZZ_IMPLEMENTATION set, so objects can be pickled by one implementation
# and unpickled by the other.
_CROSS_SCRIPT = """
import pickle, sys
from rapidfuzz import fuzz, process, utils
from rapidfuzz.distance import Editop, Levenshtein, MatchingBlock, Opcode, ScoreAlignment

FUNCTIONS = [
    fuzz.ratio, Levenshtein.distance, Levenshtein.normalized_similarity,
    process.extract, process.extractOne, process.extract_iter, process.cdist, process.cpdist,
    utils.default_process, utils.default_process_with_marks,
]
VALUES = [
    Editop("insert", 1, 2), Editop("transpose", 0, 0, 1, 1), Opcode("equal", 0, 1, 0, 1),
    ScoreAlignment(100.0, 0, 1, 0, 1), MatchingBlock(1, 2, 3),
    Levenshtein.editops("ab", "ba"), Levenshtein.opcodes("ab", "ba"),
]
matcher = process.Matcher({"a": "abc", "b": "abd"}, fuzz.ratio, processor=utils.default_process)

if sys.argv[1] == "dump":
    sys.stdout.buffer.write(pickle.dumps((FUNCTIONS, VALUES, matcher)))
else:
    functions, values, loaded = pickle.loads(sys.stdin.buffer.read())
    assert all(a is b for a, b in zip(functions, FUNCTIONS, strict=True))
    assert all(a == b and type(a) is type(b) for a, b in zip(values, VALUES, strict=True))
    assert type(loaded) is type(matcher) and loaded.keys == matcher.keys and loaded.choices == matcher.choices
"""

_HAS_CPP = importlib.util.find_spec("rapidfuzz.process_cpp") is not None


def _run(implementation, mode, data=None):
    if sys.platform in ("emscripten", "ios"):
        pytest.skip(f"{sys.platform} does not support subprocesses")
    env = {**os.environ, "RAPIDFUZZ_IMPLEMENTATION": implementation}
    try:
        return subprocess.run(
            [sys.executable, "-c", _CROSS_SCRIPT, mode],
            input=data,
            capture_output=True,
            check=True,
            env=env,
        ).stdout
    except PermissionError:
        pytest.skip("spawning subprocesses is not permitted on this target")


@pytest.mark.skipif(not _HAS_CPP, reason="C++ implementation is not available")
@pytest.mark.parametrize(
    ("creator", "loader"),
    [("python", "cpp"), ("cpp", "python"), ("python", "python"), ("cpp", "cpp")],
)
def test_unpickle_with_other_implementation(creator, loader):
    """objects are pickled by their public name, so they load into the implementation available when unpickling"""
    _run(loader, "load", _run(creator, "dump"))


def test_functions_pickled_by_public_name():
    for obj in (
        process.make_scorer,
        process.make_native_scorer,
        fuzz.partial_ratio_alignment,
        Levenshtein.editops,
        Levenshtein.opcodes,
    ):
        data = pickle.dumps(obj)
        assert b"_py" not in data
        assert b"_cpp" not in data

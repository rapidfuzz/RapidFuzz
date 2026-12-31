from __future__ import annotations

import random

import hypothesis.strategies as st
import pytest
from hypothesis import given, settings

import rapidfuzz.distance._initialize_cpp as distance_cpp
import rapidfuzz.distance._initialize_py as distance_py
from rapidfuzz.distance import Editops, Levenshtein, Opcodes


def test_editops_comparison():
    """
    test comparison with Editops
    """
    ops = Levenshtein.editops("aaabaaa", "abbaaabba")
    assert ops == ops
    assert not (ops != ops)  # noqa: SIM202
    assert ops == ops.copy()
    assert not (ops != ops.copy())  # noqa: SIM202


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_editops_get_index(module):
    """
    test __getitem__ with index of Editops
    """
    ops = module.Editops(
        [
            ("delete", 1, 1),
            ("replace", 2, 1),
            ("insert", 6, 5),
            ("insert", 6, 6),
            ("insert", 6, 7),
        ],
        7,
        9,
    )

    ops_list = [
        ("delete", 1, 1),
        ("replace", 2, 1),
        ("insert", 6, 5),
        ("insert", 6, 6),
        ("insert", 6, 7),
    ]

    assert ops[0] == ops_list[0]
    assert ops[1] == ops_list[1]
    assert ops[2] == ops_list[2]
    assert ops[3] == ops_list[3]
    assert ops[4] == ops_list[4]

    assert ops[-1] == ops_list[-1]
    assert ops[-2] == ops_list[-2]
    assert ops[-3] == ops_list[-3]
    assert ops[-4] == ops_list[-4]
    assert ops[-5] == ops_list[-5]

    with pytest.raises(IndexError):
        ops[5]
    with pytest.raises(IndexError):
        ops[-6]


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_editops_get_slice(module):
    """
    test __getitem__ with slice of Editops
    """
    ops = module.Editops(
        [
            ("delete", 1, 1),
            ("replace", 2, 1),
            ("insert", 6, 5),
            ("insert", 6, 6),
            ("insert", 6, 7),
        ],
        7,
        9,
    )

    ops_list = [
        ("delete", 1, 1),
        ("replace", 2, 1),
        ("insert", 6, 5),
        ("insert", 6, 6),
        ("insert", 6, 7),
    ]

    assert ops[::].as_list() == ops_list[::]
    assert ops[::] is not ops
    assert ops[1:].as_list() == ops_list[1:]
    assert ops[:3].as_list() == ops_list[:3]
    assert ops[1:3].as_list() == ops_list[1:3]
    assert ops[:-1].as_list() == ops_list[:-1]
    assert ops[-3:].as_list() == ops_list[-3:]
    assert ops[-3:-1].as_list() == ops_list[-3:-1]

    with pytest.raises(ValueError, match="slice step cannot be zero"):
        ops[::0]

    with pytest.raises(ValueError, match="step sizes below 0 lead to an invalid order of editops"):
        ops[::-1]


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_editops_del_slice(module):
    """
    test __delitem__ with slice of Editops
    """
    ops = module.Editops(
        [
            ("delete", 1, 1),
            ("replace", 2, 1),
            ("insert", 6, 5),
            ("insert", 6, 6),
            ("insert", 6, 7),
        ],
        7,
        9,
    )

    ops_list = [
        ("delete", 1, 1),
        ("replace", 2, 1),
        ("insert", 6, 5),
        ("insert", 6, 6),
        ("insert", 6, 7),
    ]

    def del_test(key):
        _ops = ops[::]
        _ops_list = ops_list[::]
        del _ops[key]
        del _ops_list[key]
        assert _ops.as_list() == _ops_list

    del_test(slice(None, 4, None))
    del_test(slice(1, None, None))
    del_test(slice(1, 4, None))
    del_test(slice(None, 4, 2))
    del_test(slice(1, None, 2))
    del_test(slice(1, 4, 2))

    del_test(slice(None, -1, None))
    del_test(slice(-4, None, None))
    del_test(slice(-4, -1, None))
    del_test(slice(None, -1, 2))
    del_test(slice(-4, None, 2))
    del_test(slice(-4, -1, 2))


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize("key", [-1, 0, slice(None), slice(2, None), slice(None, None, 2)])
def test_editops_del_while_iterating(module, key):
    """
    a loop over Editops that deletes from it visits the same items as the same loop over a list
    """
    ops_list = [("replace", i, i) for i in range(6)]

    def iterate(seq):
        seen = []
        for op in seq:
            seen.append(tuple(op))
            del seq[key]
        return seen

    assert iterate(module.Editops(ops_list, 6, 6)) == iterate(ops_list[::])


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_editops_inversion(module):
    """
    test correct inversion of Editops
    """
    ops = module.Editops(
        [
            ("delete", 1, 1),
            ("replace", 2, 1),
            ("insert", 6, 5),
            ("insert", 6, 6),
            ("insert", 6, 7),
        ],
        7,
        9,
    )

    assert ops.inverse().as_list() == [
        ("insert", 1, 1),
        ("replace", 1, 2),
        ("delete", 5, 6),
        ("delete", 6, 6),
        ("delete", 7, 6),
    ]


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_editops_access_returns_independent_copies(module):
    """
    indexing, slicing, iterating or copying an Editops must hand back Editop
    objects that are independent of the ones stored internally. Mutating one
    must not corrupt the Editops it came from
    """
    ops = module.Editops([("delete", 1, 1), ("replace", 2, 1)], 7, 9)
    ops_before = ops.as_list()

    ops[0].src_pos = 999
    assert ops.as_list() == ops_before

    ops[:][0].src_pos = 999
    assert ops.as_list() == ops_before

    for op in ops:
        op.src_pos = 999
    assert ops.as_list() == ops_before

    ops.copy()[0].src_pos = 999
    assert ops.as_list() == ops_before


def test_opcodes_comparison():
    """
    test comparison with Opcodes
    """
    ops = Levenshtein.opcodes("aaabaaa", "abbaaabba")
    assert ops == ops
    assert not (ops != ops)  # noqa: SIM202
    assert ops == ops.copy()
    assert not (ops != ops.copy())  # noqa: SIM202


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_opcode_py_get_index(module):
    """
    test __getitem__ with index of Opcodes
    """
    ops = module.Opcodes(
        [
            ("equal", 0, 1, 0, 1),
            ("delete", 1, 2, 1, 1),
            ("replace", 2, 3, 1, 2),
            ("equal", 3, 6, 2, 5),
            ("insert", 6, 6, 5, 8),
            ("equal", 6, 7, 8, 9),
        ],
        7,
        9,
    )

    ops_list = [
        ("equal", 0, 1, 0, 1),
        ("delete", 1, 2, 1, 1),
        ("replace", 2, 3, 1, 2),
        ("equal", 3, 6, 2, 5),
        ("insert", 6, 6, 5, 8),
        ("equal", 6, 7, 8, 9),
    ]

    assert ops[0] == ops_list[0]
    assert ops[1] == ops_list[1]
    assert ops[2] == ops_list[2]
    assert ops[3] == ops_list[3]
    assert ops[4] == ops_list[4]
    assert ops[5] == ops_list[5]

    assert ops[-1] == ops_list[-1]
    assert ops[-2] == ops_list[-2]
    assert ops[-3] == ops_list[-3]
    assert ops[-4] == ops_list[-4]
    assert ops[-5] == ops_list[-5]
    assert ops[-6] == ops_list[-6]

    with pytest.raises(IndexError):
        ops[6]
    with pytest.raises(IndexError):
        ops[-7]


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_opcode_inversion(module):
    """
    test correct inversion of Opcodes
    """
    ops = module.Opcodes(
        [
            ("equal", 0, 1, 0, 1),
            ("delete", 1, 2, 1, 1),
            ("replace", 2, 3, 1, 2),
            ("equal", 3, 6, 2, 5),
            ("insert", 6, 6, 5, 8),
            ("equal", 6, 7, 8, 9),
        ],
        7,
        9,
    )

    assert ops.inverse().as_list() == [
        ("equal", 0, 1, 0, 1),
        ("insert", 1, 1, 1, 2),
        ("replace", 1, 2, 2, 3),
        ("equal", 2, 5, 3, 6),
        ("delete", 5, 8, 6, 6),
        ("equal", 8, 9, 6, 7),
    ]


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_opcodes_access_returns_independent_copies(module):
    """
    indexing, iterating or copying an Opcodes must hand back Opcode objects
    that are independent of the ones stored internally. Mutating one must
    not corrupt the Opcodes it came from
    """
    ops = module.Opcodes(
        [
            ("equal", 0, 1, 0, 1),
            ("delete", 1, 2, 1, 1),
            ("equal", 2, 7, 1, 6),
            ("insert", 7, 7, 6, 9),
        ],
        7,
        9,
    )
    ops_before = ops.as_list()

    ops[0].src_start = 999
    assert ops.as_list() == ops_before

    for op in ops:
        op.src_start = 999
    assert ops.as_list() == ops_before

    ops.copy()[0].src_start = 999
    assert ops.as_list() == ops_before


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_opcodes_empty(module):
    """
    test behavior of conversion between empty list and Editops
    """
    ops = module.Opcodes([], 0, 0)
    assert ops.as_list() == []
    assert ops.src_len == 0
    assert ops.dest_len == 0

    ops = module.Opcodes([], 0, 3)
    assert ops.as_list() == [module.Opcode(tag="equal", src_start=0, src_end=0, dest_start=0, dest_end=3)]
    assert ops.src_len == 0
    assert ops.dest_len == 3


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_editops_empty(module):
    """
    test behavior of conversion between empty list and Opcodes
    """
    ops = module.Editops([], 0, 0)
    assert ops.as_list() == []
    assert ops.src_len == 0
    assert ops.dest_len == 0

    ops = module.Editops([], 0, 3)
    assert ops.as_list() == []
    assert ops.src_len == 0
    assert ops.dest_len == 3


def test_list_initialization():
    """
    test whether list initialization works correctly
    """
    ops = Levenshtein.opcodes("aaabaaa", "abbaaabba")
    ops2 = Opcodes(ops.as_list(), ops.src_len, ops.dest_len)
    assert ops == ops2

    ops = Levenshtein.editops("aaabaaa", "abbaaabba")
    ops2 = Editops(ops.as_list(), ops.src_len, ops.dest_len)
    assert ops == ops2

    ops = Levenshtein.opcodes("aaabaaa", "abbaaabba")
    ops2 = Editops(ops.as_list(), ops.src_len, ops.dest_len)
    assert ops.as_editops() == ops2

    ops = Levenshtein.editops("aaabaaa", "abbaaabba")
    ops2 = Opcodes(ops.as_list(), ops.src_len, ops.dest_len)
    assert ops.as_opcodes() == ops2

    ops = Levenshtein.editops("skdsakldsakdlasda", "djkajkdfkdgkhdfjrmecsidjf")
    ops2 = Opcodes(ops.as_list(), ops.src_len, ops.dest_len)
    assert ops.as_opcodes() == ops2


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_merge_adjacent_blocks(module):
    """
    test whether adjacent blocks are merged
    """
    ops1 = [module.Opcode(tag="equal", src_start=0, src_end=3, dest_start=0, dest_end=3)]
    ops2 = [
        module.Opcode(tag="equal", src_start=0, src_end=1, dest_start=0, dest_end=1),
        module.Opcode(tag="equal", src_start=1, src_end=3, dest_start=1, dest_end=3),
    ]
    assert module.Opcodes(ops1, 3, 3) == module.Opcodes(ops2, 3, 3)
    assert module.Opcodes(ops2, 3, 3) == module.Opcodes(ops2, 3, 3).as_editops().as_opcodes()


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_empty_matching_blocks(module):
    """
    test behavior for empty matching blocks
    """
    assert module.Editops([], 0, 0).as_matching_blocks() == [module.MatchingBlock(a=0, b=0, size=0)]
    assert module.Editops([], 0, 3).as_matching_blocks() == [module.MatchingBlock(a=0, b=3, size=0)]
    assert module.Editops([], 3, 0).as_matching_blocks() == [module.MatchingBlock(a=3, b=0, size=0)]

    assert module.Opcodes([], 0, 0).as_matching_blocks() == [module.MatchingBlock(a=0, b=0, size=0)]
    assert module.Opcodes([], 0, 3).as_matching_blocks() == [module.MatchingBlock(a=0, b=3, size=0)]
    assert module.Opcodes([], 3, 0).as_matching_blocks() == [module.MatchingBlock(a=3, b=0, size=0)]


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_overlapping_matching_blocks(module):
    """
    an operation that starts inside the part consumed by earlier ones does not create a matching block
    """
    ops = module.Editops([("delete", 0, 0), ("insert", 0, 3)], 1, 4)
    assert ops.as_matching_blocks() == [module.MatchingBlock(a=1, b=4, size=0)]
    assert ops.inverse().as_matching_blocks() == [module.MatchingBlock(a=4, b=1, size=0)]

    ops = module.Editops([("replace", 0, 0), ("delete", 0, 1)], 1, 4)
    assert ops.as_matching_blocks() == [module.MatchingBlock(a=1, b=4, size=0)]

    ops = module.Editops([("replace", 0, 0)], 3, 3)
    ops.src_len = 0
    assert ops.as_matching_blocks() == [module.MatchingBlock(a=0, b=3, size=0)]


@given(s1=st.text(), s2=st.text())
@settings(max_examples=100, deadline=None)
def test_editops_reversible(s1, s2):
    """
    test whether conversions between editops and opcodes are reversible
    """
    ops = Levenshtein.editops(s1, s2)
    assert ops == ops.as_opcodes().as_editops()
    while ops:
        del ops[random.randrange(len(ops))]
        assert Opcodes(ops.as_list(), ops.src_len, ops.dest_len) == ops.as_opcodes()
        assert Opcodes(ops.as_opcodes().as_list(), ops.src_len, ops.dest_len) == ops.as_opcodes()
        assert ops == ops.as_opcodes().as_editops()


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize(
    "ops",
    [
        [("equal", 0, 3, 0, 2), ("insert", 3, 3, 2, 3), ("replace", 3, 4, 3, 4)],
        [("delete", 0, 1, 0, 0), ("equal", 1, 4, 0, 4)],
        [("delete", 0, 4, 0, 0), ("equal", 4, 4, 0, 4)],
        [("equal", 0, 4, 0, 0), ("insert", 4, 4, 0, 4)],
    ],
)
def test_opcodes_of_partial_editops(module, ops):
    """
    equal blocks of partial editops do not need to cover the same amount of characters in both strings
    """
    opcodes = module.Opcodes(ops, 4, 4)
    assert opcodes.as_list() == ops
    assert module.Editops(ops, 4, 4).as_opcodes() == opcodes


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize(
    "ops",
    [
        [("equal", 0, 0, 0, 0), ("replace", 0, 4, 0, 4)],
        [("replace", 0, 3, 0, 2), ("equal", 3, 4, 2, 4)],
    ],
)
def test_invalid_opcode_ranges(module, ops):
    with pytest.raises(ValueError, match="List of edit operations invalid"):
        module.Opcodes(ops, 4, 4)


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize(
    ("subsequence_list", "expected"),
    [
        ([("delete", 1, 1), ("insert", 6, 5)], [("replace", 1, 1), ("insert", 3, 3)]),
        ([("delete", 1, 1)], [("replace", 1, 1), ("insert", 3, 3), ("insert", 5, 5)]),
    ],
)
def test_editops_remove_subsequence_does_not_modify_source(module, subsequence_list, expected):
    """remove_subsequence must not mutate the Editops it is called on"""
    ops = module.Editops([("delete", 1, 1), ("replace", 2, 1), ("insert", 4, 3), ("insert", 6, 5)], 7, 9)
    ops_before = ops.as_list()

    result = ops.remove_subsequence(module.Editops(subsequence_list, 7, 9))

    assert result.as_list() == expected
    assert ops.as_list() == ops_before


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_remove_non_subsequence(module):
    """
    test invalid remove sequence from https://github.com/rapidfuzz/Levenshtein/issues/96
    """
    edit_operations = Levenshtein.editops("a", "").as_list()
    not_a_subsequence = Levenshtein.editops("", "a").as_list()

    # use the largest value that still fits into a 32-bit size_t
    str_len = 2**32 - 1
    with pytest.raises(ValueError, match="subsequence is not a subsequence"):
        module.Editops(edit_operations, str_len, str_len).remove_subsequence(
            module.Editops(not_a_subsequence, str_len, str_len)
        )


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize("kind", ["Editops", "Opcodes"])
@pytest.mark.parametrize(
    ("source", "destination", "expected"),
    [
        (b"ab", b"ac", "ac"),
        ("ab", b"ac", "ac"),
        (b"ab", "ac", "ac"),
        (b"\xffa", b"\xffb", "ÿb"),
        (b"a", b"ab", "ab"),
        (b"ab", b"a", "a"),
        (b"", b"", ""),
        (b"", b"\x00\xff", "\x00ÿ"),
        (b"\x00\xff", b"", ""),
        (b"\x00\xff", b"\x00\xff", "\x00ÿ"),
    ],
)
def test_apply_bytes(module, kind, source, destination, expected):
    operations = Levenshtein.editops(source, destination).as_list()
    edits = module.Editops(operations, len(source), len(destination))
    if kind == "Opcodes":
        edits = edits.as_opcodes()
    assert edits.apply(source, destination) == expected


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize("kind", ["Editops", "Opcodes"])
@pytest.mark.parametrize("invalid", [None, 123, [], bytearray(b"ab")])
@pytest.mark.parametrize("invalid_source", [False, True])
def test_apply_rejects_non_strings(module, kind, invalid, invalid_source):
    edits = module.Editops([], 2, 2)
    if kind == "Opcodes":
        edits = edits.as_opcodes()
    args = (invalid, "ab") if invalid_source else ("ab", invalid)
    with pytest.raises(TypeError, match="expected strings or bytes object"):
        edits.apply(*args)


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize("kind", ["Editops", "Opcodes"])
@given(source=st.binary(max_size=30), destination=st.binary(max_size=30))
def test_apply_bytes_property(module, kind, source, destination):
    operations = Levenshtein.editops(source, destination).as_list()
    edits = module.Editops(operations, len(source), len(destination))
    if kind == "Opcodes":
        edits = edits.as_opcodes()
    assert edits.apply(source, destination) == destination.decode("latin-1")


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize("kind", ["Editops", "Opcodes"])
def test_apply_all_byte_values(module, kind):
    source = bytes(range(256))
    destination = source[::-1]
    operations = Levenshtein.editops(source, destination).as_list()
    edits = module.Editops(operations, len(source), len(destination))
    if kind == "Opcodes":
        edits = edits.as_opcodes()
    assert edits.apply(source, destination) == destination.decode("latin-1")


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_apply_result_longer_than_inputs(module):
    """
    every position is valid for the string lengths, but each insert is followed
    by a match, so the result is longer than both inputs combined
    """
    n = 1000
    edits = module.Editops([("insert", i, 0) for i in range(n)], n, 1)
    assert edits.apply("a" * n, "b") == "ba" * n


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize(
    ("operations", "src_len", "dest_len"),
    [
        ([("insert", 0, 5)], 0, 10),
        ([("replace", 50, 0)], 100, 100),
        ([("delete", 50, 0)], 100, 100),
    ],
)
def test_editops_apply_out_of_range(module, operations, src_len, dest_len):
    edits = module.Editops(operations, src_len, dest_len)
    with pytest.raises(IndexError):
        edits.apply("a", "b")


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize(
    ("operations", "src_len", "dest_len"),
    [
        ([("equal", 0, 100, 0, 100)], 100, 100),
        ([("insert", 0, 0, 0, 100)], 0, 100),
        ([("replace", 0, 100, 0, 100)], 100, 100),
    ],
)
def test_opcodes_apply_out_of_range(module, operations, src_len, dest_len):
    edits = module.Opcodes(operations, src_len, dest_len)
    with pytest.raises(IndexError):
        edits.apply("a", "b")


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize("kind", ["Editops", "Opcodes"])
@pytest.mark.parametrize(
    ("operations", "source", "destination"),
    [
        ([("replace", 4, 4), ("replace", 5, 5)], "abcdef", "abcdXY"),
        ([("delete", 0, 0), ("delete", 1, 0)], "ab", ""),
        ([("transpose", 0, 0, 1, 1)], "ab", "ba"),
        ([("replace", 0, 0), ("insert", 1, 1)], "a", "bc"),
    ],
)
def test_apply_source_too_short(module, kind, operations, source, destination):
    edits = module.Editops(operations, len(source), len(destination))
    if kind == "Opcodes":
        edits = edits.as_opcodes()
    assert edits.apply(source, destination) == destination
    for length in range(len(source)):
        with pytest.raises(IndexError, match="do not fit the source string"):
            edits.apply(source[:length], destination)


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize(
    ("src", "dest", "ops", "opcodes"),
    [
        ("ab", "ba", [("transpose", 0, 0, 1, 1)], [("transpose", 0, 2, 0, 2)]),
        (
            "axb",
            "ba",
            [("transpose", 0, 0, 2, 1), ("delete", 1, 1)],
            [("transpose", 0, 3, 0, 2)],
        ),
        (
            "ab",
            "bxa",
            [("transpose", 0, 0, 1, 2), ("insert", 1, 1)],
            [("transpose", 0, 2, 0, 3)],
        ),
        (
            "zabq",
            "zbaq",
            [("transpose", 1, 1, 2, 2)],
            [("equal", 0, 1, 0, 1), ("transpose", 1, 3, 1, 3), ("equal", 3, 4, 3, 4)],
        ),
    ],
)
def test_transpose_conversions(module, src, dest, ops, opcodes):
    editops = module.Editops(ops, len(src), len(dest))
    assert editops.as_list() == [tuple(op) for op in ops]
    assert [len(op) for op in editops] == [len(op) for op in ops]
    assert editops.apply(src, dest) == dest

    converted = editops.as_opcodes()
    assert converted.as_list() == opcodes
    assert converted.apply(src, dest) == dest
    assert converted.as_editops() == editops
    assert module.Opcodes(opcodes, len(src), len(dest)).as_editops() == editops

    # inverse describes how to get back
    inv = editops.inverse()
    assert inv.src_len == len(dest)
    assert inv.dest_len == len(src)
    assert inv.inverse() == editops
    assert converted.inverse().inverse() == converted


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_transpose_editop_access(module):
    ops = module.Editops([("replace", 0, 0), ("transpose", 1, 1, 2, 2), ("delete", 4, 3)], 5, 4)
    op = ops[1]
    assert (op.tag, op.src_pos, op.dest_pos, op.src_pos2, op.dest_pos2) == ("transpose", 1, 1, 2, 2)
    assert len(op) == 5
    assert len(ops[0]) == 3
    assert op == ("transpose", 1, 1, 2, 2)
    assert op != ("transpose", 1, 1, 2, 3)
    assert op != ("replace", 1, 1)
    assert list(op) == ["transpose", 1, 1, 2, 2]
    assert op[3] == 2
    assert op[-1] == 2
    with pytest.raises(IndexError):
        op[5]
    with pytest.raises(IndexError):
        ops[0][3]
    assert "src_pos2=2" in repr(op)
    assert "src_pos2" not in repr(ops[0])
    assert [tuple(x) for x in ops] == [("replace", 0, 0), ("transpose", 1, 1, 2, 2), ("delete", 4, 3)]
    assert ops[1:2].as_list() == [("transpose", 1, 1, 2, 2)]

    assert module.Editop("transpose", 1, 1, 2, 2) == op
    with pytest.raises(TypeError):
        module.Editop("transpose", 1, 1)
    with pytest.raises(TypeError):
        module.Editop("replace", 1, 1, 2, 2)


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_transpose_list_ambiguity(module):
    """a list that only contains transpositions is read by its own format, whichever class is constructed"""
    lst = [("transpose", 0, 0, 1, 1)]
    assert module.Editops(lst, 2, 2).as_list() == lst
    assert module.Opcodes([("transpose", 0, 2, 0, 2)], 2, 2).as_list() == [("transpose", 0, 2, 0, 2)]
    for editops in (
        module.Editops(lst, 2, 2),
        module.Editops([("transpose", 1, 1, 2, 2)], 4, 4),
        module.Editops([("transpose", 0, 0, 1, 1), ("transpose", 2, 2, 3, 3)], 4, 4),
        module.Editops([("transpose", 0, 0, 2, 1), ("delete", 1, 1)], 3, 2),
    ):
        opcodes = editops.as_opcodes()
        for convert in (list, lambda ops: ops.as_list()):
            assert module.Opcodes(convert(editops), editops.src_len, editops.dest_len) == opcodes
            assert module.Editops(convert(opcodes), editops.src_len, editops.dest_len) == editops
    for cls in (module.Editops, module.Opcodes):
        with pytest.raises(ValueError):  # noqa: PT011
            cls([module.Editop("transpose", 0, 2, 0, 2)], 2, 2)
        with pytest.raises(ValueError):  # noqa: PT011
            cls([module.Opcode("transpose", 0, 2, 1, 3)], 4, 5)
    # 5-tuples with other tags are still opcodes
    ops = module.Editops([("replace", 0, 1, 0, 1), ("transpose", 1, 3, 1, 3)], 3, 3)
    assert ops.as_list() == [("replace", 0, 0), ("transpose", 1, 1, 2, 2)]


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize(
    "ops",
    [
        # 3 element transpose / 5 element non transpose
        [("transpose", 0, 0)],
        [("replace", 0, 0, 1, 1), ("replace", 1, 1)],
        # pos2 before / equal to pos
        [("transpose", 1, 0, 1, 1)],
        [("transpose", 0, 1, 1, 1)],
        # outside of the strings
        [("transpose", 0, 0, 3, 1)],
        [("transpose", 0, 0, 1, 3)],
        # overlapping transpositions
        [("transpose", 0, 0, 2, 2), ("transpose", 1, 1, 3, 3)],
        [("transpose", 0, 0, 1, 1), ("transpose", 1, 1, 2, 2)],
    ],
)
def test_transpose_invalid_editops(module, ops):
    with pytest.raises((TypeError, ValueError)):
        module.Editops(ops, 3, 3)


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
@pytest.mark.parametrize(
    "ops",
    [
        # only a single character
        [("transpose", 0, 1, 0, 1)],
        # characters in between are inserted and deleted
        [("transpose", 0, 3, 0, 3)],
        # transposition in the source without one in the destination
        [("transpose", 0, 2, 0, 1), ("equal", 2, 3, 1, 2)],
    ],
)
def test_transpose_invalid_opcodes(module, ops):
    with pytest.raises(ValueError):  # noqa: PT011
        module.Opcodes(ops, 3, 3)


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_transpose_opcodes_without_inbetween_ops(module):
    # transposition is not merged with its neighbours
    ops = module.Opcodes(
        [("transpose", 0, 2, 0, 2), ("transpose", 2, 4, 2, 4)],
        4,
        4,
    )
    assert ops.as_list() == [("transpose", 0, 2, 0, 2), ("transpose", 2, 4, 2, 4)]
    assert ops.apply("abcd", "badc") == "badc"

    # in between operations are missing
    editops = module.Editops([("transpose", 0, 0, 2, 1)], 3, 2)
    with pytest.raises(ValueError):  # noqa: PT011
        editops.as_opcodes()


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_transpose_matching_blocks(module):
    ops = module.Editops(
        [("replace", 1, 1), ("transpose", 3, 3, 5, 4), ("delete", 4, 4), ("delete", 6, 5)],
        8,
        6,
    )
    assert ops.as_matching_blocks() == ops.as_opcodes().as_matching_blocks()
    assert [tuple(b) for b in ops.as_matching_blocks()] == [(0, 0, 1), (2, 2, 1), (7, 5, 1), (8, 6, 0)]

    ops = module.Editops([("transpose", 0, 0, 1, 1)], 3, 3)
    assert [tuple(b) for b in ops.as_matching_blocks()] == [(2, 2, 1), (3, 3, 0)]


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_transpose_apply_in_place(module):
    # the characters between the transposed ones are kept, when they are not removed
    ops = module.Editops([("transpose", 0, 0, 2, 2)], 3, 3)
    assert ops.apply("abc", "cba") == "cba"
    ops = module.Editops([("transpose", 0, 0, 2, 2), ("replace", 1, 1)], 3, 3)
    assert ops.apply("abc", "cxa") == "cxa"
    with pytest.raises(IndexError):
        module.Editops([("transpose", 0, 0, 5, 5)], 6, 6).apply("abc", "abcdef")


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_transpose_remove_subsequence(module):
    ops = module.Editops(
        [("insert", 0, 0), ("transpose", 1, 1, 3, 3), ("delete", 2, 2), ("delete", 4, 4)],
        5,
        4,
    )
    # removing the deletes / inserts around a transposition rebases its positions
    result = ops.remove_subsequence(ops[0:1])
    assert result.as_list() == [("transpose", 2, 1, 4, 3), ("delete", 3, 2), ("delete", 5, 4)]
    result = ops.remove_subsequence(ops[2:3])
    assert result.as_list() == [("insert", 0, 0), ("transpose", 1, 1, 2, 3), ("delete", 3, 4)]
    result = ops.remove_subsequence(ops[1:2])
    assert result.as_list() == [("insert", 0, 0), ("delete", 2, 2), ("delete", 4, 4)]
    assert ops.remove_subsequence(ops).as_list() == []


@pytest.mark.parametrize("module", [distance_py, distance_cpp])
def test_remove_subsequence_src_len(module):
    """the result starts from the string after applying the subsequence"""
    ops = module.Editops(Levenshtein.editops("cat", "coat").as_list(), 3, 4)
    mid = ops.apply("cat", "coat")
    rest = ops.remove_subsequence(ops)
    assert (rest.src_len, rest.dest_len) == (len(mid), 4)

    ops = module.Editops([("delete", 1, 1), ("insert", 3, 2)], 4, 4)
    rest = ops.remove_subsequence(ops[0:1])
    assert (rest.src_len, rest.dest_len) == (3, 4)

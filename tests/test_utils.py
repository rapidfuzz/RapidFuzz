from __future__ import annotations

import functools
import sys
import unicodedata

import pytest
from hypothesis import given, strategies as st

from rapidfuzz import (
    fuzz_cpp,
    fuzz_py,
    process_cpp,
    process_py,
    utils,
    utils_cpp,
    utils_py,
)
from rapidfuzz.distance import Levenshtein


def test_fullProcess():
    mixed_strings = [
        "Lorem Ipsum is simply dummy text of the printing and typesetting industry.",
        "C'est la vie",
        "Ça va?",
        "Cães danados",
        "¬Camarões assados",
        "a¬ሴ€耀",
        "Á",
    ]
    mixed_strings_proc = [
        "lorem ipsum is simply dummy text of the printing and typesetting industry",
        "c est la vie",
        "ça va",
        "cães danados",
        "camarões assados",
        "a ሴ 耀",
        "á",
    ]

    for string, proc_string in zip(mixed_strings, mixed_strings_proc, strict=True):
        assert utils_cpp.default_process(string) == proc_string
        assert utils_py.default_process(string) == proc_string


def test_fullProcess_underscore():
    """
    An underscore is not alphanumeric, so it is replaced like any other punctuation
    """
    for string, proc_string in [("hello_world", "hello world"), ("__init__", "init"), ("a_B_c", "a b c")]:
        assert utils_cpp.default_process(string) == proc_string
        assert utils_py.default_process(string) == proc_string


@pytest.mark.parametrize("default_process", [utils_cpp.default_process, utils_py.default_process])
def test_default_process_bytes(default_process):
    """bytes are decoded as latin-1"""
    assert default_process(b"ABC") == "abc"
    assert default_process(b"Hello, World!") == "hello  world"
    assert default_process(b"\xc9t\xe9") == "\xe9t\xe9"
    assert default_process(b"") == ""
    # utf-8 encoded input is not decoded as utf-8: 0xC3 is "Ã" and 0xA9 is "©" in latin-1
    assert default_process("é".encode()) == "\xe3"


@pytest.mark.parametrize("default_process", [utils_cpp.default_process, utils_py.default_process])
@pytest.mark.parametrize("value", [bytearray(b"abc"), memoryview(b"abc"), 1, None, ["a"]])
def test_default_process_invalid_type(default_process, value):
    with pytest.raises(TypeError):
        default_process(value)


def test_fullProcess_unicode14():
    assert utils_cpp.default_process("\U00010570") == "\U00010597"
    assert utils_py.default_process("\U00010570") == "\U00010597"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("කුරුණෑගල", "කුරුණෑගල"),
        ("தமிழ் மொழி", "தமிழ் மொழி"),
        ("राजधानी", "राजधानी"),
        ("ශ්\u200dරී ලංකාව", "ශ්\u200dරී ලංකාව"),
        ("ද\u200d්ධ", "ද\u200d්ධ"),
        ("می\u200cروم", "می\u200cروم"),
        ("👩\u200d💻", ""),
        ("\u200dabc\u200c", "abc"),
        ("a\u200d!b", "a  b"),
        ("!Ä_ΟΔ?", "ä οδ"),
        ("A\u20dd", "a\u20dd"),
        ("\u0301", "\u0301"),
        ("cafe\u0301", "cafe\u0301"),
        ("café", "café"),
        (" \t! ", ""),
    ],
)
def test_default_process_with_marks(text, expected):
    assert utils.default_process_with_marks(text) == expected
    assert utils_cpp.default_process_with_marks(text) == expected
    assert utils_py.default_process_with_marks(text) == expected


@pytest.mark.parametrize("value", [None, b"abc", ["a", "b"]])
@pytest.mark.parametrize("module", [utils_cpp, utils_py], ids=["cpp", "python"])
def test_default_process_with_marks_requires_text(module, value):
    with pytest.raises(TypeError, match="sentence must be a string"):
        module.default_process_with_marks(value)


def test_default_process_with_marks_is_native():
    """
    The C++ implementation uses the bundled unicode database instead of calling the Python implementation
    """
    assert utils_cpp.default_process_with_marks is not utils_py.default_process_with_marks
    assert hasattr(utils_cpp.default_process_with_marks, "_RF_Preprocess")


@pytest.mark.parametrize("processor", [utils_cpp.default_process, utils_cpp.default_process_with_marks])
def test_wrapped_processor(processor):
    @functools.wraps(processor)
    def wrapper(sentence):
        return processor(sentence).removesuffix(" inc")

    s1 = "Acme Inc"
    s2 = "ACME"
    assert fuzz_cpp.ratio(s1, s2, processor=wrapper) == 100
    assert Levenshtein.distance(s1, s2, processor=wrapper) == 0

    kwargs = {"scorer": fuzz_cpp.ratio, "processor": wrapper}
    assert process_cpp.extractOne(s1, [s1], **kwargs) == (s1, 100, 0)
    assert process_cpp.extract(s1, [s1], **kwargs) == [(s1, 100, 0)]
    assert list(process_cpp.extract_iter(s1, [s1], **kwargs)) == [(s1, 100, 0)]
    assert list(process_cpp.extract_iter(s1, {"key": s1}, **kwargs)) == [(s1, 100, "key")]

    pytest.importorskip("numpy")
    assert process_cpp.cdist([s1], [s2], **kwargs)[0, 0] == 100
    assert process_cpp.cpdist([s1], [s2], **kwargs)[0] == 100
    assert process_cpp.Matcher([s2], **kwargs).all([s1])[0, 0] == 100


def _assigned_code_points():
    for code_point in range(sys.maxunicode + 1):
        char = chr(code_point)
        # characters added after the interpreter's unicode version can't be compared.
        if unicodedata.category(char) not in {"Cn", "Cs"}:
            yield char


def test_default_process_with_marks_unicode_database():
    """
    The C++ implementation and the Python implementation agree on every code point
    """
    sentence = " ".join(_assigned_code_points())
    expected = utils_py.default_process_with_marks(sentence)
    result = utils_cpp.default_process_with_marks(sentence)
    if result != expected:
        mismatches = [
            f"U+{ord(char):04X}"
            for char in _assigned_code_points()
            if utils_cpp.default_process_with_marks(char) != utils_py.default_process_with_marks(char)
        ]
        pytest.fail(f"C++ and Python implementations differ for {mismatches[:20]}")


@given(
    sentence=st.text(
        alphabet=st.sampled_from(
            "aZ1 _!'.-\t\u00e4\u0301\u20dd\u200c\u200d\u0915\u093f\u094d"
            "\u0d9a\u0dca\u0dd4\u0dbb\u0b95\u0bcd\u0627\u06cc\U0001f469\U0001f4bb"
        )
    )
)
def test_default_process_with_marks_cpp_matches_python(sentence):
    assert utils_cpp.default_process_with_marks(sentence) == utils_py.default_process_with_marks(sentence)


@pytest.mark.parametrize(
    ("process_backend", "fuzz_backend"),
    [(process_py, fuzz_py), (process_cpp, fuzz_cpp)],
    ids=["python", "cpp"],
)
@pytest.mark.parametrize(
    ("query", "unrelated"),
    [("කුරුණෑගල", "කොළඹ"), ("கொழும்பு", "மட்டக்களப்பு")],
)
def test_mark_preserving_processor_in_extract(process_backend, fuzz_backend, query, unrelated):
    choices = [query, unrelated]
    options = {"scorer": fuzz_backend.WRatio, "score_cutoff": 80}
    legacy_matches = process_backend.extract(query, choices, processor=utils_py.default_process, **options)
    assert [choice for choice, _, _ in legacy_matches] == choices

    matches = process_backend.extract(query, choices, processor=utils.default_process_with_marks, **options)
    assert matches == [(query, 100.0, 0)]


@pytest.mark.parametrize("process_backend", [process_py, process_cpp], ids=["python", "cpp"])
def test_mark_preserving_processor_keeps_sinhala_conjunct_together(process_backend):
    query = "ශ්\u200dරී ලංකාව"
    matches = process_backend.extract(
        query, [query, "රී ලංකාව"], processor=utils.default_process_with_marks, score_cutoff=90
    )
    assert matches == [(query, 100.0, 0)]


@pytest.mark.parametrize("string", ["ΑΣ", "ΑΣ Α", "Σ", "ΑΣ.", "İ", "aİb", "ΑΊΣ", " ΑΣ "])  # noqa: RUF001
def test_final_sigma_and_dotted_i(string):
    for func in ("default_process", "default_process_with_marks"):
        assert getattr(utils_cpp, func)(string) == getattr(utils_py, func)(string)

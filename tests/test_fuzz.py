from __future__ import annotations

import platform
import random
import sys
from array import array
from math import nextafter

import pytest

from rapidfuzz import fuzz_cpp, fuzz_py, utils_cpp, utils_py
from rapidfuzz._feature_detector import X86_64_V3, supports
from rapidfuzz.distance import ScoreAlignment

from .common import FalseyProcessor, requires_double_precision, symmetric_scorer_tester

# every implementation, the first one is the pure Python reference
fuzz_modules = [fuzz_py, fuzz_cpp]
try:
    if supports(X86_64_V3):
        from rapidfuzz import fuzz_cpp_x86_64_v3

        fuzz_modules.append(fuzz_cpp_x86_64_v3)
except ImportError:
    pass


def _compare_all(name, *args, **kwargs):
    results = [symmetric_scorer_tester(getattr(mod, name), *args, **kwargs) for mod in fuzz_modules]
    for res in results[1:]:
        assert pytest.approx(res) == results[0]
    return results[0]


class fuzz:
    @staticmethod
    def ratio(*args, **kwargs):
        return _compare_all("ratio", *args, **kwargs)

    @staticmethod
    def partial_ratio(*args, **kwargs):
        return _compare_all("partial_ratio", *args, **kwargs)

    @staticmethod
    def partial_ratio_alignment(*args, **kwargs):
        results = [mod.partial_ratio_alignment(*args, **kwargs) for mod in fuzz_modules]
        for res in results[1:]:
            if res is None or results[0] is None:
                assert res == results[0]
            else:
                assert pytest.approx(res[0]) == results[0][0]
                assert list(res)[1:] == list(results[0])[1:]
        return results[0]

    @staticmethod
    def token_sort_ratio(*args, **kwargs):
        return _compare_all("token_sort_ratio", *args, **kwargs)

    @staticmethod
    def token_set_ratio(*args, **kwargs):
        return _compare_all("token_set_ratio", *args, **kwargs)

    @staticmethod
    def token_ratio(*args, **kwargs):
        return _compare_all("token_ratio", *args, **kwargs)

    @staticmethod
    def partial_token_sort_ratio(*args, **kwargs):
        return _compare_all("partial_token_sort_ratio", *args, **kwargs)

    @staticmethod
    def partial_token_set_ratio(*args, **kwargs):
        return _compare_all("partial_token_set_ratio", *args, **kwargs)

    @staticmethod
    def partial_token_ratio(*args, **kwargs):
        return _compare_all("partial_token_ratio", *args, **kwargs)

    @staticmethod
    def WRatio(*args, **kwargs):
        return _compare_all("WRatio", *args, **kwargs)

    @staticmethod
    def QRatio(*args, **kwargs):
        return _compare_all("QRatio", *args, **kwargs)


scorers = [
    fuzz.ratio,
    fuzz.partial_ratio,
    fuzz.token_sort_ratio,
    fuzz.token_set_ratio,
    fuzz.token_ratio,
    fuzz.partial_token_sort_ratio,
    fuzz.partial_token_set_ratio,
    fuzz.partial_token_ratio,
    fuzz.WRatio,
    fuzz.QRatio,
]


def test_no_processor():
    assert fuzz.ratio("new york mets", "new york mets") == 100
    assert fuzz.ratio("new york mets", "new YORK mets") != 100


SCORERS = [
    "ratio",
    "partial_ratio",
    "token_sort_ratio",
    "token_set_ratio",
    "partial_token_sort_ratio",
    "partial_token_set_ratio",
    "token_ratio",
    "partial_token_ratio",
    "WRatio",
    "QRatio",
]


@pytest.mark.parametrize("module", fuzz_modules)
@pytest.mark.parametrize("scorer", [*SCORERS, "partial_ratio_alignment"])
@pytest.mark.parametrize("s1", ["abc def", None])
def test_nan_score_cutoff(module, scorer, s1):
    with pytest.raises(ValueError, match="score_cutoff"):
        getattr(module, scorer)(s1, "abc def", score_cutoff=float("nan"))


@requires_double_precision
@pytest.mark.parametrize("module", fuzz_modules)
@pytest.mark.parametrize("scorer", SCORERS)
def test_scorer_at_exact_score_cutoff(module, scorer):
    func = getattr(module, scorer)
    rng = random.Random(42)
    pairs = [("voice", "voices!"), ("cat", "category")]
    for _ in range(300):
        s1 = "".join(rng.choice("abc ") for _ in range(rng.randint(1, 14)))
        s2 = "".join(rng.choice("abc ") for _ in range(rng.randint(1, 30)))
        pairs.append((s1, s2))

    for s1, s2 in pairs:
        score = func(s1, s2)
        if 0 < score < 100:
            assert func(s1, s2, score_cutoff=score) == score
            assert func(s1, s2, score_cutoff=nextafter(score, 100)) == 0


def test_partial_ratio():
    assert fuzz.partial_ratio("new york mets", "the wonderful new york mets") == 100


@pytest.mark.parametrize("token", [-1, 0x110000])
def test_token_hashes_outside_unicode(token):
    # An EM SPACE still separates tokens, but the hash itself must be preserved.
    left = [token, 0x2003, 65]
    right = [65, 0x2003, token]
    assert fuzz.token_sort_ratio(left, right) == 100
    assert fuzz.token_set_ratio(left, [65]) == 100
    assert fuzz.token_sort_ratio(left, [65]) == 50
    assert fuzz.token_sort_ratio(left, [66, 0x2003, 65]) == pytest.approx(200 / 3)


def test_token_hashes_are_not_rehashed():
    # Rehashing the unsigned representation of -1 would conflate these tokens.
    assert fuzz.token_sort_ratio([-1], [hash((1 << 64) - 1)]) == 0


def test_token_float_array():
    assert fuzz.token_sort_ratio(array("d", [1.5, 32, 2.5]), array("d", [2.5, 32, 1.5])) == 100


@pytest.mark.parametrize(
    "scorer",
    [
        fuzz.token_sort_ratio,
        fuzz.token_set_ratio,
        fuzz.token_ratio,
        fuzz.partial_token_sort_ratio,
        fuzz.partial_token_set_ratio,
        fuzz.partial_token_ratio,
    ],
)
@pytest.mark.parametrize("other", ["apple red juice", list(b"apple red juice")])
def test_mixed_byte_tokens(scorer, other):
    assert scorer(b"red apple", other) == scorer(b"red apple", b"apple red juice")


@pytest.mark.parametrize(
    "scorer",
    [
        fuzz.token_sort_ratio,
        fuzz.token_set_ratio,
        fuzz.token_ratio,
        fuzz.partial_token_sort_ratio,
        fuzz.partial_token_set_ratio,
        fuzz.partial_token_ratio,
        fuzz.WRatio,
    ],
)
def test_byte_tokens_split_like_latin1(scorer):
    # 0x1C-0x1F, 0x85 and 0xA0 separate words as well, which bytes.split() misses
    for sep in map(chr, range(256)):
        # PyPy bug: str.split() does not split on 0x1C-0x1F, which breaks the pure Python implementation
        if platform.python_implementation() == "PyPy" and "\x1c" <= sep <= "\x1f":
            continue
        s1 = f"new{sep}york"
        assert scorer(s1.encode("latin-1"), b"york new") == scorer(s1, "york new")


@pytest.mark.parametrize("typecode", ["f", "d"])
def test_float_array_is_hashed(typecode):
    # float arrays are hashed like list elements, so both must compare equal
    values = [1.5, 2.5, 3.5]
    assert fuzz.ratio(array(typecode, values), values) == 100
    assert fuzz.ratio(array(typecode, values), array(typecode, [1.5, 2.5, 4.5])) == pytest.approx(200 / 3)


def test_token_sort_ratio():
    assert fuzz.token_sort_ratio("new york mets", "new york mets") == 100


def testPartialTokenSortRatio():
    assert fuzz.partial_token_sort_ratio("new york mets", "new york mets") == 100
    assert fuzz.partial_token_sort_ratio("new york mets vs atlanta braves", "atlanta braves vs new york mets") == 100


def testTokenSetRatio():
    assert fuzz.token_set_ratio("new york mets vs atlanta braves", "atlanta braves vs new york mets") == 100
    assert fuzz.token_set_ratio("js", "vue js") == 100


def testPartialTokenSetRatio():
    assert fuzz.partial_token_set_ratio("new york mets vs atlanta braves", "atlanta braves vs new york mets") == 100


def testQuickRatioEqual():
    assert fuzz.QRatio("new york mets", "new york mets", processor=utils_cpp.default_process) == 100
    assert fuzz.QRatio("new york mets", "new york mets", processor=utils_py.default_process) == 100


def testQuickRatioCaseInsensitive():
    assert fuzz.QRatio("new york mets", "new YORK mets", processor=utils_cpp.default_process) == 100
    assert fuzz.QRatio("new york mets", "new YORK mets", processor=utils_py.default_process) == 100


def testQuickRatioNotEqual():
    assert fuzz.QRatio("new york mets", "the wonderful new york mets") != 100


def testWRatioEqual():
    assert fuzz.WRatio("new york mets", "new york mets", processor=utils_cpp.default_process) == 100
    assert fuzz.WRatio("new york mets", "new york mets", processor=utils_py.default_process) == 100


def testWRatioCaseInsensitive():
    assert fuzz.WRatio("new york mets", "new YORK mets", processor=utils_cpp.default_process) == 100
    assert fuzz.WRatio("new york mets", "new YORK mets", processor=utils_py.default_process) == 100


def testWRatioPartialMatch():
    # a partial match is scaled by .9
    assert fuzz.WRatio("new york mets", "the wonderful new york mets") == 90


def testWRatioMisorderedMatch():
    # misordered full matches are scaled by .95
    assert fuzz.WRatio("new york mets vs atlanta braves", "atlanta braves vs new york mets") == 95


def testWRatioUnicode():
    assert fuzz.WRatio("new york mets", "new york mets") == 100


def test_issue452():
    assert pytest.approx(fuzz.WRatio("hello", "hello" + "abcde" * 7)) == 90


def testQRatioUnicode():
    assert fuzz.WRatio("new york mets", "new york mets") == 100


def test_issue76():
    assert pytest.approx(fuzz.partial_ratio("physics 2 vid", "study physics physics 2")) == 81.81818
    assert fuzz.partial_ratio("physics 2 vid", "study physics physics 2 video") == 100


def test_issue90():
    assert pytest.approx(fuzz.partial_ratio("ax b", "a b a c b")) == 85.71428


def test_issue138():
    str1 = "a" * 65
    str2 = "a" + chr(256) + "a" * 63
    assert pytest.approx(fuzz.partial_ratio(str1, str2)) == 99.22481


@pytest.mark.parametrize("impl", fuzz_modules)
@pytest.mark.parametrize(("left", "right"), [("abc", "xabcx"), ("abc", "abc"), ("xabcx", "abc"), ("abc", "xyz")])
def test_partial_ratio_alignment_score_is_float(impl, left, right):
    """the score is always a float, also for exact matches"""
    assert isinstance(impl.partial_ratio_alignment(left, right).score, float)


@pytest.mark.parametrize("impl", fuzz_modules)
def test_partial_ratio_at_exact_score_cutoff(impl):
    left, right = "aaaaba", "aab aaa bab"
    alignment = impl.partial_ratio_alignment(left, right)
    assert 0 < alignment.score < 100
    assert impl.partial_ratio_alignment(left, right, score_cutoff=alignment.score) == alignment
    assert impl.partial_ratio(left, right, score_cutoff=alignment.score) == alignment.score


@pytest.mark.parametrize(
    ("s1", "s2"),
    [
        # tie between prefixes
        ("aabbbbab", "aaabaaba"),
        ("abaaabab", "abbbbaba"),
        # tie between windows
        ("aa", "babb"),
        ("aa", "babc"),
        ("a", "bababa"),
        ("a", "bababb"),
        # tie between suffixes
        ("aaacaa", "cabbcaa"),
        ("aabaaa", "babbaba"),
        # tie between candidates of equal length
        ("ab", "aa"),
        ("ab", "ba"),
        # no common characters
        ("b", "aaa"),
        ("a", "bb"),
    ],
)
def test_partial_ratio_alignment_ties(s1, s2):
    """
    When multiple alignments have the same score, the C++ and Python implementations
    have to return the same one. The fuzz wrapper above checks this.
    """
    fuzz.partial_ratio_alignment(s1, s2)
    fuzz.partial_ratio_alignment(s2, s1)


def test_partial_ratio_alignment():
    a = "a certain string"
    s = "certain"
    assert fuzz.partial_ratio_alignment(s, a) == ScoreAlignment(100, 0, len(s), 2, 2 + len(s))
    assert fuzz.partial_ratio_alignment(a, s) == ScoreAlignment(100, 2, 2 + len(s), 0, len(s))
    assert fuzz.partial_ratio_alignment(None, "test") is None
    assert fuzz.partial_ratio_alignment("test", None) is None

    assert fuzz.partial_ratio_alignment("test", "tesx", score_cutoff=90) is None


def test_issue196():
    """
    fuzz.WRatio did not work correctly with score_cutoffs
    """
    assert pytest.approx(fuzz.WRatio("South Korea", "North Korea")) == 81.81818
    assert fuzz.WRatio("South Korea", "North Korea", score_cutoff=85.4) == 0.0
    assert fuzz.WRatio("South Korea", "North Korea", score_cutoff=85.5) == 0.0


def test_wratio_score_cutoff():
    """
    WRatio returned scores below score_cutoff when its internally scaled
    score_cutoff exceeded 100
    """
    assert fuzz.WRatio("b", " b daadabbb") == 60.0
    assert fuzz.WRatio("b", " b daadabbb", score_cutoff=59.9) == 60.0
    assert fuzz.WRatio("b", " b daadabbb", score_cutoff=61) == 0.0


@pytest.mark.parametrize("impl", fuzz_modules)
@pytest.mark.parametrize(
    "scorer_name",
    [
        "ratio",
        "partial_ratio",
        "token_sort_ratio",
        "token_set_ratio",
        "token_ratio",
        "partial_token_sort_ratio",
        "partial_token_set_ratio",
        "partial_token_ratio",
        "WRatio",
        "QRatio",
    ],
)
def test_score_cutoff_above_100(impl, scorer_name):
    """
    a score_cutoff above 100 can never be reached
    """
    scorer = getattr(impl, scorer_name)
    assert scorer("abcd", "abcd") == 100.0
    assert scorer("abcd", "abcd", score_cutoff=100) == 100.0
    assert scorer("abcd", "abcd", score_cutoff=100.1) == 0.0
    # two empty strings take an early exit, which must respect the cutoff as well
    assert scorer("", "", score_cutoff=100.1) == 0.0


def test_partial_ratio_alignment_score_cutoff_above_100():
    """
    a score_cutoff above 100 can never be reached, not even by two empty strings
    """
    assert fuzz.partial_ratio_alignment("abcd", "abcd", score_cutoff=100.1) is None
    assert fuzz.partial_ratio_alignment("", "", score_cutoff=100.1) is None


def test_issue231():
    str1 = "er merkantilismus förderte handle und verkehr mit teils marktkonformen, teils dirigistischen maßnahmen."
    str2 = "ils marktkonformen, teils dirigistischen maßnahmen. an der schwelle zum 19. jahrhundert entstand ein neu"

    alignment = fuzz.partial_ratio_alignment(str1, str2)
    assert alignment.src_start == 0
    assert alignment.src_end == 103
    assert alignment.dest_start == 0
    assert alignment.dest_end == 51


def test_empty_string():
    """
    when both strings are empty this is either a perfect match or no match
    See https://github.com/rapidfuzz/RapidFuzz/issues/110
    """
    # perfect match
    assert fuzz.ratio("", "") == 100
    assert fuzz.partial_ratio("", "") == 100
    assert fuzz.token_sort_ratio("", "") == 100
    assert fuzz.partial_token_sort_ratio("", "") == 100
    assert fuzz.token_ratio("", "") == 100
    assert fuzz.partial_token_ratio("", "") == 100

    # no match
    assert fuzz.WRatio("", "") == 0
    assert fuzz.QRatio("", "") == 0
    assert fuzz.token_set_ratio("", "") == 0
    assert fuzz.partial_token_set_ratio("", "") == 0

    # perfect match when no words
    assert fuzz.token_set_ratio("    ", "    ") == 0
    assert fuzz.partial_token_set_ratio("    ", "    ") == 0


@pytest.mark.parametrize("scorer", scorers)
def test_invalid_input(scorer):
    """
    when invalid types are passed to a scorer an exception should be thrown
    """
    with pytest.raises(TypeError):
        scorer(1, 1, catch_exceptions=True)


def unicodeArray(text):
    if sys.version_info >= (3, 13, 0):
        return array("w", list(text))
    return array("u", text)


@pytest.mark.parametrize("scorer", scorers)
def test_array(scorer):
    """
    arrays should be supported and treated in a compatible way to strings
    """
    # todo add support in pure python implementation
    assert scorer(
        unicodeArray("the wonderful new york mets"),
        unicodeArray("the wonderful new york mets"),
    )
    assert scorer("the wonderful new york mets", unicodeArray("the wonderful new york mets"))
    assert scorer(unicodeArray("the wonderful new york mets"), "the wonderful new york mets")


@pytest.mark.parametrize("scorer", scorers)
def test_bytes(scorer):
    """
    bytes should be supported and treated in a compatible way to strings
    """
    assert scorer(b"the wonderful new york mets", b"the wonderful new york mets") == 100
    assert scorer("the wonderful new york mets", b"the wonderful new york mets") == 100
    assert scorer(b"the wonderful new york mets", "the wonderful new york mets") == 100


@pytest.mark.parametrize("scorer", scorers)
def test_none_string(scorer):
    """
    when None is passed to a scorer the result should always be 0
    """
    assert scorer("test", None) == 0
    assert scorer(None, "test") == 0


@pytest.mark.parametrize("scorer", scorers)
def test_nan_string(scorer):
    """
    when float("nan") is passed to a scorer the result should always be 0
    """
    assert scorer("test", float("nan")) == 0
    assert scorer(float("nan"), "test") == 0


@pytest.mark.parametrize("scorer", scorers)
def test_simple_unicode_tests(scorer):
    """
    some very simple tests using unicode with scorers
    to catch relatively obvious implementation errors
    """
    s1 = "ÁÄ"
    s2 = "ABCD"
    assert scorer(s1, s2) == 0
    assert scorer(s1, s1) == 100


@pytest.mark.parametrize(
    "processor",
    [
        utils_cpp.default_process,
        lambda s: utils_cpp.default_process(s),  # noqa: PLW0108
        utils_py.default_process,
        lambda s: utils_py.default_process(s),  # noqa: PLW0108
        FalseyProcessor(),
    ],
)
@pytest.mark.parametrize("scorer", scorers)
def test_scorer_case_insensitive(processor, scorer):
    """
    each scorer should be able to preprocess strings properly
    """
    assert scorer("new york mets", "new YORK mets", processor=processor) == 100


@pytest.mark.parametrize("processor", [None, lambda s: s])
def test_ratio_case_censitive(processor):
    assert fuzz.ratio("new york mets", "new YORK mets", processor=processor) != 100


@pytest.mark.parametrize("scorer", scorers)
def test_custom_processor(scorer):
    """
    Any scorer should accept any type as s1 and s2, as long as it is a string
    after preprocessing.
    """
    s1 = ["chicago cubs vs new york mets", "CitiField", "2011-05-11", "8pm"]
    s2 = ["chicago cubs vs new york mets", "CitiFields", "2012-05-11", "9pm"]
    s3 = ["different string", "CitiFields", "2012-05-11", "9pm"]
    assert scorer(s1, s2, processor=lambda event: event[0]) == 100
    assert scorer(s2, s3, processor=lambda event: event[0]) != 100


@pytest.mark.parametrize("scorer", scorers)
def testIssue206(scorer):
    """
    test correct behavior of score_cutoff
    """
    score1 = scorer("South Korea", "North Korea")
    score2 = scorer("South Korea", "North Korea", score_cutoff=score1 - 0.0001)
    assert score1 == score2


@pytest.mark.parametrize("scorer", scorers)
def test_help(scorer):
    """
    test that all help texts can be printed without throwing an exception,
    since they are implemented in C++ as well
    """
    help(scorer)


def testIssue257():
    s1 = "aaaaaaaaaaaaaaaaaaaaaaaabacaaaaaaaabaaabaaaaaaaababbbbbbbbbbabbcb"
    s2 = "aaaaaaaaaaaaaaaaaaaaaaaababaaaaaaaabaaabaaaaaaaababbbbbbbbbbabbcb"
    score = fuzz.partial_ratio(s1, s2)
    assert pytest.approx(score) == 98.46153846153847
    score = fuzz.partial_ratio(s2, s1)
    assert pytest.approx(score) == 98.46153846153847

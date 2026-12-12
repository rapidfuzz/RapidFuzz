# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann
from __future__ import annotations

from array import array
from enum import Enum, auto
from sys import maxunicode

from rapidfuzz._common_py import (
    conv_sequences,
    cutoff_norm_dist_to_dist,
    cutoff_percent_to_dist,
    cutoff_percent_to_norm_dist,
    cutoff_unscale,
)
from rapidfuzz._utils import ScorerFlag, add_scorer_attrs, is_none, setupPandas
from rapidfuzz.distance import ScoreAlignment
from rapidfuzz.distance.Indel_py import (
    distance as indel_distance,
    normalized_similarity as indel_normalized_similarity,
)


def get_scorer_flags_fuzz(**_kwargs):
    return {
        "optimal_score": 100,
        "worst_score": 0,
        "flags": ScorerFlag.RESULT_F64 | ScorerFlag.SYMMETRIC,
    }


fuzz_attribute = {"get_scorer_flags": get_scorer_flags_fuzz}


def _norm_distance(dist, lensum, score_cutoff):
    score = (100 - 100 * dist / lensum) if lensum else 100
    return score if score >= score_cutoff else 0


def _split_sequence(seq):
    if isinstance(seq, (str, bytes)):
        return seq.split()

    splitted_seq = [[]]
    for x in seq:
        # Only valid code points can be whitespace.
        if x <= maxunicode and chr(x).isspace():
            splitted_seq.append([])
        else:
            splitted_seq[-1].append(x)

    return [tuple(x) for x in splitted_seq if x]


def _split_sequences(s1, s2):
    s1, s2 = conv_sequences(s1, s2)
    tokens_a = _split_sequence(s1)
    tokens_b = _split_sequence(s2)
    # In mixed comparisons, bytes tokens must match the other sequence's tuples of integers.
    if isinstance(s1, bytes) and not isinstance(s2, bytes):
        tokens_a = [tuple(token) for token in tokens_a]
    elif isinstance(s2, bytes) and not isinstance(s1, bytes):
        tokens_b = [tuple(token) for token in tokens_b]
    return tokens_a, tokens_b


def _join_splitted_sequence(seq_list):
    if not seq_list:
        return ""
    if isinstance(next(iter(seq_list)), str):
        return " ".join(seq_list)
    if isinstance(next(iter(seq_list)), bytes):
        return b" ".join(seq_list)

    # an unsigned array is not converted (hashed) again by conv_sequence
    joined = array("Q")
    for seq in seq_list:
        joined.extend(seq)
        joined.append(ord(" "))
    return joined[:-1]


def ratio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the normalized Indel similarity.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    See Also
    --------
    rapidfuzz.distance.Indel.normalized_similarity : Normalized Indel similarity

    Notes
    -----
    .. image:: img/ratio.svg

    Examples
    --------
    >>> fuzz.ratio("this is a test", "this is a test!")
    96.55171966552734
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    if score_cutoff is not None and score_cutoff > 100:
        return 0

    score = indel_normalized_similarity(s1, s2, processor=processor) * 100
    return score if score_cutoff is None or score >= score_cutoff else 0.0


class _Section(Enum):
    """sections of s2 that partial_ratio compares against s1"""

    PREFIX = auto()  # s2[:length] with length < len(s1)
    WINDOW = auto()  # s2[start:start + len(s1)]
    SUFFIX = auto()  # s2[start:] with a length < len(s1)


def _seaweed_lcs(s1, s2, update):
    """
    Semi-local LCS (seaweed combing, Tiskin 2008) for all substrings of s2 that partial_ratio
    considers. This assumes 0 < len(s1) <= len(s2). Runs in O(len1 * len2) time and
    O(len1 + len2) memory. See fuzz_impl.hpp for a description of the algorithm.
    """
    len1 = len(s1)
    len2 = len(s2)

    # hstrand[len1 - 1 - i] is the strand leaving row i on the right,
    # vstrand[j] is the strand leaving column j at the bottom
    hstrand = list(range(len1))
    vstrand = list(range(len1, len1 + len2))

    for i, ch1 in enumerate(s1):
        hs = hstrand[len1 - 1 - i]
        for j, ch2 in enumerate(s2):
            vs = vstrand[j]
            # in a match cell the strands never cross. In a mismatch cell they cross
            # unless they already crossed before
            if ch1 == ch2 or hs > vs:
                vstrand[j] = hs
                hs = vs
        hstrand[len1 - 1 - i] = hs

    # end_col[s]: bottom column where the strand starting at top column s ends
    # start_col[t]: top column where the strand ending at bottom column t started
    # -1 if the strand enters/leaves through a side instead
    end_col = [-1] * len2
    start_col = [-1] * len2
    for t, strand in enumerate(vstrand):
        if strand >= len1:
            start_col[t] = strand - len1
            end_col[strand - len1] = t

    # lcs(s1, s2[i:j]) = (j - i) - number of strands that start and end in the columns [i, j)
    inside = 0
    for k in range(len1):
        e = end_col[k]
        b = start_col[k]
        inside += (0 <= e <= k) + (0 <= b <= k) - (e == k)
        if k + 1 < len1:
            update(k + 1 - inside, 0, k + 1, _Section.PREFIX)
        else:
            update(len1 - inside, 0, len1, _Section.WINDOW)

    for i in range(len2 - len1):
        j = i + len1
        e = end_col[i]
        b = start_col[i]
        inside -= (i <= e < j) + (i <= b < j) - (e == i)
        e = end_col[j]
        b = start_col[j]
        inside += (i < e <= j) + (i < b <= j) - (e == j)
        update(len1 - inside, i + 1, j + 1, _Section.WINDOW)

    for k in range(len2 - len1, len2 - 1):
        e = end_col[k]
        b = start_col[k]
        inside -= (k <= e < len2) + (k <= b < len2) - (e == k)
        update(len2 - k - 1 - inside, k + 1, len2, _Section.SUFFIX)


def _indel_normalized_similarity_from_lcs(lcs, lensum, score_cutoff):
    """
    normalized indel similarity (in percent) calculated the same way as
    CachedIndel::normalized_similarity does for a given LCS, including the handling of score_cutoff.
    score_cutoff is in percent
    """
    cutoff_score = cutoff_percent_to_norm_dist(score_cutoff)
    cutoff_distance = cutoff_norm_dist_to_dist(lensum, cutoff_score)
    dist = lensum - 2 * lcs
    if dist > cutoff_distance:
        dist = cutoff_distance + 1
    norm_dist = dist / lensum if lensum else 0.0
    if norm_dist > cutoff_score:
        norm_dist = 1.0
    norm_sim = 1.0 - norm_dist
    score = norm_sim * 100
    return score if score >= score_cutoff else 0.0


def _partial_ratio_impl(s1, s2, _score_cutoff):
    """
    implementation of partial_ratio. This assumes len(s1) <= len(s2).

    The candidates come from a single seaweed combing pass and are compared while they are
    produced. The first best one is returned. In contrast to _partial_ratio_alignment_impl this
    does not try to find the same alignment as the C++ implementation, since only the score is
    used. The score cutoff is not used (_score_cutoff).
    """
    len1 = len(s1)
    res = ScoreAlignment(0, 0, len1, 0, len1)
    if not len1:
        return res

    best_lcs = 0
    best_len = len1
    best_start = 0

    def update(lcs, start, end, _section):
        nonlocal best_lcs, best_len, best_start
        # candidate a is better than candidate b if lcs_a / (len1 + len_a) > lcs_b / (len1 + len_b)
        if lcs * (len1 + best_len) > best_lcs * (len1 + end - start):
            best_lcs, best_len, best_start = lcs, end - start, start

    _seaweed_lcs(s1, s2, update)

    if best_lcs:
        res.score = _indel_normalized_similarity_from_lcs(best_lcs, len1 + best_len, 0)
        res.dest_start = best_start
        res.dest_end = best_start + best_len
    return res


def _partial_ratio_alignment_impl(s1, s2, score_cutoff):
    """
    implementation of partial_ratio_alignment. This assumes len(s1) <= len(s2).
    score_cutoff is in percent.

    All scores come from a single seaweed combing pass. The candidates are then checked in
    exactly the same order as in the C++ implementation, so that both implementations
    return the same alignment when several alignments have the same score.
    """
    len1 = len(s1)
    len2 = len(s2)
    res = ScoreAlignment(0, 0, len1, 0, len1)
    if not len1:
        return res

    # the C++ implementation does not check the candidates in the order they are produced in,
    # so keep them until all of them are known
    prefix_lcs = [0] * (len1 + 1)
    window_lcs = [0] * (len2 - len1 + 1)
    suffix_lcs = [0] * len2

    def update(lcs, start, end, section):
        if section is _Section.PREFIX:
            prefix_lcs[end] = lcs
        elif section is _Section.WINDOW:
            window_lcs[start] = lcs
        else:
            suffix_lcs[start] = lcs

    _seaweed_lcs(s1, s2, update)
    # for len1 == len2 the full string is checked as a prefix
    prefix_lcs[len1] = window_lcs[0]

    if len2 > len1:
        maximum = len1 * 2
        # cutoff_dist is exclusive: only a window with a smaller distance is an improvement
        cutoff_dist = cutoff_percent_to_dist(maximum, score_cutoff) + 1
        best_dist = None
        # distance of the windows s2[i:i + len1], computed lazily like in the C++ implementation
        scores = [None] * (len2 - len1)
        windows = [(0, len2 - len1 - 1)]

        while windows:
            new_windows = []
            for first, last in windows:
                if scores[first] is None:
                    scores[first] = maximum - 2 * window_lcs[first]
                    if scores[first] < cutoff_dist:
                        cutoff_dist = best_dist = scores[first]
                        res.dest_start = first
                        res.dest_end = first + len1
                        if best_dist == 0:
                            res.score = 100
                            return res
                if scores[last] is None:
                    scores[last] = maximum - 2 * window_lcs[last]
                    if scores[last] < cutoff_dist:
                        cutoff_dist = best_dist = scores[last]
                        res.dest_start = last
                        res.dest_end = last + len1
                        if best_dist == 0:
                            res.score = 100
                            return res

                cell_diff = last - first
                if cell_diff == 1:
                    continue

                # find the minimum score possible in the range first <-> last
                known_edits = abs(scores[first] - scores[last])
                # half of the cells that are not needed for known_edits can lead to a better score
                max_score_improvement = (cell_diff - known_edits // 2) // 2 * 2
                min_score = min(scores[first], scores[last]) - max_score_improvement
                if min_score < cutoff_dist:
                    center = cell_diff // 2
                    new_windows.append((first, first + center))
                    new_windows.append((first + center, last))

            windows = new_windows

        if best_dist is not None:
            score = (1.0 - best_dist / maximum) * 100
            if score >= score_cutoff:
                score_cutoff = res.score = score

    # iterate from the longest prefix down. For len2 > len1 the prefix of length len1
    # was already handled by the window search
    prefix_start = len1 - 1 if len2 > len1 else len1
    for i in range(prefix_start, 0, -1):
        ls_ratio = _indel_normalized_similarity_from_lcs(prefix_lcs[i], len1 + i, score_cutoff)
        if ls_ratio > res.score:
            score_cutoff = res.score = ls_ratio
            res.dest_start = 0
            res.dest_end = i
            if res.score == 100:
                return res

    # for len1 == len2 the full string was already checked in the prefix loop
    suffix_start = len2 - len1 if len2 > len1 else 1
    for i in range(suffix_start, len2):
        lcs = window_lcs[i] if i == len2 - len1 else suffix_lcs[i]
        ls_ratio = _indel_normalized_similarity_from_lcs(lcs, len1 + len2 - i, score_cutoff)
        if ls_ratio > res.score:
            score_cutoff = res.score = ls_ratio
            res.dest_start = i
            res.dest_end = len2
            if res.score == 100:
                return res

    return res


def _partial_ratio_search(s1, s2, processor, score_cutoff, impl):
    setupPandas()
    if is_none(s1) or is_none(s2):
        return None

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    if score_cutoff is None:
        score_cutoff = 0

    if len(s1) == 0 and len(s2) == 0:
        if score_cutoff > 100:
            return None
        return ScoreAlignment(100.0, 0, 0, 0, 0)

    s1, s2 = conv_sequences(s1, s2)
    len1 = len(s1)
    len2 = len(s2)
    if len1 <= len2:
        shorter = s1
        longer = s2
    else:
        shorter = s2
        longer = s1

    res = impl(shorter, longer, score_cutoff)
    if res.score != 100 and len1 == len2:
        score_cutoff = max(score_cutoff, res.score)
        res2 = impl(longer, shorter, score_cutoff)
        if res2.score > res.score:
            res = ScoreAlignment(res2.score, res2.dest_start, res2.dest_end, res2.src_start, res2.src_end)

    if res.score < score_cutoff:
        return None

    if len1 <= len2:
        return res

    return ScoreAlignment(res.score, res.dest_start, res.dest_end, res.src_start, res.src_end)


def partial_ratio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Searches for the optimal alignment of the shorter string in the
    longer string and returns the fuzz.ratio for this alignment.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Notes
    -----
    Depending on the length of the needle (shorter string) different
    implementations are used to improve the performance.

    short needle (length ≤ 64):
        When using a short needle length the fuzz.ratio is calculated for all
        alignments that could result in an optimal alignment. It is
        guaranteed to find the optimal alignment. For short needles this is very
        fast, since for them fuzz.ratio runs in ``O(N)`` time. This results in a worst
        case performance of ``O(NM)``.

    .. image:: img/partial_ratio_short_needle.svg

    long needle (length > 64):
        For long needles a similar implementation to FuzzyWuzzy is used.
        This implementation only considers alignments which start at one
        of the longest common substrings. This results in a worst case performance
        of ``O(N[N/64]M)``. However usually most of the alignments can be skipped.
        The following Python code shows the concept:

        .. code-block:: python

            blocks = SequenceMatcher(None, needle, longer, False).get_matching_blocks()
            score = 0
            for block in blocks:
                long_start = block[1] - block[0] if (block[1] - block[0]) > 0 else 0
                long_end = long_start + len(shorter)
                long_substr = longer[long_start:long_end]
                score = max(score, fuzz.ratio(needle, long_substr))

        This is a lot faster than checking all possible alignments. However it
        only finds one of the best alignments and not necessarily the optimal one.

    .. image:: img/partial_ratio_long_needle.svg

    Examples
    --------
    >>> fuzz.partial_ratio("this is a test", "this is a test!")
    100.0
    """
    alignment = _partial_ratio_search(s1, s2, processor, score_cutoff, _partial_ratio_impl)
    if alignment is None:
        return 0

    return alignment.score


def partial_ratio_alignment(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Searches for the optimal alignment of the shorter string in the
    longer string and returns the fuzz.ratio and the corresponding
    alignment.

    Parameters
    ----------
    s1 : str | bytes
        First string to compare.
    s2 : str | bytes
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff None is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    alignment : ScoreAlignment, optional
        alignment between s1 and s2 with the score as a float between 0 and 100

    Examples
    --------
    >>> s1 = "a certain string"
    >>> s2 = "cetain"
    >>> res = fuzz.partial_ratio_alignment(s1, s2)
    >>> res
    ScoreAlignment(score=83.33333333333334, src_start=2, src_end=8, dest_start=0, dest_end=6)

    Using the alignment information it is possible to calculate the same fuzz.ratio

    >>> fuzz.ratio(s1[res.src_start:res.src_end], s2[res.dest_start:res.dest_end])
    83.33333333333334
    """
    return _partial_ratio_search(s1, s2, processor, score_cutoff, _partial_ratio_alignment_impl)


def token_sort_ratio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Sorts the words in the strings and calculates the fuzz.ratio between them

    Parameters
    ----------
    s1 : str
        First string to compare.
    s2 : str
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Notes
    -----
    .. image:: img/token_sort_ratio.svg

    Examples
    --------
    >>> fuzz.token_sort_ratio("fuzzy wuzzy was a bear", "wuzzy fuzzy was a bear")
    100.0
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    sorted_s1 = _join_splitted_sequence(sorted(_split_sequence(s1)))
    sorted_s2 = _join_splitted_sequence(sorted(_split_sequence(s2)))
    return ratio(sorted_s1, sorted_s2, score_cutoff=score_cutoff)


def token_set_ratio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Compares the words in the strings based on unique and common words between them
    using fuzz.ratio

    Parameters
    ----------
    s1 : str
        First string to compare.
    s2 : str
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Notes
    -----
    .. image:: img/token_set_ratio.svg

    Examples
    --------
    >>> fuzz.token_sort_ratio("fuzzy was a bear", "fuzzy fuzzy was a bear")
    83.8709716796875
    >>> fuzz.token_set_ratio("fuzzy was a bear", "fuzzy fuzzy was a bear")
    100.0
    # Returns 100.0 if one string is a subset of the other, regardless of extra content in the longer string
    >>> fuzz.token_set_ratio("fuzzy was a bear but not a dog", "fuzzy was a bear")
    100.0
    # Score is reduced only when there is explicit disagreement in the two strings
    >>> fuzz.token_set_ratio("fuzzy was a bear but not a dog", "fuzzy was a bear but not a cat")
    92.3076923076923
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    if score_cutoff is None:
        score_cutoff = 0

    if score_cutoff > 100:
        return 0

    tokens_a, tokens_b = map(set, _split_sequences(s1, s2))

    # in FuzzyWuzzy this returns 0. For sake of compatibility return 0 here as well
    # see https://github.com/rapidfuzz/RapidFuzz/issues/110
    if not tokens_a or not tokens_b:
        return 0

    intersect = tokens_a.intersection(tokens_b)
    diff_ab = tokens_a.difference(tokens_b)
    diff_ba = tokens_b.difference(tokens_a)

    # one sentence is part of the other one
    if intersect and (not diff_ab or not diff_ba):
        return 100

    diff_ab_joined = _join_splitted_sequence(sorted(diff_ab))
    diff_ba_joined = _join_splitted_sequence(sorted(diff_ba))

    ab_len = len(diff_ab_joined)
    ba_len = len(diff_ba_joined)
    # todo is length sum without joining faster?
    sect_len = len(_join_splitted_sequence(intersect))

    # string length sect+ab <-> sect and sect+ba <-> sect
    sect_ab_len = sect_len + (sect_len != 0) + ab_len
    sect_ba_len = sect_len + (sect_len != 0) + ba_len

    result = 0.0
    cutoff_distance = cutoff_percent_to_dist(sect_ab_len + sect_ba_len, score_cutoff)
    dist = indel_distance(diff_ab_joined, diff_ba_joined, score_cutoff=cutoff_distance)

    if dist <= cutoff_distance:
        result = _norm_distance(dist, sect_ab_len + sect_ba_len, score_cutoff)

    # exit early since the other ratios are 0
    if not sect_len:
        return result

    # levenshtein distance sect+ab <-> sect and sect+ba <-> sect
    # since only sect is similar in them the distance can be calculated based on
    # the length difference
    sect_ab_dist = (sect_len != 0) + ab_len
    sect_ab_ratio = _norm_distance(sect_ab_dist, sect_len + sect_ab_len, score_cutoff)

    sect_ba_dist = (sect_len != 0) + ba_len
    sect_ba_ratio = _norm_distance(sect_ba_dist, sect_len + sect_ba_len, score_cutoff)

    return max(result, sect_ab_ratio, sect_ba_ratio)


def token_ratio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Helper method that returns the maximum of fuzz.token_set_ratio and fuzz.token_sort_ratio
    (faster than manually executing the two functions)

    Parameters
    ----------
    s1 : str
        First string to compare.
    s2 : str
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Notes
    -----
    .. image:: img/token_ratio.svg
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    # todo write combined implementation
    return max(
        token_set_ratio(s1, s2, processor=None, score_cutoff=score_cutoff),
        token_sort_ratio(s1, s2, processor=None, score_cutoff=score_cutoff),
    )


def partial_token_sort_ratio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    sorts the words in the strings and calculates the fuzz.partial_ratio between them

    Parameters
    ----------
    s1 : str
        First string to compare.
    s2 : str
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Notes
    -----
    .. image:: img/partial_token_sort_ratio.svg
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    sorted_s1 = _join_splitted_sequence(sorted(_split_sequence(s1)))
    sorted_s2 = _join_splitted_sequence(sorted(_split_sequence(s2)))
    return partial_ratio(sorted_s1, sorted_s2, score_cutoff=score_cutoff)


def partial_token_set_ratio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Compares the words in the strings based on unique and common words between them
    using fuzz.partial_ratio

    Parameters
    ----------
    s1 : str
        First string to compare.
    s2 : str
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Notes
    -----
    .. image:: img/partial_token_set_ratio.svg
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    if score_cutoff is not None and score_cutoff > 100:
        return 0

    tokens_a, tokens_b = map(set, _split_sequences(s1, s2))
    # in FuzzyWuzzy this returns 0. For sake of compatibility return 0 here as well
    # see https://github.com/rapidfuzz/RapidFuzz/issues/110
    if not tokens_a or not tokens_b:
        return 0

    # exit early when there is a common word in both sequences
    if tokens_a.intersection(tokens_b):
        return 100

    diff_ab = _join_splitted_sequence(sorted(tokens_a.difference(tokens_b)))
    diff_ba = _join_splitted_sequence(sorted(tokens_b.difference(tokens_a)))
    return partial_ratio(diff_ab, diff_ba, score_cutoff=score_cutoff)


def partial_token_ratio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Helper method that returns the maximum of fuzz.partial_token_set_ratio and
    fuzz.partial_token_sort_ratio (faster than manually executing the two functions)

    Parameters
    ----------
    s1 : str
        First string to compare.
    s2 : str
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Notes
    -----
    .. image:: img/partial_token_ratio.svg
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    if score_cutoff is None:
        score_cutoff = 0

    if score_cutoff > 100:
        return 0

    tokens_split_a, tokens_split_b = _split_sequences(s1, s2)
    tokens_a = set(tokens_split_a)
    tokens_b = set(tokens_split_b)

    # exit early when there is a common word in both sequences
    if tokens_a.intersection(tokens_b):
        return 100

    diff_ab = tokens_a.difference(tokens_b)
    diff_ba = tokens_b.difference(tokens_a)

    result = partial_ratio(
        _join_splitted_sequence(sorted(tokens_split_a)),
        _join_splitted_sequence(sorted(tokens_split_b)),
        score_cutoff=score_cutoff,
    )

    # do not calculate the same partial_ratio twice
    if len(tokens_split_a) == len(diff_ab) and len(tokens_split_b) == len(diff_ba):
        return result

    score_cutoff = max(score_cutoff, result)
    return max(
        result,
        partial_ratio(
            _join_splitted_sequence(sorted(diff_ab)),
            _join_splitted_sequence(sorted(diff_ba)),
            score_cutoff=score_cutoff,
        ),
    )


def WRatio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates a weighted ratio based on the other ratio algorithms

    Parameters
    ----------
    s1 : str
        First string to compare.
    s2 : str
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Notes
    -----
    .. image:: img/WRatio.svg
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    UNBASE_SCALE = 0.95

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    # in FuzzyWuzzy this returns 0. For sake of compatibility return 0 here as well
    # see https://github.com/rapidfuzz/RapidFuzz/issues/110
    if len(s1) == 0 or len(s2) == 0:
        return 0

    if score_cutoff is None:
        score_cutoff = 0

    if score_cutoff > 100:
        return 0

    len1 = len(s1)
    len2 = len(s2)
    len_ratio = len1 / len2 if len1 > len2 else len2 / len1

    end_ratio = ratio(s1, s2, score_cutoff=score_cutoff)
    final_cutoff = score_cutoff
    if len_ratio < 1.5:
        score_cutoff = cutoff_unscale(max(score_cutoff, end_ratio), UNBASE_SCALE)
        r = token_ratio(s1, s2, score_cutoff=score_cutoff, processor=None) * UNBASE_SCALE
        return max(end_ratio, r if r >= final_cutoff else 0.0)

    PARTIAL_SCALE = 0.9 if len_ratio <= 8.0 else 0.6
    score_cutoff = cutoff_unscale(max(score_cutoff, end_ratio), PARTIAL_SCALE)
    partial = partial_ratio(s1, s2, score_cutoff=score_cutoff) * PARTIAL_SCALE
    end_ratio = max(end_ratio, partial if partial >= final_cutoff else 0.0)

    score_cutoff = cutoff_unscale(max(score_cutoff, end_ratio), UNBASE_SCALE)
    r = partial_token_ratio(s1, s2, score_cutoff=score_cutoff, processor=None) * UNBASE_SCALE * PARTIAL_SCALE
    return max(end_ratio, r if r >= final_cutoff else 0.0)


def QRatio(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates a quick ratio between two strings using fuzz.ratio.

    Since v3.0 this behaves similar to fuzz.ratio with the exception that this
    returns 0 when comparing two empty strings

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 100.
        For ratio < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    similarity : float
        similarity between s1 and s2 as a float between 0 and 100

    Examples
    --------
    >>> fuzz.QRatio("this is a test", "this is a test!")
    96.55171966552734
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)
    # in FuzzyWuzzy this returns 0. For sake of compatibility return 0 here as well
    # see https://github.com/rapidfuzz/RapidFuzz/issues/110
    if len(s1) == 0 or len(s2) == 0:
        return 0

    return ratio(s1, s2, score_cutoff=score_cutoff)


add_scorer_attrs(ratio, fuzz_attribute)
add_scorer_attrs(partial_ratio, fuzz_attribute)
add_scorer_attrs(token_sort_ratio, fuzz_attribute)
add_scorer_attrs(token_set_ratio, fuzz_attribute)
add_scorer_attrs(token_ratio, fuzz_attribute)
add_scorer_attrs(partial_token_sort_ratio, fuzz_attribute)
add_scorer_attrs(partial_token_set_ratio, fuzz_attribute)
add_scorer_attrs(partial_token_ratio, fuzz_attribute)
add_scorer_attrs(WRatio, fuzz_attribute)
add_scorer_attrs(QRatio, fuzz_attribute)

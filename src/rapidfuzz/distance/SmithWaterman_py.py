# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
import operator

from rapidfuzz._common_py import (
    conv_sequences,
    validate_int_score_cutoff,
    validate_score_cutoff,
)
from rapidfuzz._utils import is_none, setupPandas
from rapidfuzz.distance._initialize_py import ScoreAlignment


def _check_weights(weights):
    match, mismatch, gap = [operator.index(weight) for weight in weights]
    if match <= 0 or mismatch > 0 or gap > 0:
        msg = "match has to be positive, while mismatch and gap can't be"
        raise ValueError(msg)

    if match > 2**31 - 1 or mismatch < -(2**31) or gap < -(2**31):
        msg = "weights have to fit into 32 bit"
        raise ValueError(msg)

    return match, mismatch, gap


def _smith_waterman_maximum(len1, len2, match):
    return min(len1, len2) * match


def distance(
    s1,
    s2,
    *,
    weights=(1, -1, -1),
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the Smith-Waterman distance between two strings.

    This is calculated as ``maximum - similarity``. The maximum is the score
    of an alignment that matches all of the shorter string, which is
    ``match * min(len1, len2)``. So when exactly one of the strings is
    empty, the distance is 0, while the normalized distance is 1.0.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int], optional
        The scores in the form (match, mismatch, gap). Default is (1, -1, -1).
        match has to be positive, while mismatch and gap can't be.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : int, optional
        Maximum distance between s1 and s2, that is
        considered as a result. If the distance is bigger than score_cutoff,
        score_cutoff + 1 is returned instead. Default is None, which deactivates
        this behaviour.

    Returns
    -------
    distance : int
        distance between s1 and s2

    Raises
    ------
    TypeError
        If one of the weights is not an integer
    ValueError
        If unsupported weights are provided a ValueError is thrown
    """
    score_cutoff = validate_int_score_cutoff(score_cutoff, 0, math.inf)
    _check_weights(weights)  # validate before processing
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    return _distance(s1, s2, weights=weights, score_cutoff=score_cutoff)


def _distance(s1, s2, *, weights=(1, -1, -1), score_cutoff=None):
    match, _, _ = _check_weights(weights)
    maximum = _smith_waterman_maximum(len(s1), len(s2), match)
    sim = _similarity(s1, s2, weights=weights)
    dist = maximum - sim

    return dist if (score_cutoff is None or dist <= score_cutoff) else score_cutoff + 1


def similarity(
    s1,
    s2,
    *,
    weights=(1, -1, -1),
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the score of the best local alignment of two strings according
    to Smith and Waterman.

    A local alignment aligns a part of each string, so both of them can start
    and end with characters that are not aligned. Each aligned pair of equal
    characters adds ``match`` to the score, each aligned pair of different
    characters adds ``mismatch`` and each character that is skipped inside the
    alignment adds ``gap``.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int], optional
        The scores in the form (match, mismatch, gap). Default is (1, -1, -1),
        so the similarity is the number of matches minus the number of
        mismatches and skipped characters. match has to be positive, while
        mismatch and gap can't be.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : int, optional
        Minimum similarity between s1 and s2, that is
        considered as a result. If the similarity is smaller than score_cutoff,
        0 is returned instead. Default is None, which deactivates
        this behaviour.

    Returns
    -------
    similarity : int
        similarity between s1 and s2

    Raises
    ------
    TypeError
        If one of the weights is not an integer
    ValueError
        If unsupported weights are provided a ValueError is thrown

    Examples
    --------
    Find the score of the best local alignment of two strings:

    >>> from rapidfuzz.distance import SmithWaterman
    >>> SmithWaterman.similarity("new york mets", "the nev york mets vs atlanta")
    11

    It is possible to select different scores by passing a `weights`
    tuple.

    >>> SmithWaterman.similarity("new york mets", "the nev york mets vs atlanta", weights=(2, -1, -1))
    23
    """
    score_cutoff = validate_int_score_cutoff(score_cutoff, 0, math.inf)
    _check_weights(weights)  # validate before processing
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    return _similarity(s1, s2, weights=weights, score_cutoff=score_cutoff)


def _similarity(s1, s2, *, weights=(1, -1, -1), score_cutoff=None):
    match, mismatch, gap = _check_weights(weights)
    # No alignment can score more than one match per character of the shorter string.
    maximum = _smith_waterman_maximum(len(s1), len(s2), match)
    if maximum == 0 or (score_cutoff is not None and score_cutoff > maximum):
        return 0

    # best score of an alignment that ends at the current character of s2 and each character of s1
    cache = [0] * len(s1)
    sim = 0
    for row, ch2 in enumerate(s2, 1):
        diag = 0
        left = 0
        for i, ch1 in enumerate(s1):
            up = cache[i]
            score = max(diag + (match if ch1 == ch2 else mismatch), up + gap, left + gap, 0)
            if score > sim:
                if score == maximum:
                    return score
                sim = score
            cache[i] = score
            diag = up
            left = score

        # Each remaining row can add at most one match, even for a new alignment.
        if score_cutoff is not None and sim + (len(s2) - row) * match < score_cutoff:
            return 0

    return sim if (score_cutoff is None or sim >= score_cutoff) else 0


def normalized_distance(
    s1,
    s2,
    *,
    weights=(1, -1, -1),
    processor=None,
    score_cutoff=None,
):
    """
    Calculates a normalized Smith-Waterman distance in the range [1, 0].

    This is calculated as ``distance / maximum``, where maximum is
    ``match * min(len1, len2)``. When exactly one of the strings is empty,
    the normalized distance is 1.0.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int], optional
        The scores in the form (match, mismatch, gap). Default is (1, -1, -1).
        match has to be positive, while mismatch and gap can't be.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 1.0.
        For norm_dist > score_cutoff 1.0 is returned instead. Default is None,
        which deactivates this behaviour.

    Returns
    -------
    norm_dist : float
        normalized distance between s1 and s2 as a float between 1.0 and 0.0

    Raises
    ------
    TypeError
        If one of the weights is not an integer
    ValueError
        If unsupported weights are provided a ValueError is thrown
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 1.0

    validate_score_cutoff(score_cutoff, 1.0, 0.0)
    match, _, _ = _check_weights(weights)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    maximum = _smith_waterman_maximum(len(s1), len(s2), match)
    dist = _distance(s1, s2, weights=weights)
    # the maximum is 0 when a string is empty, and only two empty strings are equal
    norm_dist = dist / maximum if maximum else (0.0 if len(s1) == len(s2) else 1.0)

    return norm_dist if (score_cutoff is None or norm_dist <= score_cutoff) else 1.0


def normalized_similarity(
    s1,
    s2,
    *,
    weights=(1, -1, -1),
    processor=None,
    score_cutoff=None,
):
    """
    Calculates a normalized Smith-Waterman similarity in the range [0, 1].

    This is calculated as ``1 - normalized_distance``. A non-empty string that
    is a substring of the other one has a normalized similarity of 1.0.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int], optional
        The scores in the form (match, mismatch, gap). Default is (1, -1, -1).
        match has to be positive, while mismatch and gap can't be.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 1.0.
        For norm_sim < score_cutoff 0 is returned instead. Default is None,
        which deactivates this behaviour.

    Returns
    -------
    norm_sim : float
        normalized similarity between s1 and s2 as a float between 0 and 1.0

    Raises
    ------
    TypeError
        If one of the weights is not an integer
    ValueError
        If unsupported weights are provided a ValueError is thrown

    Examples
    --------
    >>> from rapidfuzz.distance import SmithWaterman
    >>> SmithWaterman.normalized_similarity("new york mets", "the nev york mets vs atlanta")
    0.8461538461538461
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0.0

    validate_score_cutoff(score_cutoff, 0.0, 1.0)
    _check_weights(weights)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    match, _, _ = _check_weights(weights)
    maximum = _smith_waterman_maximum(len(s1), len(s2), match)
    if maximum:
        norm_sim = _similarity(s1, s2, weights=weights) / maximum
    else:
        norm_sim = 1.0 if len(s1) == len(s2) else 0.0

    return norm_sim if (score_cutoff is None or norm_sim >= score_cutoff) else 0.0


def alignment(
    s1,
    s2,
    *,
    weights=(1, -1, -1),
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the best local alignment of two strings according to Smith and
    Waterman, as its score and the part of each string that it covers.

    The score is the similarity. When no characters match, it is 0 and both
    parts are empty.

    When multiple alignments have the best score, the one that ends first in
    s2 and then in s1 is returned. It starts where a traceback from this end
    to the first cell with a score of 0 would stop, when that prefers aligning
    two characters over skipping one of s1 over skipping one of s2. This
    depends on the order of the strings, so swapping them does not always
    swap the two parts of the result.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int], optional
        The scores in the form (match, mismatch, gap). Default is (1, -1, -1).
        match has to be positive, while mismatch and gap can't be.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : int, optional
        Minimum score of the alignment. If the score is smaller than
        score_cutoff, None is returned instead. Default is None, which
        deactivates this behaviour.

    Returns
    -------
    alignment : ScoreAlignment, optional
        The score, the part of s1 as src_start and src_end and the
        part of s2 as dest_start and dest_end

    Raises
    ------
    TypeError
        If one of the weights is not an integer
    ValueError
        If unsupported weights are provided a ValueError is thrown

    Examples
    --------
    >>> from rapidfuzz.distance import SmithWaterman
    >>> s1 = "new york mets"
    >>> s2 = "the nev york mets vs atlanta"
    >>> res = SmithWaterman.alignment(s1, s2)
    >>> res
    ScoreAlignment(score=11, src_start=0, src_end=13, dest_start=4, dest_end=17)
    >>> s2[res.dest_start:res.dest_end]
    'nev york mets'
    """
    score_cutoff = validate_int_score_cutoff(score_cutoff, 0, math.inf)
    match, mismatch, gap = _check_weights(weights)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    maximum = _smith_waterman_maximum(len(s1), len(s2), match)
    if score_cutoff is not None and score_cutoff > maximum:
        return None
    if maximum == 0:
        return ScoreAlignment(0, 0, 0, 0, 0)

    # best alignment that ends at the current character of s2 and each position in s1:
    # its score and where it starts in s1 and s2
    scores = [0] * (len(s1) + 1)
    s1_starts = [0] * (len(s1) + 1)
    s2_starts = [0] * (len(s1) + 1)
    res = ScoreAlignment(0, 0, 0, 0, 0)

    for s2_pos, ch2 in enumerate(s2):
        diag = diag_s1_start = diag_s2_start = 0
        for s1_pos, ch1 in enumerate(s1):
            # an alignment with a score of 0 is empty, so a new one starts here
            if diag > 0:
                score, s1_start, s2_start = diag, diag_s1_start, diag_s2_start
            else:
                score, s1_start, s2_start = 0, s1_pos, s2_pos
            score += match if ch1 == ch2 else mismatch

            # skip the character of s1
            if scores[s1_pos] + gap > score:
                score, s1_start, s2_start = scores[s1_pos] + gap, s1_starts[s1_pos], s2_starts[s1_pos]
            # skip the character of s2
            if scores[s1_pos + 1] + gap > score:
                score, s1_start, s2_start = scores[s1_pos + 1] + gap, s1_starts[s1_pos + 1], s2_starts[s1_pos + 1]
            score = max(score, 0)

            diag, diag_s1_start, diag_s2_start = scores[s1_pos + 1], s1_starts[s1_pos + 1], s2_starts[s1_pos + 1]
            scores[s1_pos + 1], s1_starts[s1_pos + 1], s2_starts[s1_pos + 1] = score, s1_start, s2_start

            if score > res.score:
                res = ScoreAlignment(score, s1_start, s1_pos + 1, s2_start, s2_pos + 1)
                # The traversal order already selects the first alignment at a given score.
                if score == maximum:
                    return res

        if score_cutoff is not None and res.score + (len(s2) - s2_pos - 1) * match < score_cutoff:
            return None

    if score_cutoff is None or res.score >= score_cutoff:
        return res

    return None

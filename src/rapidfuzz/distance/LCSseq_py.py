# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann
from __future__ import annotations

import math
from collections import deque

from rapidfuzz._common_py import (
    common_affix,
    conv_sequences,
    hirschberg_pos,
    row_scores,
    validate_int_score_cutoff,
    validate_score_cutoff,
)
from rapidfuzz._utils import is_none, setupPandas
from rapidfuzz.distance._initialize_py import Editop, Editops


def similarity(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the length of the longest common subsequence

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : int, optional
        Maximum distance between s1 and s2, that is
        considered as a result. If the similarity is smaller than score_cutoff,
        0 is returned instead. Default is None, which deactivates
        this behaviour.

    Returns
    -------
    similarity : int
        similarity between s1 and s2
    """
    score_cutoff = validate_int_score_cutoff(score_cutoff, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    return _similarity(s1, s2, score_cutoff=score_cutoff)


def _similarity(s1, s2, *, score_cutoff=None):
    if len(s1) == 0:
        return 0

    S = (1 << len(s1)) - 1
    block = {}
    block_get = block.get
    x = 1
    for ch1 in s1:
        block[ch1] = block_get(ch1, 0) | x
        x <<= 1

    for ch2 in s2:
        Matches = block_get(ch2, 0)
        u = S & Matches
        S = (S + u) | (S - u)

    # calculate the equivalent of popcount(~S) in C. This breaks for len(s1) == 0
    res = bin(S)[-len(s1) :].count("0")
    return res if (score_cutoff is None or res >= score_cutoff) else 0


def distance(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the LCS distance in the range [0, max].

    This is calculated as ``max(len1, len2) - similarity``.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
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

    Examples
    --------
    Find the LCS distance between two strings:

    >>> from rapidfuzz.distance import LCSseq
    >>> LCSseq.distance("lewenstein", "levenshtein")
    2

    Setting a maximum distance allows the implementation to select
    a more efficient implementation:

    >>> LCSseq.distance("lewenstein", "levenshtein", score_cutoff=1)
    2

    """
    score_cutoff = validate_int_score_cutoff(score_cutoff, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    return _distance(s1, s2, score_cutoff=score_cutoff)


def _distance(s1, s2, *, score_cutoff=None):
    maximum = max(len(s1), len(s2))
    sim = _similarity(s1, s2)
    dist = maximum - sim
    return dist if (score_cutoff is None or dist <= score_cutoff) else score_cutoff + 1


def normalized_distance(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates a normalized LCS similarity in the range [1, 0].

    This is calculated as ``distance / max(len1, len2)``.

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
        Optional argument for a score threshold as a float between 0 and 1.0.
        For norm_dist > score_cutoff 1.0 is returned instead. Default is 1.0,
        which deactivates this behaviour.

    Returns
    -------
    norm_dist : float
        normalized distance between s1 and s2 as a float between 0 and 1.0
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 1.0

    validate_score_cutoff(score_cutoff, 1.0, 0.0)

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    return _normalized_distance(s1, s2, score_cutoff=score_cutoff)


def _normalized_distance(s1, s2, *, score_cutoff=None):
    maximum = max(len(s1), len(s2))
    dist = _distance(s1, s2)
    norm_dist = dist / maximum if maximum else 0.0
    return norm_dist if (score_cutoff is None or norm_dist <= score_cutoff) else 1.0


def normalized_similarity(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates a normalized LCS similarity in the range [0, 1].

    This is calculated as ``1 - normalized_distance``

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
        Optional argument for a score threshold as a float between 0 and 1.0.
        For norm_sim < score_cutoff 0 is returned instead. Default is 0,
        which deactivates this behaviour.

    Returns
    -------
    norm_sim : float
        normalized similarity between s1 and s2 as a float between 0 and 1.0

    Examples
    --------
    Find the normalized LCS similarity between two strings:

    >>> from rapidfuzz.distance import LCSseq
    >>> LCSseq.normalized_similarity("lewenstein", "levenshtein")
    0.8181818181818181

    Setting a score_cutoff allows the implementation to select
    a more efficient implementation:

    >>> LCSseq.normalized_similarity("lewenstein", "levenshtein", score_cutoff=0.9)
    0.0

    When a different processor is used s1 and s2 do not have to be strings

    >>> LCSseq.normalized_similarity(["lewenstein"], ["levenshtein"], processor=lambda s: s[0])
    0.8181818181818181
    """
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0.0

    validate_score_cutoff(score_cutoff, 0.0, 1.0)

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    maximum = max(len(s1), len(s2))
    sim = _similarity(s1, s2)
    norm_sim = sim / maximum if maximum else 1.0
    return norm_sim if (score_cutoff is None or norm_sim >= score_cutoff) else 0.0


def _rows(s1, s2, max_dist):
    """
    yields (S, lo, hi, base): the bit vector, a set bit adds one to the Indel distance, of every row. Only the columns lo to hi within max_dist of the diagonal are calculated, so bit 0
    belongs to s1[lo]. base is the score in column lo.
    """
    block = {}
    block_get = block.get
    x = 1
    for ch1 in s1:
        block[ch1] = block_get(ch1, 0) | x
        x <<= 1

    len1 = len(s1)
    # two columns more than needed, so every cell read by the backtrace or a transposition is computed
    band = max_dist + 2
    lo = 0
    hi = min(len1, band)
    mask = S = (1 << hi) - 1
    base = 0

    for row, ch2 in enumerate(s2, 1):
        if row - band - 1 > lo:
            base += 1 if S & 1 else -1
            S >>= 1
            mask >>= 1
            lo += 1
        if row + band <= len1:
            bit = 1 << (hi - lo)
            S |= bit
            mask |= bit
            hi += 1

        u = S & (block_get(ch2, 0) >> lo)
        S = ((S + u) | (S - u)) & mask

        base += 1
        yield (S, lo, hi, base)


def _last_row(s1, s2, max_dist):
    """Indel distance of each prefix of s1 to s2, or a larger value where it exceeds max_dist"""
    S, lo, hi, base = deque(_rows(s1, s2, max_dist), maxlen=1)[0]
    far = len(s1) + len(s2)
    return [far] * lo + row_scores(S, ~S, hi - lo, base) + [far] * (len(s1) - hi)


def editops(
    s1,
    s2,
    *,
    processor=None,
):
    """
    Return Editops describing how to turn s1 into s2.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.

    Returns
    -------
    editops : Editops
        edit operations required to turn s1 into s2

    Examples
    --------
    >>> from rapidfuzz.distance import LCSseq
    >>> for tag, src_pos, dest_pos in LCSseq.editops("qabxcd", "abycdf"):
    ...    print(("%7s s1[%d] s2[%d]" % (tag, src_pos, dest_pos)))
     delete s1[0] s2[0]
     insert s1[3] s2[2]
     delete s1[3] s2[3]
     insert s1[6] s2[5]
    """
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    return _editops(s1, s2)


def _editops(s1, s2):
    editops = Editops([], 0, 0)
    editops._src_len = len(s1)
    editops._dest_len = len(s2)
    _align(editops._editops, s1, s2, 0, 0, len(s1) + len(s2))
    return editops


def _align(ops, s1, s2, src_pos, dest_pos, max_dist):
    """
    Appends an optimal alignment of at most max_dist operations to ops. Which one of several optimal
    alignments is returned depends on where long strings are split by Hirschbergs algorithm, so they are
    split under the same conditions as in the C++ implementation.
    """
    # prefix and suffix are no-ops, which do not need to be added to the editops
    prefix_len, suffix_len = common_affix(s1, s2)
    src_pos += prefix_len
    dest_pos += prefix_len
    s1 = s1[prefix_len : len(s1) - suffix_len]
    s2 = s2[prefix_len : len(s2) - suffix_len]
    len1 = len(s1)
    len2 = len(s2)

    band_words = min((len1 + 63) // 64, (max_dist + 1) // 64 + 2)
    matrix_size = 8 * band_words * len2
    if len1 >= 65 and len2 >= 10 and matrix_size >= 1024 * 1024:
        s2_mid = len2 // 2
        s1_mid, left, right = hirschberg_pos(_last_row(s1, s2[:s2_mid], max_dist), _last_row(s1[::-1], s2[s2_mid:][::-1], max_dist))

        _align(ops, s1[:s1_mid], s2[:s2_mid], src_pos, dest_pos, left)
        _align(ops, s1[s1_mid:], s2[s2_mid:], src_pos + s1_mid, dest_pos + s2_mid, right)
        return

    matrix = list(_rows(s1, s2, max_dist)) if s1 and s2 else []
    if matrix:
        S, lo, hi, base = matrix[-1]
        dist = base + 2 * bin(S).count("1") - (hi - lo)
    else:
        dist = len1 + len2
    if dist == 0:
        return

    editop_list = [None] * dist
    col = len(s1)
    row = len(s2)
    while row != 0 and col != 0:
        S, lo, _, _ = matrix[row - 1]

        # deletion
        if S & (1 << (col - 1 - lo)):
            # each bit test is O(len(s1)), so a whole run of deletions is taken from one look at the row
            run_start = lo + (~S & ((1 << (col - lo)) - 1)).bit_length()
            while col > run_start:
                dist -= 1
                col -= 1
                editop_list[dist] = Editop("delete", col + src_pos, row + dest_pos)
        else:
            row -= 1

            # insertion
            if row:
                S, lo, _, _ = matrix[row - 1]
            if row and not (S & (1 << (col - 1 - lo))):
                dist -= 1
                editop_list[dist] = Editop("insert", col + src_pos, row + dest_pos)
            # match
            else:
                col -= 1

    while col != 0:
        dist -= 1
        col -= 1
        editop_list[dist] = Editop("delete", col + src_pos, row + dest_pos)

    while row != 0:
        dist -= 1
        row -= 1
        editop_list[dist] = Editop("insert", col + src_pos, row + dest_pos)

    ops.extend(editop_list)


def opcodes(
    s1,
    s2,
    *,
    processor=None,
):
    """
    Return Opcodes describing how to turn s1 into s2.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    processor: callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.

    Returns
    -------
    opcodes : Opcodes
        edit operations required to turn s1 into s2

    Examples
    --------
    >>> from rapidfuzz.distance import LCSseq

    >>> a = "qabxcd"
    >>> b = "abycdf"
    >>> for tag, i1, i2, j1, j2 in LCSseq.opcodes(a, b):
    ...    print(("%7s a[%d:%d] (%s) b[%d:%d] (%s)" %
    ...           (tag, i1, i2, a[i1:i2], j1, j2, b[j1:j2])))
     delete a[0:1] (q) b[0:0] ()
      equal a[1:3] (ab) b[0:2] (ab)
     insert a[3:3] () b[2:3] (y)
     delete a[3:4] (x) b[3:3] ()
      equal a[4:6] (cd) b[3:5] (cd)
     insert a[6:6] () b[5:6] (f)
    """
    return editops(s1, s2, processor=processor).as_opcodes()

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


def _osa_distance_hyrroe2003(s1, s2):
    if len(s1) == 0:
        return len(s2)

    all_bits = (1 << len(s1)) - 1
    VP = all_bits
    VN = 0
    D0 = 0
    PM_j_old = 0
    currDist = len(s1)
    mask = 1 << (len(s1) - 1)

    block = {}
    block_get = block.get
    x = 1
    for ch1 in s1:
        block[ch1] = block_get(ch1, 0) | x
        x <<= 1

    for ch2 in s2:
        # Step 1: Computing D0
        PM_j = block_get(ch2, 0)
        TR = (((~D0) & PM_j) << 1) & PM_j_old
        D0 = (((PM_j & VP) + VP) ^ VP) | PM_j | VN
        D0 = D0 | TR

        # Step 2: Computing HP and HN
        HP = VN | ~(D0 | VP)
        HN = D0 & VP

        # Step 3: Computing the value D[m,j]
        currDist += (HP & mask) != 0
        currDist -= (HN & mask) != 0

        # Step 4: Computing Vp and VN
        HP = (HP << 1) | 1
        HN = HN << 1
        VP = (HN | ~(D0 | HP)) & all_bits
        VN = HP & D0 & all_bits
        PM_j_old = PM_j

    return currDist


def distance(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the optimal string alignment (OSA) distance.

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
    Find the OSA distance between two strings:

    >>> from rapidfuzz.distance import OSA
    >>> OSA.distance("CA", "AC")
    1
    >>> OSA.distance("CA", "ABC")
    3
    """
    score_cutoff = validate_int_score_cutoff(score_cutoff, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    return _distance(s1, s2, score_cutoff=score_cutoff)


def _distance(s1, s2, *, score_cutoff=None):
    dist = _osa_distance_hyrroe2003(s1, s2)
    return dist if (score_cutoff is None or dist <= score_cutoff) else score_cutoff + 1


def similarity(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the optimal string alignment (OSA) similarity in the range [max, 0].

    This is calculated as ``max(len1, len2) - distance``.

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
    maximum = max(len(s1), len(s2))
    dist = _distance(s1, s2)
    sim = maximum - dist
    return sim if (score_cutoff is None or sim >= score_cutoff) else 0


def normalized_distance(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates a normalized optimal string alignment (OSA) similarity in the range [1, 0].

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
    Calculates a normalized optimal string alignment (OSA) similarity in the range [0, 1].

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
    dist = _distance(s1, s2)
    norm_sim = (maximum - dist) / maximum if maximum else 1.0
    return norm_sim if (score_cutoff is None or norm_sim >= score_cutoff) else 0.0


def _rows(s1, s2, max_dist):
    """
    yields (VP, VN, lo, hi, base): the vertical delta vectors of every row. Only the columns lo to hi within max_dist of the diagonal are calculated, so bit 0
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
    mask = VP = (1 << hi) - 1
    VN = 0
    D0 = 0
    PM_j_old = 0
    base = 0

    for row, ch2 in enumerate(s2, 1):
        if row - band - 1 > lo:
            base += (VP & 1) - (VN & 1)
            VP >>= 1
            VN >>= 1
            D0 >>= 1
            PM_j_old >>= 1
            mask >>= 1
            lo += 1
        if row + band <= len1:
            bit = 1 << (hi - lo)
            VP |= bit
            mask |= bit
            hi += 1

        # Step 1: Computing D0
        PM_j = (block_get(ch2, 0) >> lo) & mask
        TR = (((~D0) & PM_j) << 1) & PM_j_old
        D0 = (((PM_j & VP) + VP) ^ VP) | PM_j | VN
        D0 = (D0 | TR) & mask

        # Step 2: Computing HP and HN
        HP = VN | ~(D0 | VP)
        HN = D0 & VP

        # Step 3: Computing Vp and VN
        HP = (HP << 1) | 1
        HN = HN << 1
        VP = (HN | ~(D0 | HP)) & mask
        VN = HP & D0 & mask
        PM_j_old = PM_j

        base += 1
        yield (VP, VN, lo, hi, base)


def _last_rows(s1, s2, max_dist):
    """distance of each prefix of s1 to s2[:-1] and to s2, or a larger value where it exceeds max_dist"""
    far = len(s1) + len(s2)
    return tuple(
        [far] * lo + row_scores(VP, VN, hi - lo, base) + [far] * (len(s1) - hi)
        for VP, VN, lo, hi, base in deque(_rows(s1, s2, max_dist), maxlen=2)
    )


def _find_hirschberg_pos(s1, s2, max_dist):
    """
    Returns i, j, left, right, transpose: s1[:i] is aligned to s2[:j] using left operations, the next two
    characters are transposed when transpose is set, and what follows is aligned using right operations
    """
    s2_mid = len(s2) // 2
    left_prev, left = _last_rows(s1, s2[:s2_mid], max_dist)
    right_prev, right = _last_rows(s1[::-1], s2[s2_mid:][::-1], max_dist)

    # the alignment goes through the cell (s1_mid, s2_mid)
    s1_mid, left_score, right_score = hirschberg_pos(left, right)
    best = (s1_mid, s2_mid, left_score, right_score, False)
    best_score = left_score + right_score

    # the alignment transposes s1[i], s1[i + 1] into s2[s2_mid - 1], s2[s2_mid], one on each side of the split
    for i in range(len(s1) - 1):
        if s1[i] != s2[s2_mid] or s1[i + 1] != s2[s2_mid - 1] or s1[i] == s1[i + 1]:
            continue

        left_score = left_prev[i]
        right_score = right_prev[len(s1) - i - 2]
        if left_score + 1 + right_score < best_score:
            best = (i, s2_mid - 1, left_score, right_score, True)
            best_score = left_score + 1 + right_score

    return best


def editops(
    s1,
    s2,
    *,
    processor=None,
    score_hint=None,
):
    """
    Return Editops describing how to turn s1 into s2.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    processor : callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_hint : int, optional
        Expected distance between s1 and s2. This is used to select a
        faster implementation. When there are several optimal alignments, it can change
        which one is returned. Default is None, which deactivates this behaviour.

    Returns
    -------
    editops : Editops
        edit operations required to turn s1 into s2. Swapping two adjacent characters is
        returned as a single ``transpose`` operation.

    Examples
    --------
    >>> from rapidfuzz.distance import OSA
    >>> for op in OSA.editops("qabxcd", "aqbxcdf"):
    ...    print(tuple(op))
    ('transpose', 0, 0, 1, 1)
    ('insert', 6, 6)
    """
    validate_int_score_cutoff(score_hint, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    result = Editops([], 0, 0)
    result._src_len = len(s1)
    result._dest_len = len(s2)
    _align(result._editops, s1, s2, 0, 0, max(len(s1), len(s2)))
    return result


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

    full_band = min(len1, 2 * max_dist + 1)
    matrix_size = 2 * full_band * len2 // 8
    if len1 >= 65 and len2 >= 10 and matrix_size >= 1024 * 1024:
        i, j, left, right, transpose = _find_hirschberg_pos(s1, s2, max_dist)

        _align(ops, s1[:i], s2[:j], src_pos, dest_pos, left)
        if transpose:
            ops.append(Editop("transpose", src_pos + i, dest_pos + j, src_pos + i + 1, dest_pos + j + 1))
            i += 2
            j += 2
        _align(ops, s1[i:], s2[j:], src_pos + i, dest_pos + j, right)
        return

    matrix = list(_rows(s1, s2, max_dist)) if s1 and s2 else []
    if matrix:
        VP, VN, lo, _, base = matrix[-1]
        dist = base + bin(VP).count("1") - bin(VN).count("1")
    else:
        dist = len1 + len2
    if dist == 0:
        return

    editop_list = [None] * dist
    col = len(s1)
    row = len(s2)
    while row != 0 and col != 0:
        VP, _, lo, _, _ = matrix[row - 1]
        if row > 1:
            _, VN_prev, lo_prev, _, _ = matrix[row - 2]

        # deletion
        if VP & (1 << (col - 1 - lo)):
            # each bit test is O(len(s1)), so a whole run of deletions is taken from one look at the row
            run_start = lo + (~VP & ((1 << (col - lo)) - 1)).bit_length()
            while col > run_start:
                dist -= 1
                col -= 1
                editop_list[dist] = Editop("delete", col + src_pos, row + dest_pos)
        # insertion
        elif row > 1 and (VN_prev & (1 << (col - 1 - lo_prev))):
            dist -= 1
            row -= 1
            editop_list[dist] = Editop("insert", col + src_pos, row + dest_pos)
        # match
        elif s1[col - 1] == s2[row - 1]:
            col -= 1
            row -= 1
        # transposition
        elif row > 1 and col > 1 and s1[col - 1] == s2[row - 2] and s1[col - 2] == s2[row - 1]:
            dist -= 1
            col -= 2
            row -= 2
            editop_list[dist] = Editop(
                "transpose", col + src_pos, row + dest_pos, col + 1 + src_pos, row + 1 + dest_pos
            )
        # replacement
        else:
            dist -= 1
            col -= 1
            row -= 1
            editop_list[dist] = Editop("replace", col + src_pos, row + dest_pos)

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
    score_hint=None,
):
    """
    Return Opcodes describing how to turn s1 into s2.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    processor : callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_hint : int, optional
        Expected distance between s1 and s2. This is used to select a
        faster implementation. When there are several optimal alignments, it can change
        which one is returned. Default is None, which deactivates this behaviour.

    Returns
    -------
    opcodes : Opcodes
        edit operations required to turn s1 into s2. A ``transpose`` opcode exchanges
        its two characters.

    Examples
    --------
    >>> from rapidfuzz.distance import OSA
    >>> for tag, i1, i2, j1, j2 in OSA.opcodes("abcd", "acbd"):
    ...    print(tag, i1, i2, j1, j2)
    equal 0 1 0 1
    transpose 1 3 1 3
    equal 3 4 3 4
    """
    return editops(s1, s2, processor=processor, score_hint=score_hint).as_opcodes()

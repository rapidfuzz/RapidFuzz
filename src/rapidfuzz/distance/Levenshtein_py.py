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
from rapidfuzz.distance import LCSseq_py as LCSseq
from rapidfuzz.distance._initialize_py import Editop, Editops, _to_size


def _check_weights(weights):
    if weights is None:
        return (1, 1, 1)

    insert, delete, replace = weights
    return (_to_size(insert), _to_size(delete), _to_size(replace))


def _levenshtein_maximum(s1, s2, weights):
    len1 = len(s1)
    len2 = len(s2)
    insert, delete, replace = weights

    max_dist = len1 * delete + len2 * insert

    if len1 >= len2:
        max_dist = min(max_dist, len2 * replace + (len1 - len2) * delete)
    else:
        max_dist = min(max_dist, len1 * replace + (len2 - len1) * insert)

    return max_dist


def _uniform_generic(s1, s2, weights, score_cutoff=None):
    """
    Wagner-Fischer restricted to the diagonals (i - j) that can still lead to a
    distance <= score_cutoff. Reaching diagonal +t requires >= t deletions and
    t - (len1 - len2) insertions, diagonal -t requires >= t insertions and
    t + (len1 - len2) deletions, which bounds the band depending on score_cutoff.
    """
    len1 = len(s1)
    len2 = len(s2)
    insert, delete, replace = weights

    maximum = _levenshtein_maximum(s1, s2, weights)
    max_dist = maximum if score_cutoff is None else min(score_cutoff, maximum)

    diff = len1 - len2
    min_dist = diff * delete if diff >= 0 else -diff * insert
    if min_dist > max_dist:
        return max_dist + 1

    band_up = len1
    band_down = len2
    if insert + delete != 0:
        band_up = min(band_up, (max_dist + diff * insert) // (insert + delete))
        band_down = min(band_down, (max_dist - diff * delete) // (insert + delete))

    inf = maximum + 1
    cache = [inf] * (len1 + 1)
    for i in range(min(len1, band_up) + 1):
        cache[i] = i * delete

    for row, ch2 in enumerate(s2, 1):
        lo = max(0, row - band_down)
        hi = min(len1, row + band_up)

        if lo == 0:
            diag = cache[0]
            cache[0] += insert
            left = cache[0]
            start = 1
        else:
            diag = cache[lo - 1]
            left = inf
            start = lo

        for i in range(start, hi + 1):
            up = cache[i]
            if s1[i - 1] == ch2:
                cur = diag
            else:
                cur = min(left + delete, up + insert, diag + replace)
            diag = up
            cache[i] = cur
            left = cur

    return cache[-1]


def _uniform_distance(s1, s2):
    if len(s1) == 0:
        return len(s2)

    mask = (1 << len(s1)) - 1
    VP = mask
    VN = 0

    block = {}
    block_get = block.get
    x = 1
    for ch1 in s1:
        block[ch1] = block_get(ch1, 0) | x
        x <<= 1

    for ch2 in s2:
        # Step 1: Computing D0
        PM_j = block_get(ch2, 0)
        X = PM_j
        D0 = (((X & VP) + VP) ^ VP) | X | VN
        # Step 2: Computing HP and HN
        HP = VN | ~(D0 | VP)
        HN = D0 & VP
        # Step 3: Computing VP and VN
        # (masked so the vectors do not grow beyond len(s1) bits)
        HP = (HP << 1) | 1
        HN = HN << 1
        VP = (HN | ~(D0 | HP)) & mask
        VN = HP & D0 & mask

    # D[0,n] = n, the vertical differences of the last column give D[m,n]
    return len(s2) + VP.bit_count() - VN.bit_count()


def distance(
    s1,
    s2,
    *,
    weights=(1, 1, 1),
    processor=None,
    score_cutoff=None,
    score_hint=None,
):
    """
    Calculates the minimum number of insertions, deletions, and substitutions
    required to change one sequence into the other according to Levenshtein with custom
    costs for insertion, deletion and substitution

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int] or None, optional
        The weights for the three operations in the form
        (insertion, deletion, substitution). Default is (1, 1, 1),
        which gives all three operations a weight of 1.
    processor : callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : int, optional
        Maximum distance between s1 and s2, that is
        considered as a result. If the distance is bigger than score_cutoff,
        score_cutoff + 1 is returned instead. Default is None, which deactivates
        this behaviour.
    score_hint : int, optional
        Expected distance between s1 and s2. This is used to select a
        faster implementation. Default is None, which deactivates this behaviour.

    Returns
    -------
    distance : int
        distance between s1 and s2

    Raises
    ------
    ValueError
        If unsupported weights are provided a ValueError is thrown

    Examples
    --------
    Find the Levenshtein distance between two strings:

    >>> from rapidfuzz.distance import Levenshtein
    >>> Levenshtein.distance("lewenstein", "levenshtein")
    2

    Setting a maximum distance allows the implementation to select
    a more efficient implementation:

    >>> Levenshtein.distance("lewenstein", "levenshtein", score_cutoff=1)
    2

    It is possible to select different weights by passing a `weight`
    tuple.

    >>> Levenshtein.distance("lewenstein", "levenshtein", weights=(1,1,2))
    3
    """
    score_cutoff = validate_int_score_cutoff(score_cutoff, 0, math.inf)
    validate_int_score_cutoff(score_hint, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    weights = _check_weights(weights)
    s1, s2 = conv_sequences(s1, s2)
    return _distance(s1, s2, weights=weights, score_cutoff=score_cutoff)


def _distance(s1, s2, *, weights=(1, 1, 1), score_cutoff=None):
    if weights is None or weights == (1, 1, 1):
        dist = _uniform_distance(s1, s2)
    elif weights[2] >= weights[0] + weights[1]:
        # substitutions are never optimal, so only the LCS matters
        insert, delete, _ = weights
        lcs = LCSseq._similarity(s1, s2)
        dist = delete * (len(s1) - lcs) + insert * (len(s2) - lcs)
    else:
        dist = _uniform_generic(s1, s2, weights, score_cutoff)

    return dist if (score_cutoff is None or dist <= score_cutoff) else score_cutoff + 1


def similarity(
    s1,
    s2,
    *,
    weights=(1, 1, 1),
    processor=None,
    score_cutoff=None,
    score_hint=None,
):
    """
    Calculates the levenshtein similarity in the range [max, 0] using custom
    costs for insertion, deletion and substitution.

    This is calculated as ``max - distance``, where max is the maximal possible
    Levenshtein distance given the lengths of the sequences s1/s2 and the weights.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int] or None, optional
        The weights for the three operations in the form
        (insertion, deletion, substitution). Default is (1, 1, 1),
        which gives all three operations a weight of 1.
    processor : callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : int, optional
        Maximum distance between s1 and s2, that is
        considered as a result. If the similarity is smaller than score_cutoff,
        0 is returned instead. Default is None, which deactivates
        this behaviour.
    score_hint : int, optional
        Expected similarity between s1 and s2. This is used to select a
        faster implementation. Default is None, which deactivates this behaviour.

    Returns
    -------
    similarity : int
        similarity between s1 and s2

    Raises
    ------
    ValueError
        If unsupported weights are provided a ValueError is thrown
    """
    score_cutoff = validate_int_score_cutoff(score_cutoff, 0, math.inf)
    validate_int_score_cutoff(score_hint, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    weights = _check_weights(weights)
    s1, s2 = conv_sequences(s1, s2)
    return _similarity(s1, s2, weights=weights, score_cutoff=score_cutoff)


def _similarity(s1, s2, *, weights=(1, 1, 1), score_cutoff=None):
    weights = weights or (1, 1, 1)
    maximum = _levenshtein_maximum(s1, s2, weights)
    dist = _distance(s1, s2, weights=weights)
    sim = maximum - dist
    return sim if (score_cutoff is None or sim >= score_cutoff) else 0


def normalized_distance(
    s1,
    s2,
    *,
    weights=(1, 1, 1),
    processor=None,
    score_cutoff=None,
    score_hint=None,
):
    """
    Calculates a normalized levenshtein distance in the range [1, 0] using custom
    costs for insertion, deletion and substitution.

    This is calculated as ``distance / max``, where max is the maximal possible
    Levenshtein distance given the lengths of the sequences s1/s2 and the weights.

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int] or None, optional
        The weights for the three operations in the form
        (insertion, deletion, substitution). Default is (1, 1, 1),
        which gives all three operations a weight of 1.
    processor : callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 1.0.
        For norm_dist > score_cutoff 1.0 is returned instead. Default is None,
        which deactivates this behaviour.
    score_hint : float, optional
        Expected normalized distance between s1 and s2. This is used to select a
        faster implementation. Default is None, which deactivates this behaviour.

    Returns
    -------
    norm_dist : float
        normalized distance between s1 and s2 as a float between 1.0 and 0.0

    Raises
    ------
    ValueError
        If unsupported weights are provided a ValueError is thrown
    """
    _ = score_hint
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 1.0

    validate_score_cutoff(score_cutoff, 1.0, 0.0)

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    weights = _check_weights(weights)
    s1, s2 = conv_sequences(s1, s2)
    return _normalized_distance(s1, s2, weights=weights, score_cutoff=score_cutoff)


def _normalized_distance(s1, s2, *, weights=(1, 1, 1), score_cutoff=None):
    weights = weights or (1, 1, 1)
    maximum = _levenshtein_maximum(s1, s2, weights)
    dist = _distance(s1, s2, weights=weights)
    norm_dist = dist / maximum if maximum else 0.0
    return norm_dist if (score_cutoff is None or norm_dist <= score_cutoff) else 1.0


def normalized_similarity(
    s1,
    s2,
    *,
    weights=(1, 1, 1),
    processor=None,
    score_cutoff=None,
    score_hint=None,
):
    """
    Calculates a normalized levenshtein similarity in the range [0, 1] using custom
    costs for insertion, deletion and substitution.

    This is calculated as ``1 - normalized_distance``

    Parameters
    ----------
    s1 : Sequence[Hashable]
        First string to compare.
    s2 : Sequence[Hashable]
        Second string to compare.
    weights : tuple[int, int, int] or None, optional
        The weights for the three operations in the form
        (insertion, deletion, substitution). Default is (1, 1, 1),
        which gives all three operations a weight of 1.
    processor : callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.
    score_cutoff : float, optional
        Optional argument for a score threshold as a float between 0 and 1.0.
        For norm_sim < score_cutoff 0 is returned instead. Default is None,
        which deactivates this behaviour.
    score_hint : int, optional
        Expected normalized similarity between s1 and s2. This is used to select a
        faster implementation. Default is None, which deactivates this behaviour.

    Returns
    -------
    norm_sim : float
        normalized similarity between s1 and s2 as a float between 0 and 1.0

    Raises
    ------
    ValueError
        If unsupported weights are provided a ValueError is thrown

    Examples
    --------
    Find the normalized Levenshtein similarity between two strings:

    >>> from rapidfuzz.distance import Levenshtein
    >>> Levenshtein.normalized_similarity("lewenstein", "levenshtein")
    0.8181818181818181

    Setting a score_cutoff allows the implementation to select
    a more efficient implementation:

    >>> Levenshtein.normalized_similarity("lewenstein", "levenshtein", score_cutoff=0.85)
    0.0

    It is possible to select different weights by passing a `weight`
    tuple.

    >>> Levenshtein.normalized_similarity("lewenstein", "levenshtein", weights=(1,1,2))
    0.8571428571428572

    When a different processor is used s1 and s2 do not have to be strings

    >>> Levenshtein.normalized_similarity(["lewenstein"], ["levenshtein"], processor=lambda s: s[0])
    0.8181818181818181
    """
    _ = score_hint
    setupPandas()
    if is_none(s1) or is_none(s2):
        return 0.0

    validate_score_cutoff(score_cutoff, 0.0, 1.0)

    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    weights = _check_weights(weights)
    s1, s2 = conv_sequences(s1, s2)
    weights = weights or (1, 1, 1)
    maximum = _levenshtein_maximum(s1, s2, weights)
    dist = _distance(s1, s2, weights=weights)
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
    base = 0

    for row, ch2 in enumerate(s2, 1):
        if row - band - 1 > lo:
            base += (VP & 1) - (VN & 1)
            VP >>= 1
            VN >>= 1
            mask >>= 1
            lo += 1
        if row + band <= len1:
            bit = 1 << (hi - lo)
            VP |= bit
            mask |= bit
            hi += 1

        # Step 1: Computing D0
        X = (block_get(ch2, 0) >> lo) & mask
        D0 = (((X & VP) + VP) ^ VP) | X | VN
        # Step 2: Computing HP and HN
        HP = VN | ~(D0 | VP)
        HN = D0 & VP
        # Step 3: Computing Vp and VN
        HP = (HP << 1) | 1
        HN = HN << 1
        VP = (HN | ~(D0 | HP)) & mask
        VN = HP & D0 & mask

        base += 1
        yield (VP, VN, lo, hi, base)


def _last_row(s1, s2, max_dist):
    """distance of each prefix of s1 to s2, or a larger value where it exceeds max_dist"""
    VP, VN, lo, hi, base = deque(_rows(s1, s2, max_dist), maxlen=1)[0]
    far = len(s1) + len(s2)
    return [far] * lo + row_scores(VP, VN, hi - lo, base) + [far] * (len(s1) - hi)


def _generic_editops(s1, s2, weights):
    """
    Alignment for arbitrary weights using the full Wagner-Fischer matrix
    (O(len1 * len2) memory). When several alignments are optimal, matches are
    preferred over deletions, deletions over insertions and insertions over
    replacements. Operations with a cost of 0 are recorded like any other
    operation, so the number of editops is not necessarily the distance.
    """
    insert, delete, replace = weights
    src_len = len(s1)
    dest_len = len(s2)
    prefix_len, suffix_len = common_affix(s1, s2)
    s1 = s1[prefix_len : len(s1) - suffix_len]
    s2 = s2[prefix_len : len(s2) - suffix_len]
    len1 = len(s1)
    len2 = len(s2)

    # D[i][j] = cost of turning s1[:i] into s2[:j]
    D = [[j * insert for j in range(len2 + 1)]]
    for i in range(1, len1 + 1):
        prev = D[-1]
        ch1 = s1[i - 1]
        row = [i * delete]
        for j in range(1, len2 + 1):
            diag = prev[j - 1] + (0 if ch1 == s2[j - 1] else replace)
            row.append(min(diag, prev[j] + delete, row[j - 1] + insert))
        D.append(row)

    editop_list = []
    i = len1
    j = len2
    while i and j:
        cur = D[i][j]
        if s1[i - 1] == s2[j - 1] and cur == D[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif cur == D[i - 1][j] + delete:
            i -= 1
            editop_list.append(Editop("delete", i + prefix_len, j + prefix_len))
        elif cur == D[i][j - 1] + insert:
            j -= 1
            editop_list.append(Editop("insert", i + prefix_len, j + prefix_len))
        else:
            i -= 1
            j -= 1
            editop_list.append(Editop("replace", i + prefix_len, j + prefix_len))

    while i:
        i -= 1
        editop_list.append(Editop("delete", i + prefix_len, j + prefix_len))

    while j:
        j -= 1
        editop_list.append(Editop("insert", i + prefix_len, j + prefix_len))

    editop_list.reverse()
    return Editops(editop_list, src_len, dest_len)


def editops(
    s1,
    s2,
    *,
    weights=(1, 1, 1),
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
    weights : tuple[int, int, int] or None, optional
        The weights for the three operations in the form
        (insertion, deletion, substitution). Default is (1, 1, 1),
        which gives all three operations a weight of 1. The number of
        operations is only the distance for the default weights, otherwise
        the distance is the sum of the weights of the operations. Weights
        that are neither uniform nor make substitutions pointless
        (substitution >= insertion + deletion) use a quadratic time and
        memory implementation.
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
        edit operations required to turn s1 into s2

    Examples
    --------
    >>> from rapidfuzz.distance import Levenshtein
    >>> for tag, src_pos, dest_pos in Levenshtein.editops("qabxcd", "abycdf"):
    ...    print(("%7s s1[%d] s2[%d]" % (tag, src_pos, dest_pos)))
     delete s1[0] s2[0]
    replace s1[3] s2[2]
     insert s1[6] s2[5]
    """
    validate_int_score_cutoff(score_hint, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    weights = _check_weights(weights)
    s1, s2 = conv_sequences(s1, s2)
    if weights != (1, 1, 1):
        insert, delete, replace = weights
        if replace >= insert + delete:
            # substitutions are never optimal, so only insertions/deletions are used
            return LCSseq._editops(s1, s2)
        if not (insert == delete == replace):
            return _generic_editops(s1, s2, (insert, delete, replace))

    editops = Editops([], 0, 0)
    editops._src_len = len(s1)
    editops._dest_len = len(s2)
    _align(editops._editops, s1, s2, 0, 0, max(len(s1), len(s2)))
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

    full_band = min(len1, 2 * max_dist + 1)
    matrix_size = 2 * full_band * len2 // 8
    if len1 >= 65 and len2 >= 10 and matrix_size >= 1024 * 1024:
        s2_mid = len2 // 2
        s1_mid, left, right = hirschberg_pos(_last_row(s1, s2[:s2_mid], max_dist), _last_row(s1[::-1], s2[s2_mid:][::-1], max_dist))

        _align(ops, s1[:s1_mid], s2[:s2_mid], src_pos, dest_pos, left)
        _align(ops, s1[s1_mid:], s2[s2_mid:], src_pos + s1_mid, dest_pos + s2_mid, right)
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

        # deletion
        if VP & (1 << (col - 1 - lo)):
            # each bit test is O(len(s1)), so a whole run of deletions is taken from one look at the row
            run_start = lo + (~VP & ((1 << (col - lo)) - 1)).bit_length()
            while col > run_start:
                dist -= 1
                col -= 1
                editop_list[dist] = Editop("delete", col + src_pos, row + dest_pos)
        else:
            row -= 1

            # insertion
            if row:
                _, VN, lo, _, _ = matrix[row - 1]
            if row and (VN & (1 << (col - 1 - lo))):
                dist -= 1
                editop_list[dist] = Editop("insert", col + src_pos, row + dest_pos)
            else:
                col -= 1

                # replace (Matches are not recorded)
                if s1[col] != s2[row]:
                    dist -= 1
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
    weights=(1, 1, 1),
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
    weights : tuple[int, int, int] or None, optional
        The weights for the three operations in the form
        (insertion, deletion, substitution). Default is (1, 1, 1),
        which gives all three operations a weight of 1.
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
        edit operations required to turn s1 into s2

    Examples
    --------
    >>> from rapidfuzz.distance import Levenshtein

    >>> a = "qabxcd"
    >>> b = "abycdf"
    >>> for tag, i1, i2, j1, j2 in Levenshtein.opcodes("qabxcd", "abycdf"):
    ...    print(("%7s a[%d:%d] (%s) b[%d:%d] (%s)" %
    ...           (tag, i1, i2, a[i1:i2], j1, j2, b[j1:j2])))
     delete a[0:1] (q) b[0:0] ()
      equal a[1:3] (ab) b[0:2] (ab)
    replace a[3:4] (x) b[2:3] (y)
      equal a[4:6] (cd) b[3:5] (cd)
     insert a[6:6] () b[5:6] (f)
    """
    return editops(s1, s2, weights=weights, processor=processor, score_hint=score_hint).as_opcodes()

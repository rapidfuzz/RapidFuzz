# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann
from __future__ import annotations

import math

from rapidfuzz._common_py import common_affix, conv_sequences, validate_score_cutoff
from rapidfuzz._utils import is_none, setupPandas
from rapidfuzz.distance._initialize_py import Editop, Editops


def _damerau_levenshtein_distance_zhao(s1, s2):
    maxVal = max(len(s1), len(s2)) + 1
    last_row_id = {}
    last_row_id_get = last_row_id.get
    size = len(s2) + 2
    FR = [maxVal] * size
    R1 = [maxVal] * size
    R = list(range(size))
    R[-1] = maxVal

    for i in range(1, len(s1) + 1):
        R, R1 = R1, R
        last_col_id = -1
        last_i2l1 = R[0]
        R[0] = i
        T = maxVal

        for j in range(1, len(s2) + 1):
            diag = R1[j - 1] + (s1[i - 1] != s2[j - 1])
            left = R[j - 1] + 1
            up = R1[j] + 1
            temp = min(diag, left, up)

            if s1[i - 1] == s2[j - 1]:
                last_col_id = j  # last occurrence of s1_i
                FR[j] = R1[j - 2]  # save H_k-1,j-2
                T = last_i2l1  # save H_i-2,l-1
            else:
                k = last_row_id_get(s2[j - 1], -1)
                l = last_col_id  # noqa:  E741

                if (j - l) == 1:
                    transpose = FR[j] + (i - k)
                    temp = min(temp, transpose)
                elif (i - k) == 1:
                    transpose = T + (j - l)
                    temp = min(temp, transpose)

            last_i2l1 = R[j]
            R[j] = temp

        last_row_id[s1[i - 1]] = i

    return R[len(s2)]


def distance(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the Damerau-Levenshtein distance.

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
    Find the Damerau-Levenshtein distance between two strings:

    >>> from rapidfuzz.distance import DamerauLevenshtein
    >>> DamerauLevenshtein.distance("CA", "ABC")
    2
    """
    validate_score_cutoff(score_cutoff, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    dist = _damerau_levenshtein_distance_zhao(s1, s2)
    return dist if (score_cutoff is None or dist <= score_cutoff) else score_cutoff + 1


def similarity(
    s1,
    s2,
    *,
    processor=None,
    score_cutoff=None,
):
    """
    Calculates the Damerau-Levenshtein similarity in the range [max, 0].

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
    validate_score_cutoff(score_cutoff, 0, math.inf)
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    maximum = max(len(s1), len(s2))
    dist = distance(s1, s2)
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
    Calculates a normalized Damerau-Levenshtein distance in the range [1, 0].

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
    maximum = max(len(s1), len(s2))
    dist = distance(s1, s2)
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
    Calculates a normalized Damerau-Levenshtein similarity in the range [0, 1].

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
    norm_dist = normalized_distance(s1, s2)
    norm_sim = 1.0 - norm_dist
    return norm_sim if (score_cutoff is None or norm_sim >= score_cutoff) else 0.0


def _trace_pass(s1, s2):
    """
    DP of s1 against s2 (s2 is the outer loop), which keeps the values required to find
    transpositions crossing the middle of the original s2.

    Returns H, Hprev, FR, V, where H[i] = DL(s1[:i], s2), Hprev[i] = DL(s1[:i], s2[:-1]),
    FR[j] = DL(s2[:v], s1[:j - 2]) and V[j] = v for the last index v in s2 with s2[v] == s1[j - 1]
    (-1 if there is none).
    """
    len1 = len(s1)
    len2 = len(s2)
    maxVal = len1 + len2 + 2
    # the last element is accessed by index -1, which is infinity
    R2 = [maxVal] * (len1 + 2)
    R1 = [maxVal] * (len1 + 2)
    R = list(range(len1 + 1)) + [maxVal]
    FR = [maxVal] * (len1 + 2)
    V = [-1] * (len1 + 1)
    last_row_id = {}

    for i in range(1, len2 + 1):
        R2, R1, R = R1, R, R2
        R[0] = i
        last_col_id = -1
        T = maxVal
        c2 = s2[i - 1]

        for j in range(1, len1 + 1):
            c1 = s1[j - 1]
            temp = min(R1[j - 1] + (c1 != c2), R[j - 1] + 1, R1[j] + 1)

            if c1 == c2:
                last_col_id = j
                FR[j] = R1[j - 2]
                V[j] = i - 1
                T = R2[j - 1]
            else:
                k = last_row_id.get(c1, -1)
                if j - last_col_id == 1:
                    temp = min(temp, FR[j] + (i - k))
                elif i - k == 1:
                    temp = min(temp, T + (j - last_col_id))

            R[j] = min(temp, maxVal)

        last_row_id[c2] = i

    return R[: len1 + 1], R1[: len1 + 1], FR[: len1 + 1], V


def _trace(ops, s1, s2, src_pos, dest_pos):
    """
    Optimal alignment based on the paper "Linear space string correction algorithm using the
    Damerau-Levenshtein distance" (LS_TRACE2) from Chunchun Zhao and Sartaj Sahni. s2 is split in the
    middle and transpositions crossing the middle are handled separately.
    """
    # prefix and suffix are no-ops, which do not need to be added to the editops
    prefix_len, suffix_len = common_affix(s1, s2)
    src_pos += prefix_len
    dest_pos += prefix_len
    s1 = s1[prefix_len : len(s1) - suffix_len]
    s2 = s2[prefix_len : len(s2) - suffix_len]

    len1 = len(s1)
    len2 = len(s2)

    if len1 == 0:
        ops.extend(Editop("insert", src_pos, dest_pos + q) for q in range(len2))
        return
    if len2 == 0:
        ops.extend(Editop("delete", src_pos + q, dest_pos) for q in range(len1))
        return

    # a transposition requires two characters in both strings, so this is a Levenshtein
    # alignment that keeps the first matching character
    if len1 == 1:
        p = next((q for q in range(len2) if s2[q] == s1[0]), None)
        if p is None:
            ops.append(Editop("replace", src_pos, dest_pos))
            p = 0
        ops.extend(Editop("insert", src_pos if q < p else src_pos + 1, dest_pos + q) for q in range(len2) if q != p)
        return
    if len2 == 1:
        p = next((q for q in range(len1) if s1[q] == s2[0]), None)
        if p is None:
            ops.append(Editop("replace", src_pos, dest_pos))
            p = 0
        ops.extend(Editop("delete", src_pos + q, dest_pos if q < p else dest_pos + 1) for q in range(len1) if q != p)
        return

    mid = len2 // 2
    m = len1
    n = len2
    f_H, f_Hprev, f_FR, f_V = _trace_pass(s1, s2[:mid])
    b_H, b_Hprev, b_FR, b_V = _trace_pass(s1[::-1], s2[mid:][::-1])

    # no crossing transposition: cut s1 at i
    best_cost = None
    best_i = 0
    for i in range(m + 1):
        cost = f_H[i] + b_H[m - i]
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_i = i

    # crossing transposition of s1[u1], s1[u2] with s2[v1], s2[v2] (v2 < mid <= v1)
    cc_cost = best_cost
    crossing = None

    # adjacent in s2: v2 = mid - 1, v1 = mid
    if s2[mid - 1] != s2[mid]:
        best_prefix = None
        best_u1 = 0
        for u2 in range(1, m):
            u1 = u2 - 1
            if s1[u1] == s2[mid]:
                cand = f_Hprev[u1] - u1
                if best_prefix is None or cand < best_prefix:
                    best_prefix = cand
                    best_u1 = u1
            if s1[u2] == s2[mid - 1] and best_prefix is not None:
                cost = best_prefix + u2 + b_Hprev[m - (u2 + 1)]
                if cost < cc_cost:
                    cc_cost = cost
                    crossing = (best_u1, u2, mid, mid - 1)

    # adjacent in s1
    for u1 in range(m - 1):
        u2 = u1 + 1
        if s1[u1] == s1[u2]:
            continue
        v2 = f_V[u2 + 1]
        vr = b_V[m - u1]
        if v2 < 0 or vr < 0:
            continue
        v1 = n - 1 - vr
        cost = f_FR[u2 + 1] + b_FR[m - u1] + (v1 - v2)
        if cost < cc_cost:
            cc_cost = cost
            crossing = (u1, u2, v1, v2)

    if crossing is None:
        _trace(ops, s1[:best_i], s2[:mid], src_pos, dest_pos)
        _trace(ops, s1[best_i:], s2[mid:], src_pos + best_i, dest_pos + mid)
        return

    u1, u2, v1, v2 = crossing
    _trace(ops, s1[:u1], s2[:v2], src_pos, dest_pos)

    ops.append(Editop("transpose", src_pos + u1, dest_pos + v2, src_pos + u2, dest_pos + v1))
    # characters between the transposed ones are deleted / inserted
    ops.extend(Editop("delete", src_pos + q, dest_pos + v2 + 1) for q in range(u1 + 1, u2))
    ops.extend(Editop("insert", src_pos + u2, dest_pos + q) for q in range(v2 + 1, v1))

    _trace(ops, s1[u2 + 1 :], s2[v1 + 1 :], src_pos + u2 + 1, dest_pos + v1 + 1)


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
    processor : callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.

    Returns
    -------
    editops : Editops
        edit operations required to turn s1 into s2. Swapping two characters is
        returned as a single ``transpose`` operation. The characters between the two
        transposed characters are deleted / inserted by additional operations.

    Notes
    -----
    The alignment is calculated using the linear space algorithm LS_TRACE2 described
    in [1]_. It has a time complexity of ``O(N * M)`` and a memory usage of ``O(N + M)``.

    References
    ----------
    .. [1] Zhao, Chunchun & Sahni, Sartaj. "Linear space string correction algorithm
           using the Damerau-Levenshtein distance." BMC Bioinformatics (2020).

    Examples
    --------
    >>> from rapidfuzz.distance import DamerauLevenshtein
    >>> for op in DamerauLevenshtein.editops("qabxcd", "aqbxcdf"):
    ...    print(tuple(op))
    ('transpose', 0, 0, 1, 1)
    ('insert', 6, 6)
    """
    if processor is not None:
        s1 = processor(s1)
        s2 = processor(s2)

    s1, s2 = conv_sequences(s1, s2)
    result = Editops([], 0, 0)
    result._src_len = len(s1)
    result._dest_len = len(s2)
    _trace(result._editops, s1, s2, 0, 0)
    return result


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
    processor : callable, optional
        Optional callable that is used to preprocess the strings before
        comparing them. Default is None, which deactivates this behaviour.

    Returns
    -------
    opcodes : Opcodes
        edit operations required to turn s1 into s2. A ``transpose`` opcode exchanges
        the first and last character of its range.

    Notes
    -----
    See :func:`editops` for the used algorithm.

    Examples
    --------
    >>> from rapidfuzz.distance import DamerauLevenshtein
    >>> for tag, i1, i2, j1, j2 in DamerauLevenshtein.opcodes("abcd", "acbd"):
    ...    print(tag, i1, i2, j1, j2)
    equal 0 1 0 1
    transpose 1 3 1 3
    equal 3 4 3 4
    """
    return editops(s1, s2, processor=processor).as_opcodes()

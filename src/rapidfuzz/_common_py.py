# SPDX-License-Identifier: MIT
# Copyright (C) 2023 Max Bachmann

from __future__ import annotations

import operator
from array import array
from collections.abc import Hashable, Sequence
from itertools import accumulate
from math import floor, inf, nextafter

_UINT64_MASK = (1 << 64) - 1


def _equals_minus_one(elem: Hashable) -> bool:
    # `==` runs user code that may raise (e.g. pandas.NA): treat that as "not equal"
    try:
        return bool(elem == -1)
    except Exception:
        return False


def _hash_elem(elem: Hashable) -> int:
    # hash(-1) == hash(-2) in CPython. -1 is never a valid hash, so it is the key of everything == -1
    h = hash(elem)
    if h == -2 and _equals_minus_one(elem):
        h = -1
    return h & _UINT64_MASK


def conv_sequence(s: Sequence[Hashable]) -> Sequence[Hashable]:
    # hashes are stored as uint64 like in the C++ implementation. Must not be called twice,
    # since that would hash the keys again
    if isinstance(s, str):
        return list(map(ord, s))

    if isinstance(s, bytes):
        return list(s)

    if isinstance(s, array):
        if s.typecode in ("u", "w"):
            return list(map(ord, s))
        # hash every element, so equal values get equal keys in every container
        return [_hash_elem(x) for x in s]

    if s is None:
        return s

    return [ord(elem) if isinstance(elem, str) and len(elem) == 1 else _hash_elem(elem) for elem in s]


def conv_sequences(s1: Sequence[Hashable], s2: Sequence[Hashable]) -> tuple[Sequence[Hashable], Sequence[Hashable]]:
    if isinstance(s1, str) and isinstance(s2, str):
        return s1, s2

    if isinstance(s1, bytes) and isinstance(s2, bytes):
        return s1, s2

    return conv_sequence(s1), conv_sequence(s2)


def common_prefix(s1: Sequence[Hashable], s2: Sequence[Hashable]) -> int:
    prefix_len = 0
    for ch1, ch2 in zip(s1, s2, strict=False):
        if ch1 != ch2:
            break

        prefix_len += 1

    return prefix_len


def common_suffix(s1: Sequence[Hashable], s2: Sequence[Hashable]) -> int:
    suffix_len = 0
    for ch1, ch2 in zip(reversed(s1), reversed(s2), strict=False):
        if ch1 != ch2:
            break

        suffix_len += 1

    return suffix_len


def common_affix(s1: Sequence[Hashable], s2: Sequence[Hashable]) -> tuple[int, int]:
    prefix_len = common_prefix(s1, s2)
    suffix_len = common_suffix(s1[prefix_len:], s2[prefix_len:])
    return (prefix_len, suffix_len)


def row_scores(VP: int, VN: int, len1: int, score: int) -> list[int]:
    """scores of one matrix row: the first one is score, each bit in VP adds one and each bit in VN subtracts one"""
    mask = (1 << len1) - 1
    pos, neg = (f"{x & mask:0{len1}b}"[::-1].encode() for x in (VP, VN))
    return list(accumulate(map(operator.sub, pos, neg), initial=score))


def hirschberg_pos(left: list[int], right: list[int]) -> tuple[int, int, int]:
    """first position where the left and the reversed right scores add up to the lowest sum, and these two scores"""
    scores = list(map(operator.add, left, reversed(right)))
    pos = scores.index(min(scores))
    return (pos, left[pos], right[-1 - pos])


def validate_score_cutoff(score_cutoff, worst_score, optimal_score):
    if score_cutoff is None:
        return

    if optimal_score > worst_score:
        # e.g. 0.0 - 100.0
        if score_cutoff < worst_score or score_cutoff > optimal_score:
            msg = f"score_cutoff has to be in the range of {worst_score} - {optimal_score}"
            raise ValueError(msg)
    # e.g. DBL_MAX - 0
    elif score_cutoff > worst_score or score_cutoff < optimal_score:
        msg = f"score_cutoff has to be in the range of {optimal_score} - {worst_score}"
        raise ValueError(msg)


def validate_int_score_cutoff(score_cutoff, worst_score, optimal_score):
    """validate_score_cutoff for scorers returning integers, which rejects non integer values like floats"""
    if score_cutoff is None:
        return None

    score_cutoff = operator.index(score_cutoff)
    validate_score_cutoff(score_cutoff, worst_score, optimal_score)
    return score_cutoff


def cutoff_percent_to_norm_sim(percent_cutoff):
    """lower bound (percent) -> lower bound (normalized similarity)"""
    return max(0.0, nextafter(percent_cutoff / 100.0, -inf))


def cutoff_norm_sim_to_norm_dist(norm_sim_cutoff):
    """lower bound (normalized similarity) -> upper bound (normalized distance)"""
    return min(1.0, max(0.0, 1.0 - nextafter(norm_sim_cutoff, -inf)))


def cutoff_percent_to_norm_dist(percent_cutoff):
    """lower bound (percent) -> upper bound (normalized distance)"""
    return cutoff_norm_sim_to_norm_dist(cutoff_percent_to_norm_sim(percent_cutoff))


def cutoff_norm_dist_to_dist(maximum, norm_dist_cutoff):
    """upper bound (normalized distance) -> upper bound (integer distance)"""
    dist = floor(nextafter(maximum * norm_dist_cutoff, inf))
    return max(0, min(maximum, dist))


def cutoff_percent_to_dist(maximum, percent_cutoff):
    """lower bound (percent) -> upper bound (integer distance)"""
    return cutoff_norm_dist_to_dist(maximum, cutoff_percent_to_norm_dist(percent_cutoff))


def cutoff_dist_to_sim(maximum, dist_cutoff):
    """upper bound (float distance) -> lower bound (float similarity)"""
    return max(0.0, maximum - nextafter(dist_cutoff, inf))


def cutoff_unscale(score_cutoff, scale):
    """lower bound of a score -> lower bound of the score before it is multiplied by scale"""
    return nextafter(score_cutoff / scale, -inf)

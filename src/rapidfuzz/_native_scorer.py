# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Max Bachmann
"""
ctypes based implementation of process.make_native_scorer, which is used when the C++ implementation of
RapidFuzz is not available. The structs mirror rapidfuzz.h and have to be kept in sync with it.
"""

from __future__ import annotations

import ctypes
from math import isnan
from operator import index
from sys import byteorder
from typing import cast
from weakref import finalize

from rapidfuzz._common_py import conv_sequence
from rapidfuzz._utils import is_none, setupPandas

SCORER_STRUCT_VERSION = 5

_RESULT_F64 = 1 << 5
_RESULT_I64 = 1 << 6
_RESULT_SIZE_T = 1 << 7
_NONE_IS_WORST_SCORE = 1 << 13
_SIZE_MAX = ctypes.c_size_t(-1).value
_VOID_P = ctypes.c_void_p
_RELEASE = ctypes.CFUNCTYPE(None, _VOID_P)
_UTF32 = f"utf-32-{byteorder[0]}e"


class RF_String(ctypes.Structure):
    _fields_ = (
        ("release_context", _RELEASE),
        ("kind", ctypes.c_int),
        # void* in C. Assigning bytes to a c_char_p points to their content without copying it
        ("data", ctypes.c_char_p),
        ("length", ctypes.c_int64),
        ("context", _VOID_P),
    )


class RF_Kwargs(ctypes.Structure):
    _fields_ = (("release_context", _RELEASE), ("context", _VOID_P))


class RF_Error(ctypes.Structure):
    _fields_ = (("release_context", _RELEASE), ("raise_error", _VOID_P), ("context", _VOID_P))


class RF_ScoreBound(ctypes.Union):
    _fields_ = (("f64", ctypes.c_double), ("i64", ctypes.c_int64), ("sizet", ctypes.c_size_t))


class RF_MultiStringInfo(ctypes.Structure):
    _fields_ = (("max_batch", ctypes.c_int64), ("multi_count", _VOID_P))


class RF_ScorerFlags(ctypes.Structure):
    _fields_ = (
        ("flags", ctypes.c_uint32),
        ("optimal_score", RF_ScoreBound),
        ("worst_score", RF_ScoreBound),
        ("multi_string", RF_MultiStringInfo),
    )


class RF_Scorer(ctypes.Structure):
    _fields_ = (
        ("version", ctypes.c_uint32),
        ("kwargs_init", _VOID_P),
        ("get_scorer_flags", _VOID_P),
        ("scorer_func_init", _VOID_P),
        ("uncached_scorer_func", _VOID_P),
        ("scorer_flags", RF_ScorerFlags),
    )


# PYFUNCTYPE keeps the GIL and raises the Python exception set by the called function
_KwargsInit = ctypes.PYFUNCTYPE(ctypes.c_bool, ctypes.POINTER(RF_Kwargs), ctypes.py_object)
_GetScorerFlags = ctypes.PYFUNCTYPE(ctypes.c_bool, ctypes.POINTER(RF_Kwargs), ctypes.POINTER(RF_ScorerFlags))
_RaiseError = ctypes.PYFUNCTYPE(None, ctypes.POINTER(RF_Error))


def _uncached_scorer_type(ctype: type[ctypes.c_double | ctypes.c_size_t | ctypes.c_int64]):
    return ctypes.PYFUNCTYPE(
        ctypes.c_bool,
        ctypes.POINTER(RF_String),
        ctypes.POINTER(RF_String),
        ctypes.POINTER(RF_Kwargs),
        ctype,
        ctype,
        ctypes.POINTER(ctype),
        ctypes.POINTER(RF_Error),
    )


# member of RF_ScoreBound -> (type of the scores, type of the scorer function)
_RESULT_TYPES = {
    member: (ctype, _uncached_scorer_type(ctype))
    for member, ctype in (("f64", ctypes.c_double), ("sizet", ctypes.c_size_t), ("i64", ctypes.c_int64))
}


def _result_member(flags):
    if flags.flags & _RESULT_F64:
        return "f64"
    if flags.flags & _RESULT_SIZE_T:
        return "sizet"
    if flags.flags & _RESULT_I64:
        return "i64"

    msg = "scorer does not properly use the C-API"
    raise ValueError(msg)


def _score_bound(value, member, worst, optimal, name):
    """validate score_cutoff / score_hint like the C++ implementation"""
    if value is None:
        return worst

    if member == "f64":
        value = float(value)
        if isnan(value):
            msg = f"{name} must not be NaN"
            raise ValueError(msg)
    else:
        value = index(value)
        lower, upper = (0, 2**64) if member == "sizet" else (-(2**63), 2**63)
        if not lower <= value < upper:
            msg = f"{name} is out of range"
            raise OverflowError(msg)
        if member == "sizet":
            value = min(value, _SIZE_MAX)

    lowest, highest = sorted((worst, optimal))
    if not lowest <= value <= highest:
        msg = f"{name} has to be in the range of {lowest} - {highest}"
        raise ValueError(msg)
    return value


def _to_string(s):
    """RF_String viewing a bytes object, which is kept alive by the RF_String"""
    if s is None:
        msg = "object of type 'NoneType' has no len()"
        raise TypeError(msg)

    if isinstance(s, str):
        # ASCII strings can be checked for and encoded quickly. UTF-32 is used for all others, since finding
        # the smallest character type would be slower than passing wider characters
        if s.isascii():
            kind, width, data = 0, 1, s.encode("ascii")
        else:
            kind, width, data = 2, 4, s.encode(_UTF32, "surrogatepass")
    elif isinstance(s, bytes):
        kind, width, data = 0, 1, s
    else:
        # conv_sequence returns integers for everything which is not a str
        keys = [x % 2**64 for x in cast("list[int]", conv_sequence(s))]
        kind, width, data = 3, 8, bytes((ctypes.c_uint64 * len(keys))(*keys))

    # setting the fields is faster than passing them to the constructor
    string = RF_String()
    string.kind = kind
    string.data = data
    string.length = len(data) // width
    return string


def _capsule_pointer(capsule):
    api = getattr(ctypes, "pythonapi", None)
    if api is None:
        msg = "make_native_scorer requires either the C++ implementation of RapidFuzz or CPython"
        raise ImportError(msg)

    # indexing creates new function objects, so the argument types of ctypes.pythonapi stay untouched
    is_valid = api["PyCapsule_IsValid"]
    is_valid.restype, is_valid.argtypes = ctypes.c_int, (ctypes.py_object, ctypes.c_char_p)
    if not is_valid(capsule, None):
        msg = "capsule has to be an unnamed PyCapsule holding a pointer to a RF_Scorer"
        raise TypeError(msg)

    get_pointer = api["PyCapsule_GetPointer"]
    get_pointer.restype, get_pointer.argtypes = _VOID_P, (ctypes.py_object, ctypes.c_char_p)
    return get_pointer(capsule, None)


def _release_kwargs(kwargs):
    if kwargs.release_context:
        kwargs.release_context(kwargs.context)


class NativeScorer:
    """scorer calling the RapidFuzz C-API behind a capsule, see make_native_scorer"""

    def __init__(self, capsule, name, doc):
        self._scorer = RF_Scorer.from_address(_capsule_pointer(capsule))
        if self._scorer.version != SCORER_STRUCT_VERSION:
            msg = (
                f"the scorer uses RF_Scorer version {self._scorer.version}, "
                f"while this version of RapidFuzz supports version {SCORER_STRUCT_VERSION}"
            )
            raise ValueError(msg)

        self._RF_Scorer = capsule
        # member of RF_ScoreBound -> scorer function, created on first use
        self._functions = {}
        # result of _setup without scorer_kwargs, created on first use
        self._default_setup = None
        if self._scorer.get_scorer_flags:
            self._RF_ScorerPy = {"get_scorer_flags": self._get_scorer_flags}
        else:
            self._RF_ScorerPy = {"scorer_flags": self._get_scorer_flags()}
        # used to detect the scorer hasn't been wrapped afterwards
        self._RF_OriginalScorer = self
        self.__name__ = name
        self.__qualname__ = name
        self.__doc__ = doc

    def _init_kwargs(self, scorer_kwargs):
        kwargs = RF_Kwargs()
        if self._scorer.kwargs_init:
            _KwargsInit(self._scorer.kwargs_init)(kwargs, scorer_kwargs)
        elif scorer_kwargs:
            msg = "Got unexpected keyword arguments: "
            raise TypeError(msg, ", ".join(map(str, scorer_kwargs)))
        return kwargs

    def _flags(self, kwargs):
        if not self._scorer.get_scorer_flags:
            return self._scorer.scorer_flags

        flags = RF_ScorerFlags()
        _GetScorerFlags(self._scorer.get_scorer_flags)(kwargs, flags)
        return flags

    def _setup(self, scorer_kwargs):
        """(kwargs, flags, member of RF_ScoreBound, optimal score, worst score) for scorer_kwargs"""
        kwargs = self._init_kwargs(scorer_kwargs)
        try:
            flags = self._flags(kwargs)
            member = _result_member(flags)
            optimal = getattr(flags.optimal_score, member)
            worst = getattr(flags.worst_score, member)
        except BaseException:
            _release_kwargs(kwargs)
            raise
        return kwargs, flags.flags, member, optimal, worst

    def _setup_without_kwargs(self):
        # most calls have no scorer_kwargs, so this is only done once per scorer
        setup = self._default_setup
        if setup is None:
            setup = self._default_setup = self._setup({})
            finalize(self, _release_kwargs, setup[0])
        return setup

    def _get_scorer_flags(self, **scorer_kwargs):
        setup = self._setup(scorer_kwargs) if scorer_kwargs else self._setup_without_kwargs()
        kwargs, flags, member, optimal, worst = setup
        if scorer_kwargs:
            _release_kwargs(kwargs)

        if member == "sizet":
            # the scorers of rapidfuzz use 2**63 - 1 as largest size_t in the pure Python implementation
            optimal, worst = (2**63 - 1 if x == _SIZE_MAX else min(x, 2**63 - 1) for x in (optimal, worst))
        return {"optimal_score": optimal, "worst_score": worst, "flags": flags}

    def __call__(self, s1, s2, *, score_cutoff=None, score_hint=None, **scorer_kwargs):
        setup = self._setup(scorer_kwargs) if scorer_kwargs else self._setup_without_kwargs()
        kwargs, flags, member, optimal, worst = setup
        setupPandas()
        try:
            if flags & _NONE_IS_WORST_SCORE and (is_none(s1) or is_none(s2)):
                return worst

            str1 = _to_string(s1)
            str2 = _to_string(s2)
            ctype, function_type = _RESULT_TYPES[member]
            function = self._functions.get(member)
            if function is None:
                function = self._functions[member] = function_type(self._scorer.uncached_scorer_func)
            result = ctype()
            error = RF_Error()
            success = function(
                str1,
                str2,
                kwargs,
                _score_bound(score_cutoff, member, worst, optimal, "score_cutoff"),
                _score_bound(score_hint, member, worst, optimal, "score_hint"),
                result,
                error,
            )
            if not success:
                try:
                    _RaiseError(error.raise_error)(error)
                finally:
                    if error.release_context:
                        error.release_context(error.context)
            return result.value
        finally:
            # the kwargs of calls without scorer_kwargs are kept for later calls
            if scorer_kwargs:
                _release_kwargs(kwargs)

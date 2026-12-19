# Cython declarations of the C-API in rapidfuzz.h. This file is installed with RapidFuzz, so extensions written
# in Cython can use `from rapidfuzz cimport ...`. Keep it in sync with rapidfuzz.h.

from libc.stdint cimport int64_t, uint32_t
from libcpp cimport bool


cdef extern from "rapidfuzz.h":
    cdef enum RF_StringType:
        RF_UINT8
        RF_UINT16
        RF_UINT32
        RF_UINT64

    uint32_t RF_SCORER_FLAG_MULTI_STRING_INIT
    uint32_t RF_SCORER_FLAG_RESULT_F64
    uint32_t RF_SCORER_FLAG_RESULT_I64
    uint32_t RF_SCORER_FLAG_RESULT_SIZE_T
    uint32_t RF_SCORER_FLAG_SYMMETRIC
    uint32_t RF_SCORER_FLAG_TRIANGLE_INEQUALITY
    uint32_t RF_SCORER_NONE_IS_WORST_SCORE

    ctypedef struct RF_String:
        void (*release_context) (void*) nogil

        RF_StringType kind
        void* data
        int64_t length
        void* context

    ctypedef bool (*RF_Preprocess) (object, RF_String*) except False
    ctypedef bool (*RF_PreprocessRaw) (const RF_String*, RF_String*) noexcept nogil

    uint32_t PREPROCESSOR_STRUCT_VERSION

    ctypedef struct RF_Preprocessor:
        uint32_t version
        RF_Preprocess preprocess
        RF_PreprocessRaw preprocess_raw

    ctypedef struct RF_Kwargs:
        void (*release_context) (void*)

        void* context

    ctypedef bool (*RF_KwargsInit) (RF_Kwargs*, dict) except False

    ctypedef struct RF_Error:
        void (*release_context) (void*) noexcept nogil
        void (*raise_error) (const RF_Error*) noexcept

        void* context

    ctypedef union _RF_ScorerFunc_union:
        bool (*f64) (const RF_ScorerFunc*, const RF_String*, int64_t, double, double, double*, RF_Error*) noexcept nogil
        bool (*i64) (const RF_ScorerFunc*, const RF_String*, int64_t, int64_t, int64_t, int64_t*, RF_Error*) noexcept nogil
        bool (*sizet) (const RF_ScorerFunc*, const RF_String*, int64_t, size_t, size_t, size_t*, RF_Error*) noexcept nogil

    ctypedef struct RF_ScorerFunc:
        void (*release_context) (void*) nogil
        _RF_ScorerFunc_union call

        void* context

    ctypedef union RF_UncachedScorerFunc:
        bool (*f64) (const RF_String*, const RF_String*, const RF_Kwargs*, double, double, double*, RF_Error*) noexcept nogil
        bool (*i64) (const RF_String*, const RF_String*, const RF_Kwargs*, int64_t, int64_t, int64_t*, RF_Error*) noexcept nogil
        bool (*sizet) (const RF_String*, const RF_String*, const RF_Kwargs*, size_t, size_t, size_t*, RF_Error*) noexcept nogil

    ctypedef union RF_ScoreBound:
        double  f64
        int64_t i64
        size_t sizet

    ctypedef struct RF_InitHints:
        RF_ScoreBound score_cutoff
        int64_t longest_other

    ctypedef bool (*RF_ScorerFuncInit) (RF_ScorerFunc*, const RF_Kwargs*, int64_t, const RF_String*, const RF_InitHints*, RF_Error*) noexcept nogil

    ctypedef union _RF_RF_ScorerFlags_OptimalScore_union:
        double  f64
        int64_t i64
        size_t sizet

    ctypedef union _RF_RF_ScorerFlags_WorstScore_union:
        double  f64
        int64_t i64
        size_t sizet

    ctypedef struct RF_MultiStringInfo:
        int64_t max_batch

    ctypedef struct RF_ScorerFlags:
        uint32_t flags
        _RF_RF_ScorerFlags_OptimalScore_union optimal_score
        _RF_RF_ScorerFlags_WorstScore_union worst_score
        RF_MultiStringInfo multi_string

    ctypedef bool (*RF_GetScorerFlags) (const RF_Kwargs*, RF_ScorerFlags*) except False nogil

    uint32_t SCORER_STRUCT_VERSION

    ctypedef struct RF_Scorer:
        uint32_t version
        RF_KwargsInit kwargs_init
        RF_GetScorerFlags get_scorer_flags
        RF_ScorerFuncInit scorer_func_init
        RF_UncachedScorerFunc uncached_scorer_func
        RF_ScorerFlags scorer_flags

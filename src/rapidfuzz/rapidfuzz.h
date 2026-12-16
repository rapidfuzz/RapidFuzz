/* C-API for custom scorers and preprocessors. The Cython declarations are in rapidfuzz/__init__.pxd and have
 * to be kept in sync with this file. */
#ifndef RAPIDFUZZ_CAPI_H
#define RAPIDFUZZ_CAPI_H

#ifdef __cplusplus
extern "C" {
#endif

#include "Python.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/**
 * @brief string types
 */
typedef enum RF_StringType {
    RF_UINT8,  /**< char type uint8_t */
    RF_UINT16, /**< char type uint16_t */
    RF_UINT32, /**< char type uint32_t */
    RF_UINT64  /**< char type uint64_t */
} RF_StringType;

/**
 * @brief basic string type used for all strings in RapidFuzz
 */
typedef struct _RF_String {
    /**
     * @brief releases `context` (optional). It is called once, when the string is no longer used. Often
     * the owner of the string data is stored in the context, which makes it possible to use e.g. `free`
     * directly.
     *
     * @param context `context` of the string
     */
    void (*release_context)(void* context);

    /* members */
    RF_StringType kind; /**< flag to specify string type stored in data */
    void* data;         /**< string data */
    int64_t length;     /**< string length */
    void* context;      /**< context which can be used to store addition information
                         * required for the string like e.g. a PyObject which needs
                         * to be decrefed in release_context */
} RF_String;

/**
 * @brief convert python object to RF_String and preprocess it
 *
 * @param[in] obj Python object
 * @param[out] str Preprocessed String
 *
 * @return true on success and false with a Python exception set on failure
 */
typedef bool (*RF_Preprocess)(PyObject* obj, RF_String* str);

/**
 * @brief preprocess an already converted string without touching any Python object
 *
 * This function is called without holding the GIL and potentially from multiple threads
 * at the same time, so it has to be thread safe and must not call into the Python C-API.
 *
 * For any Python `str` object `obj` the result has to be the same as the result of
 * RF_Preprocess(obj, out). Callers only use it for `str` objects and fall back to
 * RF_Preprocess for all other objects.
 *
 * @param[in] str string view to preprocess. It is borrowed: it must neither be modified nor freed
 * @param[out] out preprocessed string, which owns its memory (released through out->release_context)
 *
 * @return true on success and false on failure (e.g. out of memory). No Python exception is set.
 */
typedef bool (*RF_PreprocessRaw)(const RF_String* str, RF_String* out);

/**
 * @brief struct describing a Processor callback function.
 */
typedef struct {
#define PREPROCESSOR_STRUCT_VERSION ((uint32_t)2)
    uint32_t version;         /**< version number of the structure. Set to PREPROCESSOR_STRUCT_VERSION */
    RF_Preprocess preprocess; /**< function to preprocess string */
    RF_PreprocessRaw preprocess_raw; /**< optional GIL free version of preprocess (may be NULL) */
} RF_Preprocessor;

/**
 * @brief struct describing keyword arguments
 */
typedef struct _RF_Kwargs {
    /**
     * @brief releases `context` (optional)
     *
     * @param context `context` of the RF_Kwargs
     */
    void (*release_context)(void* context);

    /* members */
    void* context; /**< context used to store the keyword arguments */
} RF_Kwargs;

/**
 * @brief construct RF_Kwargs
 *
 * @param[out] self constructed RF_Kwargs instance
 * @param[in] kwargs Python dictionary holding keyword arguments
 *
 * @return true on success and false with a Python exception set on failure
 */
typedef bool (*RF_KwargsInit)(RF_Kwargs* self, PyObject* kwargs);

/**
 * @brief error reported by functions that can run on threads which are not known to Python
 *
 * Such functions must neither acquire the GIL nor touch the Python error indicator. Instead they fill an
 * RF_Error, which can be handed to any thread and is turned into a Python exception later by the thread that
 * holds the GIL.
 */
typedef struct _RF_Error {
    /**
     * @brief releases `context` (optional). Called exactly once for every filled RF_Error. It is not
     * guaranteed to be called with the GIL held, so it must not require it.
     *
     * @param context `context` of the RF_Error
     */
    void (*release_context)(void* context);

    /**
     * @brief set the Python error indicator of the calling thread. Requires the GIL.
     *
     * Does not release the error. The caller still has to call release_context
     *
     * @param self pointer to RF_Error instance
     */
    void (*raise_error)(const struct _RF_Error* self);

    /* members */
    void* context; /**< context used to store the error */
} RF_Error;

/**
 * @brief struct describing a Scorer
 */
typedef struct _RF_ScorerFunc {
    /**
     * @brief releases `context` (optional)
     *
     * @param context `context` of the RF_ScorerFunc
     */
    void (*release_context)(void* context);

    /**
     * @brief Calculate edit distance
     *
     * @note has to be specified using RF_SCORER_FLAG_*:
     * - RF_SCORER_FLAG_RESULT_F64 -> call.f64
     * - RF_SCORER_FLAG_RESULT_I64 -> call.i64
     * - RF_SCORER_FLAG_RESULT_SIZE_T -> call.sizet
     *
     * @param[in] self pointer to RF_ScorerFunc instance
     * @param[in] str string to calculate distance with `strings` passed into `ctor`
     * @param[in] score_cutoff argument for a score threshold
     * @param[in] score_hint argument for an expected score to improve the performance
     * @param[out] result array for the results of the calculation. It has to hold `str_count` elements,
     * rounded up to a multiple of RF_MultiStringInfo::short_batch (or long_batch) when the scorer was created with
     * multiple strings, since multi string scorers may write results for whole simd vectors
     *
     * @param[out] error only filled on failure
     *
     * @return true on success and false on failure with error filled. No Python exception is set. Can be
     * called without holding the GIL and from threads that are not known to Python.
     */
    union {
        bool (*f64)(const struct _RF_ScorerFunc* self, const RF_String* str, int64_t str_count,
                    double score_cutoff, double score_hint, double* result, RF_Error* error);
        bool (*i64)(const struct _RF_ScorerFunc* self, const RF_String* str, int64_t str_count,
                    int64_t score_cutoff, int64_t score_hint, int64_t* result, RF_Error* error);
        bool (*sizet)(const struct _RF_ScorerFunc* self, const RF_String* str, int64_t str_count,
                      size_t score_cutoff, size_t score_hint, size_t* result, RF_Error* error);
    } call;

    /* members */
    void* context; /**< context of the scorer */
} RF_ScorerFunc;

/**
 * @brief function comparing two strings in one call (without precomputing anything for the query)
 *
 * Which member is used is specified by RF_SCORER_FLAG_RESULT_*:
 * - RF_SCORER_FLAG_RESULT_F64 -> f64
 * - RF_SCORER_FLAG_RESULT_I64 -> i64
 * - RF_SCORER_FLAG_RESULT_SIZE_T -> sizet
 */
typedef union _RF_UncachedScorerFunc {
    bool (*f64)(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs, double score_cutoff,
                double score_hint, double* result, RF_Error* error);
    bool (*i64)(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs, int64_t score_cutoff,
                int64_t score_hint, int64_t* result, RF_Error* error);
    bool (*sizet)(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs, size_t score_cutoff,
                  size_t score_hint, size_t* result, RF_Error* error);
} RF_UncachedScorerFunc;

/**
 * @brief construct RF_ScorerFunc.
 *
 * @param[out] self constructed RF_ScorerFunc instance
 * @param[in] kwargs keyword arguments for additional parameters
 * @param[in] str_count size of the strings array can only be != 1 if
 *                      RF_SCORER_FLAG_MULTI_STRING is set
 * @param[in] strings array of strings to compare in distance function
 * @param[out] error only filled on failure
 *
 * @return true on success and false on failure with error filled. No Python exception is set. Can be
 * called without holding the GIL and from threads that are not known to Python.
 */
typedef bool (*RF_ScorerFuncInit)(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                                  const RF_String* strings, RF_Error* error);

/* EXPERIMENTAL: the multi string support (this flag, RF_SCORER_FLAG_MULTI_STRING_CALL and
 * RF_MultiStringInfo) is subject to change or removal in any release, including minor and patch releases.
 * Do not rely on it outside of RapidFuzz itself until it is declared stable.
 *
 * RF_ScorerFuncInit supports str_count != 1.
 * This is useful for scorers which have SIMD support
 */
#define RF_SCORER_FLAG_MULTI_STRING_INIT ((uint32_t)1 << 0)

/* EXPERIMENTAL: see RF_SCORER_FLAG_MULTI_STRING_INIT
 *
 * RF_ScorerFunc::call can be called with str_count != 1
 * This is useful for scorers which have SIMD support
 */
#define RF_SCORER_FLAG_MULTI_STRING_CALL ((uint32_t)1 << 1)

/* scorer returns result as double */
#define RF_SCORER_FLAG_RESULT_F64 ((uint32_t)1 << 5)

/* scorer returns result as int64_t */
#define RF_SCORER_FLAG_RESULT_I64 ((uint32_t)1 << 6)

/* scorer returns result as size_t */
#define RF_SCORER_FLAG_RESULT_SIZE_T ((uint32_t)1 << 7)

/* scorer is symmetric: scorer(a, b) == scorer(b, a) */
#define RF_SCORER_FLAG_SYMMETRIC ((uint32_t)1 << 11)

/* scorer adheres to triangle inequality: scorer(a,b) <= scorer(a,c) + scorer(b,c)
 * Implies that the scorer is symmetric
 */
#define RF_SCORER_FLAG_TRIANGLE_INEQUALITY ((uint32_t)1 << 12 | RF_SCORER_FLAG_SYMMETRIC)

/* when none is passed this is the worst score */
#define RF_SCORER_NONE_IS_WORST_SCORE ((uint32_t)1 << 13)

/**
 * @brief EXPERIMENTAL: describes how a scorer can be called with multiple strings at once. Only used with
 * RF_SCORER_FLAG_MULTI_STRING_INIT.
 *
 * This struct, its fields and their meaning are subject to change or removal in any release, including
 * minor and patch releases. More experience is required before external code can depend on it.
 *
 * A scorer accepts strings of any length in RF_ScorerFuncInit, and picks its implementation from the
 * strings it receives. The values below tell the caller, which strings are worth passing as a batch, since
 * a scorer which has to fall back to the scalar implementation can not be spread over threads as well.
 * Results are always written for multiples of the batch size that applies to the strings.
 */
typedef struct {
    /** strings up to this length use the short (8/16/32-bit lane) implementation */
    int64_t short_max_len;
    /** batch size of the short implementation. Results are written for multiples of it */
    int64_t short_batch;
    /** batch size (64-bit lanes) for strings longer than short_max_len. 0: no long implementation */
    int64_t long_batch;
    /** batches of the long implementation with fewer strings than this are faster using scalar code */
    int64_t long_min_count;
} RF_MultiStringInfo;

/**
 * @brief information associated with a scorer
 */
typedef struct _RF_ScorerFlags {
    /**
     * @brief flags of the scorer
     */
    uint32_t flags;
    /**
     * @brief optimal score which can be achieved.
     */
    union {
        double f64;
        int64_t i64;
        size_t sizet;
    } optimal_score;

    /**
     * @brief worst score which can be achieved.
     */
    union {
        double f64;
        int64_t i64;
        size_t sizet;
    } worst_score;

    /**
     * @brief EXPERIMENTAL, see RF_MultiStringInfo. Only used with RF_SCORER_FLAG_MULTI_STRING_INIT
     */
    RF_MultiStringInfo multi_string;
} RF_ScorerFlags;

/**
 * @brief retrieve flags associated with the scorer
 *
 * @param[in] kwargs keyword arguments of the scorer
 * @param[out] scorer_flags Scorer Flags associated with the scorer
 *
 * @return true on success and false with a Python exception set on failure
 */
typedef bool (*RF_GetScorerFlags)(const RF_Kwargs* kwargs, RF_ScorerFlags* scorer_flags);

/**
 * @brief struct describing a Scorer callback function.
 *
 * kwargs_init is optional: when it is NULL the scorer takes no keyword arguments, and RapidFuzz rejects any
 * it is given and passes an RF_Kwargs with NULL members.
 *
 * get_scorer_flags is optional: when it is NULL, RapidFuzz uses scorer_flags instead. This is enough for
 * scorers whose flags do not depend on the keyword arguments.
 *
 * scorer_func_init is optional: when it is NULL, RapidFuzz creates the RF_ScorerFunc itself. It keeps
 * a copy of the query and calls uncached_scorer_func for every comparison. This is enough for scorers that do
 * not precompute anything for the query, but it does not support RF_SCORER_FLAG_MULTI_STRING_INIT. The
 * RF_Kwargs outlive the RF_ScorerFunc.
 */
typedef struct {
#define SCORER_STRUCT_VERSION ((uint32_t)4)
    uint32_t version;                   /**< version number of the structure. Set to SCORER_STRUCT_VERSION */
    RF_KwargsInit kwargs_init;          /**< keyword argument constructor (optional) */
    RF_GetScorerFlags get_scorer_flags; /**< function to retrieve the flags of the scorer (optional) */
    RF_ScorerFuncInit scorer_func_init; /**< scorer constructor (optional) */
    RF_UncachedScorerFunc uncached_scorer_func; /**< uncached scorer */
    RF_ScorerFlags scorer_flags;                /**< flags used when get_scorer_flags is NULL */
} RF_Scorer;

#ifdef __cplusplus
}
#endif

#endif /* RAPIDFUZZ_CAPI_H */

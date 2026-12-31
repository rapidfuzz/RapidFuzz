#cython: freethreading_compatible = True

from rapidfuzz.fuzz import WRatio, ratio

from . import process_py

cimport cython
from cpp_common cimport (
    InitScorerFuncOrRaise,
    RF_KwargsWrapper,
    RF_StringWrapper,
    SetFuncAttrs,
    conv_sequence_with_none,
    conv_sequence,
    convert_string,
    get_processor_capsule,
    get_processor_context,
    get_processor_raw,
    get_score_cutoff_f64,
    get_score_cutoff_i64,
    get_score_cutoff_size_t,
    GetScorerFlags,
    InitKwargs,
    is_none
)
from cpython cimport Py_buffer
from cpython.buffer cimport (
    PyBUF_F_CONTIGUOUS,
    PyBUF_FORMAT,
    PyBUF_ND,
    PyBUF_SIMPLE,
    PyBUF_STRIDES,
    PyBUF_WRITABLE,
    PyBuffer_IsContiguous,
    PyBuffer_Release,
    PyObject_GetBuffer,
)
from cpython.exc cimport PyErr_CheckSignals
from cpython.object cimport PyObject, PyObject_LengthHint
from cpython.number cimport PyNumber_Index
from cpython.ref cimport Py_CLEAR
from libcpp.cmath cimport floor, isnan
from libc.stdlib cimport free
from libc.stdint cimport int32_t, int64_t, uint8_t, uint64_t, SIZE_MAX, INT64_MAX
from libcpp cimport bool
from libcpp.memory cimport unique_ptr
from libcpp.utility cimport move
from libcpp.vector cimport vector

from array import array
import sys

from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_IsValid

from rapidfuzz cimport (
    RF_SCORER_FLAG_RESULT_F64,
    RF_SCORER_FLAG_RESULT_I64,
    RF_SCORER_FLAG_RESULT_SIZE_T,
    RF_SCORER_FLAG_SYMMETRIC,
    RF_SCORER_NONE_IS_WORST_SCORE,
    SCORER_STRUCT_VERSION,
    PREPROCESSOR_STRUCT_VERSION,
    RF_Error,
    RF_Kwargs,
    RF_Preprocess,
    RF_PreprocessRaw,
    RF_Preprocessor,
    RF_Scorer,
    RF_ScorerFlags,
    RF_ScorerFunc,
    RF_String,
)

pandas_NA = None
numpy_floating = None

cdef inline void setupPandas() noexcept:
    global pandas_NA, numpy_floating
    if pandas_NA is None:
        pandas = sys.modules.get('pandas')
        if hasattr(pandas, 'NA'):
            pandas_NA = pandas.NA
    if numpy_floating is None:
        numpy_floating = getattr(sys.modules.get('numpy'), 'floating', None)

setupPandas()

cdef extern from "process_cpp.hpp":
    void CppExn2PyErr()

    cdef cppclass RF_ScorerWrapper:
        RF_ScorerFunc scorer_func

        RF_ScorerWrapper()
        RF_ScorerWrapper(RF_ScorerFunc)

        void call(const RF_String*, double, double, double*) except +CppExn2PyErr
        void call(const RF_String*, int64_t, int64_t, int64_t*) except +CppExn2PyErr
        void call(const RF_String*, size_t, size_t, size_t*) except +CppExn2PyErr

    cdef bool is_lowest_score_worst[T](const RF_ScorerFlags* scorer_flags)

    cdef cppclass ExtractTopK[T]:
        ExtractTopK(const RF_ScorerFlags*, const RF_Kwargs*, RF_StringWrapper, int64_t, bool, T, T, T) except +CppExn2PyErr
        void add(const RF_Kwargs*, RF_Scorer*, const vector[RF_StringWrapper]&, int, T) except +CppExn2PyErr
        bool done()
        void finish() except +CppExn2PyErr
        int64_t size()
        T score(int64_t)
        int64_t index(int64_t)

    cdef enum class MatrixType:
        UNDEFINED = 0
        FLOAT32 = 1
        FLOAT64 = 2
        INT8 = 3
        INT16 = 4
        INT32 = 5
        INT64 = 6
        UINT8 = 7
        UINT16 = 8
        UINT32 = 9
        UINT64 = 10

    cdef cppclass RfMatrix "Matrix":
        RfMatrix() except +CppExn2PyErr
        RfMatrix(MatrixType, size_t, size_t) except +CppExn2PyErr
        int get_dtype_size() except +CppExn2PyErr
        const char* get_format() except +CppExn2PyErr
        void set[T](size_t, size_t, T) except +CppExn2PyErr

        MatrixType m_dtype
        size_t m_rows
        size_t m_cols
        void* m_matrix
        bool vector_output

    RfMatrix cdist_impl[T](const RF_ScorerFlags* scorer_flags, const RF_Kwargs*, RF_Scorer*,
        const vector[RF_StringWrapper]&, const vector[RF_StringWrapper]*, MatrixType, int, T, T, T, T, void*) except +CppExn2PyErr
    void topk_impl[T](const RF_ScorerFlags*, const RF_Kwargs*, RF_Scorer*,
        const vector[RF_StringWrapper]&, const vector[RF_StringWrapper]&, int64_t, bool, int,
        T, T, T, T, RfMatrix&, RfMatrix&) except +CppExn2PyErr
    void within_impl[T](const RF_ScorerFlags*, const RF_Kwargs*, RF_Scorer*,
        const vector[RF_StringWrapper]&, const vector[RF_StringWrapper]*, bool, int,
        T, T, T, T, RfMatrix&, RfMatrix&, RfMatrix&) except +CppExn2PyErr
    void best_impl[T](const RF_ScorerFlags*, const RF_Kwargs*, RF_Scorer*,
        const vector[RF_StringWrapper]&, const vector[RF_StringWrapper]&, bool, int,
        T, T, T, T, RfMatrix&, RfMatrix&, RfMatrix&) except +CppExn2PyErr
    RfMatrix cpdist_cpp_impl[T](const RF_Kwargs*, RF_Scorer*,
        const vector[RF_StringWrapper]&, const vector[RF_StringWrapper]*, MatrixType, int, T, T, T, T) except +CppExn2PyErr

    int preprocess_worker_count(int, int64_t)
    void preprocess_raw_parallel(RF_PreprocessRaw, vector[RF_StringWrapper]&, const vector[int64_t]&, int) except +CppExn2PyErr


cdef inline vector[RF_StringWrapper] preprocess(
    const RF_ScorerFlags* scorer_flags, queries, processor, int workers, bint skip_none=False
) except *:
    """
    preprocessed queries. None elements are stored as empty strings, which are skipped (skip_none) or assigned
    the worst score. Scorers without a worst score for None reject them otherwise
    """
    cdef vector[RF_StringWrapper] proc_queries
    cdef vector[int64_t] pending
    cdef int64_t queries_len = <int64_t>PyObject_LengthHint(queries, 0)
    cdef RF_String proc_str
    cdef RF_String view
    cdef RF_Preprocessor* processor_context = NULL
    cdef RF_PreprocessRaw preprocess_raw = NULL
    cdef int raw_workers = 1
    cdef bint none_allowed = skip_none or (scorer_flags.flags & RF_SCORER_NONE_IS_WORST_SCORE)
    proc_queries.reserve(queries_len)

    # Preserve the legacy False sentinel without truth-testing callables.
    if processor is None:
        for query in queries:
            conv_sequence_with_none(query, &proc_str)
            if proc_str.data == NULL:
                if none_allowed:
                    proc_queries.emplace_back()
                else:
                    raise ValueError(f"passed unsupported element {query}")
            else:
                proc_queries.emplace_back(proc_str, <PyObject*>query)
    else:
        processor_context = get_processor_context(processor)

        # use RapidFuzz C-Api
        if processor_context != NULL:
            preprocess_raw = get_processor_raw(processor_context)
            # INT64_MAX defers preprocessing until the number of strings is known
            raw_workers = preprocess_worker_count(workers, queries_len if queries_len > 0 else INT64_MAX)
            for query in queries:
                # checked first, since a str is never None and is_none is comparably expensive
                if preprocess_raw != NULL and isinstance(query, str):
                    if raw_workers == 1:
                        # process right away, while the string data is still cached
                        view = convert_string(query)
                        if not preprocess_raw(&view, &proc_str):
                            raise MemoryError
                        proc_queries.emplace_back(proc_str, <PyObject*>query)
                    else:
                        # store a borrowed view into the string, which is processed without the GIL below
                        pending.push_back(<int64_t>proc_queries.size())
                        proc_queries.emplace_back(convert_string(query), <PyObject*>query)
                elif none_allowed and is_none(query):
                    proc_queries.emplace_back()
                else:
                    processor_context.preprocess(query, &proc_str)
                    proc_queries.emplace_back(proc_str, <PyObject*>query)

            raw_workers = preprocess_worker_count(workers, <int64_t>pending.size())
            preprocess_raw_parallel(preprocess_raw, proc_queries, pending, raw_workers)

        # Call Processor through Python
        else:
            for query in queries:
                if none_allowed and is_none(query):
                    proc_queries.emplace_back()
                else:
                    proc_query = processor(query)
                    if not is_none(proc_query):
                        proc_queries.emplace_back(conv_sequence(proc_query), <PyObject*>proc_query)
                    elif none_allowed:
                        proc_queries.emplace_back()
                    else:
                        raise ValueError(f"passed unsupported element {proc_query}")

    return move(proc_queries)

cdef void release_copied_objects(vector[RF_StringWrapper]& strings) noexcept:
    # the garbage collector can not see these references, so only keep the ones the data is borrowed from
    cdef size_t i
    for i in range(strings.size()):
        if strings[i].string.release_context == free and strings[i].string.context == strings[i].string.data:
            Py_CLEAR(strings[i].obj)

cdef RF_Scorer* get_capi_scorer(scorer) except? NULL:
    """the C-API of scorer, or NULL when it has to be called through Python"""
    cdef RF_Scorer* scorer_context = NULL
    scorer_capsule = getattr(scorer, "_RF_Scorer", scorer)
    if PyCapsule_IsValid(scorer_capsule, NULL):
        scorer_context = <RF_Scorer*>PyCapsule_GetPointer(scorer_capsule, NULL)

    if (
        scorer_context == NULL
        or getattr(scorer, "_RF_OriginalScorer", None) is not scorer
        or scorer_context.version != SCORER_STRUCT_VERSION
    ):
        return NULL
    return scorer_context


ctypedef fused ExtractScore:
    double
    int64_t
    size_t

# chunks of choices preprocessed at once by extract and extractOne. They start small, so an early optimal
# match only requires preprocessing a few choices, and grow to reduce the overhead of each chunk
cdef int64_t extract_min_chunk = 1024
cdef int64_t extract_max_chunk = 65536

cdef list extract_topk(
    ExtractScore score_cutoff, ExtractScore score_hint, ExtractScore optimal_score, ExtractScore worst_score,
    query, choices, RF_Scorer* scorer, const RF_ScorerFlags* scorer_flags, processor, limit,
    const RF_Kwargs* scorer_kwargs, int workers
):
    """
    the best limit matches (all for None) of query in choices as list of (choice, score, key or index), ordered
    by score and then by index. None choices are skipped. The choices are compared in chunks, so the search
    can stop before preprocessing all of them, once enough choices reached the optimal score
    """
    cdef unique_ptr[ExtractTopK[ExtractScore]] topk
    cdef vector[RF_StringWrapper] proc_chunk
    cdef int64_t chunk_size = extract_min_chunk
    cdef int64_t offset = 0
    cdef int64_t choices_len, end, k, i, index

    keys = None
    if hasattr(choices, "items"):
        if type(choices) is dict:
            keys = list(choices)
            values = list(choices.values())
        else:
            keys = []
            values = []
            for key, value in choices.items():
                keys.append(key)
                values.append(value)
    else:
        values = choices if isinstance(choices, (list, tuple)) else list(choices)

    choices_len = <int64_t>len(values)
    k = choices_len if limit is None else min(<int64_t>PyNumber_Index(limit), choices_len)
    if k == 0:
        return []

    topk.reset(new ExtractTopK[ExtractScore](
        scorer_flags, scorer_kwargs, move(RF_StringWrapper(conv_sequence(query))), k, k == choices_len,
        score_cutoff, optimal_score, worst_score))
    while offset < choices_len:
        PyErr_CheckSignals()
        end = min(offset + chunk_size, choices_len)
        proc_chunk = preprocess(scorer_flags, values[offset:end], processor, workers, True)
        topk.get().add(scorer_kwargs, scorer, proc_chunk, workers, score_hint)
        offset = end
        if topk.get().done():
            break
        chunk_size = min(chunk_size * 4, extract_max_chunk)
    topk.get().finish()

    result = []
    for i in range(topk.get().size()):
        index = topk.get().index(i)
        result.append((values[index], topk.get().score(i), index if keys is None else keys[index]))
    return result


cdef list extract_matches(query, choices, RF_Scorer* scorer, processor, limit, score_cutoff, score_hint,
                          scorer_kwargs, workers):
    """extract_topk for scorers using the RapidFuzz C-API"""
    cdef RF_ScorerFlags flags
    cdef int c_workers = PyNumber_Index(workers)
    kwargs_context = RF_KwargsWrapper()
    InitKwargs(scorer, &kwargs_context.kwargs, dict(scorer_kwargs) if scorer_kwargs else {})
    GetScorerFlags(scorer, &kwargs_context.kwargs, &flags)

    if flags.flags & RF_SCORER_FLAG_RESULT_F64:
        return extract_topk[double](
            get_score_cutoff_f64(score_cutoff, flags.worst_score.f64, flags.optimal_score.f64),
            get_score_cutoff_f64(score_hint, flags.worst_score.f64, flags.optimal_score.f64, name="score_hint"),
            flags.optimal_score.f64, flags.worst_score.f64,
            query, choices, scorer, &flags, processor, limit, &kwargs_context.kwargs, c_workers)
    elif flags.flags & RF_SCORER_FLAG_RESULT_SIZE_T:
        return extract_topk[size_t](
            get_score_cutoff_size_t(score_cutoff, flags.worst_score.sizet, flags.optimal_score.sizet),
            get_score_cutoff_size_t(score_hint, flags.worst_score.sizet, flags.optimal_score.sizet, name="score_hint"),
            flags.optimal_score.sizet, flags.worst_score.sizet,
            query, choices, scorer, &flags, processor, limit, &kwargs_context.kwargs, c_workers)
    elif flags.flags & RF_SCORER_FLAG_RESULT_I64:
        return extract_topk[int64_t](
            get_score_cutoff_i64(score_cutoff, flags.worst_score.i64, flags.optimal_score.i64),
            get_score_cutoff_i64(score_hint, flags.worst_score.i64, flags.optimal_score.i64, name="score_hint"),
            flags.optimal_score.i64, flags.worst_score.i64,
            query, choices, scorer, &flags, processor, limit, &kwargs_context.kwargs, c_workers)

    raise ValueError("scorer does not properly use the C-API")


def extractOne(query, choices, *, scorer=WRatio, processor=None, score_cutoff=None, score_hint=None, workers=1, scorer_kwargs=None):
    cdef RF_Scorer* scorer_context = get_capi_scorer(scorer)

    if scorer_context == NULL:
        return process_py.extractOne(query, choices, scorer=scorer, processor=processor,
            score_cutoff=score_cutoff, score_hint=score_hint, scorer_kwargs=scorer_kwargs, workers=workers)

    setupPandas()
    workers = PyNumber_Index(workers)

    if is_none(query):
        return None

    # preprocess the query
    if callable(processor):
        query = processor(query)
        if is_none(query):
            return None

    result = extract_matches(query, choices, scorer_context, processor, 1, score_cutoff, score_hint,
        scorer_kwargs, workers)
    return result[0] if result else None

SetFuncAttrs(extractOne, process_py.extractOne)

def extract(query, choices, *, scorer=WRatio, processor=None, limit=5, score_cutoff=None, score_hint=None, workers=1, scorer_kwargs=None):
    cdef RF_Scorer* scorer_context = get_capi_scorer(scorer)

    if scorer_context == NULL:
        return process_py.extract(query, choices, scorer=scorer, processor=processor, limit=limit,
            score_cutoff=score_cutoff, score_hint=score_hint, scorer_kwargs=scorer_kwargs, workers=workers)

    if limit is not None:
        limit = PyNumber_Index(limit)
        if limit < 0:
            raise ValueError("limit must be None or a non-negative integer")

    setupPandas()
    workers = PyNumber_Index(workers)

    if is_none(query):
        return []

    # preprocess the query
    if callable(processor):
        query = processor(query)
        if is_none(query):
            return []

    return extract_matches(query, choices, scorer_context, processor, limit, score_cutoff, score_hint,
        scorer_kwargs, workers)

SetFuncAttrs(extract, process_py.extract)

cdef extract_iter_matches(query, choices, RF_Scorer* scorer_context, processor, processor_capsule, score_cutoff,
                          score_hint, scorer_kwargs):
    cdef RF_ScorerFlags scorer_flags
    cdef RF_Preprocessor* processor_context = NULL
    cdef RF_KwargsWrapper kwargs_context

    def extract_iter_dict_f64():
        """
        implementation of extract_iter for dict, scorer using RapidFuzz C-API with the result type
        float64
        """
        cdef RF_String proc_str
        cdef double c_score_cutoff = get_score_cutoff_f64(score_cutoff, scorer_flags.worst_score.f64, scorer_flags.optimal_score.f64)
        cdef double c_score_hint = get_score_cutoff_f64(score_hint, scorer_flags.worst_score.f64, scorer_flags.optimal_score.f64, name="score_hint")
        query_proc = RF_StringWrapper(conv_sequence(query))

        cdef RF_ScorerFunc scorer_func
        InitScorerFuncOrRaise(scorer_context, &scorer_flags, &scorer_func, &kwargs_context.kwargs, 1, &query_proc.string)
        cdef RF_ScorerWrapper ScorerFunc = RF_ScorerWrapper(scorer_func)
        cdef bool lowest_score_worst = is_lowest_score_worst[double](&scorer_flags)
        cdef double score

        for choice_key, choice in choices.items():
            if is_none(choice):
                continue

            # use RapidFuzz C-Api
            if processor_context != NULL and processor_context.version == PREPROCESSOR_STRUCT_VERSION:
                processor_context.preprocess(choice, &proc_str)
                choice_proc = RF_StringWrapper(proc_str)
            elif processor is not None:
                proc_choice = processor(choice)
                if is_none(proc_choice):
                    continue

                choice_proc = RF_StringWrapper(conv_sequence(proc_choice))
            else:
                choice_proc = RF_StringWrapper(conv_sequence(choice))

            ScorerFunc.call(&choice_proc.string, c_score_cutoff, c_score_hint, &score)
            if lowest_score_worst:
                if score >= c_score_cutoff:
                    yield (choice, score, choice_key)
            else:
                if score <= c_score_cutoff:
                    yield (choice, score, choice_key)

    def extract_iter_dict_i64():
        """
        implementation of extract_iter for dict, scorer using RapidFuzz C-API with the result type
        int64_t
        """
        cdef RF_String proc_str
        cdef int64_t c_score_cutoff = get_score_cutoff_i64(score_cutoff, scorer_flags.worst_score.i64, scorer_flags.optimal_score.i64)
        cdef int64_t c_score_hint = get_score_cutoff_i64(score_hint, scorer_flags.worst_score.i64, scorer_flags.optimal_score.i64, name="score_hint")
        query_proc = RF_StringWrapper(conv_sequence(query))

        cdef RF_ScorerFunc scorer_func
        InitScorerFuncOrRaise(scorer_context, &scorer_flags, &scorer_func, &kwargs_context.kwargs, 1, &query_proc.string)
        cdef RF_ScorerWrapper ScorerFunc = RF_ScorerWrapper(scorer_func)
        cdef bool lowest_score_worst = is_lowest_score_worst[int64_t](&scorer_flags)
        cdef int64_t score

        for choice_key, choice in choices.items():
            if is_none(choice):
                continue

            # use RapidFuzz C-Api
            if processor_context != NULL and processor_context.version == PREPROCESSOR_STRUCT_VERSION:
                processor_context.preprocess(choice, &proc_str)
                choice_proc = RF_StringWrapper(proc_str)
            elif processor is not None:
                proc_choice = processor(choice)
                if is_none(proc_choice):
                    continue

                choice_proc = RF_StringWrapper(conv_sequence(proc_choice))
            else:
                choice_proc = RF_StringWrapper(conv_sequence(choice))

            ScorerFunc.call(&choice_proc.string, c_score_cutoff, c_score_hint, &score)
            if lowest_score_worst:
                if score >= c_score_cutoff:
                    yield (choice, score, choice_key)
            else:
                if score <= c_score_cutoff:
                    yield (choice, score, choice_key)

    def extract_iter_dict_size_t():
        """
        implementation of extract_iter for dict, scorer using RapidFuzz C-API with the result type
        size_t
        """
        cdef RF_String proc_str
        cdef size_t c_score_cutoff = get_score_cutoff_size_t(score_cutoff, scorer_flags.worst_score.sizet, scorer_flags.optimal_score.sizet)
        cdef size_t c_score_hint = get_score_cutoff_size_t(score_hint, scorer_flags.worst_score.sizet, scorer_flags.optimal_score.sizet, name="score_hint")
        query_proc = RF_StringWrapper(conv_sequence(query))

        cdef RF_ScorerFunc scorer_func
        InitScorerFuncOrRaise(scorer_context, &scorer_flags, &scorer_func, &kwargs_context.kwargs, 1, &query_proc.string)
        cdef RF_ScorerWrapper ScorerFunc = RF_ScorerWrapper(scorer_func)
        cdef bool lowest_score_worst = is_lowest_score_worst[size_t](&scorer_flags)
        cdef size_t score

        for choice_key, choice in choices.items():
            if is_none(choice):
                continue

            # use RapidFuzz C-Api
            if processor_context != NULL and processor_context.version == PREPROCESSOR_STRUCT_VERSION:
                processor_context.preprocess(choice, &proc_str)
                choice_proc = RF_StringWrapper(proc_str)
            elif processor is not None:
                proc_choice = processor(choice)
                if is_none(proc_choice):
                    continue

                choice_proc = RF_StringWrapper(conv_sequence(proc_choice))
            else:
                choice_proc = RF_StringWrapper(conv_sequence(choice))

            ScorerFunc.call(&choice_proc.string, c_score_cutoff, c_score_hint, &score)
            if lowest_score_worst:
                if score >= c_score_cutoff:
                    yield (choice, score, choice_key)
            else:
                if score <= c_score_cutoff:
                    yield (choice, score, choice_key)

    def extract_iter_list_f64():
        """
        implementation of extract_iter for list, scorer using RapidFuzz C-API with the result type
        float64
        """
        cdef RF_String proc_str
        cdef double c_score_cutoff = get_score_cutoff_f64(score_cutoff, scorer_flags.worst_score.f64, scorer_flags.optimal_score.f64)
        cdef double c_score_hint = get_score_cutoff_f64(score_hint, scorer_flags.worst_score.f64, scorer_flags.optimal_score.f64, name="score_hint")
        query_proc = RF_StringWrapper(conv_sequence(query))

        cdef RF_ScorerFunc scorer_func
        InitScorerFuncOrRaise(scorer_context, &scorer_flags, &scorer_func, &kwargs_context.kwargs, 1, &query_proc.string)
        cdef RF_ScorerWrapper ScorerFunc = RF_ScorerWrapper(scorer_func)
        cdef bool lowest_score_worst = is_lowest_score_worst[double](&scorer_flags)
        cdef double score

        for i, choice in enumerate(choices):
            if is_none(choice):
                continue

            # use RapidFuzz C-Api
            if processor_context != NULL and processor_context.version == PREPROCESSOR_STRUCT_VERSION:
                processor_context.preprocess(choice, &proc_str)
                choice_proc = RF_StringWrapper(proc_str)
            elif processor is not None:
                proc_choice = processor(choice)
                if is_none(proc_choice):
                    continue

                choice_proc = RF_StringWrapper(conv_sequence(proc_choice))
            else:
                choice_proc = RF_StringWrapper(conv_sequence(choice))

            ScorerFunc.call(&choice_proc.string, c_score_cutoff, c_score_hint, &score)
            if lowest_score_worst:
                if score >= c_score_cutoff:
                    yield (choice, score, i)
            else:
                if score <= c_score_cutoff:
                    yield (choice, score, i)

    def extract_iter_list_i64():
        """
        implementation of extract_iter for list, scorer using RapidFuzz C-API with the result type
        int64_t
        """
        cdef RF_String proc_str
        cdef int64_t c_score_cutoff = get_score_cutoff_i64(score_cutoff, scorer_flags.worst_score.i64, scorer_flags.optimal_score.i64)
        cdef int64_t c_score_hint = get_score_cutoff_i64(score_hint, scorer_flags.worst_score.i64, scorer_flags.optimal_score.i64, name="score_hint")
        query_proc = RF_StringWrapper(conv_sequence(query))

        cdef RF_ScorerFunc scorer_func
        InitScorerFuncOrRaise(scorer_context, &scorer_flags, &scorer_func, &kwargs_context.kwargs, 1, &query_proc.string)
        cdef RF_ScorerWrapper ScorerFunc = RF_ScorerWrapper(scorer_func)
        cdef bool lowest_score_worst = is_lowest_score_worst[int64_t](&scorer_flags)
        cdef int64_t score

        for i, choice in enumerate(choices):
            if is_none(choice):
                continue

            # use RapidFuzz C-Api
            if processor_context != NULL and processor_context.version == PREPROCESSOR_STRUCT_VERSION:
                processor_context.preprocess(choice, &proc_str)
                choice_proc = RF_StringWrapper(proc_str)
            elif processor is not None:
                proc_choice = processor(choice)
                if is_none(proc_choice):
                    continue

                choice_proc = RF_StringWrapper(conv_sequence(proc_choice))
            else:
                choice_proc = RF_StringWrapper(conv_sequence(choice))

            ScorerFunc.call(&choice_proc.string, c_score_cutoff, c_score_hint, &score)
            if lowest_score_worst:
                if score >= c_score_cutoff:
                    yield (choice, score, i)
            else:
                if score <= c_score_cutoff:
                    yield (choice, score, i)

    def extract_iter_list_size_t():
        """
        implementation of extract_iter for list, scorer using RapidFuzz C-API with the result type
        size_t
        """
        cdef RF_String proc_str
        cdef size_t c_score_cutoff = get_score_cutoff_size_t(score_cutoff, scorer_flags.worst_score.sizet, scorer_flags.optimal_score.sizet)
        cdef size_t c_score_hint = get_score_cutoff_size_t(score_hint, scorer_flags.worst_score.sizet, scorer_flags.optimal_score.sizet, name="score_hint")
        query_proc = RF_StringWrapper(conv_sequence(query))

        cdef RF_ScorerFunc scorer_func
        InitScorerFuncOrRaise(scorer_context, &scorer_flags, &scorer_func, &kwargs_context.kwargs, 1, &query_proc.string)
        cdef RF_ScorerWrapper ScorerFunc = RF_ScorerWrapper(scorer_func)
        cdef bool lowest_score_worst = is_lowest_score_worst[size_t](&scorer_flags)
        cdef size_t score

        for i, choice in enumerate(choices):
            if is_none(choice):
                continue

            # use RapidFuzz C-Api
            if processor_context != NULL and processor_context.version == PREPROCESSOR_STRUCT_VERSION:
                processor_context.preprocess(choice, &proc_str)
                choice_proc = RF_StringWrapper(proc_str)
            elif processor is not None:
                proc_choice = processor(choice)
                if is_none(proc_choice):
                    continue

                choice_proc = RF_StringWrapper(conv_sequence(proc_choice))
            else:
                choice_proc = RF_StringWrapper(conv_sequence(choice))

            ScorerFunc.call(&choice_proc.string, c_score_cutoff, c_score_hint, &score)
            if lowest_score_worst:
                if score >= c_score_cutoff:
                    yield (choice, score, i)
            else:
                if score <= c_score_cutoff:
                    yield (choice, score, i)

    kwargs_context = RF_KwargsWrapper()
    InitKwargs(scorer_context, &kwargs_context.kwargs, scorer_kwargs)
    GetScorerFlags(scorer_context, &kwargs_context.kwargs, &scorer_flags)

    if PyCapsule_IsValid(processor_capsule, NULL):
        processor_context = <RF_Preprocessor*>PyCapsule_GetPointer(processor_capsule, NULL)

    if hasattr(choices, "items"):
        if scorer_flags.flags & RF_SCORER_FLAG_RESULT_F64:
            return extract_iter_dict_f64()
        elif scorer_flags.flags & RF_SCORER_FLAG_RESULT_SIZE_T:
            return extract_iter_dict_size_t()
        elif scorer_flags.flags & RF_SCORER_FLAG_RESULT_I64:
            return extract_iter_dict_i64()
    else:
        if scorer_flags.flags & RF_SCORER_FLAG_RESULT_F64:
            return extract_iter_list_f64()
        elif scorer_flags.flags & RF_SCORER_FLAG_RESULT_SIZE_T:
            return extract_iter_list_size_t()
        elif scorer_flags.flags & RF_SCORER_FLAG_RESULT_I64:
            return extract_iter_list_i64()

    raise ValueError("scorer does not properly use the C-API")


def extract_iter(query, choices, *, scorer=WRatio, processor=None, score_cutoff=None, score_hint=None, scorer_kwargs=None):
    cdef RF_Scorer* scorer_context = get_capi_scorer(scorer)

    if scorer_context == NULL:
        yield from process_py.extract_iter(query, choices, scorer=scorer, processor=processor,
            score_cutoff=score_cutoff, score_hint=score_hint, scorer_kwargs=scorer_kwargs)
        return

    scorer_kwargs = dict(scorer_kwargs) if scorer_kwargs else {}

    setupPandas()

    if is_none(query):
        # finish generator
        return

    # preprocess the query
    if callable(processor):
        query = processor(query)
        if is_none(query):
            # finish generator
            return

    processor_capsule = get_processor_capsule(processor)

    yield from extract_iter_matches(query, choices, scorer_context, processor, processor_capsule, score_cutoff,
        score_hint, scorer_kwargs)

SetFuncAttrs(extract_iter, process_py.extract_iter)

FLOAT32 = MatrixType.FLOAT32
FLOAT64 = MatrixType.FLOAT64
INT8 = MatrixType.INT8
INT16 = MatrixType.INT16
INT32 = MatrixType.INT32
INT64 = MatrixType.INT64
UINT8 = MatrixType.UINT8
UINT16 = MatrixType.UINT16
UINT32 = MatrixType.UINT32
UINT64 = MatrixType.UINT64

cdef inline MatrixType dtype_to_type_num_f64(dtype) except MatrixType.UNDEFINED:
    if dtype is None:
        return MatrixType.FLOAT32
    return <MatrixType>dtype

cdef inline MatrixType dtype_to_type_num_i64(dtype) except MatrixType.UNDEFINED:
    if dtype is None:
        return MatrixType.INT32
    return <MatrixType>dtype

cdef inline MatrixType dtype_to_type_num_size_t(dtype) except MatrixType.UNDEFINED:
    if dtype is None:
        return MatrixType.UINT32
    return <MatrixType>dtype


from cpython cimport Py_buffer
from libcpp.vector cimport vector


cdef class Matrix:

    cdef RfMatrix matrix
    cdef Py_ssize_t shape[2]
    cdef Py_ssize_t strides[2]
    cdef bint vector_output

    def __cinit__(self, bint vector_output=False):
        self.vector_output = vector_output

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        # the matrix is always stored C-contiguous. A 2D matrix with more than
        # one row and column is not F-contiguous
        if (
            not self.vector_output
            and (flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS
            and self.matrix.m_rows > 1
            and self.matrix.m_cols > 1
        ):
            raise BufferError("Matrix is C-contiguous and can not provide a Fortran-contiguous buffer")

        if self.vector_output:
            self.shape[0] = self.matrix.m_rows
            self.strides[0] = self.matrix.get_dtype_size()
            buffer.ndim = 1
        else:
            self.shape[0] = self.matrix.m_rows
            self.shape[1] = self.matrix.m_cols
            self.strides[1] = self.matrix.get_dtype_size()
            self.strides[0] = self.matrix.m_cols * self.strides[1]
            buffer.ndim = 2

        buffer.buf = <char *>self.matrix.m_matrix
        buffer.format = <char *>self.matrix.get_format() if (flags & PyBUF_FORMAT) else NULL
        buffer.internal = NULL
        buffer.itemsize = self.matrix.get_dtype_size()
        buffer.len = self.matrix.m_rows * self.matrix.m_cols * self.matrix.get_dtype_size()
        buffer.obj = self
        buffer.readonly = 0
        buffer.shape = self.shape
        buffer.strides = self.strides
        buffer.suboffsets = NULL

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

cdef Matrix cpdist_cpp(
    queries, choices,
    RF_Scorer* scorer,
    const RF_ScorerFlags* scorer_flags,
    processor,
    score_cutoff,
    score_hint,
    score_multiplier,
    dtype,
    int c_workers,
    const RF_Kwargs* scorer_kwargs
):
    cdef vector[RF_StringWrapper] proc_queries = preprocess(scorer_flags, queries, processor, c_workers)
    cdef vector[RF_StringWrapper] proc_choices
    cdef const vector[RF_StringWrapper]* proc_choices_ptr = &proc_queries
    if queries is not choices:
        proc_choices = preprocess(scorer_flags, choices, processor, c_workers)
        proc_choices_ptr = &proc_choices
    if proc_queries.size() != proc_choices_ptr.size():
        raise ValueError("Length of queries and choices must be the same!")
    flags = scorer_flags.flags
    cdef Matrix matrix = Matrix(vector_output=True)

    if flags & RF_SCORER_FLAG_RESULT_F64:
        matrix.matrix = cpdist_cpp_impl[double](
            scorer_kwargs, scorer, proc_queries, proc_choices_ptr,
            dtype_to_type_num_f64(dtype),
            c_workers,
            get_score_cutoff_f64(score_cutoff, scorer_flags.worst_score.f64, scorer_flags.optimal_score.f64),
            get_score_cutoff_f64(score_hint, scorer_flags.worst_score.f64, scorer_flags.optimal_score.f64, name="score_hint"),
            <double>score_multiplier,
            scorer_flags.worst_score.f64
        )
    elif flags & RF_SCORER_FLAG_RESULT_SIZE_T:
        matrix.matrix = cpdist_cpp_impl[size_t](
            scorer_kwargs, scorer, proc_queries, proc_choices_ptr,
            dtype_to_type_num_size_t(dtype),
            c_workers,
            get_score_cutoff_size_t(score_cutoff, scorer_flags.worst_score.sizet, scorer_flags.optimal_score.sizet),
            get_score_cutoff_size_t(score_hint, scorer_flags.worst_score.sizet, scorer_flags.optimal_score.sizet, name="score_hint"),
            <size_t>score_multiplier,
            scorer_flags.worst_score.sizet
        )
    elif flags & RF_SCORER_FLAG_RESULT_I64:
        matrix.matrix = cpdist_cpp_impl[int64_t](
            scorer_kwargs, scorer, proc_queries, proc_choices_ptr,
            dtype_to_type_num_i64(dtype),
            c_workers,
            get_score_cutoff_i64(score_cutoff, scorer_flags.worst_score.i64, scorer_flags.optimal_score.i64),
            get_score_cutoff_i64(score_hint, scorer_flags.worst_score.i64, scorer_flags.optimal_score.i64, name="score_hint"),
            <int64_t>score_multiplier,
            scorer_flags.worst_score.i64
        )
    else:
        raise ValueError("scorer does not properly use the C-API")

    return matrix

import sys
cdef char NATIVE_BYTE_ORDER = b'<' if sys.byteorder == "little" else b'>'


cdef MatrixType matrix_type_from_buffer(const Py_buffer* view) except MatrixType.UNDEFINED:
    cdef const char* fmt = view.format
    cdef Py_ssize_t size = view.itemsize
    cdef char kind

    # no format means unsigned bytes
    if fmt == NULL:
        fmt = "B"
    if fmt[0] == b'@' or fmt[0] == b'=' or fmt[0] == NATIVE_BYTE_ORDER:
        fmt += 1
    kind = fmt[0]
    if kind != 0 and fmt[1] == 0:
        if kind == b'f' and size == 4:
            return MatrixType.FLOAT32
        if kind == b'd' and size == 8:
            return MatrixType.FLOAT64
        if kind == b'b' and size == 1:
            return MatrixType.INT8
        if kind == b'B' and size == 1:
            return MatrixType.UINT8
        if kind == b'h' and size == 2:
            return MatrixType.INT16
        if kind == b'H' and size == 2:
            return MatrixType.UINT16
        # the size of l, L, n and N depends on the prefix and the platform, so the itemsize decides
        if size == 4 and (kind == b'i' or kind == b'l' or kind == b'n'):
            return MatrixType.INT32
        if size == 8 and (kind == b'q' or kind == b'l' or kind == b'n'):
            return MatrixType.INT64
        if size == 4 and (kind == b'I' or kind == b'L' or kind == b'N'):
            return MatrixType.UINT32
        if size == 8 and (kind == b'Q' or kind == b'L' or kind == b'N'):
            return MatrixType.UINT64
    format_name = view.format.decode() if view.format != NULL else "B"
    raise TypeError(f"unsupported dtype: buffer format {format_name!r} with itemsize {size}")


cdef object cdist_cpp(
    const vector[RF_StringWrapper]& proc_queries,
    const vector[RF_StringWrapper]* proc_choices,
    RF_Scorer* scorer,
    const RF_ScorerFlags* scorer_flags,
    score_cutoff,
    score_hint,
    score_multiplier,
    dtype,
    int c_workers,
    const RF_Kwargs* scorer_kwargs,
    out
):
    """
    compares the preprocessed queries with the preprocessed choices. When proc_choices is NULL
    the queries are compared with themselves, which requires a symmetric scorer
    """
    flags = scorer_flags.flags
    cdef Matrix matrix = Matrix()
    cdef Py_buffer view
    cdef bint has_buffer = False
    cdef void* out_data = NULL
    cdef MatrixType out_type = MatrixType.UNDEFINED
    cdef Py_ssize_t rows = <Py_ssize_t>proc_queries.size()
    cdef Py_ssize_t cols = <Py_ssize_t>(proc_choices.size() if proc_choices != NULL else proc_queries.size())

    if out is not None:
        try:
            PyObject_GetBuffer(out, &view, PyBUF_WRITABLE | PyBUF_STRIDES | PyBUF_FORMAT)
        except TypeError:
            raise TypeError(f"out has to support the buffer protocol, got {type(out).__name__}") from None
        except (BufferError, ValueError):
            # exporters report read-only buffers as BufferError, numpy as ValueError
            raise ValueError("out has to be writable") from None
        has_buffer = True

    try:
        if has_buffer:
            if view.ndim != 2:
                raise ValueError(f"out has to be a 2-dimensional matrix, got {view.ndim} dimension(s)")
            if not PyBuffer_IsContiguous(&view, b'C'):
                raise ValueError("out has to be C-contiguous")
            out_type = matrix_type_from_buffer(&view)
            if dtype is not None and <MatrixType>dtype != out_type:
                raise ValueError("dtype does not match the dtype of out")
            if view.shape[0] != rows or view.shape[1] != cols:
                raise ValueError(
                    f"out has shape ({view.shape[0]}, {view.shape[1]}), but the result has shape ({rows}, {cols})")
            out_data = view.buf

        if flags & RF_SCORER_FLAG_RESULT_F64:
            matrix.matrix = cdist_impl[double](
                scorer_flags, scorer_kwargs, scorer, proc_queries, proc_choices,
                out_type if has_buffer else dtype_to_type_num_f64(dtype),
                c_workers,
                get_score_cutoff_f64(score_cutoff, scorer_flags.worst_score.f64, scorer_flags.optimal_score.f64),
                get_score_cutoff_f64(score_hint, scorer_flags.worst_score.f64, scorer_flags.optimal_score.f64, name="score_hint"),
                <double>score_multiplier,
                scorer_flags.worst_score.f64,
                out_data
            )
        elif flags & RF_SCORER_FLAG_RESULT_SIZE_T:
            matrix.matrix = cdist_impl[size_t](
                scorer_flags, scorer_kwargs, scorer, proc_queries, proc_choices,
                out_type if has_buffer else dtype_to_type_num_size_t(dtype),
                c_workers,
                get_score_cutoff_size_t(score_cutoff, scorer_flags.worst_score.sizet, scorer_flags.optimal_score.sizet),
                get_score_cutoff_size_t(score_hint, scorer_flags.worst_score.sizet, scorer_flags.optimal_score.sizet, name="score_hint"),
                <size_t>score_multiplier,
                scorer_flags.worst_score.sizet,
                out_data
            )
        elif flags & RF_SCORER_FLAG_RESULT_I64:
            matrix.matrix = cdist_impl[int64_t](
                scorer_flags, scorer_kwargs, scorer, proc_queries, proc_choices,
                out_type if has_buffer else dtype_to_type_num_i64(dtype),
                c_workers,
                get_score_cutoff_i64(score_cutoff, scorer_flags.worst_score.i64, scorer_flags.optimal_score.i64),
                get_score_cutoff_i64(score_hint, scorer_flags.worst_score.i64, scorer_flags.optimal_score.i64, name="score_hint"),
                <int64_t>score_multiplier,
                scorer_flags.worst_score.i64,
                out_data
            )
        else:
            raise ValueError("scorer does not properly use the C-API")
    finally:
        if has_buffer:
            PyBuffer_Release(&view)

    if has_buffer:
        return out
    return matrix


@cython.boundscheck(False)
@cython.wraparound(False)
def cdist(queries, choices, *, scorer=ratio, processor=None, score_cutoff=None, score_hint=None, score_multiplier=1, dtype=None, workers=1, scorer_kwargs=None, out=None):
    cdef RF_Scorer* scorer_context = get_capi_scorer(scorer)
    cdef RF_ScorerFlags scorer_flags
    cdef vector[RF_StringWrapper] proc_queries
    cdef vector[RF_StringWrapper] proc_choices
    cdef const vector[RF_StringWrapper]* proc_choices_ptr

    # process_cpp.cdist calls process_py.cdist for the other scorers
    if scorer_context == NULL:
        raise TypeError("scorer does not support the RapidFuzz C-API")

    setupPandas()
    workers = PyNumber_Index(workers)

    scorer_kwargs = dict(scorer_kwargs) if scorer_kwargs else {}

    kwargs_context = RF_KwargsWrapper()
    InitKwargs(scorer_context, &kwargs_context.kwargs, scorer_kwargs)
    GetScorerFlags(scorer_context, &kwargs_context.kwargs, &scorer_flags)

    proc_queries = preprocess(&scorer_flags, queries, processor, workers)
    if queries is not choices:
        proc_choices = preprocess(&scorer_flags, choices, processor, workers)
        proc_choices_ptr = &proc_choices
    # scorer(queries[i], choices[j]) == scorer(queries[j], choices[i]), so only half of the matrix is computed
    elif scorer_flags.flags & RF_SCORER_FLAG_SYMMETRIC:
        proc_choices_ptr = NULL
    else:
        proc_choices_ptr = &proc_queries

    return cdist_cpp(
        proc_queries, proc_choices_ptr, scorer_context, &scorer_flags,
        score_cutoff, score_hint, score_multiplier,
        dtype, workers, &kwargs_context.kwargs, out)

SetFuncAttrs(cdist, process_py.cdist)

def cpdist(queries, choices, *, scorer=ratio, processor=None, score_cutoff=None, score_hint=None, score_multiplier=1, dtype=None, workers=1, scorer_kwargs=None):
    cdef RF_Scorer* scorer_context = get_capi_scorer(scorer)
    cdef RF_ScorerFlags scorer_flags

    # process_cpp.cpdist calls process_py.cpdist for the other scorers
    if scorer_context == NULL:
        raise TypeError("scorer does not support the RapidFuzz C-API")

    setupPandas()
    workers = PyNumber_Index(workers)

    scorer_kwargs = dict(scorer_kwargs) if scorer_kwargs else {}

    kwargs_context = RF_KwargsWrapper()
    InitKwargs(scorer_context, &kwargs_context.kwargs, scorer_kwargs)
    GetScorerFlags(scorer_context, &kwargs_context.kwargs, &scorer_flags)

    return cpdist_cpp(
        queries, choices, scorer_context, &scorer_flags, processor,
        score_cutoff, score_hint, score_multiplier,
        dtype, workers, &kwargs_context.kwargs)

SetFuncAttrs(cpdist, process_py.cpdist)


cdef bool raise_scorer_error(RF_Error* error) except False:
    """raise the Python exception for an error reported by the C-API of a scorer"""
    error.raise_error(error)
    if error.release_context != NULL:
        error.release_context(error.context)
    return False


class _CapsuleScorer:
    """scorer calling the RapidFuzz C-API behind a capsule, see make_native_scorer"""

    def __init__(self, capsule, name, doc):
        self._RF_Scorer = capsule
        cdef RF_Scorer* scorer = <RF_Scorer*>PyCapsule_GetPointer(capsule, NULL)
        # the scorer flags for the pure Python implementation, which can not read them from the capsule
        if scorer.get_scorer_flags == NULL:
            # static flags can be read right away
            self._RF_ScorerPy = {"scorer_flags": self._get_scorer_flags()}
        else:
            self._RF_ScorerPy = {"get_scorer_flags": self._get_scorer_flags}
        # used to detect the scorer hasn't been wrapped afterwards
        self._RF_OriginalScorer = self
        self.__name__ = name
        self.__qualname__ = name
        self.__doc__ = doc

    def _get_scorer_flags(self, **scorer_kwargs):
        cdef RF_Scorer* scorer = <RF_Scorer*>PyCapsule_GetPointer(self._RF_Scorer, NULL)
        cdef RF_ScorerFlags flags

        kwargs_context = RF_KwargsWrapper()
        InitKwargs(scorer, &kwargs_context.kwargs, scorer_kwargs)
        GetScorerFlags(scorer, &kwargs_context.kwargs, &flags)

        if flags.flags & RF_SCORER_FLAG_RESULT_F64:
            optimal, worst = flags.optimal_score.f64, flags.worst_score.f64
        elif flags.flags & RF_SCORER_FLAG_RESULT_I64:
            optimal, worst = flags.optimal_score.i64, flags.worst_score.i64
        else:
            # the scorers of rapidfuzz use 2**63 - 1 as largest size_t in the pure Python implementation.
            # SIZE_MAX is below that on 32 bit platforms, so it has to be mapped explicitly
            optimal = 2**63 - 1 if flags.optimal_score.sizet == SIZE_MAX else min(flags.optimal_score.sizet, 2**63 - 1)
            worst = 2**63 - 1 if flags.worst_score.sizet == SIZE_MAX else min(flags.worst_score.sizet, 2**63 - 1)
        return {"optimal_score": optimal, "worst_score": worst, "flags": flags.flags}

    def __call__(self, s1, s2, *, score_cutoff=None, score_hint=None, **scorer_kwargs):
        cdef RF_Scorer* scorer = <RF_Scorer*>PyCapsule_GetPointer(self._RF_Scorer, NULL)
        cdef RF_ScorerFlags flags
        cdef RF_Error error
        cdef double c_f64_cutoff, c_f64_hint, f64_result
        cdef int64_t c_i64_cutoff, c_i64_hint, i64_result
        cdef size_t c_sizet_cutoff, c_sizet_hint, sizet_result

        kwargs_context = RF_KwargsWrapper()
        InitKwargs(scorer, &kwargs_context.kwargs, scorer_kwargs)
        GetScorerFlags(scorer, &kwargs_context.kwargs, &flags)

        setupPandas()
        none_is_worst = (flags.flags & RF_SCORER_NONE_IS_WORST_SCORE) and (is_none(s1) or is_none(s2))
        if not none_is_worst:
            s1_proc = RF_StringWrapper(conv_sequence(s1))
            s2_proc = RF_StringWrapper(conv_sequence(s2))

        if flags.flags & RF_SCORER_FLAG_RESULT_F64:
            if none_is_worst:
                return flags.worst_score.f64
            c_f64_cutoff = get_score_cutoff_f64(score_cutoff, flags.worst_score.f64, flags.optimal_score.f64)
            c_f64_hint = get_score_cutoff_f64(score_hint, flags.worst_score.f64, flags.optimal_score.f64, name="score_hint")
            if not scorer.uncached_scorer_func.f64(
                &s1_proc.string, &s2_proc.string, &kwargs_context.kwargs, c_f64_cutoff, c_f64_hint, &f64_result, &error
            ):
                raise_scorer_error(&error)
            return f64_result
        elif flags.flags & RF_SCORER_FLAG_RESULT_SIZE_T:
            if none_is_worst:
                return flags.worst_score.sizet
            c_sizet_cutoff = get_score_cutoff_size_t(score_cutoff, flags.worst_score.sizet, flags.optimal_score.sizet)
            c_sizet_hint = get_score_cutoff_size_t(score_hint, flags.worst_score.sizet, flags.optimal_score.sizet, name="score_hint")
            if not scorer.uncached_scorer_func.sizet(
                &s1_proc.string, &s2_proc.string, &kwargs_context.kwargs, c_sizet_cutoff, c_sizet_hint, &sizet_result, &error
            ):
                raise_scorer_error(&error)
            return sizet_result
        elif flags.flags & RF_SCORER_FLAG_RESULT_I64:
            if none_is_worst:
                return flags.worst_score.i64
            c_i64_cutoff = get_score_cutoff_i64(score_cutoff, flags.worst_score.i64, flags.optimal_score.i64)
            c_i64_hint = get_score_cutoff_i64(score_hint, flags.worst_score.i64, flags.optimal_score.i64, name="score_hint")
            if not scorer.uncached_scorer_func.i64(
                &s1_proc.string, &s2_proc.string, &kwargs_context.kwargs, c_i64_cutoff, c_i64_hint, &i64_result, &error
            ):
                raise_scorer_error(&error)
            return i64_result

        raise ValueError("scorer does not properly use the C-API")


def make_native_scorer(capsule, *, name=None, doc=None):
    cdef RF_Scorer* scorer_context = NULL

    if not PyCapsule_IsValid(capsule, NULL):
        raise TypeError("capsule has to be an unnamed PyCapsule holding a pointer to a RF_Scorer")

    scorer_context = <RF_Scorer*>PyCapsule_GetPointer(capsule, NULL)
    if scorer_context == NULL:
        raise ValueError("capsule holds a NULL pointer")
    if scorer_context.version != SCORER_STRUCT_VERSION:
        raise ValueError(
            f"the scorer uses RF_Scorer version {scorer_context.version}, "
            f"while this version of RapidFuzz supports version {SCORER_STRUCT_VERSION}"
        )

    return _CapsuleScorer(capsule, "scorer" if name is None else name, doc)

SetFuncAttrs(make_native_scorer, process_py.make_native_scorer)


def _capi_layout():
    """version and struct sizes of rapidfuzz.h, to test the ctypes definitions in _native_scorer"""
    return {
        "SCORER_STRUCT_VERSION": SCORER_STRUCT_VERSION,
        "RF_String": sizeof(RF_String),
        "RF_Kwargs": sizeof(RF_Kwargs),
        "RF_Error": sizeof(RF_Error),
        "RF_ScorerFlags": sizeof(RF_ScorerFlags),
        "RF_Scorer": sizeof(RF_Scorer),
    }


def _supports_capi(scorer):
    """whether Matcher, cdist and cpdist support scorer, which requires the RapidFuzz C-API"""
    return get_capi_scorer(scorer) != NULL


cdef class Matcher:
    """
    C++ implementation of process_py.Matcher for scorers supporting the RapidFuzz C-API. The choices are
    preprocessed once on creation.
    """
    cdef readonly tuple choices
    cdef readonly object keys
    cdef object _processor
    cdef dict _scorer_kwargs
    cdef RF_Scorer* _scorer_context
    cdef RF_ScorerFlags _scorer_flags
    cdef RF_KwargsWrapper _kwargs_context
    cdef vector[RF_StringWrapper] _proc_choices

    # initialized in __cinit__, so __init__ can not reinitialize an object, which might be used by other threads
    def __cinit__(self, choices, scorer, *, processor=None, scorer_kwargs=None):
        setupPandas()

        self._scorer_context = get_capi_scorer(scorer)
        if self._scorer_context == NULL:
            raise TypeError("scorer does not support the RapidFuzz C-API")

        self.keys = None
        if hasattr(choices, "items"):
            keys = []
            values = []
            for key, value in choices.items():
                keys.append(key)
                values.append(value)
            self.keys = tuple(keys)
            choices = values

        # the preprocessed strings do not necessarily reference the original choices
        self.choices = tuple(choices)

        self._processor = processor
        self._scorer_kwargs = dict(scorer_kwargs) if scorer_kwargs else {}
        InitKwargs(self._scorer_context, &self._kwargs_context.kwargs, self._scorer_kwargs)
        GetScorerFlags(self._scorer_context, &self._kwargs_context.kwargs, &self._scorer_flags)
        # topk, within and best never match None, so only all has to reject it
        self._proc_choices = preprocess(&self._scorer_flags, self.choices, processor, 1, skip_none=True)
        release_copied_objects(self._proc_choices)

    def __len__(self):
        return self._proc_choices.size()

    cdef int _reject_none_choices(self) except -1:
        """None choices have no score in a matrix, unless the scorer has a worst score for them"""
        cdef size_t i
        if not self._scorer_flags.flags & RF_SCORER_NONE_IS_WORST_SCORE:
            for i in range(self._proc_choices.size()):
                if self._proc_choices[i].is_none():
                    raise ValueError(f"passed unsupported element {self.choices[i]}")
        return 0

    def all(self, queries=None, *, score_cutoff=None, score_hint=None, score_multiplier=1, dtype=None, workers=1, out=None):
        cdef vector[RF_StringWrapper] proc_queries
        cdef const vector[RF_StringWrapper]* proc_choices = &self._proc_choices
        cdef int c_workers = PyNumber_Index(workers)

        setupPandas()
        self._reject_none_choices()

        if queries is None:
            # scorer(choices[i], choices[j]) == scorer(choices[j], choices[i]), so only half of the matrix is computed
            if self._scorer_flags.flags & RF_SCORER_FLAG_SYMMETRIC:
                proc_choices = NULL
            return cdist_cpp(
                self._proc_choices, proc_choices, self._scorer_context, &self._scorer_flags,
                score_cutoff, score_hint, score_multiplier,
                dtype, c_workers, &self._kwargs_context.kwargs, out)

        proc_queries = preprocess(&self._scorer_flags, queries, self._processor, c_workers)
        return cdist_cpp(
            proc_queries, proc_choices, self._scorer_context, &self._scorer_flags,
            score_cutoff, score_hint, score_multiplier,
            dtype, c_workers, &self._kwargs_context.kwargs, out)

    def topk(self, queries=None, k=1, *, score_cutoff=None, score_hint=None, bint exclude_self=False, workers=1):
        cdef vector[RF_StringWrapper] proc_queries
        cdef const vector[RF_StringWrapper]* queries_ptr = &self._proc_choices
        cdef const RF_ScorerFlags* flags = &self._scorer_flags
        cdef int c_workers = PyNumber_Index(workers)
        cdef Matrix indices = Matrix()
        cdef Matrix scores = Matrix()

        setupPandas()

        k = PyNumber_Index(k)
        if k < 0:
            raise ValueError("k must be a non-negative integer")

        if queries is not None:
            if exclude_self:
                raise ValueError("exclude_self is only supported when comparing the choices with themselves")
            proc_queries = preprocess(flags, queries, self._processor, c_workers, skip_none=True)
            queries_ptr = &proc_queries

        if flags.flags & RF_SCORER_FLAG_RESULT_F64:
            topk_impl[double](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], self._proc_choices,
                k, exclude_self, c_workers,
                get_score_cutoff_f64(score_cutoff, flags.worst_score.f64, flags.optimal_score.f64),
                get_score_cutoff_f64(score_hint, flags.worst_score.f64, flags.optimal_score.f64, name="score_hint"),
                flags.optimal_score.f64, flags.worst_score.f64, scores.matrix, indices.matrix)
        elif flags.flags & RF_SCORER_FLAG_RESULT_SIZE_T:
            topk_impl[size_t](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], self._proc_choices,
                k, exclude_self, c_workers,
                get_score_cutoff_size_t(score_cutoff, flags.worst_score.sizet, flags.optimal_score.sizet),
                get_score_cutoff_size_t(score_hint, flags.worst_score.sizet, flags.optimal_score.sizet, name="score_hint"),
                flags.optimal_score.sizet, flags.worst_score.sizet, scores.matrix, indices.matrix)
        elif flags.flags & RF_SCORER_FLAG_RESULT_I64:
            topk_impl[int64_t](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], self._proc_choices,
                k, exclude_self, c_workers,
                get_score_cutoff_i64(score_cutoff, flags.worst_score.i64, flags.optimal_score.i64),
                get_score_cutoff_i64(score_hint, flags.worst_score.i64, flags.optimal_score.i64, name="score_hint"),
                flags.optimal_score.i64, flags.worst_score.i64, scores.matrix, indices.matrix)
        else:
            raise ValueError("scorer does not properly use the C-API")

        return indices, scores

    def within(self, queries=None, *, score_cutoff, score_hint=None, bint exclude_self=False, workers=1):
        cdef vector[RF_StringWrapper] proc_queries
        cdef const vector[RF_StringWrapper]* queries_ptr = &self._proc_choices
        cdef const vector[RF_StringWrapper]* choices_ptr = &self._proc_choices
        cdef const RF_ScorerFlags* flags = &self._scorer_flags
        cdef int c_workers = PyNumber_Index(workers)
        cdef Matrix indptr = Matrix()
        cdef Matrix indices = Matrix()
        cdef Matrix scores = Matrix()

        setupPandas()

        if queries is None:
            # scorer(choices[i], choices[j]) == scorer(choices[j], choices[i]), so only half of the pairs are scored
            if flags.flags & RF_SCORER_FLAG_SYMMETRIC:
                choices_ptr = NULL
        else:
            if exclude_self:
                raise ValueError("exclude_self is only supported when comparing the choices with themselves")
            proc_queries = preprocess(flags, queries, self._processor, c_workers, skip_none=True)
            queries_ptr = &proc_queries

        if flags.flags & RF_SCORER_FLAG_RESULT_F64:
            within_impl[double](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], choices_ptr,
                exclude_self, c_workers,
                get_score_cutoff_f64(score_cutoff, flags.worst_score.f64, flags.optimal_score.f64),
                get_score_cutoff_f64(score_hint, flags.worst_score.f64, flags.optimal_score.f64, name="score_hint"),
                flags.optimal_score.f64, flags.worst_score.f64, indptr.matrix, indices.matrix, scores.matrix)
        elif flags.flags & RF_SCORER_FLAG_RESULT_SIZE_T:
            within_impl[size_t](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], choices_ptr,
                exclude_self, c_workers,
                get_score_cutoff_size_t(score_cutoff, flags.worst_score.sizet, flags.optimal_score.sizet),
                get_score_cutoff_size_t(score_hint, flags.worst_score.sizet, flags.optimal_score.sizet, name="score_hint"),
                flags.optimal_score.sizet, flags.worst_score.sizet, indptr.matrix, indices.matrix, scores.matrix)
        elif flags.flags & RF_SCORER_FLAG_RESULT_I64:
            within_impl[int64_t](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], choices_ptr,
                exclude_self, c_workers,
                get_score_cutoff_i64(score_cutoff, flags.worst_score.i64, flags.optimal_score.i64),
                get_score_cutoff_i64(score_hint, flags.worst_score.i64, flags.optimal_score.i64, name="score_hint"),
                flags.optimal_score.i64, flags.worst_score.i64, indptr.matrix, indices.matrix, scores.matrix)
        else:
            raise ValueError("scorer does not properly use the C-API")

        return indptr, indices, scores

    def best(self, queries=None, *, score_cutoff=None, score_hint=None, bint exclude_self=False, workers=1):
        cdef vector[RF_StringWrapper] proc_queries
        cdef const vector[RF_StringWrapper]* queries_ptr = &self._proc_choices
        cdef const RF_ScorerFlags* flags = &self._scorer_flags
        cdef int c_workers = PyNumber_Index(workers)
        cdef Matrix indptr = Matrix()
        cdef Matrix indices = Matrix()
        cdef Matrix scores = Matrix()

        setupPandas()

        if queries is not None:
            if exclude_self:
                raise ValueError("exclude_self is only supported when comparing the choices with themselves")
            proc_queries = preprocess(flags, queries, self._processor, c_workers, skip_none=True)
            queries_ptr = &proc_queries

        if flags.flags & RF_SCORER_FLAG_RESULT_F64:
            best_impl[double](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], self._proc_choices,
                exclude_self, c_workers,
                get_score_cutoff_f64(score_cutoff, flags.worst_score.f64, flags.optimal_score.f64),
                get_score_cutoff_f64(score_hint, flags.worst_score.f64, flags.optimal_score.f64, name="score_hint"),
                flags.optimal_score.f64, flags.worst_score.f64, indptr.matrix, indices.matrix, scores.matrix)
        elif flags.flags & RF_SCORER_FLAG_RESULT_SIZE_T:
            best_impl[size_t](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], self._proc_choices,
                exclude_self, c_workers,
                get_score_cutoff_size_t(score_cutoff, flags.worst_score.sizet, flags.optimal_score.sizet),
                get_score_cutoff_size_t(score_hint, flags.worst_score.sizet, flags.optimal_score.sizet, name="score_hint"),
                flags.optimal_score.sizet, flags.worst_score.sizet, indptr.matrix, indices.matrix, scores.matrix)
        elif flags.flags & RF_SCORER_FLAG_RESULT_I64:
            best_impl[int64_t](
                flags, &self._kwargs_context.kwargs, self._scorer_context, queries_ptr[0], self._proc_choices,
                exclude_self, c_workers,
                get_score_cutoff_i64(score_cutoff, flags.worst_score.i64, flags.optimal_score.i64),
                get_score_cutoff_i64(score_hint, flags.worst_score.i64, flags.optimal_score.i64, name="score_hint"),
                flags.optimal_score.i64, flags.worst_score.i64, indptr.matrix, indices.matrix, scores.matrix)
        else:
            raise ValueError("scorer does not properly use the C-API")

        return indptr, indices, scores

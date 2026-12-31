from cpython.buffer cimport Py_buffer, PyBUF_FORMAT, PyBuffer_Release, PyObject_CheckBuffer, PyObject_GetBuffer
from cpython.object cimport PyObject
from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_IsValid, PyCapsule_New
from cpython.number cimport PyNumber_Index
from libc.stddef cimport wchar_t
from libc.stdint cimport int64_t, uint64_t, SIZE_MAX, UINT64_MAX
from libc.stdlib cimport free, malloc
from libc.string cimport memset
from libc.math cimport NAN
from libcpp cimport bool
from libcpp.cmath cimport isnan
from libcpp.utility cimport move, pair
from libcpp.vector cimport vector

from rapidfuzz cimport (
    PREPROCESSOR_STRUCT_VERSION,
    SCORER_STRUCT_VERSION,
    RF_Error,
    RF_InitHints,
    RF_GetScorerFlags,
    RF_Kwargs,
    RF_KwargsInit,
    RF_Preprocess,
    RF_PreprocessRaw,
    RF_Preprocessor,
    RF_Scorer,
    RF_ScorerFlags,
    RF_ScorerFunc,
    RF_ScorerFuncInit,
    RF_UncachedScorerFunc,
    RF_String,
    RF_StringType,
)

# these are only for the cython compiler
# each module still has to define them on it's own
from array import array
pandas_NA = None
numpy_floating = None

cdef extern from "rapidfuzz/details/types.hpp" namespace "rapidfuzz" nogil:
    cdef enum class EditType:
        None    = 0,
        Replace = 1,
        Insert  = 2,
        Delete  = 3,
        Transpose = 4

    ctypedef struct RfEditOp "rapidfuzz::EditOp":
        EditType type
        size_t src_pos
        size_t dest_pos
        size_t src_pos2
        size_t dest_pos2

    cdef cppclass RfScoreAlignment "rapidfuzz::ScoreAlignment"[T]:
        T score
        size_t src_start
        size_t src_end
        size_t dest_start
        size_t dest_end

        RfScoreAlignment()
        RfScoreAlignment(T score, size_t src_start, size_t src_end, size_t dest_start, size_t dest_end)

    cdef cppclass RfOpcodes "rapidfuzz::Opcodes"

    cdef cppclass RfEditops "rapidfuzz::Editops":
        ctypedef size_t size_type
        ctypedef ptrdiff_t difference_type

        cppclass iterator:
            iterator() except +
            iterator(iterator&) except +
            RfEditOp& operator*()
            iterator operator++()
            iterator operator--()
            iterator operator++(int)
            iterator operator--(int)
            iterator operator+(size_type)
            iterator operator-(size_type)
            difference_type operator-(iterator)
            difference_type operator-(const_iterator)
            bint operator==(iterator)
            bint operator==(const_iterator)
            bint operator!=(iterator)
            bint operator!=(const_iterator)
            bint operator<(iterator)
            bint operator<(const_iterator)
            bint operator>(iterator)
            bint operator>(const_iterator)
            bint operator<=(iterator)
            bint operator<=(const_iterator)
            bint operator>=(iterator)
            bint operator>=(const_iterator)
        cppclass const_iterator:
            const_iterator() except +
            const_iterator(iterator&) except +
            const_iterator(const_iterator&) except +
            operator=(iterator&) except +
            const RfEditOp& operator*()
            const_iterator operator++()
            const_iterator operator--()
            const_iterator operator++(int)
            const_iterator operator--(int)
            const_iterator operator+(size_type)
            const_iterator operator-(size_type)
            difference_type operator-(iterator)
            difference_type operator-(const_iterator)
            bint operator==(iterator)
            bint operator==(const_iterator)
            bint operator!=(iterator)
            bint operator!=(const_iterator)
            bint operator<(iterator)
            bint operator<(const_iterator)
            bint operator>(iterator)
            bint operator>(const_iterator)
            bint operator<=(iterator)
            bint operator<=(const_iterator)
            bint operator>=(iterator)
            bint operator>=(const_iterator)

        RfEditops() except +
        RfEditops(size_t) except +
        RfEditops(const RfEditops&) except +
        RfEditops(const RfOpcodes&) except +
        bool operator==(const RfEditops&)
        RfEditOp& operator[](size_t pos) except +
        size_t size()
        RfEditops inverse() except +
        RfEditops remove_subsequence(const RfEditops& subsequence) except +
        RfEditops slice(int, int, int) except +
        void remove_slice(int, int, int) except +
        size_t get_src_len()
        void set_src_len(size_t)
        size_t get_dest_len()
        void set_dest_len(size_t)
        RfEditops reverse()
        void emplace_back(...)
        void reserve(size_t) except +
        void shrink_to_fit() except +

        iterator begin()
        iterator end()
        const_iterator cbegin()
        const_iterator cend()
        iterator erase(iterator)

    ctypedef struct RfOpcode "rapidfuzz::Opcode":
        EditType type
        size_t src_begin
        size_t src_end
        size_t dest_begin
        size_t dest_end

    cdef cppclass RfOpcodes "rapidfuzz::Opcodes":
        ctypedef size_t size_type
        ctypedef ptrdiff_t difference_type

        cppclass iterator:
            iterator() except +
            iterator(iterator&) except +
            RfOpcode& operator*()
            iterator operator++()
            iterator operator--()
            iterator operator++(int)
            iterator operator--(int)
            iterator operator+(size_type)
            iterator operator-(size_type)
            difference_type operator-(iterator)
            difference_type operator-(const_iterator)
            bint operator==(iterator)
            bint operator==(const_iterator)
            bint operator!=(iterator)
            bint operator!=(const_iterator)
            bint operator<(iterator)
            bint operator<(const_iterator)
            bint operator>(iterator)
            bint operator>(const_iterator)
            bint operator<=(iterator)
            bint operator<=(const_iterator)
            bint operator>=(iterator)
            bint operator>=(const_iterator)
        cppclass const_iterator:
            const_iterator() except +
            const_iterator(iterator&) except +
            const_iterator(const_iterator&) except +
            operator=(iterator&) except +
            const RfOpcode& operator*()
            const_iterator operator++()
            const_iterator operator--()
            const_iterator operator++(int)
            const_iterator operator--(int)
            const_iterator operator+(size_type)
            const_iterator operator-(size_type)
            difference_type operator-(iterator)
            difference_type operator-(const_iterator)
            bint operator==(iterator)
            bint operator==(const_iterator)
            bint operator!=(iterator)
            bint operator!=(const_iterator)
            bint operator<(iterator)
            bint operator<(const_iterator)
            bint operator>(iterator)
            bint operator>(const_iterator)
            bint operator<=(iterator)
            bint operator<=(const_iterator)
            bint operator>=(iterator)
            bint operator>=(const_iterator)

        RfOpcodes() except +
        RfOpcodes(size_t) except +
        RfOpcodes(const RfOpcodes&) except +
        RfOpcodes(const RfEditops&) except +
        bool operator==(const RfOpcodes&)
        RfOpcode& operator[](size_t pos) except +
        size_t size()
        RfOpcodes inverse() except +
        size_t get_src_len()
        void set_src_len(size_t)
        size_t get_dest_len()
        void set_dest_len(size_t)
        RfOpcodes reverse()
        void emplace_back(...)
        void reserve(size_t) except +
        RfOpcode& back() except +
        void shrink_to_fit() except +
        bint empty()

        iterator begin()
        iterator end()
        const_iterator cbegin()
        const_iterator cend()
        iterator erase(iterator)

cdef extern from "cpp_common.hpp":
    void SetMultiStringFlags(RF_ScorerFlags*) nogil
    void SetMultiStringLongFlags(RF_ScorerFlags*) nogil
    bool InitScorerFunc(const RF_Scorer*, const RF_ScorerFlags*, RF_ScorerFunc*, const RF_Kwargs*, int64_t, const RF_String*, const RF_InitHints*, RF_Error*) noexcept nogil

    cdef cppclass RF_StringWrapper:
        RF_String string
        PyObject* obj

        RF_StringWrapper()
        RF_StringWrapper(RF_String)
        RF_StringWrapper(RF_String, object)
        bool is_none() const

    cdef cppclass RF_KwargsWrapper:
        RF_Kwargs kwargs

        RF_KwargsWrapper()
        RF_KwargsWrapper(RF_Kwargs)

    cdef cppclass PyObjectWrapper:
        PyObject* obj

        PyObjectWrapper()
        PyObjectWrapper(object)


    int is_valid_string(object py_str) except +
    RF_String convert_string(object py_str)
    void validate_string(object py_str, const char* err) except +

cdef inline bint equals_minus_one(elem) noexcept:
    # `==` runs user code that may raise (e.g. pandas.NA): treat that as "not equal".
    # noexcept, so the conversion to bint has to happen inside the try block.
    cdef bint equal
    try:
        equal = elem == -1
    except Exception:
        return False
    return equal

cdef inline uint64_t hash_elem(elem) except? 0:
    # hash(-1) == hash(-2) in CPython. -1 is never a valid hash, so it is the key of everything == -1
    cdef Py_hash_t h = hash(elem)
    if h == -2 and equals_minus_one(elem):
        h = -1
    return <uint64_t>h

# --- conversion of the elements of arrays, directly from the buffer of the array ---
# the C types behind the typecodes of array.array
ctypedef fused signed_int_t:
    signed char
    short
    int
    long
    long long

ctypedef fused unsigned_int_t:
    unsigned char
    unsigned short
    unsigned int
    unsigned long
    unsigned long long
    wchar_t # 'u'
    Py_UCS4 # 'w'

ctypedef fused floating_t:
    float
    double

# keys of C integers are equal to hash_elem of the Python int
cdef inline uint64_t uint64_key(uint64_t x) noexcept nogil:
    # CPython: hash(int) == int mod (2**bits - 1), with bits = 61 (64 bit hashes) or 31 (32 bit hashes).
    cdef int bits = 61 if sizeof(Py_hash_t) >= 8 else 31
    cdef uint64_t M = (<uint64_t>1 << bits) - 1
    x = (x & M) + (x >> bits)
    if bits < 61:
        x = (x & M) + (x >> bits)
    if x >= M:
        x -= M
    return x

cdef inline uint64_t int64_key(int64_t v) noexcept nogil:
    cdef uint64_t h
    if v >= 0:
        return uint64_key(<uint64_t>v)

    h = uint64_key(0 - <uint64_t>v)
    if v == -1:
        return UINT64_MAX
    if h == 1:
        return UINT64_MAX - 1
    return 0 - h

cdef inline void signed_ints_to_keys(signed_int_t* src, Py_ssize_t n, uint64_t* dst) noexcept nogil:
    cdef Py_ssize_t i
    for i in range(n):
        dst[i] = int64_key(<int64_t>src[i])

cdef inline void unsigned_ints_to_keys(unsigned_int_t* src, Py_ssize_t n, uint64_t* dst) noexcept nogil:
    cdef Py_ssize_t i
    for i in range(n):
        dst[i] = uint64_key(<uint64_t>src[i])

cdef inline bool floats_to_keys(floating_t* src, Py_ssize_t n, uint64_t* dst) except False:
    cdef Py_ssize_t i
    cdef double v
    cdef Py_hash_t h
    for i in range(n):
        v = <double>src[i]
        h = hash(v)
        if h == -2 and v == -1.0: # see hash_elem
            h = -1
        dst[i] = <uint64_t>h
    return True

cdef inline bool hash_array(arr, RF_String* s_proc) except *:
    # Converts an array.array into hashed keys. Returns False without touching s_proc
    # when the element type is not handled here (e.g. 'e' (half precision float) and
    # 'Zf' / 'Zd' (complex, Python 3.15+)), so the caller can fall back to hash_sequence,
    # where each element is hashed.
    cdef Py_buffer view
    cdef Py_ssize_t n
    cdef uint64_t* dst
    cdef char fmt

    if not PyObject_CheckBuffer(arr):
        return False

    # there is no way to ask an exporter up front whether it supports PyBUF_FORMAT.
    # The protocol signals this by raising BufferError, in which case view is not filled
    # and nothing has to be released.
    try:
        PyObject_GetBuffer(arr, &view, PyBUF_FORMAT)
    except BufferError:
        return False

    try:
        if view.format == NULL or view.format[0] == 0 or view.format[1] != 0 or view.itemsize <= 0:
            return False
        fmt = view.format[0]
        if fmt not in b"bBuwhHiIlLqQfd":
            return False

        n = view.len // view.itemsize
        s_proc.length = <int64_t>n
        s_proc.data = malloc(s_proc.length * sizeof(uint64_t))
        if s_proc.data == NULL:
            raise MemoryError
        s_proc.kind = RF_StringType.RF_UINT64
        dst = <uint64_t*>s_proc.data
        try:
            if fmt == b'b':
                signed_ints_to_keys(<signed char*>view.buf, n, dst)
            elif fmt == b'B':
                unsigned_ints_to_keys(<unsigned char*>view.buf, n, dst)
            elif fmt == b'u':
                unsigned_ints_to_keys(<wchar_t*>view.buf, n, dst)
            elif fmt == b'w':
                unsigned_ints_to_keys(<Py_UCS4*>view.buf, n, dst)
            elif fmt == b'h':
                signed_ints_to_keys(<short*>view.buf, n, dst)
            elif fmt == b'H':
                unsigned_ints_to_keys(<unsigned short*>view.buf, n, dst)
            elif fmt == b'i':
                signed_ints_to_keys(<int*>view.buf, n, dst)
            elif fmt == b'I':
                unsigned_ints_to_keys(<unsigned int*>view.buf, n, dst)
            elif fmt == b'l':
                signed_ints_to_keys(<long*>view.buf, n, dst)
            elif fmt == b'L':
                unsigned_ints_to_keys(<unsigned long*>view.buf, n, dst)
            elif fmt == b'q':
                signed_ints_to_keys(<long long*>view.buf, n, dst)
            elif fmt == b'Q':
                unsigned_ints_to_keys(<unsigned long long*>view.buf, n, dst)
            elif fmt == b'f':
                floats_to_keys(<float*>view.buf, n, dst)
            elif fmt == b'd':
                floats_to_keys(<double*>view.buf, n, dst)
            else:
                raise ValueError("unsupported array format")
        except BaseException:
            free(s_proc.data)
            s_proc.data = NULL
            raise
    finally:
        PyBuffer_Release(&view)

    s_proc.context = s_proc.data
    s_proc.release_context = free
    return True


cdef inline bool hash_sequence(seq, RF_String* s_proc) except False:
    cdef int64_t i = 0
    s_proc.length = <int64_t>len(seq)

    s_proc.data = malloc(s_proc.length * sizeof(uint64_t))

    if s_proc.data == NULL:
        raise MemoryError

    try:
        s_proc.kind = RF_StringType.RF_UINT64
        for elem in seq:
            if i == s_proc.length:
                raise TypeError("len(seq) differs from the number of elements")
            # this is required so e.g. a list of char can be compared to a string
            if isinstance(elem, str) and len(elem) == 1:
                (<uint64_t*>s_proc.data)[i] = <uint64_t><Py_UCS4>elem
            else:
                (<uint64_t*>s_proc.data)[i] = hash_elem(elem)
            i += 1

        if i != s_proc.length:
            raise TypeError("len(seq) differs from the number of elements")
    except BaseException:
        free(s_proc.data)
        s_proc.data = NULL
        raise

    s_proc.context = s_proc.data
    s_proc.release_context = free
    return True

cdef inline bool is_none(s) noexcept:
    if s is None or s is pandas_NA:
        return True

    if isinstance(s, float):
        return isnan(<double>s)

    return numpy_floating is not None and isinstance(s, numpy_floating) and s != s

# todo we will probably want to clean up the various methods of
# converting strings. This has to be done carefully, since especially with preprocessor functions
# the none check is often required before calling the preprocessing functions to keep the current behaviour
cdef inline bool conv_sequence_with_none(seq, RF_String* c_seq) except False:
    if is_valid_string(seq):
        c_seq[0] = move(convert_string(seq))
    elif is_none(seq):
        c_seq.length = 0
        c_seq.data = NULL
    elif isinstance(seq, array) and hash_array(seq, c_seq):
        pass
    else:
        hash_sequence(seq, c_seq)

    return True

cdef inline RF_String conv_sequence(seq) except *:
    cdef RF_String c_seq
    if is_valid_string(seq):
        c_seq = move(convert_string(seq))
    elif isinstance(seq, array) and hash_array(seq, &c_seq):
        pass
    else:
        hash_sequence(seq, &c_seq)

    return move(c_seq)

cdef inline double get_fuzz_score_cutoff(score_cutoff) except *:
    cdef double c_score_cutoff = 0.0
    if score_cutoff is not None:
        c_score_cutoff = score_cutoff
        if c_score_cutoff != c_score_cutoff:
            raise ValueError("score_cutoff must not be NaN")
    return c_score_cutoff

cdef inline double get_score_cutoff_f64(score_cutoff, double worst_score, double optimal_score, name="score_cutoff") except *:
    cdef double c_score_cutoff = worst_score

    if score_cutoff is not None:
        c_score_cutoff = score_cutoff
        if c_score_cutoff != c_score_cutoff:
            raise ValueError(f"{name} must not be NaN")
        if optimal_score > worst_score:
            # e.g. 0.0 - 100.0
            if c_score_cutoff < worst_score or c_score_cutoff > optimal_score:
                raise ValueError("%s has to be in the range of %s - %s" % (name, worst_score, optimal_score))
        else:
            # e.g. DBL_MAX - 0
            if c_score_cutoff > worst_score or c_score_cutoff < optimal_score:
                raise ValueError(f"{name} has to be in the range of {optimal_score} - {worst_score}")

    return c_score_cutoff

cdef inline int64_t get_score_cutoff_i64(score_cutoff, int64_t worst_score, int64_t optimal_score, name="score_cutoff") except *:
    cdef int64_t c_score_cutoff = worst_score

    if score_cutoff is not None:
        c_score_cutoff = PyNumber_Index(score_cutoff)
        if optimal_score > worst_score:
            # e.g. 0.0 - 100.0
            if c_score_cutoff < worst_score or c_score_cutoff > optimal_score:
                raise ValueError(f"{name} has to be in the range of {worst_score} - {optimal_score}")
        else:
            # e.g. DBL_MAX - 0
            if c_score_cutoff > worst_score or c_score_cutoff < optimal_score:
                raise ValueError(f"{name} has to be in the range of {optimal_score} - {worst_score}")

    return c_score_cutoff

cdef inline size_t get_score_cutoff_size_t(score_cutoff, size_t worst_score, size_t optimal_score, name="score_cutoff") except *:
    cdef uint64_t c_score_cutoff = worst_score

    if score_cutoff is not None:
        c_score_cutoff = PyNumber_Index(score_cutoff)
        if c_score_cutoff > SIZE_MAX:
            c_score_cutoff = SIZE_MAX

        if optimal_score > worst_score:
            # e.g. 0.0 - 100.0
            if c_score_cutoff < worst_score or c_score_cutoff > optimal_score:
                raise ValueError(f"{name} has to be in the range of {worst_score} - {optimal_score}")
        else:
            # e.g. DBL_MAX - 0
            if c_score_cutoff > worst_score or c_score_cutoff < optimal_score:
                raise ValueError(f"{name} has to be in the range of {optimal_score} - {worst_score}")

    return <size_t>c_score_cutoff

cdef inline bool preprocess_strings(s1, s2, processor, RF_StringWrapper* s1_proc, RF_StringWrapper* s2_proc) except False:
    cdef RF_Preprocessor* preprocess_context = NULL

    if processor is None:
        s1_proc[0] = RF_StringWrapper(conv_sequence(s1))
        s2_proc[0] = RF_StringWrapper(conv_sequence(s2))
    else:
        preprocess_context = get_processor_context(processor)

        if preprocess_context != NULL:
            preprocess_context.preprocess(s1, &(s1_proc[0].string))
            preprocess_context.preprocess(s2, &(s2_proc[0].string))
        else:
            s1 = processor(s1)
            s1_proc[0] = RF_StringWrapper(conv_sequence(s1), s1)
            s2 = processor(s2)
            s2_proc[0] = RF_StringWrapper(conv_sequence(s2), s2)

    return True

cdef inline bool CheckKwargs(dict kwargs, tuple allowed) except False:
    unexpected = [key for key in kwargs if key not in allowed]
    if unexpected:
        raise TypeError("Got unexpected keyword arguments: ", ", ".join(map(str, unexpected)))
    return True

cdef inline bool InitKwargs(const RF_Scorer* scorer, RF_Kwargs* kwargs, dict scorer_kwargs) except False:
    if scorer.kwargs_init != NULL:
        return scorer.kwargs_init(kwargs, scorer_kwargs)

    if scorer_kwargs:
        raise TypeError("Got unexpected keyword arguments: ", ", ".join(map(str, scorer_kwargs)))

    kwargs.context = NULL
    kwargs.release_context = NULL
    return True

cdef inline RF_Scorer CreateScorerContext(RF_KwargsInit kwargs_init, RF_GetScorerFlags get_scorer_flags, RF_ScorerFuncInit scorer_func_init, RF_UncachedScorerFunc uncached_scorer_func) noexcept:
    cdef RF_Scorer context
    # scorer_flags is only used by scorers without get_scorer_flags
    memset(&context, 0, sizeof(RF_Scorer))
    context.version = SCORER_STRUCT_VERSION
    context.kwargs_init = kwargs_init
    context.get_scorer_flags = get_scorer_flags
    context.scorer_func_init = scorer_func_init
    context.uncached_scorer_func = uncached_scorer_func
    return context

# scorer without keyword arguments, so its flags are fixed: get_scorer_flags is evaluated once to fill scorer_flags.
# Flags that depend on the hardware (SIMD support) are detected at this point as well
cdef inline RF_Scorer CreateScorerContextFixedFlags(RF_GetScorerFlags get_scorer_flags, RF_ScorerFuncInit scorer_func_init, RF_UncachedScorerFunc uncached_scorer_func) except *:
    cdef RF_Scorer context = CreateScorerContext(NULL, NULL, scorer_func_init, uncached_scorer_func)
    get_scorer_flags(NULL, &context.scorer_flags)
    return context

cdef inline void SetFuncAttrs(cpp_func, py_func) except *:
    cpp_func.__name__ = py_func.__name__
    cpp_func.__qualname__ = py_func.__qualname__
    cpp_func.__doc__ = py_func.__doc__
    # Report the public module (e.g. rapidfuzz.distance.Levenshtein instead of the private
    # rapidfuzz.distance.metrics_cpp_x86_64_v3), so the function can be pickled by reference:
    # the public module re-exports the function under its qualified name
    module = py_func.__module__
    if module.endswith("_py"):
        module = module[:-3]
    cpp_func.__module__ = module

cdef inline void SetScorerAttrs(cpp_func, py_func, RF_Scorer* context) except *:
    SetFuncAttrs(cpp_func, py_func)
    cpp_func._RF_Scorer = PyCapsule_New(context, NULL, NULL)
    cpp_func._RF_ScorerPy = py_func._RF_ScorerPy

    # used to detect the function hasn't been wrapped afterwards
    cpp_func._RF_OriginalScorer = cpp_func

cdef inline bool GetScorerFlags(const RF_Scorer* scorer, const RF_Kwargs* kwargs, RF_ScorerFlags* flags) except False:
    if scorer.get_scorer_flags != NULL:
        return scorer.get_scorer_flags(kwargs, flags)

    flags[0] = scorer.scorer_flags
    return True

# constructs an RF_ScorerFunc, raising the Python exception when the scorer reports an error
cdef inline bool InitScorerFuncOrRaise(
    const RF_Scorer* scorer, const RF_ScorerFlags* flags, RF_ScorerFunc* func, const RF_Kwargs* kwargs, int64_t count, const RF_String* strings, const RF_InitHints* hints=NULL
) except False:
    cdef RF_Error error
    if InitScorerFunc(scorer, flags, func, kwargs, count, strings, hints, &error):
        return True

    error.raise_error(&error)
    if error.release_context != NULL:
        error.release_context(error.context)
    return False

cdef inline RF_Preprocessor CreateProcessorContext(RF_Preprocess preprocess, RF_PreprocessRaw preprocess_raw=NULL) except *:
    cdef RF_Preprocessor context
    context.version = PREPROCESSOR_STRUCT_VERSION
    context.preprocess = preprocess
    context.preprocess_raw = preprocess_raw
    return context

cdef inline get_processor_capsule(processor):
    if getattr(processor, '_RF_OriginalProcessor', None) is not processor:
        return processor
    return getattr(processor, '_RF_Preprocess', processor)

cdef inline RF_Preprocessor* get_processor_context(processor) except? NULL:
    cdef RF_Preprocessor* context = NULL
    processor_capsule = get_processor_capsule(processor)
    if PyCapsule_IsValid(processor_capsule, NULL):
        context = <RF_Preprocessor*>PyCapsule_GetPointer(processor_capsule, NULL)

    if context != NULL and context.version == PREPROCESSOR_STRUCT_VERSION:
        return context
    return NULL

cdef inline RF_PreprocessRaw get_processor_raw(const RF_Preprocessor* context) noexcept:
    if context != NULL:
        return context.preprocess_raw
    return NULL

cdef inline void SetProcessorAttrs(cpp_func, py_func, RF_Preprocessor* context) except *:
    SetFuncAttrs(cpp_func, py_func)
    cpp_func._RF_Preprocess = PyCapsule_New(context, NULL, NULL)

    cpp_func._RF_OriginalProcessor = cpp_func

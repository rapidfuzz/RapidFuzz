#pragma once
#include "Python.h"
#include <cstdint>
#include <exception>
#include <vector>
#include <stdexcept>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <rapidfuzz/distance.hpp>
#include <rapidfuzz/fuzz.hpp>

#include "rapidfuzz.h"

#define PYTHON_VERSION(major, minor, micro) ((major << 24) | (minor << 16) | (micro << 8))

/* the multi string scorers are used on x86-64, and on AArch64 with NEON (set by rapidfuzz-cpp) */
#if defined(__amd64__) || defined(__amd64) || defined(__x86_64__) || defined(__x86_64) || defined(_M_X64) || \
    defined(_M_AMD64) || defined(RAPIDFUZZ_NEON)
#define RAPIDFUZZ_MULTI_SCORERS
#endif

namespace rf = rapidfuzz;
namespace fuzz = rf::fuzz;
using rf::detail::Range;

/* longest string supported by the multi string scorers */
static constexpr int64_t multi_string_max_len = 64;

/* strings in one simd vector with 8 bit lanes. Vectors with wider lanes hold a divisor of this */
static inline int64_t multi_string_batch_size()
{
#if defined(RAPIDFUZZ_AVX2)
    return rf::detail::simd_avx2::native_simd<uint8_t>::size;
#elif defined(RAPIDFUZZ_NEON)
    return rf::detail::simd_neon::native_simd<uint8_t>::size;
#elif defined(RAPIDFUZZ_SSE2)
    return rf::detail::simd_sse2::native_simd<uint8_t>::size;
#else
    return 1;
#endif
}

static inline int64_t multi_count_full_groups(int64_t count, int64_t longest_len)
{
    int64_t lane_bytes = longest_len <= 8 ? 1 : longest_len <= 16 ? 2 : longest_len <= 32 ? 4 : 8;
    int64_t remainder = count % std::max<int64_t>(multi_string_batch_size() / lane_bytes, 1);
    return remainder < 2 ? count - remainder : count;
}

static inline int64_t multi_count_short(const RF_Kwargs*, int64_t count, int64_t longest_len,
                                        const RF_InitHints*)
{
    return longest_len <= multi_string_max_len ? multi_count_full_groups(count, longest_len) : 0;
}

static inline int64_t multi_count_long(const RF_Kwargs*, int64_t count, int64_t longest_len,
                                       const RF_InitHints*)
{
    return multi_count_full_groups(count, longest_len);
}

/* marks a scorer supporting RF_ScorerFuncInit with multiple strings */
static inline void SetMultiStringFlags(RF_ScorerFlags* scorer_flags)
{
    scorer_flags->flags |= RF_SCORER_FLAG_MULTI_STRING_INIT;
    scorer_flags->multi_string = {multi_string_batch_size(), multi_count_short};
}

static inline void SetMultiStringLongFlags(RF_ScorerFlags* scorer_flags)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    scorer_flags->multi_string.multi_count = multi_count_long;
#else
    (void)scorer_flags;
#endif
}

class PythonTypeError : public std::bad_typeid {
public:
    PythonTypeError(char const* error) : m_error(error)
    {}

    char const* what() const noexcept override
    {
        return m_error;
    }

private:
    char const* m_error;
};

class RfErrorException : public std::exception {
public:
    explicit RfErrorException(const RF_Error& error) : m_error(copy_error(error))
    {}

    const char* what() const noexcept override
    {
        return "error reported by scorer";
    }

    /* requires the GIL */
    void raise() const
    {
        m_error->raise_error(m_error.get());
    }

private:
    static std::shared_ptr<RF_Error> copy_error(const RF_Error& error)
    {
        RF_Error* copy = new (std::nothrow) RF_Error(error);
        if (!copy) {
            RF_Error release = error;
            if (release.release_context) release.release_context(release.context);
            throw std::bad_alloc();
        }

        return std::shared_ptr<RF_Error>(copy, [](RF_Error* e) {
            if (e->release_context) e->release_context(e->context);
            delete e;
        });
    }

    std::shared_ptr<RF_Error> m_error;
};

/* copy from cython */
static inline void CppExn2PyErr()
{
    try {
        // let the latest Python exn pass through and ignore the current one
        if (!PyErr_Occurred()) throw;
    }
    catch (const RfErrorException& exn) {
        exn.raise();
    }
    catch (const std::bad_alloc& exn) {
        PyErr_SetString(PyExc_MemoryError, exn.what());
    }
    catch (const std::bad_cast& exn) {
        PyErr_SetString(PyExc_TypeError, exn.what());
    }
    catch (const std::bad_typeid& exn) {
        PyErr_SetString(PyExc_TypeError, exn.what());
    }
    catch (const std::domain_error& exn) {
        PyErr_SetString(PyExc_ValueError, exn.what());
    }
    catch (const std::invalid_argument& exn) {
        PyErr_SetString(PyExc_ValueError, exn.what());
    }
    catch (const std::ios_base::failure& exn) {
        PyErr_SetString(PyExc_IOError, exn.what());
    }
    catch (const std::out_of_range& exn) {
        PyErr_SetString(PyExc_IndexError, exn.what());
    }
    catch (const std::overflow_error& exn) {
        PyErr_SetString(PyExc_OverflowError, exn.what());
    }
    catch (const std::range_error& exn) {
        PyErr_SetString(PyExc_ArithmeticError, exn.what());
    }
    catch (const std::underflow_error& exn) {
        PyErr_SetString(PyExc_ArithmeticError, exn.what());
    }
    catch (const std::exception& exn) {
        PyErr_SetString(PyExc_RuntimeError, exn.what());
    }
    catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "Unknown exception");
    }
}

/* throws the error reported by an RF_Scorer function as C++ exception when it failed */
static inline void ThrowIfFailed(bool success, RF_Error& error)
{
    if (!success) throw RfErrorException(error);
}

/**
 * Error reporting for the functions of an RF_Scorer: the exception is stored in the RF_Error and converted
 * into a Python exception later (on a thread holding the GIL). Does not touch any Python state, so it is
 * safe to use on any thread.
 */
static inline void CppError_release(void* context)
{
    delete static_cast<std::exception_ptr*>(context);
}

static inline void CppError_raise(const RF_Error* self)
{
    if (!self->context) {
        PyErr_NoMemory();
        return;
    }

    try {
        std::rethrow_exception(*static_cast<const std::exception_ptr*>(self->context));
    }
    catch (...) {
        CppExn2PyErr();
    }
}

template <typename Func>
static inline bool PyExceptionHandler(RF_Error* error, Func&& func) noexcept
{
    try {
        func();
    }
    catch (...) {
        error->release_context = CppError_release;
        error->raise_error = CppError_raise;
        /* a failed allocation is reported as MemoryError by CppError_raise */
        error->context = new (std::nothrow) std::exception_ptr(std::current_exception());
        return false;
    }
    return true;
}

static inline size_t RfCharSize(RF_StringType kind)
{
    switch (kind) {
    case RF_UINT8: return 1;
    case RF_UINT16: return 2;
    case RF_UINT32: return 4;
    default: return 8;
    }
}

template <typename T>
struct UncachedScorerContext {
    const RF_Scorer* scorer;
    const RF_Kwargs* kwargs;
    RF_String query;
    /* storage of the query, as uint64_t to be aligned for any character type */
    std::vector<uint64_t> query_data;

    UncachedScorerContext(const RF_Scorer* scorer_, const RF_Kwargs* kwargs_, const RF_String& str)
        : scorer(scorer_), kwargs(kwargs_)
    {
        const size_t bytes = static_cast<size_t>(str.length) * RfCharSize(str.kind);
        query_data.resize((bytes + 7) / 8);
        if (bytes) std::memcpy(query_data.data(), str.data, bytes);
        query = {nullptr, str.kind, query_data.data(), str.length, nullptr};
    }

    static void release(void* context)
    {
        delete static_cast<UncachedScorerContext*>(context);
    }

    static bool call(const RF_ScorerFunc* self, const RF_String* str, int64_t /*str_count*/, T score_cutoff,
                     T score_hint, T* result, RF_Error* error)
    {
        const auto* ctx = static_cast<const UncachedScorerContext*>(self->context);
        const RF_UncachedScorerFunc& func = ctx->scorer->uncached_scorer_func;
        if constexpr (std::is_same_v<T, double>)
            return func.f64(&ctx->query, str, ctx->kwargs, score_cutoff, score_hint, result, error);
        else if constexpr (std::is_same_v<T, int64_t>)
            return func.i64(&ctx->query, str, ctx->kwargs, score_cutoff, score_hint, result, error);
        else
            return func.sizet(&ctx->query, str, ctx->kwargs, score_cutoff, score_hint, result, error);
    }

    /* the RF_ScorerFunc comparing a copy of str with other strings */
    static void init(RF_ScorerFunc* self, const RF_Scorer* scorer, const RF_Kwargs* kwargs,
                     const RF_String& str)
    {
        auto ctx = std::make_unique<UncachedScorerContext>(scorer, kwargs, str);
        self->context = ctx.release();
        self->release_context = release;
        if constexpr (std::is_same_v<T, double>)
            self->call.f64 = call;
        else if constexpr (std::is_same_v<T, int64_t>)
            self->call.i64 = call;
        else
            self->call.sizet = call;
    }
};

/**
 * RF_Scorer::scorer_func_init with a fallback for scorers that do not have one. T is the result type of the
 * scorer.
 */
template <typename T>
static inline bool InitScorerFuncTyped(const RF_Scorer* scorer, RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                       int64_t str_count, const RF_String* strings, const RF_InitHints* hints,
                                       RF_Error* error)
{
    if (scorer->scorer_func_init)
        return scorer->scorer_func_init(self, kwargs, str_count, strings, hints, error);

    return PyExceptionHandler(error, [&] {
        if (str_count != 1)
            throw std::invalid_argument("scorers without scorer_func_init do not support multiple strings");

        UncachedScorerContext<T>::init(self, scorer, kwargs, strings[0]);
    });
}

static inline RF_InitHints default_init_hints(const RF_ScorerFlags* flags)
{
    RF_InitHints hints;
    if (flags->flags & RF_SCORER_FLAG_RESULT_F64)
        hints.score_cutoff.f64 = flags->worst_score.f64;
    else if (flags->flags & RF_SCORER_FLAG_RESULT_I64)
        hints.score_cutoff.i64 = flags->worst_score.i64;
    else
        hints.score_cutoff.sizet = flags->worst_score.sizet;
    hints.longest_other = -1;
    return hints;
}

template <typename T>
static inline RF_InitHints make_init_hints(T score_cutoff, int64_t longest_other = -1)
{
    RF_InitHints hints;
    if constexpr (std::is_floating_point_v<T>)
        hints.score_cutoff.f64 = score_cutoff;
    else if constexpr (std::is_same_v<T, int64_t>)
        hints.score_cutoff.i64 = score_cutoff;
    else
        hints.score_cutoff.sizet = score_cutoff;
    hints.longest_other = longest_other;
    return hints;
}

static inline bool InitScorerFunc(const RF_Scorer* scorer, const RF_ScorerFlags* flags, RF_ScorerFunc* self,
                                  const RF_Kwargs* kwargs, int64_t str_count, const RF_String* strings,
                                  const RF_InitHints* hints, RF_Error* error)
{
    RF_InitHints default_hints;
    if (!hints) {
        default_hints = default_init_hints(flags);
        hints = &default_hints;
    }

    if (flags->flags & RF_SCORER_FLAG_RESULT_F64)
        return InitScorerFuncTyped<double>(scorer, self, kwargs, str_count, strings, hints, error);
    if (flags->flags & RF_SCORER_FLAG_RESULT_I64)
        return InitScorerFuncTyped<int64_t>(scorer, self, kwargs, str_count, strings, hints, error);
    return InitScorerFuncTyped<size_t>(scorer, self, kwargs, str_count, strings, hints, error);
}

#define LIST_OF_CASES()                                                                                      \
    X_ENUM(RF_UINT8, uint8_t)                                                                                \
    X_ENUM(RF_UINT16, uint16_t)                                                                              \
    X_ENUM(RF_UINT32, uint32_t)                                                                              \
    X_ENUM(RF_UINT64, uint64_t)

/* RAII Wrapper for RF_String */
struct RF_StringWrapper {
    RF_String string;
    PyObject* obj;

    RF_StringWrapper() : string({nullptr, (RF_StringType)0, nullptr, 0, nullptr}), obj(nullptr)
    {}

    RF_StringWrapper(RF_String string_) : string(string_), obj(nullptr)
    {}

    RF_StringWrapper(RF_String string_, PyObject* o) : string(string_), obj(o)
    {
        Py_XINCREF(obj);
    }

    RF_StringWrapper(const RF_StringWrapper&) = delete;
    RF_StringWrapper& operator=(const RF_StringWrapper&) = delete;

    RF_StringWrapper(RF_StringWrapper&& other) : RF_StringWrapper()
    {
        swap(*this, other);
    }

    RF_StringWrapper& operator=(RF_StringWrapper&& other)
    {
        if (&other != this) {
            if (string.release_context) string.release_context(string.context);

            Py_XDECREF(obj);
            string = other.string;
            obj = other.obj;
            other.string = {nullptr, (RF_StringType)0, nullptr, 0, nullptr};
            other.obj = nullptr;
        }
        return *this;
    };

    ~RF_StringWrapper()
    {
        if (string.release_context) string.release_context(string.context);

        Py_XDECREF(obj);
    }

    bool is_none() const
    {
        return string.data == nullptr;
    }

    size_t size() const noexcept
    {
        return static_cast<size_t>(string.length);
    }

    friend void swap(RF_StringWrapper& first, RF_StringWrapper& second) noexcept
    {
        using std::swap;
        swap(first.string, second.string);
        swap(first.obj, second.obj);
    }
};

/* RAII Wrapper for RF_Kwargs */
struct RF_KwargsWrapper {
    RF_Kwargs kwargs;

    RF_KwargsWrapper() : kwargs({NULL, NULL})
    {}

    RF_KwargsWrapper(RF_Kwargs kwargs_) : kwargs(kwargs_)
    {}

    RF_KwargsWrapper(const RF_KwargsWrapper&) = delete;
    RF_KwargsWrapper& operator=(const RF_KwargsWrapper&) = delete;

    RF_KwargsWrapper(RF_KwargsWrapper&& other) : RF_KwargsWrapper()
    {
        swap(*this, other);
    }

    RF_KwargsWrapper& operator=(RF_KwargsWrapper&& other)
    {
        if (&other != this) {
            if (kwargs.release_context) kwargs.release_context(kwargs.context);

            kwargs = other.kwargs;
            other.kwargs = {NULL, NULL};
        }
        return *this;
    };

    ~RF_KwargsWrapper()
    {
        if (kwargs.release_context) kwargs.release_context(kwargs.context);
    }

    friend void swap(RF_KwargsWrapper& first, RF_KwargsWrapper& second) noexcept
    {
        using std::swap;
        swap(first.kwargs, second.kwargs);
    }
};

/* RAII Wrapper for PyObject* */
struct PyObjectWrapper {
    PyObject* obj;

    PyObjectWrapper() noexcept : obj(nullptr)
    {}

    PyObjectWrapper(PyObject* o) noexcept : obj(o)
    {
        Py_XINCREF(obj);
    }

    PyObjectWrapper(const PyObjectWrapper& other) noexcept
    {
        obj = other.obj;
        Py_XINCREF(obj);
    }
    PyObjectWrapper& operator=(PyObjectWrapper other) noexcept
    {
        swap(*this, other);
        return *this;
    }

    PyObjectWrapper(PyObjectWrapper&& other) noexcept : PyObjectWrapper()
    {
        swap(*this, other);
    }

    PyObjectWrapper& operator=(PyObjectWrapper&& other) noexcept
    {
        swap(*this, other);
        return *this;
    };

    ~PyObjectWrapper()
    {
        Py_XDECREF(obj);
    }

    friend void swap(PyObjectWrapper& first, PyObjectWrapper& second) noexcept
    {
        using std::swap;
        swap(first.obj, second.obj);
    }
};

template <typename Func, typename... Args>
auto visit(const RF_String& str, Func&& f, Args&&... args)
{
    switch (str.kind) {
#define X_ENUM(kind, type)                                                                                   \
    case kind: return f(Range((type*)str.data, (type*)str.data + str.length), std::forward<Args>(args)...);
        LIST_OF_CASES()
#undef X_ENUM
    default: throw std::logic_error("Invalid string type");
    }
}

template <typename Func, typename... Args>
auto visitor(const RF_String& str1, const RF_String& str2, Func&& f, Args&&... args)
{
    return visit(str2, [&](auto s1) {
        return visit(str1, std::forward<Func>(f), s1, std::forward<Args>(args)...);
    });
}

static inline bool is_valid_string(PyObject* py_str)
{
    return PyBytes_Check(py_str) || PyUnicode_Check(py_str);
}

static inline void validate_string(PyObject* py_str, const char* err)
{
    if (!PyBytes_Check(py_str) && !PyUnicode_Check(py_str)) throw PythonTypeError(err);
}

static inline RF_String convert_string(PyObject* py_str)
{
    if (PyBytes_Check(py_str))
        return {nullptr, RF_UINT8, PyBytes_AS_STRING(py_str), static_cast<int64_t>(PyBytes_GET_SIZE(py_str)),
                nullptr};
    else {
        RF_StringType kind;
        switch (PyUnicode_KIND(py_str)) {
        case PyUnicode_1BYTE_KIND: kind = RF_UINT8; break;
        case PyUnicode_2BYTE_KIND: kind = RF_UINT16; break;
        default: kind = RF_UINT32; break;
        }

        return {nullptr, kind, PyUnicode_DATA(py_str), static_cast<int64_t>(PyUnicode_GET_LENGTH(py_str)),
                nullptr};
    }
}

template <typename CachedScorer>
static void scorer_release(void* context)
{
    delete (CachedScorer*)context;
}

template <typename CachedScorer, typename T>
static inline bool distance_func_wrapper(const RF_ScorerFunc* self, const RF_String* str, int64_t str_count,
                                         T score_cutoff, T score_hint, T* result, RF_Error* error)
{
    return PyExceptionHandler(error, [&] {
        CachedScorer& scorer = *(CachedScorer*)self->context;
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        *result = visit(*str, [&](auto s) {
            return scorer.distance(s, score_cutoff, score_hint);
        });
    });
}

template <typename CachedScorer, typename T>
static inline bool normalized_distance_func_wrapper(const RF_ScorerFunc* self, const RF_String* str,
                                                    int64_t str_count, T score_cutoff, T score_hint,
                                                    T* result, RF_Error* error)
{
    return PyExceptionHandler(error, [&] {
        CachedScorer& scorer = *(CachedScorer*)self->context;
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        *result = visit(*str, [&](auto s) {
            return scorer.normalized_distance(s, score_cutoff, score_hint);
        });
    });
}

template <typename CachedScorer, typename T>
static inline bool similarity_func_wrapper(const RF_ScorerFunc* self, const RF_String* str, int64_t str_count,
                                           T score_cutoff, T score_hint, T* result, RF_Error* error)
{
    return PyExceptionHandler(error, [&] {
        CachedScorer& scorer = *(CachedScorer*)self->context;
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        *result = visit(*str, [&](auto s) {
            return scorer.similarity(s, score_cutoff, score_hint);
        });
    });
}

template <typename CachedScorer, typename T>
static inline bool normalized_similarity_func_wrapper(const RF_ScorerFunc* self, const RF_String* str,
                                                      int64_t str_count, T score_cutoff, T score_hint,
                                                      T* result, RF_Error* error)
{
    return PyExceptionHandler(error, [&] {
        CachedScorer& scorer = *(CachedScorer*)self->context;
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        *result = visit(*str, [&](auto s) {
            return scorer.normalized_similarity(s, score_cutoff, score_hint);
        });
    });
}

// todo cleanup
typedef bool (*func_f64)(const struct _RF_ScorerFunc*, const RF_String*, int64_t, double, double, double*,
                         RF_Error*);
typedef bool (*func_i64)(const struct _RF_ScorerFunc*, const RF_String*, int64_t, int64_t, int64_t, int64_t*,
                         RF_Error*);
typedef bool (*func_size_t)(const struct _RF_ScorerFunc*, const RF_String*, int64_t, size_t, size_t, size_t*,
                            RF_Error*);

static inline void assign_callback(RF_ScorerFunc& context, func_f64 func)
{
    context.call.f64 = func;
}

static inline void assign_callback(RF_ScorerFunc& context, func_i64 func)
{
    context.call.i64 = func;
}

static inline void assign_callback(RF_ScorerFunc& context, func_size_t func)
{
    context.call.sizet = func;
}

template <template <typename> class CachedScorer, typename T, typename Sentence1, typename... Args>
static inline RF_ScorerFunc get_ScorerContext(Sentence1 s1, Args... args)
{
    RF_ScorerFunc context;
    /* deduction guides are broken here in some gcc versions */
    context.context = (void*)new CachedScorer<typename decltype(s1)::value_type>(s1, args...);
    context.release_context = scorer_release<CachedScorer<typename Sentence1::value_type>>;
    return context;
}

template <template <typename> class CachedScorer, typename T, typename... Args>
static inline bool distance_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                 const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        *self = visit(*strings, [&](auto s) {
            using CharT1 = typename decltype(s)::value_type;
            RF_ScorerFunc context = get_ScorerContext<CachedScorer, T>(s, args...);
            assign_callback(context, distance_func_wrapper<CachedScorer<CharT1>, T>);
            return context;
        });
    });
}

template <template <typename> class CachedScorer, typename T, typename... Args>
static inline bool normalized_distance_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                            const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        *self = visit(*strings, [&](auto s) {
            using CharT1 = typename decltype(s)::value_type;
            RF_ScorerFunc context = get_ScorerContext<CachedScorer, T>(s, args...);
            assign_callback(context, normalized_distance_func_wrapper<CachedScorer<CharT1>, T>);
            return context;
        });
    });
}

template <template <typename> class CachedScorer, typename T, typename... Args>
static inline bool similarity_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                   const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        *self = visit(*strings, [&](auto s) {
            using CharT1 = typename decltype(s)::value_type;
            RF_ScorerFunc context = get_ScorerContext<CachedScorer, T>(s, args...);
            assign_callback(context, similarity_func_wrapper<CachedScorer<CharT1>, T>);
            return context;
        });
    });
}

template <template <typename> class CachedScorer, typename T, typename... Args>
static inline bool normalized_similarity_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                              const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        *self = visit(*strings, [&](auto s) {
            using CharT1 = typename decltype(s)::value_type;
            RF_ScorerFunc context = get_ScorerContext<CachedScorer, T>(s, args...);
            assign_callback(context, normalized_similarity_func_wrapper<CachedScorer<CharT1>, T>);
            return context;
        });
    });
}

template <typename CachedScorer, typename T>
static inline bool multi_similarity_func_wrapper(const RF_ScorerFunc* self, const RF_String* str,
                                                 int64_t str_count, T score_cutoff,
                                                 [[maybe_unused]] T score_hint, T* result, RF_Error* error)
{
    return PyExceptionHandler(error, [&] {
        CachedScorer& scorer = *(CachedScorer*)self->context;
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        visit(*str, [&](auto s) {
            scorer.similarity(result, scorer.result_count(), s, score_cutoff);
        });
    });
}

template <typename CachedScorer, typename T>
static inline bool multi_distance_func_wrapper(const RF_ScorerFunc* self, const RF_String* str,
                                               int64_t str_count, T score_cutoff,
                                               [[maybe_unused]] T score_hint, T* result, RF_Error* error)
{
    return PyExceptionHandler(error, [&] {
        CachedScorer& scorer = *(CachedScorer*)self->context;
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        visit(*str, [&](auto s) {
            scorer.distance(result, scorer.result_count(), s, score_cutoff);
        });
    });
}

template <typename CachedScorer, typename T>
static inline bool multi_normalized_similarity_func_wrapper(const RF_ScorerFunc* self, const RF_String* str,
                                                            int64_t str_count, T score_cutoff,
                                                            [[maybe_unused]] T score_hint, T* result,
                                                            RF_Error* error)
{
    return PyExceptionHandler(error, [&] {
        CachedScorer& scorer = *(CachedScorer*)self->context;
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        visit(*str, [&](auto s) {
            scorer.normalized_similarity(result, scorer.result_count(), s, score_cutoff);
        });
    });
}

template <typename CachedScorer, typename T>
static inline bool multi_normalized_distance_func_wrapper(const RF_ScorerFunc* self, const RF_String* str,
                                                          int64_t str_count, T score_cutoff,
                                                          [[maybe_unused]] T score_hint, T* result,
                                                          RF_Error* error)
{
    return PyExceptionHandler(error, [&] {
        CachedScorer& scorer = *(CachedScorer*)self->context;
        if (str_count != 1) throw std::logic_error("Only str_count == 1 supported");

        visit(*str, [&](auto s) {
            scorer.normalized_distance(result, scorer.result_count(), s, score_cutoff);
        });
    });
}

template <typename CachedScorer, typename T, typename... Args>
static inline RF_ScorerFunc get_MultiScorerContext(int64_t str_count, const RF_String* strings, Args... args)
{
    std::unique_ptr<CachedScorer> scorer(new CachedScorer(str_count, args...));
    for (int64_t i = 0; i < str_count; ++i)
        visit(strings[i], [&](auto s) {
            scorer->insert(s);
        });

    RF_ScorerFunc context;
    context.context = (void*)scorer.release();
    context.release_context = scorer_release<CachedScorer>;
    return context;
}

template <typename CachedScorer, typename T, typename... Args>
static inline RF_ScorerFunc get_MultiScorerContext_similarity(int64_t str_count, const RF_String* strings,
                                                              Args... args)
{
    RF_ScorerFunc context = get_MultiScorerContext<CachedScorer, T>(str_count, strings, args...);
    assign_callback(context, multi_similarity_func_wrapper<CachedScorer, T>);
    return context;
}

template <typename CachedScorer, typename T, typename... Args>
static inline RF_ScorerFunc get_MultiScorerContext_distance(int64_t str_count, const RF_String* strings,
                                                            Args... args)
{
    RF_ScorerFunc context = get_MultiScorerContext<CachedScorer, T>(str_count, strings, args...);
    assign_callback(context, multi_distance_func_wrapper<CachedScorer, T>);
    return context;
}

template <typename CachedScorer, typename T, typename... Args>
static inline RF_ScorerFunc
get_MultiScorerContext_normalized_similarity(int64_t str_count, const RF_String* strings, Args... args)
{
    RF_ScorerFunc context = get_MultiScorerContext<CachedScorer, T>(str_count, strings, args...);
    assign_callback(context, multi_normalized_similarity_func_wrapper<CachedScorer, T>);
    return context;
}

template <typename CachedScorer, typename T, typename... Args>
static inline RF_ScorerFunc get_MultiScorerContext_normalized_distance(int64_t str_count,
                                                                       const RF_String* strings, Args... args)
{
    RF_ScorerFunc context = get_MultiScorerContext<CachedScorer, T>(str_count, strings, args...);
    assign_callback(context, multi_normalized_distance_func_wrapper<CachedScorer, T>);
    return context;
}

template <template <int> class CachedScorer, typename T, typename... Args>
static inline bool multi_similarity_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                         const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        int64_t length = 0;
        for (int64_t i = 0; i < str_count; ++i)
            length = std::max(length, strings[i].length);

        if (length <= 8)
            *self = get_MultiScorerContext_similarity<CachedScorer<8>, T>(str_count, strings, args...);
        else if (length <= 16)
            *self = get_MultiScorerContext_similarity<CachedScorer<16>, T>(str_count, strings, args...);
        else if (length <= 32)
            *self = get_MultiScorerContext_similarity<CachedScorer<32>, T>(str_count, strings, args...);
        else if (length <= 64)
            *self = get_MultiScorerContext_similarity<CachedScorer<64>, T>(str_count, strings, args...);
        else
            throw std::runtime_error("invalid string length");
    });
}

template <template <int> class CachedScorer, typename T, typename... Args>
static inline bool multi_distance_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                       const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        int64_t length = 0;
        for (int64_t i = 0; i < str_count; ++i)
            length = std::max(length, strings[i].length);

        if (length <= 8)
            *self = get_MultiScorerContext_distance<CachedScorer<8>, T>(str_count, strings, args...);
        else if (length <= 16)
            *self = get_MultiScorerContext_distance<CachedScorer<16>, T>(str_count, strings, args...);
        else if (length <= 32)
            *self = get_MultiScorerContext_distance<CachedScorer<32>, T>(str_count, strings, args...);
        else if (length <= 64)
            *self = get_MultiScorerContext_distance<CachedScorer<64>, T>(str_count, strings, args...);
        else
            throw std::runtime_error("invalid string length");
    });
}

template <template <int> class CachedScorer, typename T, typename... Args>
static inline bool multi_normalized_similarity_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                                    const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        int64_t length = 0;
        for (int64_t i = 0; i < str_count; ++i)
            length = std::max(length, strings[i].length);

        if (length <= 8)
            *self =
                get_MultiScorerContext_normalized_similarity<CachedScorer<8>, T>(str_count, strings, args...);
        else if (length <= 16)
            *self = get_MultiScorerContext_normalized_similarity<CachedScorer<16>, T>(str_count, strings,
                                                                                      args...);
        else if (length <= 32)
            *self = get_MultiScorerContext_normalized_similarity<CachedScorer<32>, T>(str_count, strings,
                                                                                      args...);
        else if (length <= 64)
            *self = get_MultiScorerContext_normalized_similarity<CachedScorer<64>, T>(str_count, strings,
                                                                                      args...);
        else
            throw std::runtime_error("invalid string length");
    });
}

template <template <int> class CachedScorer, typename T, typename... Args>
static inline bool multi_normalized_distance_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                                  const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        int64_t length = 0;
        for (int64_t i = 0; i < str_count; ++i)
            length = std::max(length, strings[i].length);

        if (length <= 8)
            *self =
                get_MultiScorerContext_normalized_distance<CachedScorer<8>, T>(str_count, strings, args...);
        else if (length <= 16)
            *self =
                get_MultiScorerContext_normalized_distance<CachedScorer<16>, T>(str_count, strings, args...);
        else if (length <= 32)
            *self =
                get_MultiScorerContext_normalized_distance<CachedScorer<32>, T>(str_count, strings, args...);
        else if (length <= 64)
            *self =
                get_MultiScorerContext_normalized_distance<CachedScorer<64>, T>(str_count, strings, args...);
        else
            throw std::runtime_error("invalid string length");
    });
}

/* longest string passed to a multi string scorer */
static inline int64_t multi_string_longest_len(int64_t str_count, const RF_String* strings)
{
    int64_t length = 0;
    for (int64_t i = 0; i < str_count; ++i)
        length = std::max(length, strings[i].length);
    return length;
}

/* scorers for strings of any length. Some of them have to know the longest string when they are created */
template <typename CachedScorer, typename... Args>
static inline CachedScorer* new_multi_long_scorer(std::true_type, int64_t str_count, const RF_String* strings,
                                                  Args... args)
{
    return new CachedScorer(static_cast<size_t>(str_count),
                            static_cast<size_t>(multi_string_longest_len(str_count, strings)), args...);
}

template <typename CachedScorer, typename... Args>
static inline CachedScorer* new_multi_long_scorer(std::false_type, int64_t str_count, const RF_String*,
                                                  Args... args)
{
    return new CachedScorer(static_cast<size_t>(str_count), args...);
}

template <typename CachedScorer, typename T, typename... Args>
static inline RF_ScorerFunc get_MultiLongScorerContext(int64_t str_count, const RF_String* strings,
                                                       Args... args)
{
    std::unique_ptr<CachedScorer> scorer(new_multi_long_scorer<CachedScorer>(
        std::is_constructible<CachedScorer, size_t, size_t, Args...>{}, str_count, strings, args...));
    for (int64_t i = 0; i < str_count; ++i)
        visit(strings[i], [&](auto s) {
            scorer->insert(s);
        });

    RF_ScorerFunc context;
    context.context = (void*)scorer.release();
    context.release_context = scorer_release<CachedScorer>;
    return context;
}

template <typename CachedScorer, typename T, typename... Args>
static inline bool multi_long_distance_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                            const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        *self = get_MultiLongScorerContext<CachedScorer, T>(str_count, strings, args...);
        assign_callback(*self, multi_distance_func_wrapper<CachedScorer, T>);
    });
}

template <typename CachedScorer, typename T, typename... Args>
static inline bool multi_long_similarity_init(RF_ScorerFunc* self, RF_Error* error, int64_t str_count,
                                              const RF_String* strings, Args... args)
{
    return PyExceptionHandler(error, [&] {
        *self = get_MultiLongScorerContext<CachedScorer, T>(str_count, strings, args...);
        assign_callback(*self, multi_similarity_func_wrapper<CachedScorer, T>);
    });
}

template <typename CachedScorer, typename T, typename... Args>
static inline bool multi_long_normalized_distance_init(RF_ScorerFunc* self, RF_Error* error,
                                                       int64_t str_count, const RF_String* strings,
                                                       Args... args)
{
    return PyExceptionHandler(error, [&] {
        *self = get_MultiLongScorerContext<CachedScorer, T>(str_count, strings, args...);
        assign_callback(*self, multi_normalized_distance_func_wrapper<CachedScorer, T>);
    });
}

template <typename CachedScorer, typename T, typename... Args>
static inline bool multi_long_normalized_similarity_init(RF_ScorerFunc* self, RF_Error* error,
                                                         int64_t str_count, const RF_String* strings,
                                                         Args... args)
{
    return PyExceptionHandler(error, [&] {
        *self = get_MultiLongScorerContext<CachedScorer, T>(str_count, strings, args...);
        assign_callback(*self, multi_normalized_similarity_func_wrapper<CachedScorer, T>);
    });
}

static inline PyObject* opcodes_apply(const rf::Opcodes& ops, const RF_String& str1, const RF_String& str2)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        auto proc_str = ops.apply<std::vector<uint32_t>>(s1, s2);
        return PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, proc_str.data(), (Py_ssize_t)proc_str.size());
    });
}

static inline PyObject* editops_apply(const rf::Editops& ops, const RF_String& str1, const RF_String& str2)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        auto proc_str = ops.apply<std::vector<uint32_t>>(s1, s2);
        return PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, proc_str.data(), (Py_ssize_t)proc_str.size());
    });
}

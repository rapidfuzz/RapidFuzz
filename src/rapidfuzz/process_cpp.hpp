#pragma once
#include <chrono>
#include "cpp_common.hpp"
#include "rapidfuzz.h"
#include "thread_pool.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#endif
using namespace std::chrono_literals;

struct RF_ScorerWrapper {
    RF_ScorerFunc scorer_func;

    RF_ScorerWrapper() : scorer_func({nullptr, {nullptr}, nullptr})
    {}
    explicit RF_ScorerWrapper(RF_ScorerFunc scorer_func_) : scorer_func(scorer_func_)
    {}

    RF_ScorerWrapper(const RF_ScorerWrapper&) = delete;
    RF_ScorerWrapper& operator=(const RF_ScorerWrapper&) = delete;

    RF_ScorerWrapper(RF_ScorerWrapper&& other) : scorer_func(other.scorer_func)
    {
        other.scorer_func = {nullptr, {nullptr}, nullptr};
    }

    RF_ScorerWrapper& operator=(RF_ScorerWrapper&& other)
    {
        if (&other != this) {
            if (scorer_func.release_context) {
                scorer_func.release_context(scorer_func.context);
            }

            scorer_func = other.scorer_func;
            other.scorer_func = {nullptr, {nullptr}, nullptr};
        }
        return *this;
    };

    ~RF_ScorerWrapper()
    {
        if (scorer_func.release_context) {
            scorer_func.release_context(scorer_func.context);
        }
    }

    void call(const RF_String* str, double score_cutoff, double score_hint, double* result) const
    {
        RF_Error error;
        ThrowIfFailed(scorer_func.call.f64(&scorer_func, str, 1, score_cutoff, score_hint, result, &error),
                      error);
    }

    void call(const RF_String* str, int64_t score_cutoff, int64_t score_hint, int64_t* result) const
    {
        RF_Error error;
        ThrowIfFailed(scorer_func.call.i64(&scorer_func, str, 1, score_cutoff, score_hint, result, &error),
                      error);
    }

    void call(const RF_String* str, size_t score_cutoff, size_t score_hint, size_t* result) const
    {
        RF_Error error;
        ThrowIfFailed(scorer_func.call.sizet(&scorer_func, str, 1, score_cutoff, score_hint, result, &error),
                      error);
    }
};

struct RF_UncachedScorerWrapper {
    RF_UncachedScorerFunc scorer_func;

    explicit RF_UncachedScorerWrapper(RF_UncachedScorerFunc scorer_func_) : scorer_func(scorer_func_)
    {}

    RF_UncachedScorerWrapper(const RF_UncachedScorerWrapper&) = delete;
    RF_UncachedScorerWrapper& operator=(const RF_UncachedScorerWrapper&) = delete;

    RF_UncachedScorerWrapper(RF_UncachedScorerWrapper&& other) : scorer_func(other.scorer_func)
    {}

    RF_UncachedScorerWrapper& operator=(RF_UncachedScorerWrapper&& other)
    {
        if (&other != this) scorer_func = other.scorer_func;

        return *this;
    };

    void call(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs, double score_cutoff,
              double score_hint, double* result) const
    {
        RF_Error error;
        ThrowIfFailed(scorer_func.f64(str1, str2, kwargs, score_cutoff, score_hint, result, &error), error);
    }

    void call(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs, int64_t score_cutoff,
              int64_t score_hint, int64_t* result) const
    {
        RF_Error error;
        ThrowIfFailed(scorer_func.i64(str1, str2, kwargs, score_cutoff, score_hint, result, &error), error);
    }

    void call(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs, size_t score_cutoff,
              size_t score_hint, size_t* result) const
    {
        RF_Error error;
        ThrowIfFailed(scorer_func.sizet(str1, str2, kwargs, score_cutoff, score_hint, result, &error), error);
    }
};

template <typename T>
bool is_lowest_score_worst(const RF_ScorerFlags* scorer_flags)
{
    if (std::is_same<T, double>::value) {
        return scorer_flags->optimal_score.f64 > scorer_flags->worst_score.f64;
    }
    else if (std::is_same<T, size_t>::value) {
        return scorer_flags->optimal_score.sizet > scorer_flags->worst_score.sizet;
    }
    else {
        return scorer_flags->optimal_score.i64 > scorer_flags->worst_score.i64;
    }
}

int64_t any_round(double score)
{
    return std::llround(score);
}

int64_t any_round(int64_t score)
{
    return score;
}

size_t any_round(size_t score)
{
    return score;
}

enum class MatrixType {
    UNDEFINED,
    FLOAT32,
    FLOAT64,
    INT8,
    INT16,
    INT32,
    INT64,
    UINT8,
    UINT16,
    UINT32,
    UINT64,
};

static inline void* matrix_alloc(size_t bytes)
{
    bytes = std::max<size_t>(bytes, 1);
    void* ptr = malloc(bytes);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr size_t min_huge_bytes = size_t(1) << 22;
    constexpr uintptr_t page_size = 4096;
    if (ptr != nullptr && bytes >= min_huge_bytes) {
        uintptr_t offset = (page_size - reinterpret_cast<uintptr_t>(ptr) % page_size) % page_size;
        madvise(static_cast<char*>(ptr) + offset, bytes - offset, MADV_HUGEPAGE);
    }
#endif
    return ptr;
}

struct Matrix {
    MatrixType m_dtype;
    size_t m_rows;
    size_t m_cols;
    void* m_matrix;
    bool m_owned = true; /* false for the memory of a buffer provided by the user */

    Matrix() : m_dtype(MatrixType::FLOAT32), m_rows(0), m_cols(0), m_matrix(nullptr)
    {}

    /* matrix stored in the memory of the user, which has to hold rows * cols elements and is not freed */
    Matrix(MatrixType dtype, size_t rows, size_t cols, void* data)
        : m_dtype(dtype), m_rows(rows), m_cols(cols), m_matrix(data), m_owned(false)
    {}

    Matrix(MatrixType dtype, size_t rows, size_t cols) : m_dtype(dtype), m_rows(rows), m_cols(cols)
    {
        if (m_cols != 0 && m_rows > static_cast<size_t>(PY_SSIZE_T_MAX) / get_dtype_size() / m_cols)
            throw std::bad_alloc();

        m_matrix = matrix_alloc(get_dtype_size() * m_rows * m_cols);
        if (m_matrix == nullptr) throw std::bad_alloc();
    }

    Matrix(const Matrix& other) : m_dtype(other.m_dtype), m_rows(other.m_rows), m_cols(other.m_cols)
    {
        m_matrix = matrix_alloc(get_dtype_size() * m_rows * m_cols);
        if (m_matrix == nullptr) throw std::bad_alloc();

        memcpy(m_matrix, other.m_matrix, get_dtype_size() * m_rows * m_cols);
    }

    Matrix(Matrix&& other) noexcept : m_dtype(MatrixType::FLOAT32), m_rows(0), m_cols(0), m_matrix(nullptr)
    {
        other.swap(*this);
    }

    Matrix& operator=(Matrix other)
    {
        other.swap(*this);
        return *this;
    }

    void swap(Matrix& rhs) noexcept
    {
        using std::swap;
        swap(m_rows, rhs.m_rows);
        swap(m_cols, rhs.m_cols);
        swap(m_dtype, rhs.m_dtype);
        swap(m_matrix, rhs.m_matrix);
        swap(m_owned, rhs.m_owned);
    }

    ~Matrix()
    {
        if (m_owned) free(m_matrix);
    }

    int get_dtype_size()
    {
        switch (m_dtype) {
        case MatrixType::FLOAT32: return 4;
        case MatrixType::FLOAT64: return 8;
        case MatrixType::INT8: return 1;
        case MatrixType::INT16: return 2;
        case MatrixType::INT32: return 4;
        case MatrixType::INT64: return 8;
        case MatrixType::UINT8: return 1;
        case MatrixType::UINT16: return 2;
        case MatrixType::UINT32: return 4;
        case MatrixType::UINT64: return 8;
        default: throw std::invalid_argument("invalid dtype");
        }
    }

    const char* get_format()
    {
        switch (m_dtype) {
        case MatrixType::FLOAT32: return "f";
        case MatrixType::FLOAT64: return "d";
        case MatrixType::INT8: return "b";
        case MatrixType::INT16: return "h";
        case MatrixType::INT32: return sizeof(long) == 4 ? "l" : "i";
        case MatrixType::INT64: return sizeof(long) == 8 ? "l" : "q";
        case MatrixType::UINT8: return "B";
        case MatrixType::UINT16: return "H";
        case MatrixType::UINT32: return sizeof(long) == 4 ? "L" : "I";
        case MatrixType::UINT64: return sizeof(long) == 8 ? "L" : "Q";
        default: throw std::invalid_argument("invalid dtype");
        }
    }

    template <typename T>
    void set(size_t row, size_t col, T score)
    {
        void* data = (char*)m_matrix + get_dtype_size() * (row * m_cols + col);
        switch (m_dtype) {
        case MatrixType::FLOAT32: *((float*)data) = (float)score; break;
        case MatrixType::FLOAT64: *((double*)data) = (double)score; break;
        case MatrixType::INT8: *((int8_t*)data) = (int8_t)any_round(score); break;
        case MatrixType::INT16: *((int16_t*)data) = (int16_t)any_round(score); break;
        case MatrixType::INT32: *((int32_t*)data) = (int32_t)any_round(score); break;
        case MatrixType::INT64: *((int64_t*)data) = any_round(score); break;
        case MatrixType::UINT8: *((uint8_t*)data) = (uint8_t)any_round(score); break;
        case MatrixType::UINT16: *((uint16_t*)data) = (uint16_t)any_round(score); break;
        case MatrixType::UINT32: *((uint32_t*)data) = (uint32_t)any_round(score); break;
        case MatrixType::UINT64: *((uint64_t*)data) = (uint64_t)any_round(score); break;
        default: assert(false); break;
        }
    }
};

bool KeyboardInterruptOccured(PyThreadState*& save)
{
    PyEval_RestoreThread(save);
    bool res = PyErr_CheckSignals() != 0;
    save = PyEval_SaveThread();
    return res;
}

static inline int resolve_workers(int workers)
{
    /* cached, since hardware_concurrency reads system files on some platforms */
    static const int cores = std::max(static_cast<int>(std::thread::hardware_concurrency()), 1);
    if (workers < 0 || workers > cores) return cores;
    return std::max(workers, 1);
}

template <typename Func>
void run_parallel(int workers, int64_t rows, int64_t step_size, Func&& func)
{
    PyThreadState* save = PyEval_SaveThread();

    auto run_serial = [&]() {
        /* re-acquiring the GIL can block for a full switch interval when another thread is busy, so
         * (like in the parallel branch) KeyboardInterrupt is only checked once a second */
        auto last_check = std::chrono::steady_clock::now() - 1s;
        for (int64_t row = 0; row < rows; row += step_size) {
            auto now = std::chrono::steady_clock::now();
            if (now - last_check >= 1s) {
                last_check = now;
                if (KeyboardInterruptOccured(save)) {
                    PyEval_RestoreThread(save);
                    throw std::runtime_error("");
                }
            }

            try {
                func(row, std::min(row + step_size, rows));
            }
            catch (...) {
                PyEval_RestoreThread(save);
                throw;
            }
        }

        PyEval_RestoreThread(save);
    };

    int64_t step_count = (rows + step_size - 1) / step_size;
    workers = static_cast<int>(std::min<int64_t>(resolve_workers(workers), step_count));

    /* for these cases spawning threads causes too much overhead to be worth it */
    if (workers <= 1) {
        run_serial();
        return;
    }

    /* the calling thread works as well, so workers - 1 threads of the pool help. Threads that fail to start
     * (e.g. in restricted containers or because of resource limits) only reduce the parallelism */
    size_t wanted_helpers = static_cast<size_t>(workers - 1);
    SharedThreadPool::Lease pool = SharedThreadPool::acquire();
    size_t helpers = pool ? std::min(pool.get()->reserve(wanted_helpers), wanted_helpers) : 0;

    ParallelLoopJob<Func> job(func, rows, step_size, step_count);
    if (helpers) pool.get()->submit(job, helpers);

    /* checking for KeyboardInterrupt requires the GIL, so it is only done once a second */
    bool interrupted = false;
    auto last_check = std::chrono::steady_clock::now();
    auto check_interrupt = [&] {
        auto now = std::chrono::steady_clock::now();
        if (now - last_check < 1s) return false;
        last_check = now;
        interrupted = interrupted || KeyboardInterruptOccured(save);
        return interrupted;
    };

    job.run(check_interrupt);

    if (helpers) {
        /* helpers that did not start yet are not needed anymore */
        pool.get()->retire(job);
        while (!pool.get()->wait_for(job, 1s)) {
            if (check_interrupt()) job.cancelled.store(true, std::memory_order_relaxed);
        }
    }

    PyEval_RestoreThread(save);
    if (interrupted) throw std::runtime_error("");

    if (job.exception) std::rethrow_exception(job.exception);
}

/* job running work(stop) once on every thread. stop() returns true once the work should be aborted, because
 * another thread failed or the user interrupted the program */
template <typename Work>
struct ParallelWorkJob final : ThreadPool::Job {
    Work& work_fn;
    std::atomic<bool> cancelled{false};
    std::exception_ptr exception = nullptr;
    std::atomic<int> exceptions_occurred{0};

    explicit ParallelWorkJob(Work& work_fn_) : work_fn(work_fn_)
    {}

    /* after_step returns true to cancel the work of all threads. It is called whenever stop is called */
    template <typename AfterStep>
    void run(AfterStep&& after_step) noexcept
    {
        auto stop = [&] {
            if (after_step()) cancelled.store(true, std::memory_order_relaxed);
            return cancelled.load(std::memory_order_relaxed);
        };

        try {
            work_fn(stop);
        }
        catch (...) {
            cancelled.store(true, std::memory_order_relaxed);
            /* only store first exception */
            if (exceptions_occurred.fetch_add(1) == 0) exception = std::current_exception();
        }
    }

    void work() noexcept override
    {
        run([] {
            return false;
        });
    }
};

/**
 * @brief calls work(stop) once on each of up to workers threads, which share the work through atomics
 *
 * Like run_parallel the GIL is released and KeyboardInterrupt is only checked once a second. work has to
 * call stop() regularly and return when it returns true. It must not rely on a certain number of threads
 * taking part, since threads that fail to start only reduce the parallelism.
 */
template <typename Work>
void run_threads(int workers, Work&& work)
{
    PyThreadState* save = PyEval_SaveThread();
    workers = resolve_workers(workers);

    if (workers <= 1) {
        auto last_check = std::chrono::steady_clock::now() - 1s;
        bool interrupted = false;
        unsigned calls = 0;
        auto stop = [&] {
            if (interrupted) return true;
            /* work calls stop often, which should not cost a clock read each time */
            if ((++calls & 7u) != 0) return false;
            auto now = std::chrono::steady_clock::now();
            if (now - last_check >= 1s) {
                last_check = now;
                interrupted = KeyboardInterruptOccured(save);
            }
            return interrupted;
        };

        try {
            work(stop);
        }
        catch (...) {
            PyEval_RestoreThread(save);
            throw;
        }
        PyEval_RestoreThread(save);
        if (interrupted) throw std::runtime_error("");
        return;
    }

    size_t wanted_helpers = static_cast<size_t>(workers - 1);
    SharedThreadPool::Lease pool = SharedThreadPool::acquire();
    size_t helpers = pool ? std::min(pool.get()->reserve(wanted_helpers), wanted_helpers) : 0;

    ParallelWorkJob<std::remove_reference_t<Work>> job(work);
    if (helpers) pool.get()->submit(job, helpers);

    bool interrupted = false;
    auto last_check = std::chrono::steady_clock::now();
    auto check_interrupt = [&] {
        auto now = std::chrono::steady_clock::now();
        if (now - last_check < 1s) return false;
        last_check = now;
        interrupted = interrupted || KeyboardInterruptOccured(save);
        return interrupted;
    };

    /* work calls stop often, which should not cost a clock read each time */
    unsigned calls = 0;
    job.run([&] {
        return (++calls & 15u) == 0 ? check_interrupt() : interrupted;
    });

    if (helpers) {
        /* helpers that did not start yet are not needed anymore */
        pool.get()->retire(job);
        while (!pool.get()->wait_for(job, 1s)) {
            if (check_interrupt()) job.cancelled.store(true, std::memory_order_relaxed);
        }
    }

    PyEval_RestoreThread(save);
    if (interrupted) throw std::runtime_error("");

    if (job.exception) std::rethrow_exception(job.exception);
}

/**
 * @brief number of threads worth using to preprocess count strings
 *
 * Handing work to the thread pool costs around 10us. Below a few hundred strings per thread this
 * does not pay off, since the single threaded path also processes the strings while they are cached
 */
static inline int preprocess_worker_count(int workers, int64_t count)
{
    constexpr int64_t min_strings_per_worker = 512;

    workers = resolve_workers(workers);
    if (workers == 1) return 1;

    int64_t max_workers = count / min_strings_per_worker;
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(workers, max_workers)));
}

/**
 * @brief runs a GIL free processor on the elements strings[pending[i]] in parallel
 *
 * The elements in pending have to be borrowed views (e.g. into Python strings) and are
 * replaced with the owned preprocessed strings. workers should come from preprocess_worker_count.
 * With a single worker preprocessing directly while converting the strings is faster, since the
 * string data is still cached then.
 */
static inline void preprocess_raw_parallel(RF_PreprocessRaw preprocess_raw,
                                           std::vector<RF_StringWrapper>& strings,
                                           const std::vector<int64_t>& pending, int workers)
{
    int64_t count = static_cast<int64_t>(pending.size());
    if (count == 0) return;

    /* the single threaded path reacquires the GIL to check for interrupts between steps */
    int64_t step_size = (workers == 0 || workers == 1) ? 4096 : 256;

    run_parallel(workers, count, step_size, [&](int64_t i, int64_t end) {
        for (; i < end; ++i) {
            RF_String& str = strings[static_cast<size_t>(pending[static_cast<size_t>(i)])].string;
            RF_String proc_str;
            if (!preprocess_raw(&str, &proc_str)) throw std::bad_alloc();

            if (str.release_context) str.release_context(str.context);
            str = proc_str;
        }
    });
}

/*
 * cdist kernel: the rows are grouped into blocks with one scorer each. Every thread takes a block, creates
 * its scorer and compares it with the columns. Threads finding no unclaimed block help with the columns of
 * blocks still in progress.
 */

/* minimum strings per block of a multi string scorer (rounded to whole simd vectors) */
static constexpr int64_t cdist_min_block_size = 32;

/* strings without simd support are ordered by their length in multiples of this */
static constexpr int64_t cdist_single_len_step = 64;

/* largest number of columns for which cdist caches the choices instead of the queries (see cdist_impl) */
static constexpr int64_t cdist_transpose_max_cols = 32;

/* number of None elements in a block */
static constexpr int64_t cdist_none_block_size = 32;
/* minimum number of matrix elements in a task. Single threaded this is the amount of work between two
 * checks for KeyboardInterrupt. With multiple threads tasks are kept small, since they can differ a lot
 * in their cost (e.g. rows in the upper triangle of a self comparison) */
static constexpr int64_t cdist_min_task_elements_serial = 16384;
static constexpr int64_t cdist_min_task_elements_parallel = 1024;
/* time a thread aims to spend per claim of columns */
static constexpr std::chrono::microseconds cdist_claim_time{20};
/* upper bound for the time of a claim (except single columns), also the interval between interrupt checks */
static constexpr std::chrono::microseconds cdist_max_claim_time{200};
/* minimum columns per claim, so threads rarely share cache lines of the output (unless it exceeds
 * cdist_max_claim_time) */
static constexpr int64_t cdist_min_claim_columns = 256;

template <typename OutT, typename T>
static inline void cdist_store(OutT* dst, T score)
{
    if constexpr (std::is_floating_point_v<OutT>)
        *dst = static_cast<OutT>(score);
    else
        *dst = static_cast<OutT>(any_round(score));
}

template <typename Func>
static inline void visit_matrix_data(Matrix& matrix, Func&& f)
{
    void* data = matrix.m_matrix;
    switch (matrix.m_dtype) {
    case MatrixType::FLOAT32: return f(static_cast<float*>(data));
    case MatrixType::FLOAT64: return f(static_cast<double*>(data));
    case MatrixType::INT8: return f(static_cast<int8_t*>(data));
    case MatrixType::INT16: return f(static_cast<int16_t*>(data));
    case MatrixType::INT32: return f(static_cast<int32_t*>(data));
    case MatrixType::INT64: return f(static_cast<int64_t*>(data));
    case MatrixType::UINT8: return f(static_cast<uint8_t*>(data));
    case MatrixType::UINT16: return f(static_cast<uint16_t*>(data));
    case MatrixType::UINT32: return f(static_cast<uint32_t*>(data));
    case MatrixType::UINT64: return f(static_cast<uint64_t*>(data));
    default: throw std::invalid_argument("invalid dtype");
    }
}

struct CdistBlock {
    int64_t begin; /* range of the block in CdistBlocks::order */
    int64_t end;
    bool none; /* block of None elements, which are only assigned the worst score */
};

struct CdistBlocks {
    std::vector<int64_t> order; /* indices of the strings sorted by block */
    std::vector<CdistBlock> blocks;
    int64_t none_count = 0; /* None elements are placed at the start of order */
    int64_t batch_size = 1; /* results of a scorer are written for multiples of this */
};

static inline int64_t cdist_longest_len(const std::vector<RF_StringWrapper>& strings)
{
    int64_t longest = 0;
    for (const auto& str : strings)
        if (!str.is_none()) longest = std::max(longest, str.string.length);
    return longest;
}

/**
 * @brief groups strings into blocks, which share a scorer
 *
 * order: None elements, then the other strings from the longest to the shortest (lengths above
 * multi_string_max_len are only compared in steps of cdist_single_len_step). Similar lengths per block fill
 * the vectors and let the scorers skip more choices which can not reach the score_cutoff. The scorer decides
 * which implementation it uses for a block, so it is only asked how many strings of a block it wants to get
 * at once (RF_MultiStringInfo::multi_count). The remaining strings get a block each.
 */
static inline CdistBlocks cdist_build_blocks(const std::vector<RF_StringWrapper>& strings,
                                             const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs,
                                             const RF_InitHints& hints)
{
    const bool multi = (scorer_flags->flags & RF_SCORER_FLAG_MULTI_STRING_INIT) &&
                       scorer_flags->multi_string.max_batch > 0 && scorer_flags->multi_string.multi_count;
    const int64_t batch = multi ? scorer_flags->multi_string.max_batch : 1;
    const int64_t block_size = batch * std::max<int64_t>(1, cdist_min_block_size / batch);

    CdistBlocks res;
    res.batch_size = batch;

    /* sort key: None first, then by length descending */
    auto len_key = [&](int64_t i) -> int64_t {
        const RF_StringWrapper& str = strings[static_cast<size_t>(i)];
        if (str.is_none()) return -1;
        int64_t len = str.string.length;
        return len <= multi_string_max_len ? len : multi_string_max_len + len / cdist_single_len_step;
    };

    size_t n = strings.size();
    std::vector<int64_t> key(n);
    res.order.resize(n);
    for (size_t i = 0; i < n; ++i) {
        res.order[i] = static_cast<int64_t>(i);
        key[i] = len_key(static_cast<int64_t>(i));
        if (key[i] < 0) res.none_count++;
    }
    std::stable_sort(res.order.begin(), res.order.end(), [&](int64_t a, int64_t b) {
        int64_t key_a = key[static_cast<size_t>(a)];
        int64_t key_b = key[static_cast<size_t>(b)];
        if (key_a < 0 || key_b < 0) return key_a < 0 && key_b >= 0;
        return key_a > key_b;
    });

    for (int64_t b = 0; b < res.none_count; b += cdist_none_block_size)
        res.blocks.push_back({b, std::min(b + cdist_none_block_size, res.none_count), true});

    int64_t total = static_cast<int64_t>(n);
    for (int64_t b = res.none_count; b < total; b += block_size) {
        int64_t end = std::min(b + block_size, total);
        int64_t grouped = 0;
        /* a single string is always scored one at a time */
        if (multi && end - b > 1) {
            /* lengths above multi_string_max_len are only sorted roughly */
            int64_t longest_len = 0;
            for (int64_t i = b; i < end; ++i)
                longest_len = std::max(longest_len,
                                       strings[static_cast<size_t>(res.order[static_cast<size_t>(i)])].string.length);
            grouped = scorer_flags->multi_string.multi_count(kwargs, end - b, longest_len, &hints);
            grouped = std::max<int64_t>(0, std::min(grouped, end - b));
        }
        if (grouped > 1) res.blocks.push_back({b, b + grouped, false});
        else grouped = 0;
        for (int64_t i = b + grouped; i < end; ++i)
            res.blocks.push_back({i, i + 1, false});
    }

    return res;
}

/* runs func on all tiles, where elements is the amount of matrix elements covered by all tiles */
template <typename Tile, typename Func>
static inline void cdist_run_tiles(int workers, const std::vector<Tile>& tiles, int64_t elements, Func&& func)
{
    int64_t tile_count = static_cast<int64_t>(tiles.size());
    if (tile_count == 0) return;

    /* group small tiles into one task */
    int64_t min_task_elements =
        (workers > 1) ? cdist_min_task_elements_parallel : cdist_min_task_elements_serial;
    int64_t elements_per_tile = std::max<int64_t>(elements / tile_count, 1);
    int64_t step = std::max<int64_t>(min_task_elements / elements_per_tile, 1);

    int64_t task_count = (tile_count + step - 1) / step;
    if (workers > 1 && task_count < workers) workers = static_cast<int>(task_count);

    run_parallel(workers, tile_count, step, [&](int64_t t, int64_t t_end) {
        for (; t < t_end; ++t)
            func(tiles[static_cast<size_t>(t)]);
    });
}

/* scorer for the strings of a block */
template <typename T>
struct CdistBlockScorer {
    RF_ScorerWrapper scorer_func;

    CdistBlockScorer(RF_Scorer* scorer, const RF_Kwargs* kwargs, const std::vector<RF_StringWrapper>& strings,
                     const int64_t* indices, int64_t count, const RF_InitHints& hints)
    {
        std::vector<RF_String> block_strings(static_cast<size_t>(count));
        for (int64_t k = 0; k < count; ++k)
            block_strings[static_cast<size_t>(k)] = strings[static_cast<size_t>(indices[k])].string;

        RF_ScorerFunc func;
        RF_Error error;
        ThrowIfFailed(
            InitScorerFuncTyped<T>(scorer, &func, kwargs, count, block_strings.data(), &hints, &error),
            error);
        scorer_func = RF_ScorerWrapper(func);
    }

    /* writes the scores of all strings in the block compared to str into scores */
    void score(const RF_String* str, T score_cutoff, T score_hint, T* scores) const
    {
        scorer_func.call(str, score_cutoff, score_hint, scores);
    }
};

enum CdistPhase : int {
    CDIST_UNCLAIMED, /* no thread works on the block */
    CDIST_BUILDING,  /* a thread creates the scorer of the block */
    CDIST_READY,     /* the scorer exists and columns of the block can be handed out */
    CDIST_FINISHED   /* all columns of the block were handed out */
};

/*
 * State of a block while threads compare it with the columns. The owner creates the scorer and hands out
 * columns through next_col, other threads can join while columns remain. The last thread leaving releases
 * the scorer, so at most one scorer per thread is alive.
 */
template <typename T>
struct CdistBlockState {
    std::atomic<int64_t> next_col{0}; /* first column which was not handed out yet */
    std::atomic<int> users{0};        /* threads using scorer. Zero once the block is done */
    std::atomic<int> phase{CDIST_UNCLAIMED};
    std::unique_ptr<CdistBlockScorer<T>> scorer;

    /* joins the threads using the scorer, unless the block is already done */
    bool join()
    {
        int u = users.load(std::memory_order_relaxed);
        while (u > 0)
            if (users.compare_exchange_weak(u, u + 1, std::memory_order_acq_rel, std::memory_order_relaxed))
                return true;
        return false;
    }

    void leave()
    {
        if (users.fetch_sub(1, std::memory_order_acq_rel) == 1) scorer.reset();
    }
};

/* tile size of the pass completing a symmetric matrix */
static constexpr int64_t cdist_mirror_tile = 64;
/* matrices with less elements complete the symmetric matrix on a single thread */
static constexpr int64_t cdist_mirror_min_parallel_elements = 512 * 512;

/* the tile [row_tile][col_tile] and its mirrored tile [col_tile][row_tile] */
struct CdistTilePair {
    int64_t row_tile;
    int64_t col_tile;
};

/**
 * @brief completes a symmetric matrix, where each pair was only written once
 *
 * The element [i][j] was written when pos[i] <= pos[j], otherwise [j][i]. Writing both directly
 * would require writing a different row for every element. Instead the matrix is processed in pairs of
 * tiles ([rows, cols] and [cols, rows]), which both stay in the cache.
 */
template <typename OutT>
static void cdist_mirror(OutT* out, int64_t n, const std::vector<int64_t>& pos, int workers)
{
    constexpr int64_t tile = cdist_mirror_tile;
    int64_t tile_count = (n + tile - 1) / tile;
    if (n * n < cdist_mirror_min_parallel_elements) workers = 1;

    /* pairs of tiles in the upper triangle (including the diagonal) */
    std::vector<CdistTilePair> tile_pairs;
    tile_pairs.reserve(static_cast<size_t>(tile_count * (tile_count + 1) / 2));
    for (int64_t r = 0; r < tile_count; ++r)
        for (int64_t c = r; c < tile_count; ++c)
            tile_pairs.push_back({r, c});

    cdist_run_tiles(workers, tile_pairs, n * n / 2, [&](const CdistTilePair& tile_pair) {
        int64_t row_begin = tile_pair.row_tile * tile;
        int64_t row_end = std::min(row_begin + tile, n);
        int64_t col_begin = tile_pair.col_tile * tile;
        int64_t col_end = std::min(col_begin + tile, n);

        for (int64_t i = row_begin; i < row_end; ++i) {
            int64_t pos_i = pos[static_cast<size_t>(i)];
            /* on the diagonal tile only the elements above the diagonal */
            for (int64_t j = std::max(col_begin, i + 1); j < col_end; ++j) {
                OutT* upper = out + i * n + j;
                OutT* lower = out + j * n + i;
                if (pos_i <= pos[static_cast<size_t>(j)])
                    *lower = *upper;
                else
                    *upper = *lower;
            }
        }
    });
}

/**
 * @brief compares the queries with the choices and passes all scores to sink
 *
 * blocks has to be built from the queries using cdist_build_blocks.
 * When choices is nullptr the queries are compared with themselves and every pair is only passed once
 * (the triangle at or above the diagonal in the position space of the blocks). This requires a symmetric
 * scorer. Columns are then passed as original indices as well.
 *
 * The sink receives:
 * - none_rows(rows, count, col_begin, col_end): rows of None queries. Over all calls the columns cover
 *   [0, cols) for each of these rows
 * - tile(rows, count, col_begin): the state for comparing the queries with the original indices rows with
 *   the columns starting at col_begin. The state provides:
 *   - T cutoff(): score_cutoff for the next scorer call
 *   - bool done(): skip the rest of the columns
 *   - add(col, scores, n): scores of the first n rows compared with col. n is smaller than count in the
 *     triangle, where the later rows are compared with col when their own column is reached
 *   - none_col(col): col is None (only without triangle)
 *   - finish(): called after the last column of the tile
 */
template <typename T, typename Sink>
static void cdist_kernel(const RF_Kwargs* kwargs, RF_Scorer* scorer,
                         const std::vector<RF_StringWrapper>& queries,
                         const std::vector<RF_StringWrapper>* choices, const CdistBlocks& blocks, int workers,
                         T score_hint, const RF_InitHints& hints, Sink& sink, int64_t min_claim = 1)
{
    const bool triangle = (choices == nullptr);
    int64_t rows = static_cast<int64_t>(queries.size());
    int64_t cols = triangle ? rows : static_cast<int64_t>(choices->size());
    if (rows == 0 || cols == 0) return;

    workers = resolve_workers(workers);
    const int64_t* order = blocks.order.data();
    const int64_t block_count = static_cast<int64_t>(blocks.blocks.size());

    std::vector<CdistBlockState<T>> states(static_cast<size_t>(block_count));
    for (int64_t b = 0; b < block_count; ++b) {
        const CdistBlock& block = blocks.blocks[static_cast<size_t>(b)];
        states[static_cast<size_t>(b)].next_col.store((triangle && !block.none) ? block.begin : 0,
                                                      std::memory_order_relaxed);
    }
    std::atomic<int64_t> next_block{0}; /* next block no thread works on yet */
    std::atomic<int64_t> first_open{0}; /* all blocks before are finished */

    /* compares the block b with the columns handed out by its state until no column is left. The thread has
     * to have joined the users of the scorer */
    auto run_block = [&](int64_t b, auto& stop) {
        CdistBlockState<T>& st = states[static_cast<size_t>(b)];
        const CdistBlock& block = blocks.blocks[static_cast<size_t>(b)];
        const int64_t* block_rows = order + block.begin;
        const int64_t count = block.end - block.begin;
        const CdistBlockScorer<T>& block_scorer = *st.scorer;

        /* columns per claim: scaled from the measured time of the last claim to take about claim_time */
        using Clock = std::chrono::steady_clock;
        const double claim_ns =
            std::chrono::duration<double, std::nano>(workers > 1 ? cdist_claim_time : cdist_max_claim_time)
                .count();
        const double max_claim_ns = std::chrono::duration<double, std::nano>(cdist_max_claim_time).count();
        int64_t step = 1;
        const int64_t step_floor = std::clamp<int64_t>(cols / (4 * workers), 1, std::max<int64_t>(min_claim, 1));
        Clock::time_point claim_start = Clock::now();
        /* the scorer writes results for multiples of the batch size */
        std::vector<T> scores(
            static_cast<size_t>((count + blocks.batch_size - 1) / blocks.batch_size * blocks.batch_size));

        int64_t begin = 0;
        int64_t end = 0;
        auto claim = [&] {
            int64_t first = st.next_col.fetch_add(step, std::memory_order_relaxed);
            if (first >= cols) {
                st.phase.store(CDIST_FINISHED, std::memory_order_release);
                return false;
            }
            begin = first;
            end = std::min(first + step, cols);
            return true;
        };

        bool claimed = !stop() && claim();
        while (claimed) {
            /* columns directly following each other are passed to the same tile */
            auto state = sink.tile(block_rows, count, begin);
            for (;;) {
                for (int64_t c = begin; c < end; ++c) {
                    if (state.done()) break;

                    if (triangle) {
                        /* None elements are placed first, so never in a string block's columns */
                        int64_t j = order[c];
                        block_scorer.score(&queries[static_cast<size_t>(j)].string, state.cutoff(),
                                           score_hint, scores.data());
                        state.add(j, scores.data(), std::min(block.end, c + 1) - block.begin);
                    }
                    else {
                        const RF_StringWrapper& choice = (*choices)[static_cast<size_t>(c)];
                        if (choice.is_none()) {
                            state.none_col(c);
                            continue;
                        }
                        block_scorer.score(&choice.string, state.cutoff(), score_hint, scores.data());
                        state.add(c, scores.data(), count);
                    }
                }

                /* grow slowly, since short claims are measured inaccurately */
                Clock::time_point claim_end = Clock::now();
                double elapsed_ns = std::chrono::duration<double, std::nano>(claim_end - claim_start).count();
                claim_start = claim_end;
                double ns_per_col = std::max(elapsed_ns, 1.0) / static_cast<double>(end - begin);
                int64_t min_step = std::clamp<int64_t>(static_cast<int64_t>(max_claim_ns / ns_per_col), 1,
                                                       cdist_min_claim_columns);
                step = std::clamp<int64_t>(static_cast<int64_t>(claim_ns / ns_per_col), min_step,
                                           std::max<int64_t>(step * 4, min_step));
                /* limited by time to keep interrupt checks frequent */
                int64_t floor_limit = static_cast<int64_t>(10 * max_claim_ns / ns_per_col);
                step = std::max(step, std::min(step_floor, floor_limit));

                int64_t previous_end = end;
                if (stop() || !claim()) {
                    claimed = false;
                    break;
                }
                /* another thread took the columns in between */
                if (begin != previous_end) break;
            }
            state.finish();
        }
    };

    auto work = [&](auto& stop) {
        /* take unclaimed blocks. Threads only help others when there is nothing left to claim */
        for (;;) {
            int64_t b = next_block.fetch_add(1, std::memory_order_relaxed);
            if (b >= block_count || stop()) break;

            CdistBlockState<T>& st = states[static_cast<size_t>(b)];
            const CdistBlock& block = blocks.blocks[static_cast<size_t>(b)];
            const int64_t* block_rows = order + block.begin;
            int64_t count = block.end - block.begin;

            if (block.none) {
                sink.none_rows(block_rows, count, 0, cols);
                st.phase.store(CDIST_FINISHED, std::memory_order_release);
                continue;
            }

            st.phase.store(CDIST_BUILDING, std::memory_order_relaxed);
            st.scorer =
                std::make_unique<CdistBlockScorer<T>>(scorer, kwargs, queries, block_rows, count, hints);
            st.users.store(1, std::memory_order_relaxed);
            st.phase.store(CDIST_READY, std::memory_order_release);
            run_block(b, stop);
            st.leave();
        }

        /* help with the blocks which are still in progress */
        for (;;) {
            if (stop()) return;

            bool helped = false;
            bool waiting = false;
            bool prefix_finished = true;
            int64_t end = std::min(next_block.load(std::memory_order_relaxed), block_count);
            for (int64_t b = first_open.load(std::memory_order_relaxed); b < end; ++b) {
                CdistBlockState<T>& st = states[static_cast<size_t>(b)];
                int phase = st.phase.load(std::memory_order_acquire);

                if (phase == CDIST_FINISHED) {
                    if (prefix_finished) {
                        int64_t expected = b;
                        first_open.compare_exchange_strong(expected, b + 1, std::memory_order_relaxed);
                    }
                    continue;
                }
                prefix_finished = false;

                if (phase != CDIST_READY) {
                    /* the owner is about to create the scorer */
                    waiting = true;
                    continue;
                }
                if (st.next_col.load(std::memory_order_relaxed) >= cols || !st.join()) continue;

                run_block(b, stop);
                st.leave();
                helped = true;
                if (stop()) return;
            }

            if (!helped) {
                if (!waiting) return;
                std::this_thread::yield();
            }
        }
    };

    run_threads(workers, work);
}

/* sink of cdist_kernel storing all scores in a matrix. The element of kernel row r and kernel column c is
 * stored at out[r * row_stride + c * col_stride], so a transposed matrix can be written directly */
template <typename OutT, typename T>
struct CdistMatrixSink {
    OutT* out;
    int64_t row_stride;
    int64_t col_stride;
    T score_cutoff;
    T score_multiplier;
    T worst; /* worst score already multiplied with score_multiplier */
    /* Write consecutive columns row by row to reduce cache misses.
     * Requires col_stride == 1 and ascending columns. */
    bool buffered;

    static constexpr int64_t buffer_columns = 64;

    void none_rows(const int64_t* rows, int64_t count, int64_t col_begin, int64_t col_end)
    {
        for (int64_t r = 0; r < count; ++r) {
            OutT* row = out + rows[r] * row_stride;
            for (int64_t col = col_begin; col < col_end; ++col)
                cdist_store(row + col * col_stride, worst);
        }
    }

    struct Tile {
        const CdistMatrixSink* sink;
        const int64_t* rows;
        int64_t count;
        std::vector<OutT> buffer; /* [row][column - first_col] */
        int64_t first_col = 0;
        int64_t filled = 0;

        Tile(const CdistMatrixSink* sink_, const int64_t* rows_, int64_t count_)
            : sink(sink_), rows(rows_), count(count_)
        {
            if (sink->buffered) buffer.resize(static_cast<size_t>(count * buffer_columns));
        }

        T cutoff() const
        {
            return sink->score_cutoff;
        }

        bool done() const
        {
            return false;
        }

        void add(int64_t col, const T* scores, int64_t n)
        {
            if (!sink->buffered) {
                OutT* dst = sink->out + col * sink->col_stride;
                for (int64_t r = 0; r < n; ++r)
                    cdist_store(dst + rows[r] * sink->row_stride, scores[r] * sink->score_multiplier);
                return;
            }

            if (filled == buffer_columns || (filled != 0 && col != first_col + filled)) flush();
            if (filled == 0) first_col = col;

            OutT* slot = buffer.data() + filled;
            for (int64_t r = 0; r < n; ++r)
                cdist_store(slot + r * buffer_columns, scores[r] * sink->score_multiplier);
            ++filled;
        }

        void none_col(int64_t col)
        {
            OutT* dst = sink->out + col * sink->col_stride;
            for (int64_t r = 0; r < count; ++r)
                cdist_store(dst + rows[r] * sink->row_stride, sink->worst);
        }

        void finish()
        {
            flush();
        }

    private:
        void flush()
        {
            if (filled == 0) return;
            for (int64_t r = 0; r < count; ++r)
                std::copy_n(buffer.data() + r * buffer_columns, filled,
                            sink->out + rows[r] * sink->row_stride + first_col);
            filled = 0;
        }
    };

    Tile tile(const int64_t* rows, int64_t count, int64_t) const
    {
        return Tile(this, rows, count);
    }
};

/* compares queries with choices, or with themselves when choices is nullptr (requires a symmetric scorer) */
template <typename T>
static Matrix cdist_impl(const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs, RF_Scorer* scorer,
                         const std::vector<RF_StringWrapper>& queries,
                         const std::vector<RF_StringWrapper>* choices, MatrixType dtype, int workers,
                         T score_cutoff, T score_hint, T score_multiplier, T worst_score, void* out)
{
    int64_t rows = static_cast<int64_t>(queries.size());
    int64_t cols = choices ? static_cast<int64_t>(choices->size()) : rows;
    Matrix matrix = out ? Matrix(dtype, static_cast<size_t>(rows), static_cast<size_t>(cols), out)
                        : Matrix(dtype, static_cast<size_t>(rows), static_cast<size_t>(cols));
    if (rows == 0 || cols == 0) return matrix;

    workers = resolve_workers(workers);

    /* Scorers without simd support cache each query, which is wasted when it meets only a few choices.
     * For narrow matrices cache the choices instead and write the (symmetric) result transposed. Wider
     * matrices gain nothing, and the strided writes get slow e.g. for memory mapped files. */
    bool transpose = choices && (scorer_flags->flags & RF_SCORER_FLAG_SYMMETRIC) &&
                     !(scorer_flags->flags & RF_SCORER_FLAG_MULTI_STRING_INIT) && rows >= 2 * cols &&
                     cols <= cdist_transpose_max_cols;
    const std::vector<RF_StringWrapper>& kernel_rows = transpose ? *choices : queries;
    const std::vector<RF_StringWrapper>* kernel_cols = transpose ? &queries : choices;

    RF_InitHints hints =
        make_init_hints<T>(score_cutoff, cdist_longest_len(kernel_cols ? *kernel_cols : kernel_rows));
    CdistBlocks blocks = cdist_build_blocks(kernel_rows, scorer_flags, kwargs, hints);
    visit_matrix_data(matrix, [&](auto* out) {
        using OutT = std::remove_pointer_t<decltype(out)>;
        CdistMatrixSink<OutT, T> sink{out,
                                      transpose ? 1 : cols,
                                      transpose ? cols : 1,
                                      score_cutoff,
                                      score_multiplier,
                                      worst_score * score_multiplier,
                                      !transpose && choices != nullptr};
        cdist_kernel<T>(kwargs, scorer, kernel_rows, kernel_cols, blocks, workers, score_hint, hints, sink);

        /* the triangle only wrote each pair once */
        if (!choices) {
            std::vector<int64_t> pos(static_cast<size_t>(rows));
            for (int64_t p = 0; p < rows; ++p)
                pos[static_cast<size_t>(blocks.order[static_cast<size_t>(p)])] = p;
            cdist_mirror(out, rows, pos, workers);
        }
    });

    return matrix;
}

/* a match of a query in TopKSink */
template <typename T>
struct TopKEntry {
    T score;
    int64_t index;
};

/**
 * @brief sink of cdist_kernel keeping the k best matches of each query
 *
 * Matches are ordered by score and then by index, so the result does not depend on the order in which the
 * tiles are processed. Each tile keeps its own top k for its rows and merges them into the result when it is
 * finished. When the columns are split into multiple tiles, the tiles share the score of the k-th match of
 * each row: k matches with at least this score exist, so it is a valid score_cutoff for all other tiles.
 */
template <typename T, typename ScoreT>
struct TopKSink {
    int64_t k;
    T score_cutoff;
    T optimal_score;
    bool higher_is_better;
    bool exclude_self; /* skip the column with the same index as the query */
    /* added to the columns of the kernel, when the choices are passed in multiple chunks */
    int64_t col_offset = 0;

    ScoreT* scores;             /* rows x k, sorted best first. Represents every value of T exactly */
    int64_t* indices;           /* rows x k */
    std::vector<int64_t> found; /* matches stored for each row */
    std::vector<std::atomic<T>> shared_cutoff;
    /* largest index of k optimal matches found by a tile, so tiles starting after it can stop */
    std::vector<std::atomic<int64_t>> shared_optimal_index;
    /* lock for merging a tile into its rows. Tiles of the same block share rows[0] */
    std::array<std::mutex, 64> merge_locks;

    TopKSink(int64_t rows, int64_t k_, T score_cutoff_, T optimal_score_, T worst_score, bool exclude_self_,
             ScoreT* scores_, int64_t* indices_)
        : k(k_),
          score_cutoff(score_cutoff_),
          optimal_score(optimal_score_),
          higher_is_better(optimal_score_ > worst_score),
          exclude_self(exclude_self_),
          scores(scores_),
          indices(indices_),
          found(static_cast<size_t>(rows), 0),
          shared_cutoff(static_cast<size_t>(rows)),
          shared_optimal_index(static_cast<size_t>(rows))
    {
        assert(k > 0);
        for (auto& cutoff : shared_cutoff)
            cutoff.store(score_cutoff, std::memory_order_relaxed);
        for (auto& index : shared_optimal_index)
            index.store(INT64_MAX, std::memory_order_relaxed);
    }

    bool is_better(T a, T b) const
    {
        return higher_is_better ? a > b : a < b;
    }

    bool is_better(const TopKEntry<T>& a, const TopKEntry<T>& b) const
    {
        if (a.score != b.score) return is_better(a.score, b.score);
        return a.index < b.index;
    }

    T better_score(T a, T b) const
    {
        return is_better(a, b) ? a : b;
    }

    /* None queries have no matches */
    void none_rows(const int64_t*, int64_t, int64_t, int64_t)
    {}

    struct Tile {
        /* columns between two reads of the cutoffs shared by other tiles */
        static constexpr int64_t refresh_interval = 64;

        TopKSink* sink;
        const int64_t* rows;
        int64_t count;
        int64_t col_begin;
        /* candidates of each row. Once a buffer holds 2k candidates only the best k are kept, so inserting
         * is amortized O(1) */
        std::vector<std::vector<TopKEntry<T>>> candidates;
        std::vector<T> row_cutoff;
        std::vector<char> row_optimal;
        T call_cutoff;            /* cutoff passed to the last scorer call */
        int64_t optimal_rows = 0; /* rows with k optimal matches */
        int64_t until_refresh = 0;

        Tile(TopKSink* sink_, const int64_t* rows_, int64_t count_, int64_t col_begin_)
            : sink(sink_),
              rows(rows_),
              count(count_),
              col_begin(col_begin_),
              candidates(static_cast<size_t>(count_)),
              row_cutoff(static_cast<size_t>(count_), sink_->score_cutoff),
              row_optimal(static_cast<size_t>(count_), false)
        {
            call_cutoff = sink->score_cutoff;
        }

        /* the worst cutoff of all rows, since the scorer receives a single cutoff for the whole block */
        T cutoff()
        {
            if (until_refresh-- <= 0) {
                until_refresh = refresh_interval;
                for (int64_t r = 0; r < count; ++r) {
                    size_t row = static_cast<size_t>(rows[r]);
                    row_cutoff[r] = sink->better_score(
                        row_cutoff[r], sink->shared_cutoff[row].load(std::memory_order_relaxed));
                    /* another tile found k optimal matches with smaller indices than all columns of this tile
                     */
                    if (sink->shared_optimal_index[row].load(std::memory_order_relaxed) <
                        col_begin + sink->col_offset)
                        mark_optimal(r);
                }
            }

            T cutoff = row_cutoff[0];
            for (int64_t r = 1; r < count; ++r)
                if (sink->is_better(cutoff, row_cutoff[r])) cutoff = row_cutoff[r];

            call_cutoff = cutoff;
            return cutoff;
        }

        void mark_optimal(int64_t r)
        {
            if (row_optimal[static_cast<size_t>(r)]) return;
            row_optimal[static_cast<size_t>(r)] = true;
            ++optimal_rows;
        }

        /* columns are processed in ascending order, so k optimal matches can not be replaced anymore */
        bool done() const
        {
            return optimal_rows == count;
        }

        void add(int64_t col, const T* scores, int64_t n)
        {
            for (int64_t r = 0; r < n; ++r) {
                /* scores not reaching the cutoff passed to the scorer are not exact */
                if (sink->is_better(call_cutoff, scores[r]) || sink->is_better(row_cutoff[r], scores[r]))
                    continue;
                if (sink->exclude_self && rows[r] == col) continue;
                insert(r, {scores[r], col + sink->col_offset});
            }
        }

        void none_col(int64_t)
        {}

        void insert(int64_t r, TopKEntry<T> entry)
        {
            auto& row = candidates[static_cast<size_t>(r)];
            size_t k = static_cast<size_t>(sink->k);
            if (row.empty()) row.reserve(std::min<size_t>(2 * k, 1024));
            row.push_back(entry);
            if (row.size() == k || row.size() == 2 * k) shrink(r);
        }

        /* keeps the best k candidates of row r and raises its cutoff to the k-th best score */
        void shrink(int64_t r)
        {
            auto& row = candidates[static_cast<size_t>(r)];
            size_t k = static_cast<size_t>(sink->k);
            auto comp = [&](const TopKEntry<T>& a, const TopKEntry<T>& b) {
                return sink->is_better(a, b);
            };
            std::nth_element(row.begin(), row.begin() + static_cast<ptrdiff_t>(k - 1), row.end(), comp);
            row.resize(k);

            /* k matches with at least this score exist */
            T kth = row[k - 1].score;
            if (kth == sink->optimal_score) {
                mark_optimal(r);
                /* all k matches are optimal, so row[k - 1] has the largest index */
                std::atomic<int64_t>& shared_index = sink->shared_optimal_index[static_cast<size_t>(rows[r])];
                int64_t index = shared_index.load(std::memory_order_relaxed);
                while (row[k - 1].index < index && !shared_index.compare_exchange_weak(
                                                       index, row[k - 1].index, std::memory_order_relaxed))
                {
                }
            }
            if (!sink->is_better(kth, row_cutoff[r])) return;
            row_cutoff[r] = kth;

            std::atomic<T>& shared = sink->shared_cutoff[static_cast<size_t>(rows[r])];
            T current = shared.load(std::memory_order_relaxed);
            while (sink->is_better(kth, current) &&
                   !shared.compare_exchange_weak(current, kth, std::memory_order_relaxed))
            {
            }
        }

        /* merges the matches of the tile into the result of each row */
        void finish()
        {
            int64_t k = sink->k;
            auto comp = [&](const TopKEntry<T>& a, const TopKEntry<T>& b) {
                return sink->is_better(a, b);
            };
            std::vector<TopKEntry<T>> merged;
            merged.reserve(static_cast<size_t>(k));

            std::lock_guard<std::mutex> lock(sink->merge_locks[static_cast<size_t>(rows[0]) % 64]);
            for (int64_t r = 0; r < count; ++r) {
                auto& local = candidates[static_cast<size_t>(r)];
                if (local.empty()) continue;
                if (static_cast<int64_t>(local.size()) > k) shrink(r);
                std::sort(local.begin(), local.end(), comp);

                int64_t row = rows[r];
                ScoreT* out_scores = sink->scores + row * k;
                int64_t* out_indices = sink->indices + row * k;
                int64_t old_size = sink->found[static_cast<size_t>(row)];
                int64_t local_size = static_cast<int64_t>(local.size());

                merged.clear();
                int64_t a = 0, b = 0;
                while (static_cast<int64_t>(merged.size()) < k && (a < old_size || b < local_size)) {
                    TopKEntry<T> old_entry{a < old_size ? static_cast<T>(out_scores[a]) : T(),
                                           a < old_size ? out_indices[a] : 0};
                    if (b == local_size ||
                        (a < old_size && sink->is_better(old_entry, local[static_cast<size_t>(b)])))
                    {
                        merged.push_back(old_entry);
                        ++a;
                    }
                    else {
                        merged.push_back(local[static_cast<size_t>(b++)]);
                    }
                }

                for (size_t i = 0; i < merged.size(); ++i) {
                    out_scores[i] = static_cast<ScoreT>(merged[i].score);
                    out_indices[i] = merged[i].index;
                }
                sink->found[static_cast<size_t>(row)] = static_cast<int64_t>(merged.size());
            }
        }
    };

    Tile tile(const int64_t* rows, int64_t count, int64_t col_begin)
    {
        return Tile(this, rows, count, col_begin);
    }
};

/* score type of topk and within, which represents every value of T exactly */
template <typename T>
using MatchScoreT = std::conditional_t<std::is_floating_point_v<T>, double,
                                       std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>>;

template <typename T>
static constexpr MatrixType match_score_type()
{
    return std::is_floating_point_v<T> ? MatrixType::FLOAT64
           : std::is_signed_v<T>       ? MatrixType::INT64
                                       : MatrixType::UINT64;
}

/**
 * @brief finds the k best matches of each query in choices
 *
 * scores and indices are set to matrices of shape (queries, min(k, choices)), since there can not be more
 * matches. Rows with less matches are filled with the index -1 and the worst score. For distances without
 * an upper bound (the worst score is the maximum of T) this is the maximum of the result type. With
 * exclude_self the queries have to be the choices, and a query is not matched with itself.
 */
template <typename T>
static void topk_impl(const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs, RF_Scorer* scorer,
                      const std::vector<RF_StringWrapper>& queries,
                      const std::vector<RF_StringWrapper>& choices, int64_t k, bool exclude_self, int workers,
                      T score_cutoff, T score_hint, T optimal_score, T worst_score, Matrix& scores,
                      Matrix& indices)
{
    /* scores keep the type of the scorer */
    using ScoreT = MatchScoreT<T>;
    constexpr MatrixType score_type = match_score_type<T>();
    int64_t rows = static_cast<int64_t>(queries.size());
    k = std::min(k, static_cast<int64_t>(choices.size()));
    scores = Matrix(score_type, static_cast<size_t>(rows), static_cast<size_t>(k));
    indices = Matrix(MatrixType::INT64, static_cast<size_t>(rows), static_cast<size_t>(k));

    ScoreT padding = static_cast<ScoreT>(worst_score);
    if constexpr (!std::is_floating_point_v<T>)
        if (worst_score == std::numeric_limits<T>::max()) padding = std::numeric_limits<ScoreT>::max();

    ScoreT* score_data = static_cast<ScoreT*>(scores.m_matrix);
    int64_t* index_data = static_cast<int64_t*>(indices.m_matrix);
    std::fill(score_data, score_data + rows * k, padding);
    std::fill(index_data, index_data + rows * k, int64_t(-1));
    if (rows == 0 || k == 0) return;

    TopKSink<T, ScoreT> sink(rows, k, score_cutoff, optimal_score, worst_score, exclude_self, score_data,
                             index_data);
    RF_InitHints hints = make_init_hints<T>(score_cutoff, cdist_longest_len(choices));
    CdistBlocks blocks = cdist_build_blocks(queries, scorer_flags, kwargs, hints);
    cdist_kernel<T>(kwargs, scorer, queries, &choices, blocks, workers, score_hint, hints, sink, k / 64);
}

template <typename ScoreT>
struct WithinMatch {
    int64_t row;
    int64_t col;
    ScoreT score;
};

/* sink of cdist_kernel collecting all matches reaching score_cutoff */
template <typename T, typename ScoreT>
struct WithinSink {
    T score_cutoff;
    bool higher_is_better;
    bool exclude_self; /* skip the column with the same index as the query */

    /* matches of the finished tiles */
    std::mutex mutex;
    std::vector<std::vector<WithinMatch<ScoreT>>> chunks;

    WithinSink(T score_cutoff_, T optimal_score, T worst_score, bool exclude_self_)
        : score_cutoff(score_cutoff_),
          higher_is_better(optimal_score > worst_score),
          exclude_self(exclude_self_)
    {}

    bool reaches_cutoff(T score) const
    {
        return higher_is_better ? score >= score_cutoff : score <= score_cutoff;
    }

    /* None queries have no matches */
    void none_rows(const int64_t*, int64_t, int64_t, int64_t)
    {}

    struct Tile {
        WithinSink* sink;
        const int64_t* rows;
        std::vector<WithinMatch<ScoreT>> matches;

        T cutoff() const
        {
            return sink->score_cutoff;
        }

        bool done() const
        {
            return false;
        }

        void add(int64_t col, const T* scores, int64_t n)
        {
            for (int64_t r = 0; r < n; ++r) {
                if (!sink->reaches_cutoff(scores[r])) continue;
                if (sink->exclude_self && rows[r] == col) continue;
                matches.push_back({rows[r], col, static_cast<ScoreT>(scores[r])});
            }
        }

        /* None choices are never matched */
        void none_col(int64_t)
        {}

        void finish()
        {
            if (matches.empty()) return;
            std::lock_guard<std::mutex> lock(sink->mutex);
            sink->chunks.push_back(std::move(matches));
        }
    };

    Tile tile(const int64_t* rows, int64_t, int64_t)
    {
        return Tile{this, rows, {}};
    }
};

/**
 * @brief finds all matches of each query in choices reaching score_cutoff
 *
 * The result is a sparse matrix of shape (queries, choices) in CSR format: the matches of query i are
 * indices[indptr[i]:indptr[i + 1]] with the scores scores[indptr[i]:indptr[i + 1]], ordered by their index.
 * indptr, indices and scores are set to matrices with a single column.
 * Without choices the queries are compared with themselves using a symmetric scorer, so only half of the
 * pairs are scored. With exclude_self the queries have to be the choices, and a query is not matched with
 * itself.
 */
template <typename T>
static void within_impl(const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs, RF_Scorer* scorer,
                        const std::vector<RF_StringWrapper>& queries,
                        const std::vector<RF_StringWrapper>* choices, bool exclude_self, int workers,
                        T score_cutoff, T score_hint, T optimal_score, T worst_score, Matrix& indptr,
                        Matrix& indices, Matrix& scores)
{
    using ScoreT = MatchScoreT<T>;
    int64_t rows = static_cast<int64_t>(queries.size());
    int64_t cols = choices ? static_cast<int64_t>(choices->size()) : rows;
    /* the triangle scores every pair once, so the matches are stored for both directions */
    bool mirror = (choices == nullptr);

    WithinSink<T, ScoreT> sink(score_cutoff, optimal_score, worst_score, exclude_self);
    if (rows != 0 && cols != 0) {
        RF_InitHints hints = make_init_hints<T>(score_cutoff, cdist_longest_len(choices ? *choices : queries));
        CdistBlocks blocks = cdist_build_blocks(queries, scorer_flags, kwargs, hints);
        cdist_kernel<T>(kwargs, scorer, queries, choices, blocks, workers, score_hint, hints, sink);
    }

    /* counting sort of the matches by row */
    std::vector<int64_t> row_start(static_cast<size_t>(rows) + 1, 0);
    for (const auto& chunk : sink.chunks) {
        for (const auto& match : chunk) {
            row_start[static_cast<size_t>(match.row) + 1]++;
            if (mirror && match.row != match.col) row_start[static_cast<size_t>(match.col) + 1]++;
        }
    }
    for (size_t i = 0; i < static_cast<size_t>(rows); ++i)
        row_start[i + 1] += row_start[i];
    int64_t total = row_start[static_cast<size_t>(rows)];

    std::vector<std::pair<int64_t, ScoreT>> entries(static_cast<size_t>(total));
    {
        std::vector<int64_t> pos(row_start.begin(), row_start.end() - 1);
        for (auto& chunk : sink.chunks) {
            for (const auto& match : chunk) {
                entries[static_cast<size_t>(pos[static_cast<size_t>(match.row)]++)] = {match.col,
                                                                                       match.score};
                if (mirror && match.row != match.col)
                    entries[static_cast<size_t>(pos[static_cast<size_t>(match.col)]++)] = {match.row,
                                                                                           match.score};
            }
            /* release the memory early, since all matches exist twice at this point */
            std::vector<WithinMatch<ScoreT>>().swap(chunk);
        }
    }

    indptr = Matrix(MatrixType::INT64, static_cast<size_t>(rows) + 1, 1);
    indices = Matrix(MatrixType::INT64, static_cast<size_t>(total), 1);
    scores = Matrix(match_score_type<T>(), static_cast<size_t>(total), 1);
    std::copy(row_start.begin(), row_start.end(), static_cast<int64_t*>(indptr.m_matrix));

    int64_t* index_data = static_cast<int64_t*>(indices.m_matrix);
    ScoreT* score_data = static_cast<ScoreT*>(scores.m_matrix);
    for (int64_t row = 0; row < rows; ++row) {
        auto first = entries.begin() + row_start[static_cast<size_t>(row)];
        auto last = entries.begin() + row_start[static_cast<size_t>(row) + 1];
        std::sort(first, last, [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        for (auto it = first; it != last; ++it) {
            size_t i = static_cast<size_t>(it - entries.begin());
            index_data[i] = it->first;
            score_data[i] = it->second;
        }
    }
}

/**
 * @brief the k best matches of a single query, with the choices passed in consecutive chunks
 *
 * Used by extract and extractOne, which preprocess the choices chunk by chunk, so they can stop once k
 * choices reached the optimal score without preprocessing the remaining choices. The matches are ordered
 * by score and then by index like in topk_impl. When k covers all choices, the matches reaching the cutoff
 * are collected and sorted once in finish, which is cheaper than maintaining the k best matches.
 */
template <typename T>
struct ExtractTopK {
    std::vector<RF_StringWrapper> query;
    CdistBlocks blocks;
    RF_InitHints hints;
    bool collect_all;
    std::vector<T> scores;
    std::vector<int64_t> indices;
    TopKSink<T, T> sink;
    WithinSink<T, T> all_sink;
    std::vector<TopKEntry<T>> all_matches;
    int64_t col_offset = 0;

    ExtractTopK(const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs, RF_StringWrapper query_,
                int64_t k, bool collect_all_, T score_cutoff, T optimal_score, T worst_score)
        : hints(make_init_hints<T>(score_cutoff)),
          collect_all(collect_all_),
          scores(static_cast<size_t>(collect_all_ ? 0 : k)),
          indices(static_cast<size_t>(collect_all_ ? 0 : k)),
          sink(1, k, score_cutoff, optimal_score, worst_score, false, scores.data(), indices.data()),
          all_sink(score_cutoff, optimal_score, worst_score, false)
    {
        query.push_back(std::move(query_));
        blocks = cdist_build_blocks(query, scorer_flags, kwargs, hints);
    }

    /* compares the query with the next chunk of choices */
    void add(const RF_Kwargs* kwargs, RF_Scorer* scorer, const std::vector<RF_StringWrapper>& choices,
             int workers, T score_hint)
    {
        if (collect_all) {
            cdist_kernel<T>(kwargs, scorer, query, &choices, blocks, workers, score_hint, hints, all_sink);
            for (auto& chunk : all_sink.chunks)
                for (const auto& match : chunk)
                    all_matches.push_back({match.score, match.col + col_offset});
            all_sink.chunks.clear();
        }
        else {
            cdist_kernel<T>(kwargs, scorer, query, &choices, blocks, workers, score_hint, hints, sink,
                            sink.k / 64);
            sink.col_offset += static_cast<int64_t>(choices.size());
        }
        col_offset += static_cast<int64_t>(choices.size());
    }

    /* k matches reached the optimal score, so later choices can not be part of the result */
    bool done() const
    {
        return !collect_all && sink.shared_optimal_index[0].load(std::memory_order_relaxed) != INT64_MAX;
    }

    /* orders the collected matches, has to be called after the last chunk */
    void finish()
    {
        if (!collect_all) return;
        std::sort(all_matches.begin(), all_matches.end(), [&](const TopKEntry<T>& a, const TopKEntry<T>& b) {
            return sink.is_better(a, b);
        });
    }

    int64_t size() const
    {
        return collect_all ? static_cast<int64_t>(all_matches.size()) : sink.found[0];
    }

    T score(int64_t i) const
    {
        return collect_all ? all_matches[static_cast<size_t>(i)].score : scores[static_cast<size_t>(i)];
    }

    int64_t index(int64_t i) const
    {
        return collect_all ? all_matches[static_cast<size_t>(i)].index : indices[static_cast<size_t>(i)];
    }
};

/* sink of cdist_kernel collecting the matches with the best score of each row */
template <typename T>
struct BestSink {
    T score_cutoff;
    bool higher_is_better;
    bool exclude_self; /* skip the column with the same index as the query */

    /* best score of each row found by any tile so far */
    std::vector<std::atomic<T>> shared_best;

    struct RowResult {
        bool found = false;
        T score = T();
        std::vector<int64_t> cols;
    };
    std::vector<RowResult> results;
    /* lock for merging a tile into its rows. Tiles of the same block share rows[0] */
    std::array<std::mutex, 64> merge_locks;

    BestSink(int64_t rows, T score_cutoff_, T optimal_score, T worst_score, bool exclude_self_)
        : score_cutoff(score_cutoff_),
          higher_is_better(optimal_score > worst_score),
          exclude_self(exclude_self_),
          shared_best(static_cast<size_t>(rows)),
          results(static_cast<size_t>(rows))
    {
        for (auto& best : shared_best)
            best.store(score_cutoff, std::memory_order_relaxed);
    }

    bool is_better(T a, T b) const
    {
        return higher_is_better ? a > b : a < b;
    }

    /* None queries have no matches */
    void none_rows(const int64_t*, int64_t, int64_t, int64_t)
    {}

    struct Tile {
        /* columns between two reads of the best scores shared by other tiles */
        static constexpr int64_t refresh_interval = 64;

        BestSink* sink;
        const int64_t* rows;
        int64_t count;
        std::vector<T> row_best;                      /* score the matches of each row have to reach */
        std::vector<std::vector<int64_t>> candidates; /* columns of each row with the score row_best */
        T call_cutoff;                                /* cutoff passed to the last scorer call */
        int64_t until_refresh = 0;

        Tile(BestSink* sink_, const int64_t* rows_, int64_t count_)
            : sink(sink_),
              rows(rows_),
              count(count_),
              row_best(static_cast<size_t>(count_), sink_->score_cutoff),
              candidates(static_cast<size_t>(count_)),
              call_cutoff(sink_->score_cutoff)
        {}

        /* the worst best score of all rows, since the scorer receives a single cutoff for the whole block.
         * Matches with the same score are needed as well, so the cutoff is inclusive */
        T cutoff()
        {
            if (until_refresh-- <= 0) {
                until_refresh = refresh_interval;
                for (int64_t r = 0; r < count; ++r) {
                    T shared =
                        sink->shared_best[static_cast<size_t>(rows[r])].load(std::memory_order_relaxed);
                    /* another tile found a better match, so the candidates of this tile are not needed */
                    if (sink->is_better(shared, row_best[static_cast<size_t>(r)])) {
                        row_best[static_cast<size_t>(r)] = shared;
                        candidates[static_cast<size_t>(r)].clear();
                    }
                }
            }

            T cutoff = row_best[0];
            for (int64_t r = 1; r < count; ++r)
                if (sink->is_better(cutoff, row_best[static_cast<size_t>(r)]))
                    cutoff = row_best[static_cast<size_t>(r)];

            call_cutoff = cutoff;
            return cutoff;
        }

        /* matches with the optimal score can still have ties in later columns */
        bool done() const
        {
            return false;
        }

        void add(int64_t col, const T* scores, int64_t n)
        {
            for (int64_t r = 0; r < n; ++r) {
                size_t i = static_cast<size_t>(r);
                T score = scores[r];
                /* scores not reaching the cutoff passed to the scorer are not exact */
                if (sink->is_better(call_cutoff, score) || sink->is_better(row_best[i], score)) continue;
                if (sink->exclude_self && rows[r] == col) continue;

                if (sink->is_better(score, row_best[i])) {
                    row_best[i] = score;
                    candidates[i].clear();
                    publish(r, score);
                }
                candidates[i].push_back(col);
            }
        }

        /* None choices are never matched */
        void none_col(int64_t)
        {}

        void publish(int64_t r, T score)
        {
            std::atomic<T>& shared = sink->shared_best[static_cast<size_t>(rows[r])];
            T current = shared.load(std::memory_order_relaxed);
            while (sink->is_better(score, current) &&
                   !shared.compare_exchange_weak(current, score, std::memory_order_relaxed))
            {
            }
        }

        /* merges the matches of the tile into the result of each row */
        void finish()
        {
            std::lock_guard<std::mutex> lock(sink->merge_locks[static_cast<size_t>(rows[0]) % 64]);
            for (int64_t r = 0; r < count; ++r) {
                auto& local = candidates[static_cast<size_t>(r)];
                if (local.empty()) continue;

                RowResult& res = sink->results[static_cast<size_t>(rows[r])];
                T score = row_best[static_cast<size_t>(r)];
                if (!res.found || sink->is_better(score, res.score)) {
                    res.found = true;
                    res.score = score;
                    res.cols = std::vector<int64_t>(local.begin(), local.end());
                }
                else if (score == res.score) {
                    res.cols.insert(res.cols.end(), local.begin(), local.end());
                }
            }
        }
    };

    Tile tile(const int64_t* rows, int64_t count, int64_t)
    {
        return Tile(this, rows, count);
    }
};

/**
 * @brief finds all matches of each query in choices with the best score, which reaches score_cutoff
 *
 * The result uses the same format as within_impl: a sparse matrix of shape (queries, choices) in CSR format
 * with the matches of each row ordered by their index. With exclude_self the queries have to be the choices,
 * and a query is not matched with itself.
 */
template <typename T>
static void best_impl(const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs, RF_Scorer* scorer,
                      const std::vector<RF_StringWrapper>& queries,
                      const std::vector<RF_StringWrapper>& choices, bool exclude_self, int workers,
                      T score_cutoff, T score_hint, T optimal_score, T worst_score, Matrix& indptr,
                      Matrix& indices, Matrix& scores)
{
    using ScoreT = MatchScoreT<T>;
    int64_t rows = static_cast<int64_t>(queries.size());

    BestSink<T> sink(rows, score_cutoff, optimal_score, worst_score, exclude_self);
    if (rows != 0 && !choices.empty()) {
        RF_InitHints hints = make_init_hints<T>(score_cutoff, cdist_longest_len(choices));
        CdistBlocks blocks = cdist_build_blocks(queries, scorer_flags, kwargs, hints);
        cdist_kernel<T>(kwargs, scorer, queries, &choices, blocks, workers, score_hint, hints, sink);
    }

    indptr = Matrix(MatrixType::INT64, static_cast<size_t>(rows) + 1, 1);
    int64_t* indptr_data = static_cast<int64_t*>(indptr.m_matrix);
    indptr_data[0] = 0;
    for (int64_t row = 0; row < rows; ++row)
        indptr_data[row + 1] =
            indptr_data[row] + static_cast<int64_t>(sink.results[static_cast<size_t>(row)].cols.size());
    int64_t total = indptr_data[rows];

    indices = Matrix(MatrixType::INT64, static_cast<size_t>(total), 1);
    scores = Matrix(match_score_type<T>(), static_cast<size_t>(total), 1);
    int64_t* index_data = static_cast<int64_t*>(indices.m_matrix);
    ScoreT* score_data = static_cast<ScoreT*>(scores.m_matrix);
    for (int64_t row = 0; row < rows; ++row) {
        auto& res = sink.results[static_cast<size_t>(row)];
        std::sort(res.cols.begin(), res.cols.end());
        int64_t start = indptr_data[row];
        std::copy(res.cols.begin(), res.cols.end(), index_data + start);
        std::fill(score_data + start, score_data + start + static_cast<int64_t>(res.cols.size()),
                  static_cast<ScoreT>(res.score));
    }
}

template <typename T>
static Matrix cpdist_cpp_impl(const RF_Kwargs* kwargs, RF_Scorer* scorer,
                              const std::vector<RF_StringWrapper>& queries,
                              const std::vector<RF_StringWrapper>* choices, MatrixType dtype, int workers,
                              T score_cutoff, T score_hint, T score_multiplier, T worst_score)
{
    int64_t rows = queries.size();
    int64_t cols = 1;
    Matrix matrix(dtype, static_cast<size_t>(rows), static_cast<size_t>(cols));

    if (queries.empty() || choices->empty()) return matrix;

    // TODO: Adjust the batch size based on the query, choices & hardware available
    const int batchSize = 16;

    run_parallel(workers, rows, batchSize, [&](int64_t row, int64_t row_end) {
        for (; row < row_end; ++row) {
            T score;
            if ((*choices)[row].is_none() || queries[row].is_none())
                score = worst_score;
            else
                RF_UncachedScorerWrapper(scorer->uncached_scorer_func)
                    .call(&queries[row].string, &(*choices)[row].string, kwargs, score_cutoff, score_hint,
                          &score);

            matrix.set(row, 0, score * score_multiplier);
        }
    });

    return matrix;
}

#pragma once
#include <chrono>
#include "cpp_common.hpp"
#include "rapidfuzz.h"
#include "taskflow/taskflow.hpp"
#include "taskflow/algorithm/for_each.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <exception>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>
using namespace std::chrono_literals;

template <typename T>
struct ListMatchElem {
    ListMatchElem()
    {}
    ListMatchElem(T score, int64_t index, PyObjectWrapper choice)
        : score(score), index(index), choice(std::move(choice))
    {}

    T score;
    int64_t index;
    PyObjectWrapper choice;
};

template <typename T>
struct DictMatchElem {
    DictMatchElem()
    {}
    DictMatchElem(T score, int64_t index, PyObjectWrapper choice, PyObjectWrapper key)
        : score(score), index(index), choice(std::move(choice)), key(std::move(key))
    {}

    T score;
    int64_t index;
    PyObjectWrapper choice;
    PyObjectWrapper key;
};

struct DictStringElem {
    DictStringElem() : index(-1)
    {}
    DictStringElem(int64_t index, PyObjectWrapper key, PyObjectWrapper val, RF_StringWrapper proc_val)
        : index(index), key(std::move(key)), val(std::move(val)), proc_val(std::move(proc_val))
    {}

    int64_t index;
    PyObjectWrapper key;
    PyObjectWrapper val;
    RF_StringWrapper proc_val;
};

struct ListStringElem {
    ListStringElem() : index(-1)
    {}
    ListStringElem(int64_t index, PyObjectWrapper val, RF_StringWrapper proc_val)
        : index(index), val(std::move(val)), proc_val(std::move(proc_val))
    {}

    int64_t index;
    PyObjectWrapper val;
    RF_StringWrapper proc_val;
};

struct ExtractComp {
    ExtractComp() : m_scorer_flags(nullptr)
    {}

    explicit ExtractComp(const RF_ScorerFlags* scorer_flags) : m_scorer_flags(scorer_flags)
    {}

    template <typename T>
    bool operator()(T const& a, T const& b) const
    {
        if (m_scorer_flags->flags & RF_SCORER_FLAG_RESULT_F64) {
            return is_first(a, b, m_scorer_flags->optimal_score.f64, m_scorer_flags->worst_score.f64);
        }
        if (m_scorer_flags->flags & RF_SCORER_FLAG_RESULT_SIZE_T) {
            return is_first(a, b, m_scorer_flags->optimal_score.sizet, m_scorer_flags->worst_score.sizet);
        }
        else {
            return is_first(a, b, m_scorer_flags->optimal_score.i64, m_scorer_flags->worst_score.i64);
        }
    }

private:
    template <typename T, typename U>
    static bool is_first(T const& a, T const& b, U optimal, U worst)
    {
        if (optimal > worst) {
            if (a.score > b.score) {
                return true;
            }
            else if (a.score < b.score) {
                return false;
            }
        }
        else {
            if (a.score > b.score) {
                return false;
            }
            else if (a.score < b.score) {
                return true;
            }
        }
        return a.index < b.index;
    }

    const RF_ScorerFlags* m_scorer_flags;
};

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
            if (scorer_func.dtor) {
                scorer_func.dtor(&scorer_func);
            }

            scorer_func = other.scorer_func;
            other.scorer_func = {nullptr, {nullptr}, nullptr};
        }
        return *this;
    };

    ~RF_ScorerWrapper()
    {
        if (scorer_func.dtor) {
            scorer_func.dtor(&scorer_func);
        }
    }

    void call(const RF_String* str, double score_cutoff, double score_hint, double* result) const
    {
        PyErr2RuntimeExn(scorer_func.call.f64(&scorer_func, str, 1, score_cutoff, score_hint, result));
    }

    void call(const RF_String* str, int64_t score_cutoff, int64_t score_hint, int64_t* result) const
    {
        PyErr2RuntimeExn(scorer_func.call.i64(&scorer_func, str, 1, score_cutoff, score_hint, result));
    }

    void call(const RF_String* str, size_t score_cutoff, size_t score_hint, size_t* result) const
    {
        PyErr2RuntimeExn(scorer_func.call.sizet(&scorer_func, str, 1, score_cutoff, score_hint, result));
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
        PyErr2RuntimeExn(scorer_func.call.f64(str1, str2, kwargs, score_cutoff, score_hint, result));
    }

    void call(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs, int64_t score_cutoff,
              int64_t score_hint, int64_t* result) const
    {
        PyErr2RuntimeExn(scorer_func.call.i64(str1, str2, kwargs, score_cutoff, score_hint, result));
    }

    void call(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs, size_t score_cutoff,
              size_t score_hint, size_t* result) const
    {
        PyErr2RuntimeExn(scorer_func.call.sizet(str1, str2, kwargs, score_cutoff, score_hint, result));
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

template <typename T>
T get_optimal_score(const RF_ScorerFlags* scorer_flags)
{
    if (std::is_same<T, double>::value) {
        return (T)scorer_flags->optimal_score.f64;
    }
    else if (std::is_same<T, size_t>::value) {
        return (T)scorer_flags->optimal_score.sizet;
    }
    else {
        return (T)scorer_flags->optimal_score.i64;
    }
}

template <typename T>
std::vector<DictMatchElem<T>> extract_dict_impl(const RF_Kwargs* kwargs, const RF_ScorerFlags* scorer_flags,
                                                RF_Scorer* scorer, const RF_StringWrapper& query,
                                                const std::vector<DictStringElem>& choices, T score_cutoff,
                                                T score_hint)
{
    std::vector<DictMatchElem<T>> results;
    results.reserve(choices.size());

    RF_ScorerFunc scorer_func;
    PyErr2RuntimeExn(scorer->scorer_func_init(&scorer_func, kwargs, 1, &query.string));
    RF_ScorerWrapper ScorerFunc(scorer_func);

    bool lowest_score_worst = is_lowest_score_worst<T>(scorer_flags);

    for (size_t i = 0; i < choices.size(); ++i) {
        if (i % 1000 == 0)
            if (PyErr_CheckSignals() != 0) throw std::runtime_error("");

        T score;
        ScorerFunc.call(&choices[i].proc_val.string, score_cutoff, score_hint, &score);

        if (lowest_score_worst) {
            if (score >= score_cutoff) {
                results.emplace_back(score, choices[i].index, choices[i].val, choices[i].key);
            }
        }
        else {
            if (score <= score_cutoff) {
                results.emplace_back(score, choices[i].index, choices[i].val, choices[i].key);
            }
        }
    }

    return results;
}

template <typename T>
std::vector<ListMatchElem<T>> extract_list_impl(const RF_Kwargs* kwargs, const RF_ScorerFlags* scorer_flags,
                                                RF_Scorer* scorer, const RF_StringWrapper& query,
                                                const std::vector<ListStringElem>& choices, T score_cutoff,
                                                T score_hint)
{
    std::vector<ListMatchElem<T>> results;
    results.reserve(choices.size());

    RF_ScorerFunc scorer_func;
    PyErr2RuntimeExn(scorer->scorer_func_init(&scorer_func, kwargs, 1, &query.string));
    RF_ScorerWrapper ScorerFunc(scorer_func);

    bool lowest_score_worst = is_lowest_score_worst<T>(scorer_flags);

    for (size_t i = 0; i < choices.size(); ++i) {
        if (i % 1000 == 0)
            if (PyErr_CheckSignals() != 0) throw std::runtime_error("");

        T score;
        ScorerFunc.call(&choices[i].proc_val.string, score_cutoff, score_hint, &score);

        if (lowest_score_worst) {
            if (score >= score_cutoff) {
                results.emplace_back(score, choices[i].index, choices[i].val);
            }
        }
        else {
            if (score <= score_cutoff) {
                results.emplace_back(score, choices[i].index, choices[i].val);
            }
        }
    }

    return results;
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

struct Matrix {
    MatrixType m_dtype;
    size_t m_rows;
    size_t m_cols;
    void* m_matrix;

    Matrix() : m_dtype(MatrixType::FLOAT32), m_rows(0), m_cols(0), m_matrix(nullptr)
    {}

    Matrix(MatrixType dtype, size_t rows, size_t cols) : m_dtype(dtype), m_rows(rows), m_cols(cols)
    {

        m_matrix = malloc(get_dtype_size() * m_rows * m_cols);
        if (m_matrix == nullptr) throw std::bad_alloc();
    }

    Matrix(const Matrix& other) : m_dtype(other.m_dtype), m_rows(other.m_rows), m_cols(other.m_cols)
    {
        m_matrix = malloc(get_dtype_size() * m_rows * m_cols);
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
    }

    ~Matrix()
    {
        free(m_matrix);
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
        case MatrixType::INT32: return "i";
        case MatrixType::INT64: return "q";
        case MatrixType::UINT8: return "B";
        case MatrixType::UINT16: return "H";
        case MatrixType::UINT32: return "I";
        case MatrixType::UINT64: return "Q";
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
    if (workers < 0) workers = static_cast<int>(std::thread::hardware_concurrency());
    return std::max(workers, 1);
}

template <typename Func>
void run_parallel(int workers, int64_t rows, int64_t step_size, Func&& func)
{
    PyThreadState* save = PyEval_SaveThread();

    auto run_serial = [&]() {
        for (int64_t row = 0; row < rows; row += step_size) {
            if (KeyboardInterruptOccured(save)) {
                PyEval_RestoreThread(save);
                throw std::runtime_error("");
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

    /* for these cases spawning threads causes too much overhead to be worth it */
    if (workers == 0 || workers == 1) {
        run_serial();
        return;
    }

    workers = resolve_workers(workers);

    /* creating threads can fail (e.g. in restricted containers / emulators, or when hitting
     * resource limits). The GIL has to be held again whenever an exception leaves this function,
     * since it is converted into a Python exception afterwards. Instead of failing, fall back to
     * processing everything on the calling thread. */
    std::optional<tf::Executor> executor;
    try {
        executor.emplace(workers);
    }
    catch (...) {
        run_serial();
        return;
    }

    std::exception_ptr exception = nullptr;
    std::atomic<int> exceptions_occurred{0};
    tf::Taskflow taskflow;

    taskflow.for_each_index((int64_t)0, rows, step_size, [&](int64_t row) {
        /* skip work after an exception occurred */
        if (exceptions_occurred.load() > 0) {
            return;
        }
        try {
            int64_t row_end = std::min(row + step_size, rows);
            func(row, row_end);
        }
        catch (...) {
            /* only store first exception */
            if (exceptions_occurred.fetch_add(1) == 0) {
                exception = std::current_exception();
            }
        }
    });

    auto future = executor->run(taskflow);
    while (future.wait_for(1s) != std::future_status::ready) {
        if (KeyboardInterruptOccured(save)) {
            exceptions_occurred.fetch_add(1);
            future.wait();
            PyEval_RestoreThread(save);
            /* exception already set */
            throw std::runtime_error("");
        }
    }
    PyEval_RestoreThread(save);

    if (exception) std::rethrow_exception(exception);
}

/**
 * @brief number of threads worth using to preprocess count strings
 *
 * Starting the thread pool costs a few hundred microseconds, so every thread should
 * get at least a couple of thousand strings
 */
static inline int preprocess_worker_count(int workers, int64_t count)
{
    constexpr int64_t min_strings_per_worker = 2048;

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
static inline void preprocess_raw_parallel(RF_PreprocessRaw preprocess_raw, std::vector<RF_StringWrapper>& strings,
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

            if (str.dtor) str.dtor(&str);
            str = proc_str;
        }
    });
}

/*
 * cdist kernel: the rows are grouped into blocks with one scorer each. For scorers supporting
 * multiple strings a block holds strings of a similar length, so they fill whole simd vectors.
 * The work is split into tiles of (block, column range). Columns are only split when there
 * are not enough blocks to keep all workers busy.
 */

/* maximum number of strings passed to a single scorer */
static constexpr int64_t cdist_block_size = 32;
/* the multi string scorers write results for whole simd vectors. A block of 32 strings needs up
 * to 64 results (AVX-512 with 8 bit lanes), so this leaves some headroom */
static constexpr int64_t cdist_max_results = 128;
/* minimum amount of columns in a tile when the columns are split between workers */
static constexpr int64_t cdist_min_tile_cols = 1024;
/* minimum number of matrix elements in a task. Single threaded this is the amount of work between two
 * checks for KeyboardInterrupt. With multiple threads tasks are kept small, since they can differ a lot
 * in their cost (e.g. rows in the upper triangle of a self comparison) */
static constexpr int64_t cdist_min_task_elements_serial = 16384;
static constexpr int64_t cdist_min_task_elements_parallel = 1024;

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
};

/**
 * @brief groups strings into blocks, which share a scorer
 *
 * order: None elements, strings without simd support (one per block), then strings fitting
 * into simd vectors from the longest to the shortest length class. Within a group the original
 * order is preserved.
 */
static inline CdistBlocks cdist_build_blocks(const std::vector<RF_StringWrapper>& strings, bool multi_string)
{
    enum : uint8_t { NONE, SINGLE, SIMD64, SIMD32, SIMD16, SIMD8, GROUP_COUNT };

    size_t n = strings.size();
    std::vector<uint8_t> group(n);
    std::array<int64_t, GROUP_COUNT + 1> start{};

    for (size_t i = 0; i < n; ++i) {
        uint8_t g;
        if (strings[i].is_none())
            g = NONE;
        else if (!multi_string)
            g = SINGLE;
        else {
            size_t len = strings[i].size();
            g = (len <= 8) ? SIMD8 : (len <= 16) ? SIMD16 : (len <= 32) ? SIMD32 : (len <= 64) ? SIMD64 : SINGLE;
        }
        group[i] = g;
        start[g + 1]++;
    }

    for (size_t g = 0; g < GROUP_COUNT; ++g)
        start[g + 1] += start[g];

    CdistBlocks res;
    res.none_count = start[NONE + 1];
    res.order.resize(n);
    std::array<int64_t, GROUP_COUNT> pos;
    std::copy(start.begin(), start.end() - 1, pos.begin());
    for (size_t i = 0; i < n; ++i)
        res.order[static_cast<size_t>(pos[group[i]]++)] = static_cast<int64_t>(i);

    auto add_blocks = [&](int64_t first, int64_t last, int64_t block_size, bool none) {
        for (int64_t b = first; b < last; b += block_size)
            res.blocks.push_back({b, std::min(b + block_size, last), none});
    };

    add_blocks(start[NONE], start[NONE + 1], cdist_block_size, true);
    add_blocks(start[SINGLE], start[SINGLE + 1], 1, false);
    /* the simd groups are cut into blocks as one range, so a block can mix two length classes
     * (at most three blocks do). The scorer picks its vectors from the longest string, which is a bit
     * slower for the shorter ones, but small inputs avoid a mostly empty block per length class */
    add_blocks(start[SIMD64], start[GROUP_COUNT], cdist_block_size, false);

    return res;
}

/* the strings of a block compared to a range of columns */
struct CdistTile {
    int64_t block;
    int64_t col_begin;
    int64_t col_end;
};

/* column chunk size so there are enough tiles to balance the work between workers */
static inline int64_t cdist_col_chunk(int workers, int64_t block_count, int64_t cols)
{
    if (workers <= 1 || block_count == 0) return std::max<int64_t>(cols, 1);

    int64_t target_tiles = static_cast<int64_t>(workers) * 8;
    if (block_count >= target_tiles) return std::max<int64_t>(cols, 1);

    int64_t splits = (target_tiles + block_count - 1) / block_count;
    int64_t chunk = (cols + splits - 1) / splits;
    return std::max<int64_t>(std::max<int64_t>(chunk, cdist_min_tile_cols), 1);
}

/**
 * @brief builds the tiles of all blocks for the columns [0, cols)
 *
 * With triangle set only the upper triangle in the position space of blocks.order is covered:
 * blocks start at their own first position, while None blocks still cover all columns.
 */
static inline std::vector<CdistTile> cdist_build_tiles(const CdistBlocks& blocks, int64_t cols, int64_t col_chunk,
                                                       bool triangle)
{
    std::vector<CdistTile> tiles;
    if (!triangle) tiles.reserve(blocks.blocks.size() * static_cast<size_t>((cols + col_chunk - 1) / col_chunk));

    for (size_t b = 0; b < blocks.blocks.size(); ++b) {
        const CdistBlock& block = blocks.blocks[b];
        int64_t first_col = (triangle && !block.none) ? block.begin : 0;
        for (int64_t c = first_col; c < cols; c += col_chunk)
            tiles.push_back({static_cast<int64_t>(b), c, std::min(c + col_chunk, cols)});
    }
    return tiles;
}

/* runs func on all tiles, where elements is the amount of matrix elements covered by all tiles */
template <typename Tile, typename Func>
static inline void cdist_run_tiles(int workers, const std::vector<Tile>& tiles, int64_t elements, Func&& func)
{
    int64_t tile_count = static_cast<int64_t>(tiles.size());
    if (tile_count == 0) return;

    /* group small tiles into one task */
    int64_t min_task_elements = (workers > 1) ? cdist_min_task_elements_parallel : cdist_min_task_elements_serial;
    int64_t elements_per_tile = std::max<int64_t>(elements / tile_count, 1);
    int64_t step = std::max<int64_t>(min_task_elements / elements_per_tile, 1);

    int64_t task_count = (tile_count + step - 1) / step;
    if (workers > 1 && task_count < workers) workers = static_cast<int>(task_count);

    run_parallel(workers, tile_count, step, [&](int64_t t, int64_t t_end) {
        for (; t < t_end; ++t)
            func(tiles[static_cast<size_t>(t)]);
    });
}

/* fills the rows of a None block for the columns [col_begin, col_end) with the worst score */
template <typename OutT, typename T>
static inline void cdist_fill_none_block(OutT* out, int64_t cols, const int64_t* order, const CdistBlock& block,
                                         int64_t col_begin, int64_t col_end, T worst)
{
    for (int64_t q = block.begin; q < block.end; ++q) {
        OutT* row = out + order[q] * cols;
        for (int64_t col = col_begin; col < col_end; ++col)
            cdist_store(row + col, worst);
    }
}

/* scorer for the strings of a block */
template <typename T>
struct CdistBlockScorer {
    RF_ScorerWrapper scorer_func;
    T scores[cdist_max_results];

    CdistBlockScorer(RF_Scorer* scorer, const RF_Kwargs* kwargs, const std::vector<RF_StringWrapper>& strings,
                     const int64_t* indices, int64_t count)
    {
        assert(count <= cdist_block_size);
        RF_String block_strings[cdist_block_size];
        for (int64_t k = 0; k < count; ++k)
            block_strings[k] = strings[static_cast<size_t>(indices[k])].string;

        RF_ScorerFunc func;
        PyErr2RuntimeExn(scorer->scorer_func_init(&func, kwargs, count, block_strings));
        scorer_func = RF_ScorerWrapper(func);
    }

    /* scores of all strings in the block compared to str */
    const T* score(const RF_String* str, T score_cutoff, T score_hint)
    {
        scorer_func.call(str, score_cutoff, score_hint, scores);
        return scores;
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

template <typename T>
static Matrix cdist_single_list_impl(const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs,
                                     RF_Scorer* scorer, const std::vector<RF_StringWrapper>& queries,
                                     MatrixType dtype, int workers, T score_cutoff, T score_hint,
                                     T score_multiplier, T worst_score)
{
    int64_t n = static_cast<int64_t>(queries.size());
    Matrix matrix(dtype, static_cast<size_t>(n), static_cast<size_t>(n));
    if (n == 0) return matrix;

    bool multi_string = scorer_flags->flags & RF_SCORER_FLAG_MULTI_STRING_INIT;
    CdistBlocks blocks = cdist_build_blocks(queries, multi_string);
    workers = resolve_workers(workers);
    int64_t col_chunk = cdist_col_chunk(workers, static_cast<int64_t>(blocks.blocks.size()), n);

    /* each pair is only computed and written once: None blocks fill their rows, all other blocks
     * compare their strings with the strings at the same or a later position in blocks.order.
     * Since None elements are placed first, this covers all pairs. The other half of the matrix
     * is filled afterwards by cdist_mirror. */
    std::vector<CdistTile> tiles = cdist_build_tiles(blocks, n, col_chunk, /*triangle=*/true);

    const T worst = worst_score * score_multiplier;
    const int64_t* order = blocks.order.data();

    std::vector<int64_t> pos(static_cast<size_t>(n));
    for (int64_t p = 0; p < n; ++p)
        pos[static_cast<size_t>(order[p])] = p;

    visit_matrix_data(matrix, [&](auto* out) {
        cdist_run_tiles(workers, tiles, n * n / 2, [&](const CdistTile& tile) {
            const CdistBlock& block = blocks.blocks[static_cast<size_t>(tile.block)];

            if (block.none) return cdist_fill_none_block(out, n, order, block, tile.col_begin, tile.col_end, worst);

            CdistBlockScorer<T> block_scorer(scorer, kwargs, queries, order + block.begin, block.end - block.begin);
            for (int64_t p = tile.col_begin; p < tile.col_end; ++p) {
                int64_t j = order[p];
                const T* scores = block_scorer.score(&queries[static_cast<size_t>(j)].string, score_cutoff, score_hint);

                /* rows after p are paired with j when their own column is reached */
                int64_t q_end = std::min(block.end, p + 1);
                for (int64_t q = block.begin; q < q_end; ++q)
                    cdist_store(out + order[q] * n + j, scores[q - block.begin] * score_multiplier);
            }
        });

        cdist_mirror(out, n, pos, workers);
    });

    return matrix;
}

template <typename T>
static Matrix cdist_two_lists_impl(const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs,
                                   RF_Scorer* scorer, const std::vector<RF_StringWrapper>& queries,
                                   const std::vector<RF_StringWrapper>& choices, MatrixType dtype,
                                   int workers, T score_cutoff, T score_hint, T score_multiplier,
                                   T worst_score)
{
    int64_t rows = static_cast<int64_t>(queries.size());
    int64_t cols = static_cast<int64_t>(choices.size());
    Matrix matrix(dtype, static_cast<size_t>(rows), static_cast<size_t>(cols));
    if (rows == 0 || cols == 0) return matrix;

    bool multi_string = scorer_flags->flags & RF_SCORER_FLAG_MULTI_STRING_INIT;
    CdistBlocks blocks = cdist_build_blocks(queries, multi_string);
    workers = resolve_workers(workers);
    int64_t col_chunk = cdist_col_chunk(workers, static_cast<int64_t>(blocks.blocks.size()), cols);

    std::vector<CdistTile> tiles = cdist_build_tiles(blocks, cols, col_chunk, /*triangle=*/false);

    const T worst = worst_score * score_multiplier;
    const int64_t* order = blocks.order.data();

    visit_matrix_data(matrix, [&](auto* out) {
        cdist_run_tiles(workers, tiles, rows * cols, [&](const CdistTile& tile) {
            const CdistBlock& block = blocks.blocks[static_cast<size_t>(tile.block)];

            if (block.none)
                return cdist_fill_none_block(out, cols, order, block, tile.col_begin, tile.col_end, worst);

            int64_t count = block.end - block.begin;
            CdistBlockScorer<T> block_scorer(scorer, kwargs, queries, order + block.begin, count);
            for (int64_t col = tile.col_begin; col < tile.col_end; ++col) {
                const RF_StringWrapper& choice = choices[static_cast<size_t>(col)];
                if (choice.is_none()) {
                    for (int64_t k = 0; k < count; ++k)
                        cdist_store(out + order[block.begin + k] * cols + col, worst);
                    continue;
                }

                const T* scores = block_scorer.score(&choice.string, score_cutoff, score_hint);
                for (int64_t k = 0; k < count; ++k)
                    cdist_store(out + order[block.begin + k] * cols + col, scores[k] * score_multiplier);
            }
        });
    });

    return matrix;
}

/* compares queries with choices, or with themselves when choices is nullptr (requires a symmetric scorer) */
template <typename T>
static Matrix cdist_impl(const RF_ScorerFlags* scorer_flags, const RF_Kwargs* kwargs, RF_Scorer* scorer,
                         const std::vector<RF_StringWrapper>& queries, const std::vector<RF_StringWrapper>* choices,
                         MatrixType dtype, int workers, T score_cutoff, T score_hint, T score_multiplier,
                         T worst_score)
{
    if (!choices)
        return cdist_single_list_impl<T>(scorer_flags, kwargs, scorer, queries, dtype, workers, score_cutoff,
                                         score_hint, score_multiplier, worst_score);

    return cdist_two_lists_impl<T>(scorer_flags, kwargs, scorer, queries, *choices, dtype, workers, score_cutoff,
                                   score_hint, score_multiplier, worst_score);
}

template <typename T>
static Matrix cpdist_cpp_impl(const RF_Kwargs* kwargs, RF_Scorer* scorer,
                              const std::vector<RF_StringWrapper>& queries,
                              const std::vector<RF_StringWrapper>& choices, MatrixType dtype, int workers,
                              T score_cutoff, T score_hint, T score_multiplier, T worst_score)
{
    int64_t rows = queries.size();
    int64_t cols = 1;
    Matrix matrix(dtype, static_cast<size_t>(rows), static_cast<size_t>(cols));

    if (queries.empty() || choices.empty()) return matrix;

    // TODO: Adjust the batch size based on the query, choices & hardware available
    const int batchSize = 16;

    run_parallel(workers, rows, batchSize, [&](int64_t row, int64_t row_end) {
        for (; row < row_end; ++row) {
            T score;
            if (choices[row].is_none() || queries[row].is_none())
                score = worst_score;
            else
                RF_UncachedScorerWrapper(scorer->uncached_scorer_func)
                    .call(&queries[row].string, &choices[row].string, kwargs, score_cutoff, score_hint,
                          &score);

            matrix.set(row, 0, score * score_multiplier);
        }
    });

    return matrix;
}

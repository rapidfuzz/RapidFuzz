#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>
#include <stdexcept>

#ifndef _WIN32
#include <pthread.h>
#endif

/**
 * @brief minimal thread pool running parallel loops
 *
 * Threads are started one at a time, so failing to start a thread (e.g. because of resource
 * limits) only leaves the pool with fewer threads. Jobs are claimed by up to `wanted` threads
 * each, so multiple callers can share a pool.
 */
class ThreadPool {
public:
    struct Job {
        virtual ~Job() = default;
        /* called by every thread taking part. Returns once there is no work left */
        virtual void work() noexcept = 0;

    private:
        friend class ThreadPool;
        size_t wanted = 0;
        size_t claimed = 0;
        size_t running = 0;
        bool finished = false;
        /* next job in the queue, so submitting a job does not allocate */
        Job* next = nullptr;
    };

    ThreadPool() = default;
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    ~ThreadPool()
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_work_cv.notify_all();
        for (auto& thread : m_threads)
            thread.join();
    }

    /**
     * @brief starts threads until the pool holds count threads
     * @return the number of threads in the pool, which is lower than count when starting threads failed
     */
    size_t reserve(size_t count) noexcept
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        try {
            m_threads.reserve(count);
            while (m_threads.size() < count)
                m_threads.emplace_back([this] {
                    worker_loop();
                });
        }
        catch (...) {
            /* keep the threads that were started */
        }
        return m_threads.size();
    }

    /* hands job to up to wanted threads */
    void submit(Job& job, size_t wanted) noexcept
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            job.wanted = wanted;
            Job** last = &m_jobs;
            while (*last)
                last = &(*last)->next;
            *last = &job;
        }
        if (wanted == 1)
            m_work_cv.notify_one();
        else
            m_work_cv.notify_all();
    }

    /* no further threads start working on job, e.g. because the caller already completed it */
    void retire(Job& job) noexcept
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        retire_locked(job);
    }

    /**
     * @brief waits until the job is retired and all threads working on it are done
     * @return false when timeout passed first
     */
    template <typename Rep, typename Period>
    bool wait_for(Job& job, const std::chrono::duration<Rep, Period>& timeout)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_done_cv.wait_for(lock, timeout, [&] {
            return job.finished && job.running == 0;
        });
    }

private:
    void retire_locked(Job& job) noexcept
    {
        if (job.finished) return;
        job.finished = true;
        Job** link = &m_jobs;
        while (*link != &job)
            link = &(*link)->next;
        *link = job.next;
    }

    Job* next_job()
    {
        for (Job* job = m_jobs; job; job = job->next)
            if (job->claimed < job->wanted) return job;
        return nullptr;
    }

    void worker_loop() noexcept
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        for (;;) {
            Job* job = nullptr;
            m_work_cv.wait(lock, [&] {
                return m_stop || (job = next_job()) != nullptr;
            });
            if (m_stop) return;

            job->claimed++;
            job->running++;
            lock.unlock();
            job->work();
            lock.lock();

            /* work() only returns when no work is left, so no other thread needs to join */
            retire_locked(*job);
            if (--job->running == 0) m_done_cv.notify_all();
        }
    }

    /* guards all members below and the bookkeeping inside the queued jobs */
    std::mutex m_mutex;
    std::condition_variable m_work_cv;
    std::condition_variable m_done_cv;
    std::vector<std::thread> m_threads;
    Job* m_jobs = nullptr;
    bool m_stop = false;
};

/**
 * @brief thread pool shared by all calls, so they do not have to start their own threads
 *
 * Created on first use, it grows up to the largest number of threads requested. It is never destroyed at
 * exit, since joining threads that might still be in use could hang.
 *
 * fork() only copies the calling thread. Before a fork an idle pool is shut down, so the process is not
 * forked with extra threads. A child inheriting a pool that is in use leaks it, since its threads do not
 * exist there.
 *
 * os.fork() locks the mutex while holding the GIL, so never take the GIL while holding the mutex.
 */
class SharedThreadPool {
public:
    class Lease;

    /**
     * @brief returns a lease on the shared pool, which is not destroyed while the lease exists
     *
     * The lease is empty when the pool can not be created
     */
    static Lease acquire() noexcept;

private:
    static void release(ThreadPool* pool) noexcept
    {
        State& state = get_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        /* a pool inherited by a fork child was already dropped */
        if (pool == state.pool) --state.users;
    }

    struct State {
        std::mutex mutex;
        ThreadPool* pool = nullptr;
        size_t users = 0;
    };

    static State& get_state()
    {
        /* never destroyed, see above */
        static State* state = [] {
            State* new_state = new State();
#ifndef _WIN32
            pthread_atfork(before_fork, after_fork_parent, after_fork_child);
#endif
            return new_state;
        }();
        return *state;
    }

    /* the mutex stays locked until after the fork, so the child does not inherit it locked by another thread
     */
    static void before_fork()
    {
        State& state = get_state();
        state.mutex.lock();
        if (state.pool && state.users == 0) {
            delete state.pool;
            state.pool = nullptr;
        }
    }

    static void after_fork_parent()
    {
        get_state().mutex.unlock();
    }

    static void after_fork_child()
    {
        State& state = get_state();
        state.pool = nullptr;
        state.users = 0;
        state.mutex.unlock();
    }
};

/* keeps the shared pool alive and releases it when destroyed */
class SharedThreadPool::Lease {
public:
    Lease() noexcept = default;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

    Lease(Lease&& other) noexcept : m_pool(other.m_pool)
    {
        other.m_pool = nullptr;
    }

    Lease& operator=(Lease&& other) noexcept
    {
        if (this != &other) {
            reset();
            m_pool = other.m_pool;
            other.m_pool = nullptr;
        }
        return *this;
    }

    ~Lease()
    {
        reset();
    }

    ThreadPool* get() const noexcept
    {
        return m_pool;
    }

    explicit operator bool() const noexcept
    {
        return m_pool != nullptr;
    }

    void reset() noexcept
    {
        if (m_pool) SharedThreadPool::release(m_pool);
        m_pool = nullptr;
    }

private:
    friend class SharedThreadPool;
    explicit Lease(ThreadPool* pool) noexcept : m_pool(pool)
    {}

    ThreadPool* m_pool = nullptr;
};

inline SharedThreadPool::Lease SharedThreadPool::acquire() noexcept
{
    State& state = get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.pool) {
        try {
            state.pool = new ThreadPool();
        }
        catch (...) {
            return Lease();
        }
    }
    ++state.users;
    return Lease(state.pool);
}

/* calls func(row, row_end) for the steps of a parallel loop */
template <typename Func>
struct ParallelLoopJob final : ThreadPool::Job {
    Func& func;
    int64_t rows;
    int64_t step_size;
    int64_t step_count;
    std::atomic<int64_t> next_step{0};
    std::atomic<bool> cancelled{false};
    std::exception_ptr exception = nullptr;
    std::atomic<int> exceptions_occurred{0};

    ParallelLoopJob(Func& func_, int64_t rows_, int64_t step_size_, int64_t step_count_)
        : func(func_), rows(rows_), step_size(step_size_), step_count(step_count_)
    {}

    /* processes steps until none are left. after_step returns true to cancel the remaining steps */
    template <typename AfterStep>
    void run(AfterStep&& after_step) noexcept
    {
        for (;;) {
            int64_t step = next_step.fetch_add(1, std::memory_order_relaxed);
            if (step >= step_count) return;
            /* skip work after an exception or interrupt */
            if (cancelled.load(std::memory_order_relaxed)) continue;

            try {
                int64_t row = step * step_size;
                func(row, std::min(row + step_size, rows));
            }
            catch (...) {
                cancelled.store(true, std::memory_order_relaxed);
                /* only store first exception */
                if (exceptions_occurred.fetch_add(1) == 0) exception = std::current_exception();
            }

            if (after_step()) cancelled.store(true, std::memory_order_relaxed);
        }
    }

    void work() noexcept override
    {
        run([] {
            return false;
        });
    }
};

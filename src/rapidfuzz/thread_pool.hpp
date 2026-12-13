#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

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
                m_threads.emplace_back([this] { worker_loop(); });
        }
        catch (...) {
            /* keep the threads that were started */
        }
        return m_threads.size();
    }

    size_t size()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_threads.size();
    }

    /* hands job to up to wanted threads */
    void submit(Job& job, size_t wanted)
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            job.wanted = wanted;
            m_jobs.push_back(&job);
        }
        if (wanted == 1)
            m_work_cv.notify_one();
        else
            m_work_cv.notify_all();
    }

    /**
     * @brief waits until all threads working on job are done
     * @return false when timeout passed first
     */
    template <typename Rep, typename Period>
    bool wait_for(Job& job, const std::chrono::duration<Rep, Period>& timeout)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_done_cv.wait_for(lock, timeout, [&] { return job.finished && job.running == 0; });
    }

private:
    Job* next_job()
    {
        for (Job* job : m_jobs)
            if (job->claimed < job->wanted) return job;
        return nullptr;
    }

    void worker_loop() noexcept
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        for (;;) {
            Job* job = nullptr;
            m_work_cv.wait(lock, [&] { return m_stop || (job = next_job()) != nullptr; });
            if (m_stop) return;

            job->claimed++;
            job->running++;
            lock.unlock();
            job->work();
            lock.lock();

            /* work() only returns when no work is left, so no other thread needs to join */
            if (!job->finished) {
                job->finished = true;
                m_jobs.erase(std::find(m_jobs.begin(), m_jobs.end(), job));
            }
            if (--job->running == 0) m_done_cv.notify_all();
        }
    }

    /* guards all members below and the bookkeeping inside the queued jobs */
    std::mutex m_mutex;
    std::condition_variable m_work_cv;
    std::condition_variable m_done_cv;
    std::vector<std::thread> m_threads;
    std::vector<Job*> m_jobs;
    bool m_stop = false;
};

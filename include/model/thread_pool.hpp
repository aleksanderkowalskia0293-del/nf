#pragma once
// =============================================================================
// NanoForge — Thread Pool
//
// Persistent worker pool used by ops::parallel_for.
//
// Design (v2):
//   * Every run() call owns a stack-allocated Batch; workers AND the calling
//     thread claim chunks from it with an atomic counter. Several callers (e.g.
//     two models generating on two threads) can therefore run concurrently —
//     the previous version shared one `pending_` counter and was only safe for a
//     single caller.
//   * The calling thread participates instead of idling.
//   * Dynamic chunking: a batch is split into ~2x more chunks than threads, so a
//     slow core (hybrid P/E CPUs, preempted thread) no longer stalls the batch.
//   * Workers spin briefly before parking on a condition variable, and callers
//     only issue a notify when somebody is actually asleep. A decode token makes
//     hundreds of back-to-back dispatches; paying a futex sleep/wake on each was
//     the dominant fixed cost.
//   * No std::function copies: the callable is passed as (context, trampoline).
//   * Exceptions thrown by a job are captured and rethrown on the calling thread.
//   * NF_THREADS=<n> overrides the thread count (e.g. to ignore SMT siblings).
// =============================================================================
#include <thread>
#include <vector>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <algorithm>
#include <exception>
#include <cstdlib>
#include <cstdint>
#if defined(_MSC_VER)
#  include <intrin.h>
#endif

namespace nf {

inline void cpu_relax () {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause ();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause ();
#else
    std::this_thread::yield ();
#endif
}

class ThreadPool {
public:
    using Tramp = void (*) (void*, int64_t, int64_t);

    explicit ThreadPool (int n_threads) {
        // n_threads counts the caller too: spawn n_threads-1 workers.
        int workers = std::max (0, n_threads - 1);
        workers_.reserve (workers);
        for (int i = 0; i < workers; ++i)
            workers_.emplace_back ([this] { worker_loop (); });
    }

    ~ThreadPool () {
        {
            std::lock_guard<std::mutex> lk (mtx_);
            stop_.store (true);
        }
        cv_.notify_all ();
        for (auto& t : workers_) t.join ();
    }
    ThreadPool (ThreadPool const&) = delete;
    ThreadPool& operator= (ThreadPool const&) = delete;

    int size () const { return static_cast<int> (workers_.size ()) + 1; }

    // Run fn(lo, hi) over [0, total) split into at most `n_jobs`-way parallelism.
    // Blocks until every chunk finished. Safe to call concurrently from several
    // threads; a nested call from inside a job runs inline.
    template <class F>
    void run (int64_t total, int n_jobs, F&& fn) {
        using Fn = std::remove_reference_t<F>;
        run_impl (total, n_jobs, [] (void* c, int64_t lo, int64_t hi) { (*static_cast<Fn*> (c)) (lo, hi); }, const_cast<void*> (static_cast<const void*> (&fn)));
    }

    void run_impl (int64_t total, int n_jobs, Tramp tramp, void* ctx) {
        if (total <= 0) return;
        if (n_jobs < 1) n_jobs = 1;
        const int par = static_cast<int> (std::min<int64_t> (std::min (n_jobs, size ()), total));
        // Inline when: tiny, no workers, or called from inside a job.
        if (par <= 1 || in_pool_job_) {
            tramp (ctx, 0, total);
            return;
        }

        // ~2 chunks per thread for load balance, never more chunks than items.
        int64_t chunks = std::min<int64_t> (total, (int64_t) par * 2);
        if (n_jobs >= total) chunks = total; // caller wants one item per job
        Batch b;
        b.tramp = tramp;
        b.ctx = ctx;
        b.total = total;
        b.n_chunks = static_cast<int> (chunks);
        b.chunk = (total + chunks - 1) / chunks;
        b.n_chunks = static_cast<int> ((total + b.chunk - 1) / b.chunk);

        {
            std::lock_guard<std::mutex> lk (mtx_);
            batches_.push_back (&b);
            n_batches_.fetch_add (1, std::memory_order_release);
        }
        if (sleepers_.load (std::memory_order_acquire) > 0) cv_.notify_all ();

        // Caller works too.
        const bool prev = in_pool_job_;
        in_pool_job_ = true;
        work_on (b);
        in_pool_job_ = prev;

        // Wait for chunks claimed by workers to finish.
        for (int spins = 0; b.done.load (std::memory_order_acquire) < b.n_chunks; ++spins) {
            if (spins < 4000)
                cpu_relax ();
            else
                std::this_thread::yield ();
        }
        { // unpublish, then wait until no worker still references the batch
            std::lock_guard<std::mutex> lk (mtx_);
            batches_.erase (std::find (batches_.begin (), batches_.end (), &b));
            n_batches_.fetch_sub (1, std::memory_order_release);
        }
        while (b.refs.load (std::memory_order_acquire) != 0) cpu_relax ();

        if (b.error) std::rethrow_exception (b.error);
    }

    // True while the current thread is executing a pool job.
    static inline thread_local bool in_pool_job_ = false;

private:
    struct Batch {
        Tramp tramp{nullptr};
        void* ctx{nullptr};
        int64_t total{0};
        int64_t chunk{1};
        int n_chunks{0};
        std::atomic<int> next{0};
        std::atomic<int> done{0};
        std::atomic<int> refs{0};
        std::mutex err_mtx;
        std::exception_ptr error;
    };

    static void work_on (Batch& b) {
        for (;;) {
            int i = b.next.fetch_add (1, std::memory_order_relaxed);
            if (i >= b.n_chunks) return;
            int64_t lo = (int64_t) i * b.chunk;
            int64_t hi = std::min<int64_t> (b.total, lo + b.chunk);
            try {
                b.tramp (b.ctx, lo, hi);
            }
            catch (...) {
                std::lock_guard<std::mutex> lk (b.err_mtx);
                if (!b.error) b.error = std::current_exception ();
            }
            b.done.fetch_add (1, std::memory_order_release);
        }
    }

    Batch* acquire () {
        std::lock_guard<std::mutex> lk (mtx_);
        for (Batch* b : batches_)
            if (b->next.load (std::memory_order_relaxed) < b->n_chunks) {
                b->refs.fetch_add (1, std::memory_order_acq_rel);
                return b;
            }
        return nullptr;
    }

    void worker_loop () {
        in_pool_job_ = true;
        int idle = 0;
        for (;;) {
            if (n_batches_.load (std::memory_order_acquire) > 0) {
                if (Batch* b = acquire ()) {
                    work_on (*b);
                    b->refs.fetch_sub (1, std::memory_order_acq_rel);
                    idle = 0;
                    continue;
                }
            }
            if (stop_.load ()) return;
            if (++idle < kSpin) { // brief spin: next dispatch is usually microseconds away
                cpu_relax ();
                continue;
            }
            std::unique_lock<std::mutex> lk (mtx_);
            sleepers_.fetch_add (1, std::memory_order_release);
            cv_.wait (lk, [this] { return stop_.load () || !batches_.empty (); });
            sleepers_.fetch_sub (1, std::memory_order_release);
            idle = 0;
        }
    }

    static constexpr int kSpin = 20000;

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<Batch*> batches_;
    std::atomic<int> n_batches_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
};

inline int configured_thread_count () {
    if (const char* e = std::getenv ("NF_THREADS")) {
        int v = std::atoi (e);
        if (v >= 1) return v;
    }
    return std::max (1, static_cast<int> (std::thread::hardware_concurrency ()));
}

inline ThreadPool& global_thread_pool () {
    static ThreadPool pool (configured_thread_count ());
    return pool;
}

} // namespace nf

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
//   * NUMA (opt-in, see numa.hpp): workers can be pinned to their node's CPUs
//     and, in `split` mode, a batch is divided into one contiguous ROW BLOCK per
//     node. A worker drains its own node's block first and only then steals from
//     the others, so each node mostly reads weight rows that live in its own
//     memory while load balance is preserved. With NF_NUMA unset the pool has a
//     single group and behaves exactly as before.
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
#include "numa.hpp"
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

    explicit ThreadPool (int n_threads) : ThreadPool (n_threads, numa::Plan{}) {}

    ThreadPool (int n_threads, numa::Plan plan) : plan_ (std::move (plan)) {
        // n_threads counts the caller too: spawn n_threads-1 workers.
        int workers = std::max (0, n_threads - 1);
        workers_.reserve (workers);
        for (int i = 0; i < workers; ++i)
            workers_.emplace_back ([this, i] { worker_loop (i); });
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
        b.chunk = (total + chunks - 1) / chunks;

        // NUMA-sticky grouping: one contiguous row block per node, boundaries
        // numa::block_begin(total, G, g) -- the same formula that places the
        // weight rows -- each split into chunks of `chunk` rows. G == 1 is
        // exactly the classic single-queue behaviour.
        int G = 1;
        const int nodes = (int) plan_.node_cpus.size ();
        if (plan_.sticky && nodes > 1 && chunks >= 2 * (int64_t) nodes) G = std::min (nodes, Batch::kMaxGroups);
        b.groups = G;
        int n_chunks = 0;
        for (int g = 0; g < G; ++g) {
            b.lo[g] = numa::block_begin (total, G, g);
            int64_t hi = numa::block_begin (total, G, g + 1);
            b.ng[g] = (int) ((hi - b.lo[g] + b.chunk - 1) / b.chunk);
            b.gnext[g].store (0, std::memory_order_relaxed);
            n_chunks += b.ng[g];
        }
        b.lo[G] = total;
        b.n_chunks = n_chunks;

        {
            std::lock_guard<std::mutex> lk (mtx_);
            batches_.push_back (&b);
            n_batches_.fetch_add (1, std::memory_order_release);
        }
        if (sleepers_.load (std::memory_order_acquire) > 0) cv_.notify_all ();

        // Caller works too.
        const bool prev = in_pool_job_;
        in_pool_job_ = true;
        work_on (b, -1);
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
    // Node index this thread was assigned by the NUMA plan (-1: caller / unassigned).
    static inline thread_local int tls_home_ = -1;
    static int current_home () { return tls_home_; }

private:
    struct Batch {
        Tramp tramp{nullptr};
        void* ctx{nullptr};
        int64_t total{0};
        int64_t chunk{1};
        int n_chunks{0}; // total chunks over all groups
        static constexpr int kMaxGroups = 16;
        int groups{1};
        int64_t lo[kMaxGroups + 1]{};       // row boundaries of each group
        int ng[kMaxGroups]{};               // chunks in each group
        std::atomic<int> gnext[kMaxGroups]; // next unclaimed chunk of each group
        std::atomic<int> done{0};
        std::atomic<int> refs{0};
        std::mutex err_mtx;
        std::exception_ptr error;
    };

    static bool has_work (Batch const& b) {
        for (int g = 0; g < b.groups; ++g)
            if (b.gnext[g].load (std::memory_order_relaxed) < b.ng[g]) return true;
        return false;
    }

    // `home` = the node group this thread prefers (-1: caller / no preference).
    // It drains that group first, then steals from the others in ring order.
    static void work_on (Batch& b, int home) {
        const int G = b.groups;
        const int start = home >= 0 ? home % G : 0;
        for (int off = 0; off < G; ++off) {
            const int g = (start + off) % G;
            for (;;) {
                int j = b.gnext[g].fetch_add (1, std::memory_order_relaxed);
                if (j >= b.ng[g]) break;
                int64_t lo = b.lo[g] + (int64_t) j * b.chunk;
                int64_t hi = std::min<int64_t> (b.lo[g + 1], lo + b.chunk);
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
    }

    Batch* acquire () {
        std::lock_guard<std::mutex> lk (mtx_);
        for (Batch* b : batches_)
            if (has_work (*b)) {
                b->refs.fetch_add (1, std::memory_order_acq_rel);
                return b;
            }
        return nullptr;
    }

    void worker_loop (int index) {
        in_pool_job_ = true;
        const int home = index < (int) plan_.worker_node.size () ? plan_.worker_node[index] : -1;
        tls_home_ = home;
        if (plan_.pin && home >= 0 && home < (int) plan_.node_cpus.size ())
            numa::pin_current_thread (plan_.node_cpus[home]);
        int idle = 0;
        for (;;) {
            if (n_batches_.load (std::memory_order_acquire) > 0) {
                if (Batch* b = acquire ()) {
                    work_on (*b, home);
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

    numa::Plan plan_;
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
    int hw = static_cast<int> (std::thread::hardware_concurrency ());
    // With NUMA on, use the CPUs of the selected nodes (NF_NUMA_NODES may exclude some).
    if (numa::config ().mode != numa::Mode::OFF) hw = numa::config ().selected_cpus ();
    return std::max (1, hw);
}

inline ThreadPool& global_thread_pool () {
    static ThreadPool pool = [] {
        const int n = configured_thread_count ();
        numa::Plan plan = numa::make_plan (numa::config (), n);
        // The calling thread works as a member of node 0 (see make_plan), so in
        // an opt-in NUMA mode the thread that creates the pool is pinned there.
        if (plan.pin && !plan.node_cpus.empty ()) numa::pin_current_thread (plan.node_cpus[0]);
        return ThreadPool (n, std::move (plan));
    }();
    return pool;
}

} // namespace nf

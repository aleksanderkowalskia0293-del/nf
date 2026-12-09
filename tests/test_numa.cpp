// =============================================================================
// NanoForge Tests — NUMA support (v1.2.2)
// Runs on any machine (incl. single-node): topology/plan logic is tested on
// synthetic topologies, the scheduler on simulated nodes, the Linux mbind path
// as a smoke test. Real cross-node PERFORMANCE needs real NUMA hardware.
// =============================================================================
#include "thread_pool.hpp"
#include "numa_place.hpp"
#include <atomic>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#  include <sys/mman.h>
#endif

using namespace nf;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond)                                                \
    do {                                                           \
        if (!(cond)) {                                             \
            std::cerr << "FAIL [" << __LINE__ << "]: " #cond "\n"; \
            ++g_fail;                                              \
        }                                                          \
        else                                                       \
            ++g_pass;                                              \
    } while (0)
#define CHECK_MSG(cond, msg)                                                       \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "FAIL [" << __LINE__ << "]: " #cond " — " << msg << "\n"; \
            ++g_fail;                                                              \
        }                                                                          \
        else                                                                       \
            ++g_pass;                                                              \
    } while (0)

static numa::Topology topo (std::vector<int> cpus_per_node) {
    numa::Topology t;
    int next = 0;
    for (size_t g = 0; g < cpus_per_node.size (); ++g) {
        t.node_ids.push_back ((int) g);
        t.node_cpus.emplace_back ();
        for (int i = 0; i < cpus_per_node[g]; ++i) t.node_cpus.back ().push_back (next++);
    }
    return t;
}

static void test_parse () {
    using V = std::vector<int>;
    CHECK (numa::parse_cpulist ("0-3,8,10-11\n") == (V{0, 1, 2, 3, 8, 10, 11}));
    CHECK (numa::parse_cpulist ("5") == (V{5}));
    CHECK (numa::parse_cpulist ("") == V{});
    CHECK (numa::parse_cpulist (" 2 - 4 , 9 ") == (V{2, 3, 4, 9}));
    CHECK (numa::parse_cpulist ("garbage,3,x-") == (V{3}));
}

static void test_config () {
    auto two = topo ({4, 4});
    CHECK (numa::make_config (nullptr, nullptr, nullptr, nullptr, two).mode == numa::Mode::OFF); // default off
    CHECK (numa::make_config ("off", nullptr, nullptr, nullptr, two).mode == numa::Mode::OFF);
    CHECK (numa::make_config ("bogus", nullptr, nullptr, nullptr, two).mode == numa::Mode::OFF);
    CHECK (numa::make_config ("AUTO", nullptr, nullptr, nullptr, two).mode == numa::Mode::SPLIT);      // multi-node -> split
    CHECK (numa::make_config ("auto", nullptr, nullptr, nullptr, topo ({8})).mode == numa::Mode::OFF); // single node -> off
    CHECK (numa::make_config ("pin", nullptr, nullptr, nullptr, two).mode == numa::Mode::PIN);
    CHECK (numa::make_config ("interleave", nullptr, nullptr, nullptr, two).mode == numa::Mode::INTERLEAVE);

    auto c = numa::make_config ("auto", "1", nullptr, nullptr, two); // restrict to node 1 -> pin there
    CHECK (c.mode == numa::Mode::PIN && c.topo.n_nodes () == 1 && c.topo.node_ids[0] == 1 && c.selected_cpus () == 4);
    CHECK (!c.sticky () && !c.place ());
    c = numa::make_config ("split", "7", nullptr, nullptr, two); // unknown node list is ignored
    CHECK (c.topo.n_nodes () == 2 && !c.restricted);
    c = numa::make_config ("split", nullptr, "4", nullptr, topo ({8})); // simulate 4 nodes on 1
    CHECK (c.topo.n_nodes () == 4 && c.topo.simulated && c.sticky ());
    CHECK (!c.pin () && !c.place ()); // simulated: never touches the OS
    CHECK (numa::make_config ("split", nullptr, nullptr, nullptr, two).sticky ());
    CHECK (!numa::make_config ("pin", nullptr, nullptr, nullptr, two).sticky ());
    CHECK (numa::make_config ("split", nullptr, nullptr, "1", two).verbose);
}

static void test_plan () {
    for (auto const& cpus : std::vector<std::vector<int>>{{4, 4}, {6, 2}, {4, 4, 4, 4}, {1, 7}, {3}, {2, 2, 2}}) {
        for (int n : {1, 2, 3, 5, 7, 8, 16, 33}) {
            auto cfg = numa::make_config ("split", nullptr, nullptr, nullptr, topo (cpus));
            auto p = numa::make_plan (cfg, n);
            CHECK_MSG ((int) p.worker_node.size () == n - 1, "n=" << n << " nodes=" << cpus.size ());
            for (int w : p.worker_node) CHECK (w >= 0 && w < (int) cpus.size ());
        }
    }
    // 8 threads on 2x4: caller + 3 workers on node 0, 4 workers on node 1.
    auto p = numa::make_plan (numa::make_config ("split", nullptr, nullptr, nullptr, topo ({4, 4})), 8);
    int c0 = (int) std::count (p.worker_node.begin (), p.worker_node.end (), 0);
    int c1 = (int) std::count (p.worker_node.begin (), p.worker_node.end (), 1);
    CHECK (c0 == 3 && c1 == 4);
    // proportional to CPUs: 6+2 cpus, 8 threads -> node 1 gets 2 threads
    p = numa::make_plan (numa::make_config ("split", nullptr, nullptr, nullptr, topo ({6, 2})), 8);
    CHECK (std::count (p.worker_node.begin (), p.worker_node.end (), 1) == 2);
    // off -> empty plan (== old behaviour)
    p = numa::make_plan (numa::make_config ("off", nullptr, nullptr, nullptr, topo ({4, 4})), 8);
    CHECK (p.worker_node.empty () && !p.pin && !p.sticky);
}

// Every index in [0,total) is visited exactly once, whatever the plan.
static void coverage (ThreadPool& pool, int64_t total, int n_jobs, const char* what) {
    std::vector<std::atomic<int>> hit (total);
    for (auto& h : hit) h = 0;
    pool.run (total, n_jobs, [&] (int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) hit[i].fetch_add (1);
    });
    bool ok = true;
    for (int64_t i = 0; i < total && ok; ++i) ok = hit[i] == 1;
    CHECK_MSG (ok, what << " total=" << total << " n_jobs=" << n_jobs);
}

static numa::Plan sticky_plan (std::vector<int> cpus, int n_threads) {
    auto p = numa::make_plan (numa::make_config ("split", nullptr, nullptr, nullptr, topo (cpus)), n_threads);
    p.pin = false; // never touch real affinity in tests
    return p;
}

static void test_scheduler_coverage () {
    std::mt19937 rng (5);
    for (auto cpus : std::vector<std::vector<int>>{{4, 4}, {2, 2, 2, 2}, {1, 7, 3}}) {
        ThreadPool pool (6, sticky_plan (cpus, 6));
        for (int rep = 0; rep < 300; ++rep) {
            int64_t total = 1 + (int64_t) (rng () % 700);
            if (rep % 17 == 0) total = 1 + rng () % 5;
            int n_jobs = 1 + (int) (rng () % 9);
            coverage (pool, total, n_jobs, "sticky");
        }
        coverage (pool, 1000000, 6, "sticky-large");
    }
    ThreadPool classic (4); // no plan: original path
    for (int rep = 0; rep < 200; ++rep) coverage (classic, 1 + rng () % 500, 1 + (int) (rng () % 6), "classic");
    ThreadPool single (1);
    coverage (single, 123, 4, "single-thread");

    // exceptions still propagate from any group
    ThreadPool pool (4, sticky_plan ({2, 2}, 4));
    bool threw = false;
    try {
        pool.run (64, 4, [&] (int64_t lo, int64_t) { if (lo >= 32) throw std::runtime_error ("boom"); });
    }
    catch (std::runtime_error const&) {
        threw = true;
    }
    CHECK (threw);
    coverage (pool, 100, 4, "after-exception");

    // nested run() inside a job executes inline and stays correct
    std::atomic<long> sum{0};
    pool.run (16, 4, [&] (int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i)
            pool.run (10, 4, [&] (int64_t a, int64_t b) { sum += b - a; });
    });
    CHECK (sum == 160);

    // several callers at once
    std::vector<std::thread> callers;
    std::atomic<int> bad{0};
    for (int c = 0; c < 3; ++c)
        callers.emplace_back ([&, c] {
            for (int rep = 0; rep < 100; ++rep) {
                int64_t total = 50 + c * 37 + rep;
                std::vector<std::atomic<int>> hit (total);
                for (auto& h : hit) h = 0;
                pool.run (total, 4, [&] (int64_t lo, int64_t hi) { for (int64_t i = lo; i < hi; ++i) hit[i]++; });
                for (auto& h : hit)
                    if (h != 1) ++bad;
            }
        });
    for (auto& t : callers) t.join ();
    CHECK (bad == 0);
}

// Sticky scheduling should make a worker handle (mostly) its OWN node's row
// block. Timing-based, so the bar is loose: random assignment over 4 nodes
// would score ~0.25.
static void test_scheduler_locality () {
    const int NODES = 4, THREADS = 8, TOTAL = 64;
    ThreadPool pool (THREADS, sticky_plan ({2, 2, 2, 2}, THREADS));
    long local = 0, all = 0;
    for (int rep = 0; rep < 60; ++rep) {
        pool.run (TOTAL, THREADS, [&] (int64_t lo, int64_t hi) {
            std::this_thread::sleep_for (std::chrono::microseconds (300));
            int owner = 0;
            for (int g = 0; g < NODES; ++g)
                if (lo >= numa::block_begin (TOTAL, NODES, g)) owner = g;
            int me = ThreadPool::current_home ();
            if (me < 0) me = 0; // the caller counts as node 0
            ++all;
            if (me == owner) ++local;
            (void) hi;
        });
    }
    double frac = (double) local / (double) all;
    std::cout << "  sticky locality (4 simulated nodes, 8 threads): " << (int) (frac * 100) << "% of chunks on the owning node\n";
    CHECK_MSG (frac > 0.6, "locality " << frac);
}

static void test_placement_smoke () {
#if defined(__linux__)
    const size_t len = 8u << 20;
    void* m = mmap (nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK (m != MAP_FAILED);
    if (m == MAP_FAILED) return;
    numa::touch_pages (m, len);
    auto real = numa::detect_topology ();
    bool ok = numa::bind_pages (m, len, {real.node_ids[0]}, false);
    std::cout << "  mbind(bind, node " << real.node_ids[0] << ") on this machine: " << (ok ? "ok" : "refused (sandbox/permissions?)") << "\n";
    // Row-block maths through place_weights with a hand-made 2-"node" config that maps both blocks to
    // the real node 0, so the call path (f32 / f16 / quantised, odd row counts) runs end to end.
    numa::Config cfg;
    cfg.mode = numa::Mode::SPLIT;
    cfg.topo.node_ids = {real.node_ids[0], real.node_ids[0]};
    cfg.topo.node_cpus = {real.node_cpus[0], real.node_cpus[0]};
    CHECK (cfg.place ());
    std::unordered_map<std::string, Tensor> ts;
    const int R = 1001, K = 700; // ~2.8 MB f32, odd row count
    ts["w32"] = Tensor::from_ptr ((float*) m, Shape{R, K});
    ts["w16"] = Tensor::from_half_ptr ((const uint16_t*) m, Shape{R, 1500});
    ts["bias"] = Tensor ({16});
    auto st = numa::place_weights (ts, cfg);
    CHECK (st.tensors == 2);
    if (ok) CHECK_MSG (st.refused == 0, "refused " << st.refused);
    // Row boundaries are exact and cover every row once.
    for (int G : {1, 2, 3, 4, 7}) {
        CHECK (numa::block_begin (R, G, 0) == 0 && numa::block_begin (R, G, G) == R);
        for (int g = 0; g < G; ++g) CHECK (numa::block_begin (R, G, g) <= numa::block_begin (R, G, g + 1));
    }
    munmap (m, len);
#else
    std::cout << "  (placement smoke test skipped: not Linux)\n";
#endif
}

int main () {
    std::cout << "=== NanoForge NUMA tests ===\n";
    auto t = numa::detect_topology ();
    std::cout << "  detected: " << t.n_nodes () << " node(s), " << t.total_cpus () << " cpu(s)\n";
    CHECK (t.n_nodes () >= 1 && t.total_cpus () >= 1);
    test_parse ();
    test_config ();
    test_plan ();
    test_scheduler_coverage ();
    test_scheduler_locality ();
    test_placement_smoke ();
    std::cout << "\n"
              << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail ? 1 : 0;
}

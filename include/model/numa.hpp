#pragma once
// =============================================================================
// NanoForge — NUMA support (v1.2.2)
//
// Why: token decode is memory-bandwidth bound. On a multi-socket / multi-die
// machine the weights live in whichever node's RAM they were paged into, and a
// dynamic thread pool reads them from ANY node, so roughly (N-1)/N of all
// weight traffic crosses the inter-node link. These pieces fix that:
//
//   * topology  : which logical CPUs belong to which NUMA node (Linux sysfs,
//                 Windows NUMA API), honouring taskset/cgroup/process masks.
//   * pinning   : pool workers are confined to their node's CPUs.
//   * placement : weight rows are bound/migrated to the node whose threads
//                 will read them (split), or spread evenly (interleave).
//   * sticky scheduling (thread_pool.hpp): in `split` mode each node's
//                 workers take the row-block that lives on their node first
//                 and only then steal from others (load balance is kept).
//
// Everything is OPT-IN and a strict no-op when off:
//
//   NF_NUMA=off          (default) behaviour identical to v1.2.1
//   NF_NUMA=auto         split on a multi-node machine; pin if NF_NUMA_NODES
//                        selects one node; otherwise off
//   NF_NUMA=pin          pin workers to their node, dynamic scheduling
//   NF_NUMA=split        pin + sticky scheduling + weight-row placement
//   NF_NUMA=interleave   pin + interleave weight pages over the nodes
//   NF_NUMA_NODES=0,1    use only these nodes (threads default to their CPUs)
//   NF_NUMA_FAKE=<n>     SIMULATE n nodes (no pinning/placement; for testing
//                        the scheduler on single-node machines)
//   NF_NUMA_VERBOSE=1    log the topology and decisions to stderr
//   NF_THREADS=<n>       still wins for the total thread count
//
// Limits: memory placement is Linux-only (mbind). On Windows, pinning and
// sticky scheduling work (processor-group aware) but file-mapped weight pages
// cannot be migrated; use interleave via the OS or `start /NODE`.
// =============================================================================
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  include <windows.h>
#elif defined(__linux__)
#  include <dirent.h>
#  include <pthread.h>
#  include <sched.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#  include <fstream>
#  include <sstream>
#endif

namespace nf {
namespace numa {

enum class Mode { OFF,
                  PIN,
                  SPLIT,
                  INTERLEAVE };

inline const char* mode_name (Mode m) {
    switch (m) {
        case Mode::OFF: return "off";
        case Mode::PIN: return "pin";
        case Mode::SPLIT: return "split";
        case Mode::INTERLEAVE: return "interleave";
    }
    return "off";
}

// "0-3,8,10-11" -> {0,1,2,3,8,10,11}. Tolerates spaces/newlines; ignores junk.
inline std::vector<int> parse_cpulist (std::string const& s) {
    std::vector<int> out;
    size_t i = 0;
    auto num = [&] (int& v) {
        while (i < s.size () && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
        if (i >= s.size () || s[i] < '0' || s[i] > '9') return false;
        long long x = 0;
        while (i < s.size () && s[i] >= '0' && s[i] <= '9') x = x * 10 + (s[i++] - '0');
        v = (int) std::min<long long> (x, 1 << 20);
        return true;
    };
    while (i < s.size ()) {
        int a;
        if (!num (a)) {
            ++i;
            continue;
        }
        int b = a;
        while (i < s.size () && (s[i] == ' ' || s[i] == '\t')) ++i;
        if (i < s.size () && s[i] == '-') {
            ++i;
            if (!num (b)) b = a;
        }
        for (int c = a; c <= b && c - a < 65536; ++c) out.push_back (c);
    }
    return out;
}

struct Topology {
    std::vector<int> node_ids;               // OS node ids, ascending
    std::vector<std::vector<int>> node_cpus; // logical CPUs per node (global ids)
    bool simulated{false};
    int n_nodes () const { return (int) node_ids.size (); }
    int total_cpus () const {
        int n = 0;
        for (auto const& c : node_cpus) n += (int) c.size ();
        return n;
    }
};

inline std::vector<int> allowed_cpus () {
    std::vector<int> v;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO (&set);
    if (sched_getaffinity (0, sizeof (set), &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET (c, &set)) v.push_back (c);
#endif
    if (v.empty ()) {
        int n = std::max (1u, std::thread::hardware_concurrency ());
        for (int c = 0; c < n; ++c) v.push_back (c);
    }
    return v;
}

// Drop CPUs not in `allowed` and nodes left empty.
inline void restrict_to_allowed (Topology& t, std::vector<int> const& allowed) {
    Topology o;
    for (size_t i = 0; i < t.node_ids.size (); ++i) {
        std::vector<int> c;
        for (int cpu : t.node_cpus[i])
            if (std::find (allowed.begin (), allowed.end (), cpu) != allowed.end ()) c.push_back (cpu);
        if (c.empty ()) continue;
        o.node_ids.push_back (t.node_ids[i]);
        o.node_cpus.push_back (std::move (c));
    }
    o.simulated = t.simulated;
    t = std::move (o);
}

// Split CPUs into n virtual nodes (testing aid; works with fewer CPUs than n).
inline Topology fake_topology (int n, std::vector<int> const& cpus) {
    Topology t;
    t.simulated = true;
    n = std::max (1, std::min (n, 16));
    t.node_ids.resize (n);
    t.node_cpus.resize (n);
    for (int g = 0; g < n; ++g) {
        t.node_ids[g] = g;
        size_t lo = cpus.size () * g / n, hi = cpus.size () * (g + 1) / n;
        for (size_t i = lo; i < hi; ++i) t.node_cpus[g].push_back (cpus[i]);
        if (t.node_cpus[g].empty () && !cpus.empty ()) t.node_cpus[g].push_back (cpus[g % cpus.size ()]);
    }
    return t;
}

inline Topology detect_topology () {
    Topology t;
#if defined(_WIN32)
    ULONG highest = 0;
    if (GetNumaHighestNodeNumber (&highest)) {
        for (ULONG n = 0; n <= highest; ++n) {
            GROUP_AFFINITY ga{};
            if (!GetNumaNodeProcessorMaskEx ((USHORT) n, &ga) || ga.Mask == 0) continue;
            std::vector<int> cpus;
            for (int b = 0; b < 64; ++b)
                if ((ga.Mask >> b) & 1) cpus.push_back ((int) ga.Group * 64 + b);
            t.node_ids.push_back ((int) n);
            t.node_cpus.push_back (std::move (cpus));
        }
    }
#elif defined(__linux__)
    std::vector<int> ids;
    if (DIR* d = opendir ("/sys/devices/system/node")) {
        while (dirent* e = readdir (d)) {
            std::string n = e->d_name;
            if (n.size () > 4 && n.compare (0, 4, "node") == 0 &&
                n.find_first_not_of ("0123456789", 4) == std::string::npos)
                ids.push_back (std::atoi (n.c_str () + 4));
        }
        closedir (d);
    }
    std::sort (ids.begin (), ids.end ());
    for (int id : ids) {
        std::ifstream f ("/sys/devices/system/node/node" + std::to_string (id) + "/cpulist");
        std::stringstream ss;
        ss << f.rdbuf ();
        auto cpus = parse_cpulist (ss.str ());
        if (cpus.empty ()) continue; // memory-only node (CXL, HBM): no CPUs to pin
        t.node_ids.push_back (id);
        t.node_cpus.push_back (std::move (cpus));
    }
    restrict_to_allowed (t, allowed_cpus ());
#endif
    if (t.node_ids.empty ()) { // unknown platform / no sysfs: one node, everything
        t.node_ids = {0};
        t.node_cpus = {allowed_cpus ()};
    }
    return t;
}

struct Config {
    Mode mode{Mode::OFF};
    bool verbose{false};
    Topology topo; // AFTER NF_NUMA_NODES filtering
    bool restricted{false};

    bool pin () const { return mode != Mode::OFF && !topo.simulated; }
    bool sticky () const { return mode == Mode::SPLIT && topo.n_nodes () > 1; }
    bool place () const { return (mode == Mode::SPLIT || mode == Mode::INTERLEAVE) && !topo.simulated && topo.n_nodes () > 1; }
    int selected_cpus () const { return topo.total_cpus (); }
};

// Pure: turn the raw env strings + a topology into a Config (testable).
inline Config make_config (const char* e_mode, const char* e_nodes, const char* e_fake,
                           const char* e_verbose, Topology topo) {
    Config c;
    c.verbose = e_verbose && *e_verbose && std::string (e_verbose) != "0";
    if (e_fake && std::atoi (e_fake) > 1) {
        std::vector<int> all;
        for (auto const& v : topo.node_cpus) all.insert (all.end (), v.begin (), v.end ());
        topo = fake_topology (std::atoi (e_fake), all);
    }
    if (e_nodes && *e_nodes) {
        auto want = parse_cpulist (e_nodes);
        Topology o;
        for (size_t i = 0; i < topo.node_ids.size (); ++i)
            if (std::find (want.begin (), want.end (), topo.node_ids[i]) != want.end ()) {
                o.node_ids.push_back (topo.node_ids[i]);
                o.node_cpus.push_back (topo.node_cpus[i]);
            }
        o.simulated = topo.simulated;
        if (!o.node_ids.empty ()) { // an all-unknown list is ignored rather than leaving no CPUs
            topo = std::move (o);
            c.restricted = true;
        }
    }
    c.topo = std::move (topo);

    std::string m = e_mode ? e_mode : "off";
    for (auto& ch : m) ch = (char) std::tolower ((unsigned char) ch);
    if (m == "pin")
        c.mode = Mode::PIN;
    else if (m == "split")
        c.mode = Mode::SPLIT;
    else if (m == "interleave")
        c.mode = Mode::INTERLEAVE;
    else if (m == "auto" || m == "1" || m == "on") {
        if (c.topo.n_nodes () > 1)
            c.mode = Mode::SPLIT;
        else if (c.restricted)
            c.mode = Mode::PIN; // confine to the chosen node
        else
            c.mode = Mode::OFF;
    }
    else
        c.mode = Mode::OFF;
    return c;
}

inline Config const& config () {
    static Config cfg = [] {
        Config c = make_config (std::getenv ("NF_NUMA"), std::getenv ("NF_NUMA_NODES"),
                                std::getenv ("NF_NUMA_FAKE"), std::getenv ("NF_NUMA_VERBOSE"),
                                detect_topology ());
        if (c.verbose) {
            std::fprintf (stderr, "[numa] mode=%s nodes=%d cpus=%d%s%s\n", mode_name (c.mode),
                          c.topo.n_nodes (), c.topo.total_cpus (), c.topo.simulated ? " (simulated)" : "",
                          c.restricted ? " (restricted by NF_NUMA_NODES)" : "");
            for (int i = 0; i < c.topo.n_nodes (); ++i)
                std::fprintf (stderr, "[numa]   node %d: %zu cpus\n", c.topo.node_ids[i], c.topo.node_cpus[i].size ());
        }
        return c;
    }();
    return cfg;
}

// Per-worker assignment handed to ThreadPool.
struct Plan {
    bool pin{false};
    bool sticky{false};
    std::vector<std::vector<int>> node_cpus; // by node INDEX
    std::vector<int> worker_node;            // node index of each worker (size = n_threads-1)
};

// Spread `n_threads` (caller included, as a member of node 0) over the nodes in
// proportion to their CPU counts, every node with CPUs getting at least one
// thread while threads last. Pure and deterministic.
inline Plan make_plan (Config const& cfg, int n_threads) {
    Plan p;
    if (cfg.mode == Mode::OFF || n_threads < 1) return p;
    p.pin = cfg.pin ();
    p.sticky = cfg.sticky ();
    p.node_cpus = cfg.topo.node_cpus;
    const int N = cfg.topo.n_nodes ();
    std::vector<int> share (N, 0);
    int total_cpus = std::max (1, cfg.topo.total_cpus ()), given = 0;
    for (int g = 0; g < N; ++g) {
        share[g] = (int) ((int64_t) n_threads * (int64_t) cfg.topo.node_cpus[g].size () / total_cpus);
        given += share[g];
    }
    for (int g = 0; given < n_threads; g = (g + 1) % N, ++given) ++share[g]; // remainder, front-loaded
    if (n_threads >= N)
        for (int g = 0; g < N; ++g)
            if (share[g] == 0) { // steal one from the largest share
                int big = (int) (std::max_element (share.begin (), share.end ()) - share.begin ());
                if (share[big] > 1) {
                    --share[big];
                    share[g] = 1;
                }
            }
    if (share[0] > 0)
        --share[0]; // the caller occupies one slot on node 0
    else
        for (int g = 1; g < N; ++g)
            if (share[g] > 0) {
                --share[g];
                break;
            }
    for (int g = 0; g < N; ++g)
        for (int i = 0; i < share[g]; ++i) p.worker_node.push_back (g);
    return p;
}

// ---- pinning ----------------------------------------------------------------
inline bool pin_current_thread (std::vector<int> const& cpus) {
    if (cpus.empty ()) return false;
#if defined(_WIN32)
    GROUP_AFFINITY ga{};
    ga.Group = (WORD) (cpus[0] / 64);
    for (int c : cpus)
        if ((WORD) (c / 64) == ga.Group) ga.Mask |= (KAFFINITY) 1 << (c % 64);
    return SetThreadGroupAffinity (GetCurrentThread (), &ga, nullptr) != 0;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO (&set);
    bool any = false;
    for (int c : cpus)
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET (c, &set);
            any = true;
        }
    return any && pthread_setaffinity_np (pthread_self (), sizeof (set), &set) == 0;
#else
    return false;
#endif
}

// ---- memory placement (Linux) ---------------------------------------------
// Bind [p, p+len) to `node` and MOVE pages already resident elsewhere
// (MPOL_MF_MOVE: only pages mapped by this process alone, no privileges
// needed). Trims to whole pages. Returns false if unsupported or refused.
inline bool bind_pages (const void* p, size_t len, std::vector<int> const& nodes, bool interleave) {
#if defined(__linux__) && defined(SYS_mbind)
    if (nodes.empty () || len == 0) return false;
    const uintptr_t pg = (uintptr_t) sysconf (_SC_PAGESIZE);
    uintptr_t a = ((uintptr_t) p + pg - 1) & ~(pg - 1);
    uintptr_t b = ((uintptr_t) p + len) & ~(pg - 1);
    if (b <= a) return true; // nothing page-aligned to place
    int maxn = *std::max_element (nodes.begin (), nodes.end ());
    std::vector<unsigned long> mask ((size_t) maxn / (8 * sizeof (unsigned long)) + 1, 0ul);
    for (int n : nodes) mask[(size_t) n / (8 * sizeof (unsigned long))] |= 1ul << ((size_t) n % (8 * sizeof (unsigned long)));
    const int MPOL_BIND_ = 2, MPOL_INTERLEAVE_ = 3, MPOL_MF_MOVE_ = 1 << 1;
    long r = syscall (SYS_mbind, (void*) a, (unsigned long) (b - a), interleave ? MPOL_INTERLEAVE_ : MPOL_BIND_,
                      mask.data (), (unsigned long) (mask.size () * 8 * sizeof (unsigned long) + 1), MPOL_MF_MOVE_);
    return r == 0;
#else
    (void) p;
    (void) len;
    (void) nodes;
    (void) interleave;
    return false;
#endif
}

// Fault the pages in (reads one byte per page) so a following bind_pages can
// MOVE them; for file-backed weights the page cache is otherwise filled
// wherever the readahead happened to run.
inline void touch_pages (const void* p, size_t len) {
#if defined(__linux__)
    const size_t pg = (size_t) sysconf (_SC_PAGESIZE);
    volatile const unsigned char* c = (volatile const unsigned char*) p;
    unsigned char sink = 0;
    for (size_t i = 0; i < len; i += pg) sink ^= c[i];
    (void) sink;
#else
    (void) p;
    (void) len;
#endif
}

// Row-block that node index g owns when R rows are split over G nodes.
// MUST match ThreadPool's sticky grouping (thread_pool.hpp uses the same formula).
inline int64_t block_begin (int64_t R, int G, int g) { return R * g / G; }

} // namespace numa
} // namespace nf

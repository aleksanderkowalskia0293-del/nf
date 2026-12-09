#pragma once
// =============================================================================
// NanoForge — NUMA weight placement
//
// Applies NF_NUMA=split / interleave to a loaded WeightMap. For `split`, every
// large 2-D weight [rows, K] is cut into one contiguous row block per node,
// using the SAME boundaries the sticky thread pool uses (numa::block_begin), so
// the threads that decode rows [a,b) sit on the node that owns those pages.
//
// Only weights that decode streams row-by-row benefit (all linear layers and
// the tied LM head). Small tensors (norms, biases) are left where they are.
// =============================================================================
#include "numa.hpp"
#include "quant.hpp"
#include "tensor.hpp"
#include <cstdio>
#include <unordered_map>
#include <string>

namespace nf {
namespace numa {

struct PlaceStats {
    int tensors{0};
    int placed{0};  // ranges the kernel accepted
    int refused{0}; // ranges the kernel rejected (e.g. no permission / bad node)
    double gib{0};
};

// One contiguous byte region with `rows` rows of `row_bytes` each.
inline void place_region (const void* base, int64_t rows, int64_t row_bytes, Config const& cfg, PlaceStats& st) {
    if (!base || rows <= 0 || row_bytes <= 0) return;
    const int G = cfg.topo.n_nodes ();
    if (cfg.mode == Mode::INTERLEAVE) {
        touch_pages (base, (size_t) (rows * row_bytes));
        (bind_pages (base, (size_t) (rows * row_bytes), cfg.topo.node_ids, /*interleave*/ true) ? st.placed : st.refused)++;
        return;
    }
    for (int g = 0; g < G; ++g) {
        int64_t r0 = block_begin (rows, G, g), r1 = block_begin (rows, G, g + 1);
        if (r1 <= r0) continue;
        const char* p = (const char*) base + r0 * row_bytes;
        size_t len = (size_t) ((r1 - r0) * row_bytes);
        touch_pages (p, len);
        (bind_pages (p, len, {cfg.topo.node_ids[g]}, /*interleave*/ false) ? st.placed : st.refused)++;
    }
}

template <class Map>
inline PlaceStats place_weights (Map& tensors, Config const& cfg) {
    PlaceStats st;
    if (!cfg.place ()) return st;
    constexpr int64_t kMinBytes = 1 << 20; // below 1 MiB, not worth the syscalls
    for (auto& kv : tensors) {
        Tensor const& t = kv.second;
        if (t.ndim () < 2) continue;
        const int64_t K = t.dim (t.ndim () - 1);
        if (K <= 0) continue;
        const int64_t rows = t.numel () / K;
        if (t.is_quant ()) {
            const int64_t rb = quant::row_bytes (t.qdtype, K);
            if (rows * rb < kMinBytes) continue;
            ++st.tensors;
            place_region (t.qcodes, rows, rb, cfg, st);
            const int64_t sc = quant::scale_count (rows, K, t.qgroup) * 2; // bytes
            place_region (t.qscales, rows, sc / rows, cfg, st);
            st.gib += (double) (rows * rb + sc) / (1024.0 * 1024 * 1024);
        }
        else if (t.is_half ()) {
            if (rows * K * 2 < kMinBytes) continue;
            ++st.tensors;
            place_region (t.half, rows, K * 2, cfg, st);
            st.gib += (double) rows * K * 2 / (1024.0 * 1024 * 1024);
        }
        else if (t.storage && t.storage->data) {
            if (rows * K * 4 < kMinBytes) continue;
            ++st.tensors;
            place_region (t.data_ptr (), rows, K * 4, cfg, st);
            st.gib += (double) rows * K * 4 / (1024.0 * 1024 * 1024);
        }
    }
    if (cfg.verbose)
        std::fprintf (stderr, "[numa] placed %d weight tensors (%.2f GiB): %d ranges ok, %d refused (%s)\n",
                      st.tensors, st.gib, st.placed, st.refused, mode_name (cfg.mode));
    return st;
}

} // namespace numa
} // namespace nf

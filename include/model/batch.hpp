#pragma once
// =============================================================================
// NanoForge — Batching types
//
// Everything needed to run MANY independent sequences through one model at the
// same time ("batched inference"):
//
//   SequenceState  — one sequence's private KV caches (one KVCache per layer).
//                    TransformerModel::kv_caches is the model's single built-in
//                    conversation; SequenceState is how a batch gets N of them.
//   BatchSpan      — "run these `len` tokens of this sequence in the next
//                    batched forward pass" (len > 1 = prefill chunk, len == 1
//                    = decode token; both may be mixed in one pass).
//   BatchRequest / BatchOptions / BatchStats
//                  — inputs/outputs of TransformerModel::generate_batch(), the
//                    continuous-batching generation loop.
//
// The numerics live in TransformerModel::forward_batch() (transformer.hpp),
// TransformerBlock::forward_batch() and AttentionBlock::forward_batch().
// =============================================================================
#include "config.hpp"
#include "kv_cache.hpp"
#include "generation_config.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace nf {

// ---------------------------------------------------------------------------
// SequenceState — a sequence's private KV cache (all layers).
//
// `capacity` is the maximum number of tokens this particular sequence may hold,
// and is what its caches are allocated for — NOT necessarily cfg.max_seq_len.
// generate_batch() sizes it to prompt + max_new_tokens so that N concurrent
// sequences cost N * (their actual length) of KV memory, rather than
// N * max_seq_len (which for a 32k-context model would make even a batch of 4
// impractical).
// ---------------------------------------------------------------------------
struct SequenceState {
    std::vector<KVCache> kv;      // [n_layers]
    int                  capacity{0};

    SequenceState() = default;

    SequenceState(ModelConfig const& cfg, int capacity_tokens) {
        capacity = std::max(1, std::min(capacity_tokens, cfg.max_seq_len));
        auto dtype = static_cast<KVCacheDType>(cfg.kv_cache_dtype);
        kv.reserve(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l)
            kv.emplace_back(capacity, cfg.n_kv_heads, cfg.d_head(), dtype);
    }

    // Tokens currently stored (identical across layers by construction).
    int used() const { return kv.empty() ? 0 : kv[0].used; }

    int64_t bytes() const {
        int64_t t = 0;
        for (auto const& c : kv) t += c.bytes();
        return t;
    }

    void reset() { for (auto& c : kv) c.reset(); }
};

// ---------------------------------------------------------------------------
// BatchSpan — one sequence's contribution to a single batched forward pass.
// Tokens for all spans are passed to forward_batch() as one flat array, in
// span order; span i owns the next `len` of them.
// ---------------------------------------------------------------------------
struct BatchSpan {
    SequenceState* seq{nullptr};   // not owned; must be distinct per span
    int            len{0};         // tokens of this sequence in this pass (> 0)
    bool           want_logits{true};  // compute next-token logits for this span?
};

// ---------------------------------------------------------------------------
// generate_batch() inputs / outputs
// ---------------------------------------------------------------------------
struct BatchRequest {
    std::vector<int> prompt_ids;
    GenerationConfig gc;           // per-request sampling, stop strings, callback
};

struct BatchOptions {
    // Maximum number of sequences resident (and stepped together) at once.
    // Requests beyond this wait in a queue and are admitted the moment a
    // running sequence finishes (continuous batching). Bounds KV memory and
    // per-step activation size.
    int max_batch_size = 8;

    // Maximum prompt tokens of ONE sequence fed per step (chunked prefill).
    // 0 = no limit (whole prompt in a single step). A finite value keeps a
    // long prompt from stalling the decode of everything else for one huge
    // step and bounds activation memory ([chunk, d_ff] FFN intermediates).
    int prefill_chunk = 512;
};

struct BatchStats {
    int64_t steps{0};              // batched forward passes executed
    int64_t prefill_tokens{0};     // prompt tokens processed
    int64_t decode_tokens{0};      // tokens generated
    int     peak_batch{0};         // max sequences active in one step
};

} // namespace nf

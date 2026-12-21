#pragma once
// =============================================================================
// NanoForge — TransformerModel
// Full autoregressive decoder-only Transformer.
//
// Weight layout in WeightMap:
//   embed.weight                     [vocab_size, d_model]
//   pos_embed.weight                 [max_seq_len, d_model]  (if LEARNED)
//   layers.N.ln1.weight/bias         [d_model]
//   layers.N.ln2.weight/bias         [d_model]
//   layers.N.attn.{q,k,v,o}_proj.{weight,bias}
//   layers.N.ffn.{fc1,fc2}.{weight,bias}
//   ln_final.weight/bias             [d_model]
//   lm_head.weight                   [vocab_size, d_model]  (may == embed.weight)
// =============================================================================
#include "config.hpp"
#include "generation_config.hpp"
#include "weights.hpp"
#include "tensor.hpp"
#include "ops.hpp"
#include "compute.hpp"
#include "attention.hpp"
#include "feedforward.hpp"
#include "transformer_block.hpp"
#include "batch.hpp"
#include "tokenizer.hpp"
#include <vector>
#include <numeric>
#include <string>
#include <random>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <limits>
#include <deque>
#include <memory>
#include <functional>

namespace nf {

// ---------------------------------------------------------------------------
// Sampler helpers
// ---------------------------------------------------------------------------
namespace sampler {

inline int argmax (Tensor const& logits) {
    float const* p = logits.data_ptr ();
    int n = (int) logits.numel ();
    return (int) (std::max_element (p, p + n) - p);
}

// Apply repetition/frequency/presence penalties to raw logits in-place,
// based on token_counts (a histogram over GENERATED tokens only — see
// GenerationConfig's field comments for why prompt tokens are excluded).
// Order matches common inference-server convention: multiplicative
// repetition_penalty first, then additive frequency/presence penalties.
inline void apply_repetition_penalties (Tensor& logits,
                                        std::vector<int> const& token_counts,
                                        float repetition_penalty,
                                        float frequency_penalty,
                                        float presence_penalty) {
    if (repetition_penalty == 1.0f && frequency_penalty == 0.0f && presence_penalty == 0.0f)
        return; // fast path: no-op when all penalties are at their defaults

    float* p = logits.data_ptr ();
    int n = (int) logits.numel ();
    int hist_n = (int) token_counts.size ();
    for (int id = 0; id < n && id < hist_n; ++id) {
        int count = token_counts[id];
        if (count <= 0) continue;

        if (repetition_penalty != 1.0f) {
            // CTRL-style: penalize positive logits by dividing, negative
            // logits by multiplying, so the penalty always pushes the
            // logit DOWN regardless of its sign.
            p[id] = (p[id] > 0.f) ? (p[id] / repetition_penalty)
                                  : (p[id] * repetition_penalty);
        }
        if (frequency_penalty != 0.0f) {
            p[id] -= frequency_penalty * (float) count;
        }
        if (presence_penalty != 0.0f) {
            p[id] -= presence_penalty;
        }
    }
}

// Blocks any token that would complete a repeat of an n-gram already seen
// among `generated` (the tokens produced so far this generation, NOT
// including the prompt). Zeroes out (-inf) the logit of every candidate
// token that would recreate an n-gram whose first (n-1) tokens match the
// most recent (n-1) generated tokens. No-op if n <= 0 or not enough tokens
// have been generated yet to form a window.
inline void block_repeated_ngrams (Tensor& logits,
                                   std::vector<int> const& generated,
                                   int n) {
    if (n <= 1) return;
    int gen_n = (int) generated.size ();
    if (gen_n < n - 1) return;

    // The (n-1)-token suffix that would become the start of a new n-gram
    // if we picked some next token.
    std::vector<int> suffix (generated.end () - (n - 1), generated.end ());

    float* p = logits.data_ptr ();
    int vocab_n = (int) logits.numel ();

    // Scan every historical n-gram; if its first (n-1) tokens match
    // `suffix`, its last token is now forbidden as the next pick.
    for (int start = 0; start + n <= gen_n; ++start) {
        bool match = true;
        for (int k = 0; k < n - 1; ++k) {
            if (generated[start + k] != suffix[k]) {
                match = false;
                break;
            }
        }
        if (!match) continue;
        int forbidden = generated[start + n - 1];
        if (forbidden >= 0 && forbidden < vocab_n) {
            p[forbidden] = -std::numeric_limits<float>::infinity ();
        }
    }
}

// Temperature -> softmax -> top-k -> top-p -> renormalise, IN PLACE. On return
// `logits` holds the probability distribution that sample() draws from.
// Returns false if the filtered mass collapsed to ~0 (callers then fall back
// to argmax, exactly as sample() always has). Requires temperature > 0.
inline bool filter_probs (Tensor& logits, float temperature, float top_p, int top_k) {
    int n = (int) logits.numel ();
    float* p = logits.data_ptr ();

    // Temperature scaling
    for (int i = 0; i < n; ++i) p[i] /= temperature;

    // Softmax into probability space. Deliberately CPU (ops::, not
    // compute::) even when a GPU backend is active: this is a single
    // [vocab_size] vector, run once per generated token, already back on
    // host after the LM-head matmul above — round-tripping it to device and
    // back would add transfer overhead with no parallelism win at this size.
    ops::softmax_inplace (logits);

    // Top-k / top-p WITHOUT sorting the whole vocabulary (150k entries * 2 sorts
    // per token before). One reusable index buffer; top-k uses nth_element
    // (O(n)); top-p only sorts the prefix of the ranking it actually needs,
    // growing the sorted window geometrically. Selection semantics are unchanged.
    if ((top_k > 0 && top_k < n) || top_p < 1.f) {
        static thread_local std::vector<int> idx;
        idx.resize ((size_t) n);
        std::iota (idx.begin (), idx.end (), 0);
        auto cmp = [p] (int a, int b) { return p[a] > p[b]; };

        // Top-k: zero out everything outside the k highest-probability tokens
        if (top_k > 0 && top_k < n) {
            std::nth_element (idx.begin (), idx.begin () + top_k, idx.end (), cmp);
            for (int i = top_k; i < n; ++i) p[idx[i]] = 0.f;
            idx.resize ((size_t) top_k); // survivors; everything else is already 0
        }

        // Top-p (nucleus): keep the smallest set of tokens whose cumulative
        // probability exceeds top_p.
        if (top_p < 1.f) {
            const size_t m = idx.size ();
            size_t sorted = 0, chunk = 64, cut = m;
            float cum = 0.f;
            bool found = false;
            while (sorted < m && !found) {
                size_t upto = std::min (m, sorted + chunk);
                if (upto < m)
                    std::nth_element (idx.begin () + sorted, idx.begin () + upto, idx.end (), cmp);
                std::sort (idx.begin () + sorted, idx.begin () + upto, cmp);
                for (size_t i = sorted; i < upto; ++i) {
                    cum += p[idx[i]];
                    if (cum > top_p && i > 0) {
                        cut = i;
                        found = true;
                        break;
                    }
                }
                sorted = upto;
                chunk *= 4;
            }
            if (found)
                for (size_t j = cut; j < m; ++j) p[idx[j]] = 0.f;
        }
    }

    // Renormalise
    float sum = 0.f;
    for (int i = 0; i < n; ++i) sum += p[i];
    if (sum < 1e-9f) return false;
    for (int i = 0; i < n; ++i) p[i] /= sum;
    return true;
}

// Apply temperature, top-k, top-p filtering, then draw one sample.
// logits tensor is modified in-place.
inline int sample (Tensor& logits, float temperature, float top_p, int top_k,
                   std::mt19937& rng) {
    int n = (int) logits.numel ();
    float* p = logits.data_ptr ();

    if (temperature <= 0.f) return argmax (logits);
    if (!filter_probs (logits, temperature, top_p, top_k)) return argmax (logits);

    // Categorical sample
    std::uniform_real_distribution<float> dist (0.f, 1.f);
    float u = dist (rng), cum = 0.f;
    for (int i = 0; i < n; ++i) {
        cum += p[i];
        if (u <= cum) return i;
    }
    return n - 1;
}

// Speculative-decoding acceptance test for ONE position, for a drafter that
// proposes a single concrete token (a point-mass proposal — which is what
// prompt-lookup drafting is).
//
//   logits : the target model's logits for this position, with repetition
//            penalties / n-gram blocking ALREADY applied. Modified in place.
//   greedy : true -> accept iff the draft is the argmax (deterministic).
//
// Sampling mode is standard speculative rejection sampling specialised to a
// point-mass proposal q = delta(draft): accept the draft with probability
// p(draft) under the same filtered distribution sample() would use; on
// rejection draw from p with the draft removed and renormalised. The token
// returned is then distributed EXACTLY as a direct draw from p — drafting
// changes speed, not the output distribution.
//
// Returns the token to commit; `accepted` says whether it is the draft.
inline int speculative_verify (Tensor& logits, int draft_tok, bool greedy,
                               float temperature, float top_p, int top_k,
                               std::mt19937& rng, bool& accepted) {
    int n = (int) logits.numel ();

    if (greedy || temperature <= 0.f || !filter_probs (logits, temperature, top_p, top_k)) {
        // Deterministic path (also sample()'s degenerate-mass fallback).
        int t = argmax (logits);
        accepted = (t == draft_tok);
        return t;
    }

    float* p = logits.data_ptr ();
    const bool in_range = draft_tok >= 0 && draft_tok < n;
    std::uniform_real_distribution<float> dist (0.f, 1.f);

    if (in_range && dist (rng) < p[draft_tok]) {
        accepted = true;
        return draft_tok;
    }
    accepted = false;

    // Residual distribution: p with the rejected draft token removed.
    if (in_range) p[draft_tok] = 0.f;
    float sum = 0.f;
    for (int i = 0; i < n; ++i) sum += p[i];
    if (sum < 1e-9f) return argmax (logits); // draft held ~all the mass; float edge case
    float u = dist (rng) * sum, cum = 0.f;
    for (int i = 0; i < n; ++i) {
        if (p[i] <= 0.f) continue;
        cum += p[i];
        if (u <= cum) return i;
    }
    return argmax (logits);
}

} // namespace sampler

// ---------------------------------------------------------------------------
// TransformerModel
// ---------------------------------------------------------------------------
class TransformerModel {
public:
    ModelConfig cfg;
    std::vector<TransformerBlock> layers;
    std::vector<KVCache> kv_caches;
    // Token ids whose K/V rows currently sit in kv_caches (row i <-> token i).
    // Lets generate() keep the longest common prefix of consecutive prompts
    // (multi-turn chat / agent loops) instead of re-prefilling everything.
    std::vector<int> cached_tokens_;

    // Raw pointers into wm — valid as long as wm is alive
    Tensor* embed_w{nullptr};
    Tensor* pos_embed_w{nullptr}; // null when using sinusoidal PE
    Tensor* ln_final_w{nullptr};
    Tensor* ln_final_b{nullptr}; // null when using RMSNorm
    Tensor* lm_head_w{nullptr};  // may alias embed_w when tie_embeddings=true

    WeightMap wm;
    std::mt19937 rng{42};

    TransformerModel () = default;

    // TransformerModel is move-only (WeightMap itself is move-only — see
    // weights.hpp), but move can't just be the implicit member-wise
    // default here. bind_weights() hands out raw pointers that are
    // self-referential in two distinct ways:
    //   - embed_w/ln_final_w/.../layers[l].ln1_w etc. point AT elements of
    //     this->wm.tensors (an unordered_map) — these stay valid across a
    //     move because the map's own move steals its node/bucket storage
    //     rather than relocating individual elements.
    //   - layers[l].wm_ptr/cfg_ptr point AT this->wm / this->cfg
    //     THEMSELVES (the WeightMap/ModelConfig objects, not their
    //     contents) — these do NOT survive a move: after `other` is
    //     moved-from, its wm/cfg member addresses are gone, but wm_ptr/
    //     cfg_ptr inside the (also moved) `layers` still hold those old
    //     addresses. Left unfixed, the very first rebind() call after the
    //     move (or any streaming forward pass) dereferences a pointer into
    //     a destroyed object — undefined behaviour that shows up as heap
    //     corruption / a crash inside unordered_map's internals, often far
    //     from this constructor and easy to misdiagnose as an STL bug.
    // The fix: move the plain data members, then re-run
    // bind_weight_pointers() so every raw pointer (both kinds above) is
    // re-derived fresh against *this rather than trusting stale addresses
    // to still be correct. Deliberately NOT bind_weights(): that also
    // calls reset_kv_cache(), which would silently wipe the kv_caches we
    // just moved in (e.g. discarding an in-progress generation's context
    // if the owning TransformerModel gets relocated mid-use). Cheap:
    // bind_weight_pointers() only does map lookups + pointer arithmetic,
    // no tensor data is copied or reallocated.
    TransformerModel (TransformerModel&& o) noexcept
        : cfg (std::move (o.cfg)), kv_caches (std::move (o.kv_caches)), wm (std::move (o.wm)), rng (o.rng) {
        layers.resize (cfg.n_layers);
        if (!wm.tensors.empty ()) bind_weight_pointers ();
    }

    TransformerModel& operator= (TransformerModel&& o) noexcept {
        if (this == &o) return *this;
        cfg = std::move (o.cfg);
        kv_caches = std::move (o.kv_caches);
        wm = std::move (o.wm);
        rng = o.rng;
        layers.clear ();
        layers.resize (cfg.n_layers);
        embed_w = pos_embed_w = ln_final_w = ln_final_b = lm_head_w = nullptr;
        if (!wm.tensors.empty ()) bind_weight_pointers ();
        return *this;
    }

    TransformerModel (TransformerModel const&) = delete;
    TransformerModel& operator= (TransformerModel const&) = delete;

    // -----------------------------------------------------------------------
    // init() — set config, size layer array. Does NOT allocate weights.
    // Follow with:  wm = WeightMap::random_init(cfg)  OR  wm.load(path)
    // then call:    bind_weights()
    // -----------------------------------------------------------------------
    void init (ModelConfig const& c) {
        cfg = c;
        cfg.check ();
        layers.resize (cfg.n_layers);
        kv_caches.resize (cfg.n_layers);
    }

    // -----------------------------------------------------------------------
    // bind_weights() — hook weight pointers after wm is populated
    // -----------------------------------------------------------------------
    void bind_weights () {
        bind_weight_pointers ();
        reset_kv_cache ();
    }

    // Re-derives every raw pointer this object hands out (embed_w, ln_*_w,
    // lm_head_w, and each layer's own bound pointers, including
    // TransformerBlock::wm_ptr/cfg_ptr) against *this's own wm/cfg, without
    // touching kv_caches. Split out from bind_weights() so the move
    // constructor/assignment can re-point everything after relocating wm
    // and cfg without discarding kv_caches (which it moves in directly,
    // preserving any tokens already generated) the way calling the
    // KV-cache-resetting bind_weights() would.
    void bind_weight_pointers () {
        embed_w = &wm.get ("embed.weight");
        ln_final_w = &wm.get ("ln_final.weight");

        if (!cfg.use_rms_norm)
            ln_final_b = &wm.get ("ln_final.bias");

        if (cfg.pos_embedding == PosEmbedding::LEARNED)
            pos_embed_w = &wm.get ("pos_embed.weight");

        lm_head_w = cfg.tie_embeddings
                        ? embed_w
                        : &wm.get ("lm_head.weight");

        for (int l = 0; l < cfg.n_layers; ++l) {
            std::string prefix = "layers." + std::to_string (l);
            layers[l].bind (wm, prefix, cfg);
        }
    }

    // -----------------------------------------------------------------------
    // KV-cache helpers
    // -----------------------------------------------------------------------
    // Empty the cache. Reuses the existing buffers when the geometry is unchanged
    // (O(1)); a full (re)allocation only happens on first use or after the
    // context length / KV dtype / head layout changed. The old version
    // re-allocated AND zero-filled max_seq_len * row_dim * 2 * n_layers floats on
    // every call — tens of GB for long-context models.
    void reset_kv_cache () {
        auto dtype = static_cast<KVCacheDType> (cfg.kv_cache_dtype);
        bool same = (int) kv_caches.size () == cfg.n_layers;
        for (int l = 0; same && l < cfg.n_layers; ++l) {
            auto const& c = kv_caches[l];
            same = c.max_seq_len == cfg.max_seq_len && c.n_kv_heads == cfg.n_kv_heads &&
                   c.d_head == cfg.d_head () && c.dtype == dtype;
        }
        if (same) {
            for (auto& c : kv_caches) c.reset ();
        }
        else {
            kv_caches.resize (cfg.n_layers);
            for (int l = 0; l < cfg.n_layers; ++l)
                kv_caches[l] = KVCache (cfg.max_seq_len, cfg.n_kv_heads, cfg.d_head (), dtype);
        }
        cached_tokens_.clear ();
    }

    // Roll every layer's cache back to its first `n` tokens (O(1)).
    void truncate_cache (int n) {
        for (auto& c : kv_caches) c.truncate (n);
        if ((int) cached_tokens_.size () > n) cached_tokens_.resize ((size_t) std::max (n, 0));
    }

    // Prepare the cache for generating from `prompt_ids` and return the token
    // that must be fed first (the "pending" token). Keeps the longest cached
    // prefix, prefills prompt[keep .. n-1) WITHOUT computing logits (no LM head),
    // and leaves the LAST prompt token to be fed by the decode loop — so each
    // prompt token enters the context exactly once (the old code prefilled the
    // whole prompt and then fed prompt.back() a second time).
    int prepare_prompt (std::vector<int> const& prompt_ids) {
        if (prompt_ids.empty ()) {
            reset_kv_cache ();
            return cfg.bos_token_id;
        }
        const int n = (int) prompt_ids.size ();
        int keep = 0;
        if (!cached_tokens_.empty () && (int) kv_caches.size () == cfg.n_layers &&
            kv_caches[0].max_seq_len == cfg.max_seq_len) {
            const int lim = std::min<int> (n - 1, (int) cached_tokens_.size ());
            while (keep < lim && cached_tokens_[keep] == prompt_ids[keep]) ++keep;
        }
        if (keep == 0)
            reset_kv_cache ();
        else
            truncate_cache (keep);
        if (n - 1 > keep) {
            std::vector<int> chunk (prompt_ids.begin () + keep, prompt_ids.end () - 1);
            forward_normed (chunk, true); // fills K/V only; logits are not needed
        }
        return prompt_ids.back ();
    }

    // Total resident bytes across all layers' KV caches at the current dtype.
    int64_t kv_cache_bytes () const {
        int64_t total = 0;
        for (auto const& c : kv_caches) total += c.bytes ();
        return total;
    }

    int context_used () const {
        return kv_caches.empty () ? 0 : kv_caches[0].used;
    }

    // -----------------------------------------------------------------------
    // forward() — run T tokens through all layers, return logits [vocab_size]
    //             for the LAST token position.
    //
    //  use_cache = true  → append to KV cache (autoregressive decode mode)
    //  use_cache = false → full recompute, no cache update
    // -----------------------------------------------------------------------
    // forward_normed() — everything up to and including the final norm:
    // embedding, positional encoding, all layers (+ KV append). Returns the
    // normalised hidden states [T, d_model]. forward() and forward_all() are
    // the two LM-head front-ends over it (last row only vs. every row).
    Tensor forward_normed (std::vector<int> const& token_ids, bool use_cache = true) {
        int T = (int) token_ids.size ();
        if (T == 0) throw std::runtime_error ("TransformerModel::forward: empty input");

        // Keep cached_tokens_ in lock-step with the caches; if anything throws
        // half way through the layers the caches are inconsistent -> drop them.
        struct CacheGuard {
            TransformerModel* m;
            bool active;
            bool ok{false};
            ~CacheGuard () {
                if (active && !ok) {
                    for (auto& c : m->kv_caches) c.reset ();
                    m->cached_tokens_.clear ();
                }
            }
        } guard{this, use_cache};

        // 1. Token embedding  [T, d_model]
        Tensor x = ops::embedding_lookup (*embed_w, token_ids);

        // MuP embedding scaling (IBM Granite 4.0+ "granitemoehybrid" family).
        // No-op (multiplier=1.0) for every other architecture.
        if (cfg.embedding_multiplier != 1.0f)
            ops::scale_inplace (x, cfg.embedding_multiplier);

        // 2. Positional encoding
        //    RoPE: applied inside each attention layer (not here)
        //    Sinusoidal / Learned: applied here to the embedding
        int pos_offset = use_cache ? context_used () : 0;

        if (cfg.pos_embedding == PosEmbedding::SINUSOIDAL) {
            ops::add_sinusoidal_pe (x, pos_offset);
        }
        else if (cfg.pos_embedding == PosEmbedding::LEARNED && pos_embed_w) {
            if (pos_offset + T > cfg.max_seq_len) {
                throw std::runtime_error ("TransformerModel::forward: learned positional embeddings exceed max_seq_len");
            }
            int safe_pos = (pos_offset < 0) ? 0 : pos_offset;
            Tensor pe = pos_embed_w->row_slice (safe_pos, T);
            compute::add_inplace (x, pe);
        }
        // PosEmbedding::ROTARY: nothing to add here; RoPE runs in AttentionBlock

        // 3. Transformer layers
        // In streaming mode:
        //   - load_layer(l)  : reads layer l weights from disk into RAM
        //   - layers[l].rebind(): refreshes raw pointers (tensors may have moved)
        //   - free_layer(l)  : evicts layer l from RAM after use
        // In mmap/full mode these are all no-ops.
        for (int l = 0; l < cfg.n_layers; ++l) {
            wm.load_layer (l); // no-op unless streaming
            // rebind() re-derives layers[l]'s raw Tensor* pointers from
            // wm_ptr (the WeightMap this layer was originally bound
            // against). Only meaningful in streaming mode, where
            // load_layer() just replaced those tensors' backing storage —
            // in mmap/full mode the tensors bound at bind_weights() time
            // never move, so this is not just unnecessary but actively
            // unsafe to call unconditionally: wm_ptr was captured as
            // &(this->wm) at bind_weights() time, and if this
            // TransformerModel was itself relocated since then (e.g.
            // returned by value from a factory function without NRVO —
            // legal and NOT guaranteed to be elided for a named local,
            // unlike a function's own prvalue return), wm_ptr is left
            // pointing at the address of the pre-move object's `wm`
            // member, not this one. Dereferencing it then reads freed
            // memory. Guarding on is_streaming() (the only mode that
            // actually needs rebind()) avoids that dereference entirely
            // in the common (non-streaming) case.
            if (wm.is_streaming ())
                layers[l].rebind (); // refresh ptrs after load (streaming only)
            KVCache* cache = use_cache ? &kv_caches[l] : nullptr;
            x = layers[l].forward_v2 (x, cache);
            if (wm.is_streaming () && !use_cache)
                wm.free_layer (l); // free immediately if no KV cache needed
        }

        if (use_cache) cached_tokens_.insert (cached_tokens_.end (), token_ids.begin (), token_ids.end ());
        guard.ok = true;

        // 4. Final layer normalisation
        Tensor normed = like (x);
        if (cfg.use_rms_norm)
            ops::rms_norm (x, *ln_final_w, normed, cfg.layer_norm_eps); // no IBackend equivalent
        else
            compute::layer_norm (x, *ln_final_w, *ln_final_b, normed, cfg.layer_norm_eps);

        return normed;
    }

    Tensor forward (std::vector<int> const& token_ids, bool use_cache = true) {
        Tensor normed = forward_normed (token_ids, use_cache);
        int T = normed.dim (0);

        // 5. LM head: last token row  [1, d_model] × W^T → [1, vocab_size]
        // Single-row matmul run once per generated token — small enough that
        // the host<->device transfer cost of routing it to GPU (each
        // compute:: call does its own independent transfer; see
        // sycl_backend.hpp's per-op residency limitation) may outweigh the
        // benefit versus just running it on CPU. Routed anyway for
        // consistency now that a GPU backend, once selected, drives the
        // whole forward pass; revisit if profiling shows this specific call
        // is a bottleneck.
        Tensor last = normed.row_slice (T - 1, 1);
        Tensor logits = compute::linear (last, *lm_head_w);

        // MuP logits scaling (IBM Granite 4.0+): divide AFTER the LM head
        // matmul, matching modeling_granitemoehybrid.py's
        // "logits = logits / self.config.logits_scaling" exactly.
        // No-op (multiplier=1.0) for every other architecture.
        if (cfg.logits_scaling != 1.0f)
            ops::scale_inplace (logits, 1.0f / cfg.logits_scaling);

        return logits.view ({cfg.vocab_size});
    }

    // -----------------------------------------------------------------------
    // forward_all() — like forward(), but returns logits for EVERY input
    // position: [T, vocab_size] (row i = distribution of the token that
    // follows input i). Speculative decoding verifies a whole draft with one
    // call. Same KV-cache semantics as forward().
    // -----------------------------------------------------------------------
    Tensor forward_all (std::vector<int> const& token_ids, bool use_cache = true) {
        Tensor normed = forward_normed (token_ids, use_cache);
        Tensor logits = compute::linear (normed, *lm_head_w); // [T, vocab]
        if (cfg.logits_scaling != 1.0f)
            ops::scale_inplace (logits, 1.0f / cfg.logits_scaling);
        return logits;
    }

    // -----------------------------------------------------------------------
    // forward_batch() — run a RAGGED BATCH of independent sequences through
    // all layers in ONE pass.
    //
    //   tokens : every span's tokens, concatenated in span order
    //   spans  : who the tokens belong to (see BatchSpan). Each sequence's
    //            tokens are appended to ITS OWN SequenceState (never to this
    //            model's built-in kv_caches), at ITS OWN position.
    //   returns: logits [R, vocab_size] — one row per span with
    //            want_logits == true, in span order (R == 0 -> empty Tensor).
    //
    // Why: autoregressive decode is memory-bandwidth bound — every token
    // streams the whole weight set from DRAM. Stacking the current token of B
    // sequences into one [B, d_model] activation turns each of those weight
    // reads from 1 token's worth of work into B tokens' worth (see the
    // small-M GEMM path in ops::gemm). In streaming-weights mode it also means
    // each layer is loaded from disk once per step for all B sequences.
    //
    // Results are identical (to float rounding) to calling forward() on each
    // sequence by itself; there is no cross-sequence interaction anywhere.
    // Validation happens BEFORE any state is modified, so a thrown
    // std::runtime_error leaves every SequenceState untouched.
    // -----------------------------------------------------------------------
    Tensor forward_batch (std::vector<int> const& tokens,
                          std::vector<BatchSpan> const& spans) {
        // ---- Validate ------------------------------------------------------
        if (spans.empty ())
            throw std::runtime_error ("TransformerModel::forward_batch: no spans");
        {
            int64_t total = 0;
            std::vector<SequenceState const*> seen;
            seen.reserve (spans.size ());
            for (auto const& sp : spans) {
                if (!sp.seq || sp.len <= 0)
                    throw std::runtime_error ("TransformerModel::forward_batch: invalid span");
                if ((int) sp.seq->kv.size () != cfg.n_layers)
                    throw std::runtime_error ("TransformerModel::forward_batch: SequenceState layer count mismatch");
                if (sp.seq->used () + sp.len > sp.seq->capacity)
                    throw std::runtime_error ("TransformerModel::forward_batch: sequence exceeds its KV capacity");
                if (sp.seq->used () + sp.len > cfg.max_seq_len)
                    throw std::runtime_error ("TransformerModel::forward_batch: sequence exceeds max_seq_len");
                seen.push_back (sp.seq);
                total += sp.len;
            }
            if (total != (int64_t) tokens.size ())
                throw std::runtime_error ("TransformerModel::forward_batch: token count != sum of span lengths");
            std::sort (seen.begin (), seen.end ());
            if (std::adjacent_find (seen.begin (), seen.end ()) != seen.end ())
                throw std::runtime_error ("TransformerModel::forward_batch: a sequence appears in more than one span");
        }

        const int S = (int) spans.size ();
        const int N = (int) tokens.size ();

        // ---- 1. Embedding [N, d_model] ------------------------------------
        Tensor x = ops::embedding_lookup (*embed_w, tokens);
        if (cfg.embedding_multiplier != 1.0f)
            ops::scale_inplace (x, cfg.embedding_multiplier);

        // ---- 2. Positional encoding, per sequence --------------------------
        // Each sequence sits at its own absolute position (= its own cache
        // length). RoPE is applied inside attention; sinusoidal / learned
        // embeddings are added here, span by span.
        std::vector<RaggedSeq> rs (S);
        {
            int off = 0;
            for (int i = 0; i < S; ++i) {
                rs[i].offset = off;
                rs[i].len = spans[i].len;
                const int pos = spans[i].seq->used ();
                if (cfg.pos_embedding == PosEmbedding::SINUSOIDAL) {
                    Tensor xs = x.row_slice (off, spans[i].len);
                    ops::add_sinusoidal_pe (xs, pos);
                }
                else if (cfg.pos_embedding == PosEmbedding::LEARNED && pos_embed_w) {
                    Tensor xs = x.row_slice (off, spans[i].len);
                    Tensor pe = pos_embed_w->row_slice (pos, spans[i].len);
                    ops::add_inplace (xs, pe); // host-side slice add; trivial cost
                }
                off += spans[i].len;
            }
        }

        // ---- 3. Layers -------------------------------------------------------
        // Streaming mode: each layer is loaded ONCE per call and serves every
        // sequence in the batch.
        for (int l = 0; l < cfg.n_layers; ++l) {
            wm.load_layer (l);
            if (wm.is_streaming ())
                layers[l].rebind ();
            for (int i = 0; i < S; ++i)
                rs[i].cache = &spans[i].seq->kv[l];
            x = layers[l].forward_batch (x, rs);
        }

        // ---- 4. Final norm + LM head, ONLY for rows that need logits --------
        // Prefill chunks (want_logits == false) never reach the LM head, which
        // for a 32k-vocab model is a large GEMM. Norm is row-independent, so
        // gathering first and normalising after is equivalent to forward().
        int R = 0;
        for (auto const& sp : spans)
            if (sp.want_logits) ++R;
        if (R == 0) return Tensor{};

        Tensor last ({R, cfg.d_model});
        {
            int r = 0;
            for (int i = 0; i < S; ++i) {
                if (!spans[i].want_logits) continue;
                int row = rs[i].offset + rs[i].len - 1;
                std::copy (x.data_ptr () + (size_t) row * cfg.d_model,
                           x.data_ptr () + (size_t) (row + 1) * cfg.d_model,
                           last.data_ptr () + (size_t) r * cfg.d_model);
                ++r;
            }
        }
        (void) N;

        Tensor normed = like (last);
        if (cfg.use_rms_norm)
            ops::rms_norm (last, *ln_final_w, normed, cfg.layer_norm_eps);
        else
            compute::layer_norm (last, *ln_final_w, *ln_final_b, normed, cfg.layer_norm_eps);

        Tensor logits = compute::linear (normed, *lm_head_w); // [R, vocab]
        if (cfg.logits_scaling != 1.0f)
            ops::scale_inplace (logits, 1.0f / cfg.logits_scaling);
        return logits;
    }

    // -----------------------------------------------------------------------
    // GenerationResult
    // -----------------------------------------------------------------------
    struct GenerationResult {
        std::vector<int> token_ids; // prompt + all generated tokens
        std::string text;           // decoded (if tokenizer supplied)
        int tokens_generated{0};
        bool hit_eos{false};

        // Speculative-decoding stats (all 0 unless gc.spec_draft_tokens > 0).
        // tokens_generated / spec_passes = average tokens per decode pass.
        int spec_passes{0};   // decode forward passes executed
        int spec_proposed{0}; // draft tokens sent for verification
        int spec_accepted{0}; // draft tokens the model accepted
    };

    // Result of one request in generate_batch(). `error` is non-empty iff the
    // request was rejected before running (e.g. prompt longer than the
    // context window); in that case token_ids holds just the prompt.
    struct BatchResult : GenerationResult {
        std::string error;
        bool ok () const { return error.empty (); }
    };

private:
    // -----------------------------------------------------------------------
    // DecodeState — everything generate() tracks PER SEQUENCE between steps:
    // the penalty histogram, n-gram history and stop-string tail. Factored out
    // of generate() so generate() and generate_batch() share one definition
    // of "pick the next token / decide whether to stop" and cannot drift.
    // -----------------------------------------------------------------------
    struct DecodeState {
        GenerationConfig const* gc{nullptr};
        int eos{-1};

        // Histogram of GENERATED tokens only (excludes the prompt — see
        // GenerationConfig's field comments for why), sized to vocab so the
        // penalty loop can index it directly without a hash map.
        std::vector<int> token_counts;
        std::vector<int> generated_ids; // generated-only, for n-gram blocking

        // Tail of decoded text, used to check stop_strings without
        // re-decoding the whole sequence every step. Only the longest
        // stop string's length of history needs to be kept.
        std::string decoded_tail;
        size_t max_stop_len{0};
        bool hit_stop{false};
        size_t stop_match_len{0};

        DecodeState () = default;
        DecodeState (GenerationConfig const& g, int vocab_size, int eos_id)
            : gc (&g), eos (eos_id), token_counts ((size_t) vocab_size, 0) {
            if (g.max_new_tokens > 0) generated_ids.reserve ((size_t) g.max_new_tokens);
            for (auto const& st : g.stop_strings)
                max_stop_len = std::max (max_stop_len, st.size ());
        }

        // Repetition penalties + n-gram blocking, in place. First half of
        // pick(); speculative verification calls it directly because it
        // needs the processed logits but makes its own accept/reject draw.
        void preprocess (Tensor& logits) const {
            sampler::apply_repetition_penalties (logits, token_counts,
                                                 gc->repetition_penalty,
                                                 gc->frequency_penalty,
                                                 gc->presence_penalty);
            sampler::block_repeated_ngrams (logits, generated_ids, gc->no_repeat_ngram_size);
        }

        // Penalties -> n-gram block -> sample/argmax. Modifies `logits`.
        int pick (Tensor& logits, std::mt19937& rng) const {
            preprocess (logits);
            return gc->do_sample
                       ? sampler::sample (logits, gc->temperature, gc->top_p, gc->top_k, rng)
                       : sampler::argmax (logits);
        }

        // Record `next_id`; returns true if generation must stop NOW (callback
        // declined, EOS, or a stop string completed). Order of checks matches
        // the original generate() exactly.
        bool commit (int next_id, GenerationResult& result, Tokenizer const* tok) {
            result.token_ids.push_back (next_id);
            generated_ids.push_back (next_id);
            if (next_id >= 0 && next_id < (int) token_counts.size ())
                token_counts[next_id]++;
            result.tokens_generated++;

            // Optional streaming callback — returning false stops generation
            if (gc->on_token && !gc->on_token (next_id)) return true;

            if (next_id == eos) {
                result.hit_eos = true;
                return true;
            }

            // Stop-string check: decode just this token's text and append
            // to a rolling tail, trimmed to the longest stop string's
            // length so this stays O(1) per step instead of re-decoding
            // the whole sequence. Requires a tokenizer; silently skipped
            // (not an error) if tok == nullptr — see GenerationConfig.
            if (tok && !gc->stop_strings.empty ()) {
                decoded_tail += tok->decode_token (next_id);
                if (decoded_tail.size () > max_stop_len * 2 + 64) {
                    // Keep the tail bounded; +64 slack avoids trimming
                    // mid-match on multi-byte UTF-8 sequences.
                    decoded_tail.erase (0, decoded_tail.size () - (max_stop_len * 2 + 64));
                }
                for (auto const& stop : gc->stop_strings) {
                    if (stop.empty ()) continue;
                    auto pos = decoded_tail.rfind (stop);
                    if (pos != std::string::npos && pos + stop.size () == decoded_tail.size ()) {
                        hit_stop = true;
                        stop_match_len = stop.size ();
                        break;
                    }
                }
                if (hit_stop) return true;
            }
            return false;
        }

        // Decode final text and trim the matched stop string off the end —
        // it's an instruction to STOP, not content the caller asked for.
        // Token ids are left as-is (the stop string may span a token boundary
        // oddly and there's no clean way to "un-append" a partial token),
        // only the text is trimmed.
        void finalize (GenerationResult& result, Tokenizer const* tok) const {
            if (!tok) return;
            result.text = tok->decode (result.token_ids);
            if (hit_stop && result.text.size () >= stop_match_len)
                result.text.erase (result.text.size () - stop_match_len);
        }
    };

public:
    // -----------------------------------------------------------------------
    // generate() — prefill + autoregressive decode loop
    // -----------------------------------------------------------------------
    GenerationResult generate (std::vector<int> const& prompt_ids,
                               GenerationConfig const& gc,
                               Tokenizer const* tok = nullptr) {
        // Speculative decoding (see GenerationConfig::spec_draft_tokens). The
        // GPU fused-attention path is not validated for multi-token steps
        // over an existing cache, so GPU backends keep the plain loop.
        if (gc.spec_draft_tokens > 0 && !compute::gpu_active ())
            return generate_speculative (prompt_ids, gc, tok, drafter_);

        GenerationResult result;

        // ---- Prefill prompt[0..n-1) (reusing any cached prefix); the last
        // prompt token is fed by the first decode step below.
        int last_token = prepare_prompt (prompt_ids);
        result.token_ids = prompt_ids;

        DecodeState ds (gc, cfg.vocab_size, cfg.eos_token_id);

        // ---- Decode loop
        for (int step = 0; step < gc.max_new_tokens; ++step) {
            if (context_used () >= cfg.max_seq_len) break;

            // Streaming decode: free the last active layer between tokens.
            // Each token causes all layers to be loaded one by one (in forward()),
            // so peak RAM = size of one layer, not the whole model.
            if (wm.is_streaming () && wm.streamed_layer >= 0)
                wm.free_layer (wm.streamed_layer);

            // Single-token forward; each layer is load→rebind→run→free inside
            Tensor logits = forward ({last_token}, true);

            int next_id = ds.pick (logits, rng);
            last_token = next_id;
            if (ds.commit (next_id, result, tok)) break;
        }

        ds.finalize (result, tok);
        return result;
    }

    // -----------------------------------------------------------------------
    // lookup_draft() — prompt-lookup drafting. Finds the most recent EARLIER
    // occurrence of the longest suffix n-gram of `seq` (length ngram_max down
    // to ngram_min) and proposes the tokens that followed it, up to
    // max_draft. `draft` is left empty when nothing matches. Matches may
    // overlap the suffix, so a repeating pattern keeps predicting itself.
    // -----------------------------------------------------------------------
    static void lookup_draft (std::vector<int> const& seq, int max_draft,
                              int ngram_max, int ngram_min,
                              std::vector<int>& draft) {
        draft.clear ();
        const int n = (int) seq.size ();
        if (max_draft <= 0 || ngram_min < 1) return;
        ngram_max = std::min (ngram_max, n - 1);
        for (int g = ngram_max; g >= ngram_min; --g) {
            const int* suf = seq.data () + (n - g);
            for (int st = n - g - 1; st >= 0; --st) { // newest match first
                if (seq[st] != suf[0]) continue;
                bool eq = true;
                for (int i = 1; i < g; ++i)
                    if (seq[st + i] != suf[i]) {
                        eq = false;
                        break;
                    }
                if (!eq) continue;
                const int cont = st + g;                      // first token after the match
                const int k = std::min (max_draft, n - cont); // >= 1 since st < n-g
                draft.assign (seq.begin () + cont, seq.begin () + cont + k);
                return;
            }
        }
    }

    // -----------------------------------------------------------------------
    // generate_speculative() — generate() with prompt-lookup speculative
    // decoding. Each decode pass feeds [pending, d1..dk] (the not-yet-cached
    // last token plus k drafted tokens) through ONE forward_all() call, then
    // walks the k+1 output rows in order:
    //   * row j < k : accept draft d(j+1) if the model agrees (greedy: argmax
    //                 match; sampling: rejection sampling, see
    //                 sampler::speculative_verify), else commit the model's
    //                 own token and stop — the rest of the draft is invalid;
    //   * row k     : every draft accepted -> commit one bonus token.
    // So a pass always commits >= 1 token and up to k+1. K/V rows of
    // rejected drafts are rolled back with KVCache::truncate().
    //
    // Penalties, n-gram blocking, stop strings, EOS and the streaming
    // callback all go through DecodeState::commit in token order, so they
    // behave exactly as in generate(). The prefill/decode hand-off quirk
    // (the last prompt token is fed a second time) is preserved on purpose
    // so greedy output matches generate().
    // -----------------------------------------------------------------------
    //
    // `drafter` replaces the built-in prompt-lookup drafter: called as
    // drafter(tokens_so_far, max_draft, out) it must fill `out` with at most
    // max_draft guessed continuation tokens (empty = no guess this pass).
    // Correctness never depends on draft quality, only speed does — which is
    // what lets tests inject deliberately wrong drafts, and what a future
    // small-draft-model drafter would plug into.
    using Drafter = std::function<void (std::vector<int> const& /*tokens so far*/,
                                        int /*max_draft*/,
                                        std::vector<int>& /*out*/)>;

    // Default drafter used by generate() when gc.spec_draft_tokens > 0
    // (empty = built-in prompt-lookup). Set it to a DraftModelDrafter (see
    // draft_model.hpp) for draft-model speculative decoding; still lossless.
    Drafter drafter_;
    void set_drafter (Drafter d) { drafter_ = std::move (d); }

    GenerationResult generate_speculative (std::vector<int> const& prompt_ids,
                                           GenerationConfig const& gc,
                                           Tokenizer const* tok = nullptr,
                                           Drafter const& drafter = nullptr) {
        GenerationResult result;
        int pending = prepare_prompt (prompt_ids);
        result.token_ids = prompt_ids;

        DecodeState ds (gc, cfg.vocab_size, cfg.eos_token_id);
        const bool greedy = !gc.do_sample;
        std::vector<int> draft, feed;
        bool stop = false;

        // Adaptive drafting. A verification pass over k drafts costs more than a
        // plain pass, so unconditionally drafting loses when guesses are bad.
        //   k_cur : current draft length — doubles (up to the configured max)
        //           after a pass that accepted a full draft, shrinks to
        //           accepted+2 after a partial one;
        //   after a pass that accepted NOTHING, drafting pauses for 2, 4, then 8
        //   plain passes (reset by the next accepted draft), bounding the loss
        //   on text the drafter cannot predict to a few percent.
        // Speed-only: output never depends on which drafts were tried.
        const int k_max = gc.spec_draft_tokens;
        int k_cur = k_max, cooldown = 0, miss_streak = 0;

        while (!stop && result.tokens_generated < gc.max_new_tokens) {
            const int base = context_used ();
            if (base >= cfg.max_seq_len) break;

            if (wm.is_streaming () && wm.streamed_layer >= 0)
                wm.free_layer (wm.streamed_layer);

            // Drafts must fit in the context window and must not push the
            // commit count past max_new_tokens (a pass commits <= k+1).
            int k = std::min ({k_cur,
                               cfg.max_seq_len - base - 1,
                               gc.max_new_tokens - result.tokens_generated - 1});
            if (cooldown > 0) {
                --cooldown;
                k = 0;
            }
            draft.clear ();
            if (k > 0) {
                if (drafter)
                    drafter (result.token_ids, k, draft);
                else
                    lookup_draft (result.token_ids, k, gc.spec_ngram_max, gc.spec_ngram_min, draft);
                if ((int) draft.size () > k) draft.resize ((size_t) k);
            }
            const int kd = (int) draft.size ();

            Tensor logits;
            if (kd == 0) {
                logits = forward ({pending}, true); // [vocab] — plain decode step
            }
            else {
                feed.assign (1, pending);
                feed.insert (feed.end (), draft.begin (), draft.end ());
                logits = forward_all (feed, true); // [kd+1, vocab]
            }
            ++result.spec_passes;
            result.spec_proposed += kd;

            int accepted = 0;
            bool last_was_draft = false; // was the final committed token an accepted draft?
            for (int j = 0; j <= kd; ++j) {
                Tensor row = (kd == 0) ? logits
                                       : logits.row_slice (j, 1).view ({cfg.vocab_size});
                int next;
                bool ok = true;
                if (j < kd) {
                    ds.preprocess (row);
                    next = sampler::speculative_verify (row, draft[j], greedy,
                                                        gc.temperature, gc.top_p, gc.top_k,
                                                        rng, ok);
                    if (ok) ++accepted;
                }
                else {
                    next = ds.pick (row, rng);
                }
                pending = next;
                last_was_draft = (j < kd) && ok;
                if (ds.commit (next, result, tok)) {
                    stop = true;
                    break;
                }
                if (j < kd && !ok) break; // correction committed; discard rest of draft
            }
            result.spec_accepted += accepted;

            if (kd > 0) { // adapt for the next pass
                if (accepted == 0) {
                    miss_streak = std::min (miss_streak + 1, 3);
                    cooldown = 1 << miss_streak;
                    k_cur = 1;
                }
                else {
                    miss_streak = 0;
                    k_cur = (accepted == kd) ? std::min (k_max, std::max (k_cur, kd) * 2)
                                             : std::max (1, std::min (k_max, accepted + 2));
                }
            }

            // Keep K/V for [pending, accepted drafts] only. (Row for the newly
            // committed token is not cached yet — it is next pass's `pending`.)
            // If generation just stopped on an accepted draft (e.g. EOS), that
            // token was fed as part of the pass but plain generate() never feeds
            // its final token, so drop it too: the cache ends up exactly where
            // generate() leaves it.
            if (kd > 0) {
                int keep = base + 1 + accepted;
                if (stop && last_was_draft) --keep;
                truncate_cache (keep);
            }
        }

        ds.finalize (result, tok);
        return result;
    }

    // -----------------------------------------------------------------------
    // generate_batch() — generate for MANY prompts at once with continuous
    // batching.
    //
    //   reqs : independent requests (own prompt, own GenerationConfig).
    //   tok  : optional tokenizer (needed for result.text and stop strings,
    //          exactly as in generate()).
    //   opt  : max_batch_size / prefill_chunk (see BatchOptions).
    //   stats: optional out-parameter.
    //
    // Scheduling: up to opt.max_batch_size requests are resident. Each step
    // feeds ONE ragged forward pass containing, for every resident sequence,
    // either its next prefill chunk or its single pending decode token — so
    // new prompts are prefilled alongside other sequences' decoding rather
    // than stalling them. When a sequence finishes (EOS, max_new_tokens,
    // stop string, callback returned false, or context full) its KV memory
    // is released and the next queued request takes the slot immediately.
    //
    // Per-request semantics match generate(): same penalties / n-gram
    // blocking / stop strings / callback / EOS handling, because both use
    // DecodeState. Results come back in request order. Greedy requests
    // reproduce generate() token-for-token (up to float rounding of the
    // batched GEMMs); sampling requests each draw from their OWN RNG, seeded
    // up front from this->rng in request order — so output is reproducible via
    // rng.seed() AND independent of max_batch_size / scheduling.
    //
    // Notes:
    //  * Does NOT touch this->kv_caches / context_used(): every request has
    //    its own SequenceState. A batch can therefore run any time without
    //    clobbering the built-in single conversation.
    //  * Mirrors generate()'s existing prefill/decode hand-off: after the
    //    prompt is prefilled, decoding starts by feeding the LAST PROMPT TOKEN
    //    again (or BOS for an empty prompt). Kept identical on purpose so
    //    batched and unbatched outputs agree.
    //  * Requests that cannot run (prompt longer than max_seq_len) are not
    //    fatal to the batch: BatchResult::error is set and others proceed.
    // -----------------------------------------------------------------------
    std::vector<BatchResult> generate_batch (std::vector<BatchRequest> const& reqs,
                                             Tokenizer const* tok = nullptr,
                                             BatchOptions opt = {},
                                             BatchStats* stats = nullptr) {
        const int n = (int) reqs.size ();
        std::vector<BatchResult> results (n);
        BatchStats local_stats;
        BatchStats& st = stats ? *stats : local_stats;
        st = BatchStats{};

        if (opt.max_batch_size < 1) opt.max_batch_size = 1;
        if (opt.prefill_chunk < 0) opt.prefill_chunk = 0;

        // Per-request RNG seeds, drawn in request order BEFORE any work so
        // scheduling cannot influence which random stream a request gets.
        std::vector<uint32_t> seeds (n);
        for (int i = 0; i < n; ++i) seeds[i] = (uint32_t) rng ();

        struct Slot {
            int req{0};
            SequenceState seq;
            DecodeState ds;
            std::mt19937 rng;
            size_t prompt_pos{0};
            bool decoding{false};
            int pending{0}; // token to feed next (decode)
            bool done{false};
        };

        std::deque<int> queue;
        for (int i = 0; i < n; ++i) {
            auto const& r = reqs[i];
            results[i].token_ids = r.prompt_ids;
            if ((int) r.prompt_ids.size () > cfg.max_seq_len) {
                results[i].error = "prompt (" + std::to_string (r.prompt_ids.size ()) +
                                   " tokens) exceeds max_seq_len (" +
                                   std::to_string (cfg.max_seq_len) + ")";
                continue;
            }
            bool bad_tok = false;
            for (int t : r.prompt_ids)
                if (t < 0 || t >= cfg.vocab_size) {
                    bad_tok = true;
                    break;
                }
            if (bad_tok) {
                results[i].error = "prompt contains a token id outside [0, vocab_size)";
                continue;
            }
            if (r.gc.max_new_tokens <= 0) {
                // Nothing to generate; generate() would prefill and return the
                // prompt unchanged, so skip the (unobservable) work.
                if (tok) results[i].text = tok->decode (results[i].token_ids);
                continue;
            }
            queue.push_back (i);
        }

        std::vector<std::unique_ptr<Slot>> active;
        std::vector<int> step_tokens;
        std::vector<BatchSpan> spans;
        std::vector<Slot*> decode_slots;

        auto retire = [&] (Slot& s) {
            s.ds.finalize (results[s.req], tok);
        };

        while (!queue.empty () || !active.empty ()) {
            // ---- Admit -------------------------------------------------------
            while ((int) active.size () < opt.max_batch_size && !queue.empty ()) {
                int i = queue.front ();
                queue.pop_front ();
                auto const& r = reqs[i];
                auto s = std::make_unique<Slot> ();
                s->req = i;
                // Exactly the cache length this request can ever need.
                int64_t need = (int64_t) r.prompt_ids.size () + r.gc.max_new_tokens;
                s->seq = SequenceState (cfg, (int) std::min<int64_t> (need, cfg.max_seq_len));
                s->ds = DecodeState (r.gc, cfg.vocab_size, cfg.eos_token_id);
                s->rng.seed (seeds[i]);
                // The LAST prompt token is fed by the first decode step (so each
                // prompt token enters the context once); prefill covers [0, n-1).
                if (r.prompt_ids.size () <= 1) {
                    s->decoding = true;
                    s->pending = r.prompt_ids.empty () ? cfg.bos_token_id : r.prompt_ids[0];
                }
                active.push_back (std::move (s));
            }

            // Streaming weights: drop the last layer left resident by the
            // previous step (same as generate()'s per-token free).
            if (wm.is_streaming () && wm.streamed_layer >= 0)
                wm.free_layer (wm.streamed_layer);

            // ---- Build this step's ragged batch ------------------------------
            step_tokens.clear ();
            spans.clear ();
            decode_slots.clear ();
            for (auto& up : active) {
                Slot& s = *up;
                auto const& r = reqs[s.req];
                if (!s.decoding) {
                    size_t remaining = (r.prompt_ids.size () - 1) - s.prompt_pos;
                    size_t len = opt.prefill_chunk > 0
                                     ? std::min<size_t> (remaining, (size_t) opt.prefill_chunk)
                                     : remaining;
                    step_tokens.insert (step_tokens.end (),
                                        r.prompt_ids.begin () + s.prompt_pos,
                                        r.prompt_ids.begin () + s.prompt_pos + len);
                    spans.push_back ({&s.seq, (int) len, false});
                    st.prefill_tokens += (int64_t) len;
                }
                else {
                    // Context full (generate()'s `context_used() >= max_seq_len`)
                    if (s.seq.used () >= s.seq.capacity) {
                        s.done = true;
                        continue;
                    }
                    step_tokens.push_back (s.pending);
                    spans.push_back ({&s.seq, 1, true});
                    decode_slots.push_back (&s);
                }
            }

            if (!spans.empty ()) {
                Tensor logits = forward_batch (step_tokens, spans);
                ++st.steps;
                st.peak_batch = std::max (st.peak_batch, (int) spans.size ());

                // Advance prefill slots (those spans had want_logits == false).
                {
                    size_t si = 0;
                    for (auto& up : active) {
                        Slot& s = *up;
                        if (s.done) continue;
                        if (!s.decoding) {
                            s.prompt_pos += (size_t) spans[si].len;
                            if (s.prompt_pos >= reqs[s.req].prompt_ids.size () - 1) {
                                s.decoding = true;
                                s.pending = reqs[s.req].prompt_ids.back ();
                            }
                        }
                        ++si;
                    }
                }

                // Sample for decode slots: logits row r <-> decode_slots[r].
                for (size_t r = 0; r < decode_slots.size (); ++r) {
                    Slot& s = *decode_slots[r];
                    Tensor row = logits.row_slice ((int32_t) r, 1).view ({cfg.vocab_size});
                    int next_id = s.ds.pick (row, s.rng);
                    s.pending = next_id;
                    ++st.decode_tokens;
                    bool stop = s.ds.commit (next_id, results[s.req], tok);
                    if (stop || results[s.req].tokens_generated >= reqs[s.req].gc.max_new_tokens)
                        s.done = true;
                }
            }

            // ---- Retire finished sequences (frees their KV memory) -----------
            for (size_t i = 0; i < active.size ();) {
                if (active[i]->done) {
                    retire (*active[i]);
                    active.erase (active.begin () + (std::ptrdiff_t) i);
                }
                else {
                    ++i;
                }
            }
        }
        return results;
    }

    // Convenience overload — uses generation defaults from cfg
    GenerationResult generate (std::vector<int> const& prompt_ids,
                               Tokenizer const* tok = nullptr) {
        GenerationConfig gc;
        gc.max_new_tokens = cfg.max_new_tokens;
        gc.temperature = cfg.temperature;
        gc.top_p = cfg.top_p;
        gc.top_k = cfg.top_k;
        gc.do_sample = cfg.do_sample;
        return generate (prompt_ids, gc, tok);
    }
};

// ---------------------------------------------------------------------------
// WeightMap::random_init — defined here (after ModelConfig/PosEmbedding complete)
// ---------------------------------------------------------------------------
inline WeightMap WeightMap::random_init (ModelConfig const& cfg) {
    WeightMap wm;
    std::mt19937 rng (1234);
    float init_std = 0.02f;

    // Helper: create a tensor with given shape and optional fill
    auto add = [&] (std::string const& key, Shape const& s,
                    bool randn = false, float std_dev = 0.02f, float fill_v = 0.f) {
        Tensor t (s);
        if (randn) {
            std::normal_distribution<float> dist (0.f, std_dev);
            float* p = t.data_ptr ();
            for (int64_t i = 0; i < t.numel (); ++i) p[i] = dist (rng);
        }
        else {
            t.fill (fill_v);
        }
        wm.tensors[key] = std::move (t);
    };

    // Embeddings
    add ("embed.weight", {cfg.vocab_size, cfg.d_model}, true, init_std);
    if (cfg.pos_embedding == PosEmbedding::LEARNED)
        add ("pos_embed.weight", {cfg.max_seq_len, cfg.d_model}, true, init_std);

    int d_kv = cfg.n_kv_heads * cfg.d_head ();

    // Per-layer weights
    for (int l = 0; l < cfg.n_layers; ++l) {
        std::string pfx = "layers." + std::to_string (l);

        // Layer norms: weight=1, bias=0
        add (pfx + ".ln1.weight", {cfg.d_model}, false, 0.f, 1.f);
        add (pfx + ".ln1.bias", {cfg.d_model});
        add (pfx + ".ln2.weight", {cfg.d_model}, false, 0.f, 1.f);
        add (pfx + ".ln2.bias", {cfg.d_model});

        // Attention projections
        add (pfx + ".attn.q_proj.weight", {cfg.d_model, cfg.d_model}, true, init_std);
        add (pfx + ".attn.k_proj.weight", {d_kv, cfg.d_model}, true, init_std);
        add (pfx + ".attn.v_proj.weight", {d_kv, cfg.d_model}, true, init_std);
        add (pfx + ".attn.o_proj.weight", {cfg.d_model, cfg.d_model}, true, init_std);
        add (pfx + ".attn.q_proj.bias", {cfg.d_model});
        add (pfx + ".attn.k_proj.bias", {d_kv});
        add (pfx + ".attn.v_proj.bias", {d_kv});
        add (pfx + ".attn.o_proj.bias", {cfg.d_model});

        // Feed-forward
        if (cfg.n_experts > 0) {
            // Mixture-of-Experts: router + per-expert MLPs (no biases).
            add (pfx + ".ffn.router.weight", {cfg.n_experts, cfg.d_model}, true, init_std);
            for (int e = 0; e < cfg.n_experts; ++e) {
                std::string ep = pfx + ".ffn.experts." + std::to_string (e);
                add (ep + ".fc1.weight", {cfg.d_ff, cfg.d_model}, true, init_std);
                add (ep + ".fc2.weight", {cfg.d_model, cfg.d_ff}, true, init_std);
            }
        }
        else {
            add (pfx + ".ffn.fc1.weight", {cfg.d_ff, cfg.d_model}, true, init_std);
            add (pfx + ".ffn.fc2.weight", {cfg.d_model, cfg.d_ff}, true, init_std);
            add (pfx + ".ffn.fc1.bias", {cfg.d_ff});
            add (pfx + ".ffn.fc2.bias", {cfg.d_model});
        }
    }

    // Final layer norm
    add ("ln_final.weight", {cfg.d_model}, false, 0.f, 1.f);
    add ("ln_final.bias", {cfg.d_model});

    // LM head (only when NOT tied to embedding)
    if (!cfg.tie_embeddings)
        add ("lm_head.weight", {cfg.vocab_size, cfg.d_model}, true, init_std);

    return wm;
}

} // namespace nf

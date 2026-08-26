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
#include "tokenizer.hpp"
#include <vector>
#include <string>
#include <random>
#include <stdexcept>
#include <algorithm>
#include <cmath>

namespace nf {

// ---------------------------------------------------------------------------
// Sampler helpers
// ---------------------------------------------------------------------------
namespace sampler {

inline int argmax(Tensor const& logits) {
    float const* p = logits.data_ptr();
    int n = (int)logits.numel();
    return (int)(std::max_element(p, p + n) - p);
}

// Apply temperature, top-k, top-p filtering, then draw one sample.
// logits tensor is modified in-place.
inline int sample(Tensor& logits, float temperature, float top_p, int top_k,
                  std::mt19937& rng)
{
    int n = (int)logits.numel();
    float* p = logits.data_ptr();

    if (temperature <= 0.f) return argmax(logits);

    // Temperature scaling
    for (int i = 0; i < n; ++i) p[i] /= temperature;

    // Softmax into probability space. Deliberately CPU (ops::, not
    // compute::) even when a GPU backend is active: this is a single
    // [vocab_size] vector, run once per generated token, already back on
    // host after the LM-head matmul above — round-tripping it to device and
    // back would add transfer overhead with no parallelism win at this size.
    ops::softmax_inplace(logits);

    // Top-k: zero out everything outside the k highest-probability tokens
    if (top_k > 0 && top_k < n) {
        std::vector<std::pair<float,int>> sv(n);
        for (int i = 0; i < n; ++i) sv[i] = {p[i], i};
        std::partial_sort(sv.begin(), sv.begin() + top_k, sv.end(),
                          [](auto const& a, auto const& b){ return a.first > b.first; });
        for (int i = top_k; i < n; ++i) p[sv[i].second] = 0.f;
    }

    // Top-p (nucleus): keep the smallest set of tokens whose cumulative
    // probability exceeds top_p.
    if (top_p < 1.f) {
        std::vector<std::pair<float,int>> sv(n);
        for (int i = 0; i < n; ++i) sv[i] = {p[i], i};
        std::sort(sv.begin(), sv.end(),
                  [](auto const& a, auto const& b){ return a.first > b.first; });
        float cum = 0.f;
        for (int i = 0; i < n; ++i) {
            cum += sv[i].first;
            if (cum > top_p && i > 0) {
                for (int j = i; j < n; ++j) p[sv[j].second] = 0.f;
                break;
            }
        }
    }

    // Renormalise
    float sum = 0.f;
    for (int i = 0; i < n; ++i) sum += p[i];
    if (sum < 1e-9f) return argmax(logits);
    for (int i = 0; i < n; ++i) p[i] /= sum;

    // Categorical sample
    std::uniform_real_distribution<float> dist(0.f, 1.f);
    float u = dist(rng), cum = 0.f;
    for (int i = 0; i < n; ++i) {
        cum += p[i];
        if (u <= cum) return i;
    }
    return n - 1;
}

} // namespace sampler

// ---------------------------------------------------------------------------
// TransformerModel
// ---------------------------------------------------------------------------
class TransformerModel {
public:
    ModelConfig                   cfg;
    std::vector<TransformerBlock> layers;
    std::vector<KVCache>          kv_caches;

    // Raw pointers into wm — valid as long as wm is alive
    Tensor* embed_w    {nullptr};
    Tensor* pos_embed_w{nullptr};   // null when using sinusoidal PE
    Tensor* ln_final_w {nullptr};
    Tensor* ln_final_b {nullptr};   // null when using RMSNorm
    Tensor* lm_head_w  {nullptr};   // may alias embed_w when tie_embeddings=true

    WeightMap    wm;
    std::mt19937 rng{42};

    // -----------------------------------------------------------------------
    // init() — set config, size layer array. Does NOT allocate weights.
    // Follow with:  wm = WeightMap::random_init(cfg)  OR  wm.load(path)
    // then call:    bind_weights()
    // -----------------------------------------------------------------------
    void init(ModelConfig const& c) {
        cfg = c;
        cfg.check();
        layers.resize(cfg.n_layers);
        kv_caches.resize(cfg.n_layers);
    }

    // -----------------------------------------------------------------------
    // bind_weights() — hook weight pointers after wm is populated
    // -----------------------------------------------------------------------
    void bind_weights() {
        embed_w    = &wm.get("embed.weight");
        ln_final_w = &wm.get("ln_final.weight");

        if (!cfg.use_rms_norm)
            ln_final_b = &wm.get("ln_final.bias");

        if (cfg.pos_embedding == PosEmbedding::LEARNED)
            pos_embed_w = &wm.get("pos_embed.weight");

        lm_head_w = cfg.tie_embeddings
                  ? embed_w
                  : &wm.get("lm_head.weight");

        for (int l = 0; l < cfg.n_layers; ++l) {
            std::string prefix = "layers." + std::to_string(l);
            layers[l].bind(wm, prefix, cfg);
        }

        reset_kv_cache();
    }

    // -----------------------------------------------------------------------
    // KV-cache helpers
    // -----------------------------------------------------------------------
    void reset_kv_cache() {
        auto dtype = static_cast<KVCacheDType>(cfg.kv_cache_dtype);
        for (int l = 0; l < cfg.n_layers; ++l)
            kv_caches[l] = KVCache(cfg.max_seq_len, cfg.n_kv_heads, cfg.d_head(), dtype);
    }

    // Total resident bytes across all layers' KV caches at the current dtype.
    int64_t kv_cache_bytes() const {
        int64_t total = 0;
        for (auto const& c : kv_caches) total += c.bytes();
        return total;
    }

    int context_used() const {
        return kv_caches.empty() ? 0 : kv_caches[0].used;
    }

    // -----------------------------------------------------------------------
    // forward() — run T tokens through all layers, return logits [vocab_size]
    //             for the LAST token position.
    //
    //  use_cache = true  → append to KV cache (autoregressive decode mode)
    //  use_cache = false → full recompute, no cache update
    // -----------------------------------------------------------------------
    Tensor forward(std::vector<int> const& token_ids, bool use_cache = true) {
        int T = (int)token_ids.size();
        if (T == 0) throw std::runtime_error("TransformerModel::forward: empty input");

        // 1. Token embedding  [T, d_model]
        Tensor x = ops::embedding_lookup(*embed_w, token_ids);

        // MuP embedding scaling (IBM Granite 4.0+ "granitemoehybrid" family).
        // No-op (multiplier=1.0) for every other architecture.
        if (cfg.embedding_multiplier != 1.0f)
            ops::scale_inplace(x, cfg.embedding_multiplier);

        // 2. Positional encoding
        //    RoPE: applied inside each attention layer (not here)
        //    Sinusoidal / Learned: applied here to the embedding
        int pos_offset = use_cache ? context_used() : 0;

        if (cfg.pos_embedding == PosEmbedding::SINUSOIDAL) {
            ops::add_sinusoidal_pe(x, pos_offset);
        } else if (cfg.pos_embedding == PosEmbedding::LEARNED && pos_embed_w) {
            if (pos_offset + T > cfg.max_seq_len) {
                throw std::runtime_error("TransformerModel::forward: learned positional embeddings exceed max_seq_len");
            }
            int safe_pos = (pos_offset < 0) ? 0 : pos_offset;
            Tensor pe = pos_embed_w->row_slice(safe_pos, T);
            compute::add_inplace(x, pe);
        }
        // PosEmbedding::ROTARY: nothing to add here; RoPE runs in AttentionBlock

        // 3. Transformer layers
        // In streaming mode:
        //   - load_layer(l)  : reads layer l weights from disk into RAM
        //   - layers[l].rebind(): refreshes raw pointers (tensors may have moved)
        //   - free_layer(l)  : evicts layer l from RAM after use
        // In mmap/full mode these are all no-ops.
        for (int l = 0; l < cfg.n_layers; ++l) {
            wm.load_layer(l);           // no-op unless streaming
            layers[l].rebind();         // refresh ptrs after load (streaming only)
            KVCache* cache = use_cache ? &kv_caches[l] : nullptr;
            x = layers[l].forward_v2(x, cache);
            if (wm.is_streaming() && !use_cache)
                wm.free_layer(l);       // free immediately if no KV cache needed
        }

        // 4. Final layer normalisation
        Tensor normed = like(x);
        if (cfg.use_rms_norm)
            ops::rms_norm(x, *ln_final_w, normed, cfg.layer_norm_eps);  // no IBackend equivalent
        else
            compute::layer_norm(x, *ln_final_w, *ln_final_b, normed, cfg.layer_norm_eps);

        // 5. LM head: last token row  [1, d_model] × W^T → [1, vocab_size]
        // Single-row matmul run once per generated token — small enough that
        // the host<->device transfer cost of routing it to GPU (each
        // compute:: call does its own independent transfer; see
        // sycl_backend.hpp's per-op residency limitation) may outweigh the
        // benefit versus just running it on CPU. Routed anyway for
        // consistency now that a GPU backend, once selected, drives the
        // whole forward pass; revisit if profiling shows this specific call
        // is a bottleneck.
        Tensor last   = normed.row_slice(T - 1, 1);
        Tensor logits = compute::matmul(last, ops::transpose_last2(*lm_head_w));

        // MuP logits scaling (IBM Granite 4.0+): divide AFTER the LM head
        // matmul, matching modeling_granitemoehybrid.py's
        // "logits = logits / self.config.logits_scaling" exactly.
        // No-op (multiplier=1.0) for every other architecture.
        if (cfg.logits_scaling != 1.0f)
            ops::scale_inplace(logits, 1.0f / cfg.logits_scaling);

        return logits.view({cfg.vocab_size});
    }

    // -----------------------------------------------------------------------
    // GenerationResult
    // -----------------------------------------------------------------------
    struct GenerationResult {
        std::vector<int> token_ids;          // prompt + all generated tokens
        std::string      text;               // decoded (if tokenizer supplied)
        int              tokens_generated{0};
        bool             hit_eos{false};
    };

    // -----------------------------------------------------------------------
    // generate() — prefill + autoregressive decode loop
    // -----------------------------------------------------------------------
    GenerationResult generate(std::vector<int> const& prompt_ids,
                               GenerationConfig const& gc,
                               Tokenizer const*        tok = nullptr)
    {
        GenerationResult result;
        reset_kv_cache();

        // ---- Prefill: run full prompt to populate the KV cache
        if (!prompt_ids.empty())
            forward(prompt_ids, true);

        int last_token = prompt_ids.empty()
                       ? cfg.bos_token_id
                       : prompt_ids.back();
        result.token_ids = prompt_ids;

        // ---- Decode loop
        for (int step = 0; step < gc.max_new_tokens; ++step) {
            if (context_used() >= cfg.max_seq_len) break;

            // Streaming decode: free the last active layer between tokens.
            // Each token causes all layers to be loaded one by one (in forward()),
            // so peak RAM = size of one layer, not the whole model.
            if (wm.is_streaming() && wm.streamed_layer >= 0)
                wm.free_layer(wm.streamed_layer);

            // Single-token forward; each layer is load→rebind→run→free inside
            Tensor logits = forward({last_token}, true);

            int next_id = gc.do_sample
                ? sampler::sample(logits, gc.temperature, gc.top_p, gc.top_k, rng)
                : sampler::argmax(logits);

            result.token_ids.push_back(next_id);
            result.tokens_generated++;
            last_token = next_id;

            // Optional streaming callback — returning false stops generation
            if (gc.on_token && !gc.on_token(next_id)) break;

            if (next_id == cfg.eos_token_id) {
                result.hit_eos = true;
                break;
            }
        }

        if (tok) result.text = tok->decode(result.token_ids);
        return result;
    }

    // Convenience overload — uses generation defaults from cfg
    GenerationResult generate(std::vector<int> const& prompt_ids,
                               Tokenizer const*        tok = nullptr)
    {
        GenerationConfig gc;
        gc.max_new_tokens = cfg.max_new_tokens;
        gc.temperature    = cfg.temperature;
        gc.top_p          = cfg.top_p;
        gc.top_k          = cfg.top_k;
        gc.do_sample      = cfg.do_sample;
        return generate(prompt_ids, gc, tok);
    }
};

// ---------------------------------------------------------------------------
// WeightMap::random_init — defined here (after ModelConfig/PosEmbedding complete)
// ---------------------------------------------------------------------------
inline WeightMap WeightMap::random_init(ModelConfig const& cfg) {
    WeightMap wm;
    std::mt19937 rng(1234);
    float init_std = 0.02f;

    // Helper: create a tensor with given shape and optional fill
    auto add = [&](std::string const& key, Shape const& s,
                   bool randn = false, float std_dev = 0.02f, float fill_v = 0.f)
    {
        Tensor t(s);
        if (randn) {
            std::normal_distribution<float> dist(0.f, std_dev);
            float* p = t.data_ptr();
            for (int64_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
        } else {
            t.fill(fill_v);
        }
        wm.tensors[key] = std::move(t);
    };

    // Embeddings
    add("embed.weight", {cfg.vocab_size, cfg.d_model}, true, init_std);
    if (cfg.pos_embedding == PosEmbedding::LEARNED)
        add("pos_embed.weight", {cfg.max_seq_len, cfg.d_model}, true, init_std);

    int d_kv = cfg.n_kv_heads * cfg.d_head();

    // Per-layer weights
    for (int l = 0; l < cfg.n_layers; ++l) {
        std::string pfx = "layers." + std::to_string(l);

        // Layer norms: weight=1, bias=0
        add(pfx+".ln1.weight", {cfg.d_model}, false, 0.f, 1.f);
        add(pfx+".ln1.bias",   {cfg.d_model});
        add(pfx+".ln2.weight", {cfg.d_model}, false, 0.f, 1.f);
        add(pfx+".ln2.bias",   {cfg.d_model});

        // Attention projections
        add(pfx+".attn.q_proj.weight", {cfg.d_model, cfg.d_model}, true, init_std);
        add(pfx+".attn.k_proj.weight", {d_kv,        cfg.d_model}, true, init_std);
        add(pfx+".attn.v_proj.weight", {d_kv,        cfg.d_model}, true, init_std);
        add(pfx+".attn.o_proj.weight", {cfg.d_model, cfg.d_model}, true, init_std);
        add(pfx+".attn.q_proj.bias",   {cfg.d_model});
        add(pfx+".attn.k_proj.bias",   {d_kv});
        add(pfx+".attn.v_proj.bias",   {d_kv});
        add(pfx+".attn.o_proj.bias",   {cfg.d_model});

        // Feed-forward
        add(pfx+".ffn.fc1.weight", {cfg.d_ff,    cfg.d_model}, true, init_std);
        add(pfx+".ffn.fc2.weight", {cfg.d_model, cfg.d_ff},    true, init_std);
        add(pfx+".ffn.fc1.bias",   {cfg.d_ff});
        add(pfx+".ffn.fc2.bias",   {cfg.d_model});
    }

    // Final layer norm
    add("ln_final.weight", {cfg.d_model}, false, 0.f, 1.f);
    add("ln_final.bias",   {cfg.d_model});

    // LM head (only when NOT tied to embedding)
    if (!cfg.tie_embeddings)
        add("lm_head.weight", {cfg.vocab_size, cfg.d_model}, true, init_std);

    return wm;
}

} // namespace nf

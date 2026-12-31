#pragma once
// =============================================================================
// NanoForge — Attention Block
// Implements Multi-Head Attention (MHA) and Grouped-Query Attention (GQA).
// Supports KV-cache for O(1) incremental decoding.
// =============================================================================
#include "tensor.hpp"
#include "ops.hpp"
#include "compute.hpp"
#include "config.hpp"
#include "weights.hpp"
#include "rope.hpp"
#include "kv_cache.hpp"
#include <string>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <algorithm>

namespace nf {

// ---------------------------------------------------------------------------
// RaggedSeq — one sequence's slice of a ragged batch.
//
// A "ragged batch" packs the tokens of several independent sequences,
// back-to-back, into one [N, d_model] activation matrix (N = sum of lens).
// Sequence i owns rows [offset, offset + len). Prefill spans have len > 1,
// decode spans len == 1; both can be mixed freely in the same batch. `cache`
// is THAT sequence's KV cache for the layer being run (never shared between
// sequences, never null on the batched path).
// ---------------------------------------------------------------------------
struct RaggedSeq {
    int offset{0};
    int len{0};
    KVCache* cache{nullptr};
};

// ---------------------------------------------------------------------------
// AttentionBlock
// Weights layout (loaded from WeightMap under a given prefix):
//   {prefix}.q_proj.weight  [d_model, d_model]
//   {prefix}.k_proj.weight  [d_kv, d_model]        where d_kv = n_kv_heads * d_head
//   {prefix}.v_proj.weight  [d_kv, d_model]
//   {prefix}.o_proj.weight  [d_model, d_model]
//   {prefix}.q_proj.bias    [d_model]               (optional)
//   {prefix}.k_proj.bias    [d_kv]                  (optional)
//   {prefix}.v_proj.bias    [d_kv]                  (optional)
//   {prefix}.o_proj.bias    [d_model]               (optional)
// ---------------------------------------------------------------------------
class AttentionBlock {
public:
    // Weights (pointers into WeightMap — no copy)
    Tensor* Wq{nullptr};
    Tensor* bq{nullptr};
    Tensor* Wk{nullptr};
    Tensor* bk{nullptr};
    Tensor* Wv{nullptr};
    Tensor* bv{nullptr};
    Tensor* Wo{nullptr};
    Tensor* bo{nullptr};

    // Config cache
    int n_heads{};
    int n_kv_heads{};
    int d_model{};
    int d_head{};
    int d_kv{}; // n_kv_heads * d_head
    bool use_rope{false};
    bool use_causal_mask{true};
    float rope_theta{10000.f};
    float attention_multiplier{0.0f}; // MuP override (IBM Granite 4.0+); 0.0 = "unset"

    void bind (WeightMap& wm, std::string const& prefix, ModelConfig const& cfg) {
        n_heads = cfg.n_heads;
        n_kv_heads = cfg.n_kv_heads;
        d_model = cfg.d_model;
        d_head = cfg.d_head ();
        d_kv = n_kv_heads * d_head;

        Wq = &wm.get (prefix + ".q_proj.weight");
        Wk = &wm.get (prefix + ".k_proj.weight");
        Wv = &wm.get (prefix + ".v_proj.weight");
        Wo = &wm.get (prefix + ".o_proj.weight");

        if (wm.has (prefix + ".q_proj.bias")) bq = &wm.get (prefix + ".q_proj.bias");
        if (wm.has (prefix + ".k_proj.bias")) bk = &wm.get (prefix + ".k_proj.bias");
        if (wm.has (prefix + ".v_proj.bias")) bv = &wm.get (prefix + ".v_proj.bias");
        if (wm.has (prefix + ".o_proj.bias")) bo = &wm.get (prefix + ".o_proj.bias");

        use_rope = (cfg.pos_embedding == PosEmbedding::ROTARY);
        use_causal_mask = cfg.use_causal_mask;
        rope_theta = cfg.rope_theta;
        attention_multiplier = cfg.attention_multiplier;

        if (use_rope) {
            // Initialise the global RoPE cache (idempotent)
            global_rope_cache ().init (cfg.max_seq_len, d_head, rope_theta);
        }
    }

    // -----------------------------------------------------------------------
    // Forward pass
    //   x        : [T, d_model]    input (T = sequence length for this call)
    //   kv_cache : optional KV cache (nullptr = no cache / full context)
    //   returns  : [T, d_model]
    // -----------------------------------------------------------------------
    Tensor forward (Tensor const& x, KVCache* kv_cache = nullptr) const {
        int T = x.dim (0);

        // --- Projections ---------------------------------------------------
        // Q: [T, d_model]   K,V: [T, d_kv]
        // GEMM itself routes to the GPU backend when one is active (see
        // compute::matmul); the transpose stays on CPU (IBackend has no
        // transpose op), so there's still a small CPU step here even in the
        // GPU case.
        Tensor const* qkv_w[3] = {&*Wq, &*Wk, &*Wv}; // x * W^T for all three: same input, grouped on GPU backends
        Tensor qkv[3];
        compute::linear_group (x, qkv_w, qkv, 3);
        Tensor Q = std::move (qkv[0]);
        Tensor K = std::move (qkv[1]);
        Tensor V = std::move (qkv[2]);

        // add_bias_inplace has no IBackend equivalent — always CPU.
        if (bq) ops::add_bias_inplace (Q, *bq);
        if (bk) ops::add_bias_inplace (K, *bk);
        if (bv) ops::add_bias_inplace (V, *bv);

        // --- RoPE: rotate Q and K based on position -----------------------
        // pos_offset = number of tokens already in cache (for incremental decode)
        if (use_rope) {
            int pos_offset = kv_cache ? kv_cache->used : 0;
            auto& rc = global_rope_cache ();
            // Q: [T, n_heads * d_head]
            rc.apply (Q.data_ptr (), T, n_heads, pos_offset);
            // K: [T, n_kv_heads * d_head]
            rc.apply (K.data_ptr (), T, n_kv_heads, pos_offset);
        }

        // --- KV-Cache append -----------------------------------------------
        int ctx_len = T;
        Tensor K_ctx, V_ctx;
        // Owns dequantized storage when the cache dtype isn't F32 (F16/Q8_0
        // paths materialize a contiguous f32 buffer for the GEMMs below;
        // F32 caches skip this copy entirely via has_raw_f32()). Declared
        // here so its lifetime covers the Tensor::from_ptr views into it.
        static thread_local UninitVec<float> K_dequant, V_dequant;

        if (kv_cache) {
            kv_cache->append (K.data_ptr (), V.data_ptr (), T);
            ctx_len = kv_cache->used;

            if (kv_cache->has_raw_f32 ()) {
                // No copy needed — view directly into the cache's f32 storage.
                K_ctx = Tensor::from_ptr (const_cast<float*> (kv_cache->raw_f32_K ()), {ctx_len, d_kv});
                V_ctx = Tensor::from_ptr (const_cast<float*> (kv_cache->raw_f32_V ()), {ctx_len, d_kv});
            }
            else {
                // F16/Q8_0: dequantize the whole used range into scratch
                // buffers. Cost is O(ctx_len * d_kv) per forward call —
                // small next to the GEMMs it feeds, and the point of
                // quantizing is to shrink resident memory, not compute.
                // Scratch is reused across layers/calls (no zero-fill) and the
                // conversion (F16C / int8 scale) runs on the pool.
                K_dequant.resize ((size_t) ctx_len * d_kv);
                V_dequant.resize ((size_t) ctx_len * d_kv);
                float* kp = K_dequant.data ();
                float* vp = V_dequant.data ();
                KVCache const* kc = kv_cache;
                if ((int64_t) ctx_len * d_kv >= 65536)
                    ops::parallel_for (ctx_len, [&] (int64_t r0, int64_t r1) {
                        kc->dequant_rows ((int) r0, (int) r1, kp, vp);
                    });
                else
                    kc->dequant_into (ctx_len, kp, vp);
                K_ctx = Tensor::from_ptr (kp, {ctx_len, d_kv});
                V_ctx = Tensor::from_ptr (vp, {ctx_len, d_kv});
            }
        }
        else {
            K_ctx = K;
            V_ctx = V;
        }

        // --- Reshape / GQA-expand / SDP / merge -----------------------------
        // Causal mask is only meaningful for autoregressive decoding.
        // When using KV cache with T==1, the new token should attend to all past tokens,
        // so no mask is applied in that single-token decode case.
        bool causal = use_causal_mask;
        if (causal) {
            if (kv_cache && T == 1)
                causal = false;
            else if (kv_cache == nullptr || T > 1)
                causal = true;
            else
                causal = false;
        }

        // CPU: attend straight out of the cache layout. The old path copied
        // the WHOLE context into [n_kv, ctx, d_h] (reshape_heads) and then
        // again into [n_heads, ctx, d_h] (expand_kv_heads) for every layer of
        // every token — memory traffic that grows with context and rivals the
        // weights themselves. GPU keeps the dense path (needs those layouts).
        // With a GPU active the dense path is taken only when attention will really run there. Otherwise (small, custom-scale attention, which
        // sdp_heads sends to the CPU anyway) the dense path's two whole-context copies per layer and token were pure waste.
        Tensor merged;
        if (!device_kv_attention (Q, K_ctx, V_ctx, kv_cache, T, ctx_len, merged))
            merged = (compute::gpu_active () && gpu_attention_wanted (T, ctx_len))
                         ? attend_dense (Q, K_ctx, V_ctx, T, ctx_len, causal)
                         : attend_cpu_strided (Q, K_ctx.data_ptr (), V_ctx.data_ptr (), T, ctx_len, causal);

        // --- Output projection ---------------------------------------------
        Tensor out = compute::linear (merged, *Wo);
        if (bo) ops::add_bias_inplace (out, *bo);
        return out;
    }

    // -----------------------------------------------------------------------
    // forward_batch — attention for a RAGGED BATCH of independent sequences.
    //
    //   x    : [N, d_model]  tokens of every sequence, packed back-to-back
    //   seqs : one RaggedSeq per sequence (rows [offset, offset+len) of x,
    //          plus that sequence's own KV cache for this layer)
    //   returns [N, d_model]
    //
    // What is batched, and what deliberately is not:
    //   * Q/K/V/O projections run as ONE GEMM over all N rows. During decode
    //     this is the whole point: the weight matrices (the dominant memory
    //     traffic) are streamed once per step for ALL sequences instead of
    //     once per sequence.
    //   * RoPE, KV-cache append and the attention itself are per-sequence:
    //     every sequence has its own position offset and its own context
    //     length, so there is no single [B, ctx] tensor to batch over.
    //   * Output is mathematically identical to calling forward() on each
    //     sequence separately with its own cache (verified by test_batch).
    // -----------------------------------------------------------------------
    Tensor forward_batch (Tensor const& x, std::vector<RaggedSeq> const& seqs) const {
        const int N = x.dim (0);
        {
            int64_t total = 0;
            for (auto const& s : seqs) {
                if (!s.cache || s.len <= 0 || s.offset != total)
                    throw std::runtime_error ("AttentionBlock::forward_batch: malformed RaggedSeq");
                total += s.len;
            }
            if (total != N)
                throw std::runtime_error ("AttentionBlock::forward_batch: spans do not cover input rows");
        }

        Tensor const* qkv_w[3] = {&*Wq, &*Wk, &*Wv}; // x * W^T for all three: same input, grouped on GPU backends
        Tensor qkv[3];
        compute::linear_group (x, qkv_w, qkv, 3);
        Tensor Q = std::move (qkv[0]);
        Tensor K = std::move (qkv[1]);
        Tensor V = std::move (qkv[2]);
        if (bq) ops::add_bias_inplace (Q, *bq);
        if (bk) ops::add_bias_inplace (K, *bk);
        if (bv) ops::add_bias_inplace (V, *bv);

        // Per-sequence RoPE (position = that sequence's own cache length) and
        // KV-cache append. Order matches forward(): rotate, then append.
        // `pre_used` is remembered so the causal offset can be derived below.
        for (auto const& s : seqs) {
            float* q = Q.data_ptr () + (size_t) s.offset * d_model;
            float* k = K.data_ptr () + (size_t) s.offset * d_kv;
            float* v = V.data_ptr () + (size_t) s.offset * d_kv;
            if (use_rope) {
                auto& rc = global_rope_cache ();
                rc.apply (q, s.len, n_heads, s.cache->used);
                rc.apply (k, s.len, n_kv_heads, s.cache->used);
            }
            s.cache->append (k, v, s.len);
        }

        Tensor merged ({N, d_model});

        if (compute::gpu_active ()) {
            // GPU backends use a single un-locked queue (see sdp_heads), so
            // sequences are processed one after another through the exact
            // same dense path forward() uses. Projections above are still
            // batched, which is where the GPU win is.
            for (auto const& s : seqs) {
                const int T = s.len, ctx_len = s.cache->used;
                std::vector<float> Kd, Vd;
                Tensor K_ctx, V_ctx;
                if (s.cache->has_raw_f32 ()) {
                    K_ctx = Tensor::from_ptr (const_cast<float*> (s.cache->raw_f32_K ()), {ctx_len, d_kv});
                    V_ctx = Tensor::from_ptr (const_cast<float*> (s.cache->raw_f32_V ()), {ctx_len, d_kv});
                }
                else {
                    Kd.resize ((size_t) ctx_len * d_kv);
                    Vd.resize ((size_t) ctx_len * d_kv);
                    s.cache->dequant_into (ctx_len, Kd.data (), Vd.data ());
                    K_ctx = Tensor::from_ptr (Kd.data (), {ctx_len, d_kv});
                    V_ctx = Tensor::from_ptr (Vd.data (), {ctx_len, d_kv});
                }
                Tensor Qs = Q.row_slice (s.offset, T);
                bool causal = use_causal_mask && T > 1;
                Tensor m = attend_dense (Qs, K_ctx, V_ctx, T, ctx_len, causal);
                std::copy (m.data_ptr (), m.data_ptr () + (size_t) T * d_model,
                           merged.data_ptr () + (size_t) s.offset * d_model);
            }
        }
        else {
            attend_batch_cpu (Q, merged, seqs);
        }

        Tensor out = compute::linear (merged, *Wo);
        if (bo) ops::add_bias_inplace (out, *bo);
        return out;
    }

    // Flash-attention-style forward for a single head, single thread.
    // Q: [T, d_h]  K,V: [ctx_len, d_h]  ->  O: [T, d_h]
    //
    // Tiles queries into blocks of kBr rows and keys/values into blocks of
    // kBc rows. For each query block, walks key blocks left-to-right
    // maintaining, per query row:
    //   m   = running max of raw (scaled) scores seen so far
    //   l   = running sum of exp(score - m)          (softmax denominator)
    //   acc = running sum of softmax_weight * V       (unnormalized output)
    // Standard "online softmax" rescaling (Milakov & Gimelshein / FlashAttention):
    // when a new block raises the running max from m to m_new, the old
    // l and acc are rescaled by exp(m - m_new) before adding the new
    // block's contribution, so the result is mathematically identical to
    // computing full softmax over all of [0, ctx_len) at once — just
    // without ever holding all of it in memory simultaneously.
    //
    // Peak extra memory per call: kBr*kBc (score tile) + kBr*d_h (accum) +
    // 2*kBr (m, l) floats — independent of T and ctx_len. Compare to the
    // old per_head path's T*ctx_len score buffer.
    static void flash_attn_head (float const* Q, float const* K, float const* V,
                                 float* O, int T, int ctx_len, int d_h,
                                 float scale, bool causal) {
        flash_attn_head_strided (Q, d_h, K, d_h, V, d_h, O, d_h,
                                 T, ctx_len, d_h, scale, causal);
    }

    // Same algorithm as flash_attn_head, but every operand is addressed with an
    // explicit ROW STRIDE (in floats) instead of assuming rows of d_h
    // contiguous floats. This lets one head be read straight out of a
    // [rows, n_heads * d_head] activation / KV-cache buffer (stride =
    // n_heads * d_head, base pointer offset by head * d_head) without first
    // reshaping to [n_heads, rows, d_head] — which the batched path needs so
    // it can attend per (sequence, head) without any per-sequence copies.
    //   Q : T rows,       row stride ldq     O : T rows,       row stride ldo
    //   K : ctx_len rows, row stride ldk     V : ctx_len rows, row stride ldv
    // Copy-free CPU attention. Q:[T, n_heads*d_head]; Kc/Vc:[ctx_len, d_kv]
    // (cache layout, GQA handled by indexing kv head h / rep). Writes the merged
    // [T, n_heads*d_head] result directly (no reshape / expand / merge passes).
    Tensor attend_cpu_strided (Tensor const& Q, float const* Kc, float const* Vc,
                               int T, int ctx_len, bool causal) const {
        const bool has_custom_scale = (attention_multiplier != 0.0f);
        const float scale = has_custom_scale ? attention_multiplier
                                             : 1.f / std::sqrt ((float) d_head);
        const int D = n_heads * d_head;
        const int rep = std::max (1, n_heads / std::max (1, n_kv_heads));
        Tensor merged = Tensor::uninit (Shape{T, D});
        float* po = merged.data_ptr ();
        float const* pq = Q.data_ptr ();
        const int ldq = Q.dim (1);
        // Decode (one query row): the `rep` query heads that share a K/V head are handed to the kernel together, as `rep` query rows, so that
        // head's keys and values are streamed from memory once instead of `rep` times (identical results; measured about 2x faster at 1900 and
        // 8000 context, where attention is memory bound). Groups are split further only if there are more threads than groups.
        int pack = 1;
        if (T == 1 && rep > 1 && rep <= 64 && n_heads % rep == 0 && ldq >= D) {
            pack = rep;
            const int threads = nf::global_thread_pool ().size ();
            while (pack % 2 == 0 && n_heads / pack < threads) pack /= 2;
        }
        if (pack > 1) {
            const int n_packs = n_heads / pack;
            ops::parallel_for (n_packs, [&] (int64_t p0, int64_t p1) {
                for (int64_t p = p0; p < p1; ++p) {
                    const int h = (int) p * pack, g = h / rep;
                    // causal = false: the single (last) query row sees every key anyway
                    flash_attn_head_strided (pq + h * d_head, d_head,
                                             Kc + (size_t) g * d_head, d_kv,
                                             Vc + (size_t) g * d_head, d_kv,
                                             po + h * d_head, d_head,
                                             pack, ctx_len, d_head, scale, false);
                } }, n_packs);
            return merged;
        }
        ops::parallel_for (n_heads, [&] (int64_t h0, int64_t h1) {
            for (int64_t h = h0; h < h1; ++h) {
                const int g = (int)(h / rep);
                flash_attn_head_strided(pq + h * d_head, ldq,
                                        Kc + (size_t)g * d_head, d_kv,
                                        Vc + (size_t)g * d_head, d_kv,
                                        po + h * d_head, D,
                                        T, ctx_len, d_head, scale, causal);
            } }, n_heads);
        return merged;
    }

    static void flash_attn_head_strided (float const* Q, int ldq,
                                         float const* K, int ldk,
                                         float const* V, int ldv,
                                         float* O, int ldo,
                                         int T, int ctx_len, int d_h,
                                         float scale, bool causal) {
        constexpr int kBr = 64; // query rows per tile
        constexpr int kBc = 64; // key/value rows per tile

        // Per-thread scratch: no heap allocation / zero-fill per head call.
        static thread_local std::vector<float> m_s, l_s, acc_s, s_s;
        if (m_s.size () < (size_t) kBr) {
            m_s.resize (kBr);
            l_s.resize (kBr);
        }
        if (acc_s.size () < (size_t) kBr * d_h) acc_s.resize ((size_t) kBr * d_h);
        if (s_s.size () < (size_t) kBr * kBc) s_s.resize ((size_t) kBr * kBc);
        float* const m = m_s.data ();
        float* const l = l_s.data ();
        float* const acc = acc_s.data ();
        float* const s_tile = s_s.data ();

        for (int q0 = 0; q0 < T; q0 += kBr) {
            int br = std::min (kBr, T - q0);

            std::fill (m, m + br, -std::numeric_limits<float>::infinity ());
            std::fill (l, l + br, 0.f);
            std::fill (acc, acc + (size_t) br * d_h, 0.f);

            // With a causal mask, query row q0+qi can only see keys up to
            // (ctx_len - T) + q0 + qi (the "past" offset accounts for
            // queries being the tail end of a longer KV-cache context).
            // No key block beyond that index needs to be visited at all
            // for this query tile, which additionally skips work that the
            // old dense implementation always computed (score + mask to
            // -1e30 + exp(-1e30)=0) — this is a real compute saving on
            // top of the memory saving.
            int past = ctx_len - T;
            int k_limit = causal ? std::min (ctx_len, q0 + br + past) : ctx_len;

            for (int k0 = 0; k0 < k_limit; k0 += kBc) {
                int bc = std::min (kBc, k_limit - k0);

                // s_tile[qi][kj] = scale * dot(Q[q0+qi], K[k0+kj])
                for (int qi = 0; qi < br; ++qi) {
                    float const* qrow = Q + (size_t) (q0 + qi) * ldq;
                    for (int kj = 0; kj < bc; ++kj) {
                        float const* krow = K + (size_t) (k0 + kj) * ldk;
                        s_tile[(size_t) qi * kBc + kj] = simd::dot_f32 (qrow, krow, d_h) * scale;
                    }
                }

                // Causal masking within this tile (only the boundary block
                // needs it — blocks fully inside the causal window need no
                // per-element check, but we keep it simple and correct
                // rather than special-casing the boundary block).
                if (causal) {
                    for (int qi = 0; qi < br; ++qi) {
                        int qpos = q0 + qi + past;
                        for (int kj = 0; kj < bc; ++kj) {
                            int kpos = k0 + kj;
                            if (kpos > qpos) s_tile[(size_t) qi * kBc + kj] = -std::numeric_limits<float>::infinity ();
                        }
                    }
                }

                // Online softmax update, block-local max/sum then merge
                // with the running (m, l, acc) — this is the core FA trick.
                for (int qi = 0; qi < br; ++qi) {
                    float* srow = &s_tile[(size_t) qi * kBc];

                    float blk_max = -std::numeric_limits<float>::infinity ();
                    for (int kj = 0; kj < bc; ++kj) blk_max = std::max (blk_max, srow[kj]);
                    if (blk_max == -std::numeric_limits<float>::infinity ()) continue; // fully masked block

                    float m_prev = m[qi];
                    float m_new = std::max (m_prev, blk_max);

                    // srow <- exp(srow - m_new) in place (vector exp), returns the sum
                    float blk_sum = simd::exp_sub_sum_f32 (srow, bc, m_new);

                    // Rescale previous accumulators to the new max.
                    float correction = (m_prev == -std::numeric_limits<float>::infinity ())
                                           ? 0.f
                                           : std::exp (m_prev - m_new);
                    l[qi] = l[qi] * correction + blk_sum;

                    float* arow = &acc[(size_t) qi * d_h];
                    if (correction != 1.f)
                        for (int d = 0; d < d_h; ++d) arow[d] *= correction;

                    for (int kj = 0; kj < bc; ++kj)
                        simd::axpy_f32 (arow, srow[kj], V + (size_t) (k0 + kj) * ldv, d_h);

                    m[qi] = m_new;
                }
            }

            // Normalize and write out this query tile.
            for (int qi = 0; qi < br; ++qi) {
                float inv_l = (l[qi] > 0.f) ? (1.f / l[qi]) : 0.f;
                float const* arow = &acc[(size_t) qi * d_h];
                float* orow = O + (size_t) (q0 + qi) * ldo;
                for (int d = 0; d < d_h; ++d) orow[d] = arow[d] * inv_l;
            }
        }
    }

private:
    // Dense (per-sequence) multi-head attention over an already-projected,
    // already-rotated Q [T, d_model] and a materialised K/V context
    // [ctx_len, d_kv]. Shared by forward() and by the GPU branch of
    // forward_batch(). Returns the merged heads [T, d_model] (before the
    // output projection).
    Tensor attend_dense (Tensor const& Q, Tensor const& K_ctx, Tensor const& V_ctx,
                         int T, int ctx_len, bool causal) const {
        // Q  : [T,        n_heads,    d_head]  -> [n_heads, T,       d_head]
        // K,V: [ctx_len, n_kv_heads, d_head]  -> [n_kv_heads, ctx_len, d_head]
        Tensor Qr = reshape_heads (Q, T, n_heads, d_head);
        Tensor Kr = reshape_heads (K_ctx, ctx_len, n_kv_heads, d_head);
        Tensor Vr = reshape_heads (V_ctx, ctx_len, n_kv_heads, d_head);

        // GQA: expand K,V heads if needed
        Tensor Kr_exp = Kr, Vr_exp = Vr;
        if (n_kv_heads != n_heads) {
            Kr_exp = expand_kv_heads (Kr, n_heads / n_kv_heads);
            Vr_exp = expand_kv_heads (Vr, n_heads / n_kv_heads);
        }

        Tensor attn_out = sdp_heads (Qr, Kr_exp, Vr_exp, T, ctx_len, causal);

        Tensor merged ({T, d_model});
        merge_heads (attn_out, merged, T, n_heads, d_head);
        return merged;
    }

    // CPU attention for a ragged batch. Works directly on the packed
    // activation layout and on each cache's own storage:
    //   * no [n_heads, T, d_head] reshape copies,
    //   * no GQA K/V expansion (a query head just indexes its KV group),
    //   * no per-sequence Tensor allocations.
    // One task per (sequence, head); tasks are submitted individually (not
    // pre-chunked) so the pool load-balances sequences of very different
    // context lengths — a 2000-token prefill and a 10-token decode in the
    // same batch would otherwise leave most threads idle behind a static
    // split.
    void attend_batch_cpu (Tensor const& Q, Tensor& merged,
                           std::vector<RaggedSeq> const& seqs) const {
        const int S = (int) seqs.size ();
        const int rep = n_heads / n_kv_heads;
        const bool has_custom_scale = (attention_multiplier != 0.0f);
        const float scale = has_custom_scale ? attention_multiplier
                                             : 1.f / std::sqrt ((float) d_head);

        struct Ctx {
            float const* K{nullptr};
            float const* V{nullptr};
            int len{0};
        };
        std::vector<Ctx> ctx (S);
        // Owns dequantized storage for F16/Q8_0 caches for the duration of
        // this call (F32 caches are read in place and leave these empty).
        std::vector<std::vector<float>> kdq (S), vdq (S);

        auto prep = [&] (int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) {
                KVCache const& c = *seqs[i].cache;
                ctx[i].len = c.used;
                if (c.has_raw_f32 ()) {
                    ctx[i].K = c.raw_f32_K ();
                    ctx[i].V = c.raw_f32_V ();
                }
                else {
                    kdq[i].resize ((size_t) c.used * d_kv);
                    vdq[i].resize ((size_t) c.used * d_kv);
                    c.dequant_into (c.used, kdq[i].data (), vdq[i].data ());
                    ctx[i].K = kdq[i].data ();
                    ctx[i].V = vdq[i].data ();
                }
            }
        };
        ops::parallel_for (S, prep, S);

        const int64_t n_tasks = (int64_t) S * n_heads;
        ops::parallel_for (n_tasks, [&] (int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                const int s = (int)(t / n_heads);
                const int h = (int)(t % n_heads);
                const int g = h / rep;
                RaggedSeq const& sq = seqs[s];
                float const* Qh = Q.data_ptr() + (size_t)sq.offset * d_model + (size_t)h * d_head;
                float const* Kh = ctx[s].K + (size_t)g * d_head;
                float const* Vh = ctx[s].V + (size_t)g * d_head;
                float*       Oh = merged.data_ptr() + (size_t)sq.offset * d_model + (size_t)h * d_head;
                flash_attn_head_strided(Qh, d_model, Kh, d_kv, Vh, d_kv, Oh, d_model,
                                        sq.len, ctx[s].len, d_head, scale, use_causal_mask);
            } }, (int) std::min<int64_t> (n_tasks, INT32_MAX));
    }

private:
    // Reshape [T, n_h * d_h] -> [n_h, T, d_h]  (new allocation)
    static Tensor reshape_heads (Tensor const& x, int T, int n_h, int d_h) {
        // x data is [T, n_h * d_h] row-major
        // We want [n_h, T, d_h] so element [h,t,j] = x[t, h*d_h + j]
        Tensor out ({n_h, T, d_h});
        float const* src = x.data_ptr ();
        float* dst = out.data_ptr ();
        int stride = n_h * d_h;
        for (int h = 0; h < n_h; ++h)
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < d_h; ++j)
                    dst[h * T * d_h + t * d_h + j] = src[t * stride + h * d_h + j];
        return out;
    }

    // Expand K or V from [n_kv, T, d_h] to [n_heads, T, d_h] by repeating
    static Tensor expand_kv_heads (Tensor const& kv, int rep) {
        int n_kv = kv.dim (0), T = kv.dim (1), d_h = kv.dim (2);
        int n_h = n_kv * rep;
        Tensor out ({n_h, T, d_h});
        float const* src = kv.data_ptr ();
        float* dst = out.data_ptr ();
        for (int k = 0; k < n_kv; ++k)
            for (int r = 0; r < rep; ++r) {
                int h = k * rep + r;
                std::copy (src + k * T * d_h,
                           src + (k + 1) * T * d_h,
                           dst + h * T * d_h);
            }
        return out;
    }

    // With a custom scale the fused GPU kernel cannot be used and the GPU path below issues THREE round trips per head (GEMM, softmax, GEMM).
    // At decode (T = 1) each is a tiny matrix: a Tesla T4 run of 200 tokens spent 17 of 24 s in these 270,000 calls (NF_PROFILE, 20261224),
    // ~75 us each against ~1 us of arithmetic. So small attention goes to the CPU path (the same one the CPU backend uses).
    // NF_GPU_ATTN_MIN_WORK = minimum n_heads * T * ctx_len * d_head to use the GPU per-head path (default 2^24; 0 = always GPU, old behaviour).
    // Decode attention on the GPU against a device-resident KV cache (NF_GPU_KV_ATTN, see offload_attention), from NF_GPU_KV_MIN_CTX tokens of context
    // (default 512; below that the CPU path is expected to be cheaper than a round trip per layer). F32 cache, one query row.
    bool device_kv_attention (Tensor const& Q, Tensor const& K_ctx, Tensor const& V_ctx, KVCache* cache, int T, int ctx_len, Tensor& merged) const {
        if (!cache || T != 1 || !cache->has_raw_f32 () || !compute::gpu_active () || !offload_attention ("NF_GPU_KV_ATTN")) return false;
        const char* mc = std::getenv ("NF_GPU_KV_MIN_CTX");
        if (ctx_len < (mc ? std::atoi (mc) : 512)) return false;
        const float scale = attention_multiplier != 0.0f ? attention_multiplier : 1.f / std::sqrt ((float) d_head);
        Tensor out = Tensor::uninit (Shape{1, n_heads * d_head});
        if (!nf::backend::active_backend ().kv_decode_attention (cache->device.p, Q.data_ptr (), K_ctx.data_ptr (), V_ctx.data_ptr (), ctx_len,
                                                                 cache->max_seq_len, n_kv_heads * d_head, cache->low_write, n_heads, n_kv_heads,
                                                                 d_head, scale, out.data_ptr ()))
            return false;
        cache->low_write = cache->used;
        merged = std::move (out);
        return true;
    }

    // env = 1 / 0 forces a GPU attention path on or off; unset = the backend's default (on for discrete GPUs). Read per call so tests can switch it.
    static bool offload_attention (const char* env) {
        const char* v = std::getenv (env);
        return v ? v[0] == '1' : nf::backend::active_backend ().offload_attention_by_default ();
    }

    bool gpu_attention_wanted (int T, int ctx_len) const {
        static const long long attn_min_work = [] { const char* e = std::getenv ("NF_GPU_ATTN_MIN_WORK"); return e ? std::atoll (e) : (1LL << 24); }();
        return attention_multiplier == 0.0f || (long long) n_heads * T * ctx_len * d_head >= attn_min_work;
    }

    // Scaled dot-product attention across heads
    // Q:  [n_h, T, d_h]   K,V: [n_h, ctx, d_h]  -> [n_h, T, d_h]
    //
    // GPU path: dispatches through the backend's fused flash-attention
    // kernel (active_backend().sdp_attention() — SYCLBackend::dispatch_attention
    // / OpenCLBackend::dispatch_attention), which fuses QK^T + online softmax
    // + weighted-V into a single kernel launch and never materializes the
    // full [T, ctx_len] score matrix, mirroring the CPU tiling below. Falls
    // back to the non-fused gemm/mask/softmax/gemm sequence (still GPU-
    // routed via compute::) when the fused kernel can't handle this call —
    // either because the shape falls outside what dispatch_attention
    // supports (see its own guards) or because attention_multiplier (MuP)
    // is set: the fused kernels hardcode the standard 1/sqrt(d_head) scale
    // and have no parameter for a caller-supplied override.
    //
    // CPU path: flash-attention style tiling (flash_attn_head below).
    // Never materializes the full [T, ctx_len] score matrix — bounds
    // extra memory to O(kBr * kBc) per thread regardless of context
    // length, which matters once ctx_len gets into the thousands during
    // prefill (a naive [T,ctx_len] f32 buffer at T=ctx_len=8192 is 256MB,
    // per head, per layer, times however many heads run concurrently).
    Tensor sdp_heads (Tensor const& Q, Tensor const& K, Tensor const& V,
                      int T, int ctx_len, bool causal) const {
        int n_h = n_heads, d_h = d_head;
        // attention_multiplier (MuP, IBM Granite 4.0+) REPLACES the standard
        // 1/sqrt(d_head) scaling entirely — confirmed from
        // modeling_granitemoehybrid.py: "self.scaling = config.attention_multiplier
        // # Only diff with llama". The two are never combined.
        // Sentinel 0.0f means "not set by config" -> fall back to standard scaling.
        bool has_custom_scale = (attention_multiplier != 0.0f);
        float scale = has_custom_scale ? attention_multiplier : 1.f / std::sqrt ((float) d_h);

        const bool gpu_attention = gpu_attention_wanted (T, ctx_len);

        if (compute::gpu_active () && gpu_attention) {
            // The fused kernel's contract (see SYCLBackend/OpenCLBackend
            // dispatch_attention) is the standard 1/sqrt(d_head) scale only,
            // so a custom attention_multiplier must skip it entirely and use
            // the gemm-based path below instead.
            if (!has_custom_scale) {
                Tensor out = nf::backend::active_backend ().sdp_attention (Q, K, V, causal);
                // active_backend().sdp_attention() itself falls back to
                // ops::sdp_attention (CPU) on any dispatch failure, so `out`
                // is always valid here — no separate failure path to handle.
                if (out.shape == Shape ({n_h, T, d_h})) return out;
                // Defensive: an unexpected shape (e.g. a future backend
                // returning something other than [n_h,T,d_h]) falls through
                // to the explicit gemm-based path rather than propagating a
                // shape mismatch to the caller.
            }
            else if (offload_attention ("NF_GPU_FUSED_ATTN")) {
                // Custom scale: the same fused kernel with that scale, one launch per layer instead of three GPU calls per head.
                Tensor out;
                if (nf::backend::active_backend ().sdp_attention_scaled (Q, K, V, causal, attention_multiplier, out)) return out;
            }

            // GPU backends (sycl_backend.hpp / OpenCLBackend's dispatch_*)
            // use a single command queue / SYCL queue with no internal
            // locking. Calling compute::gemm/softmax_inplace concurrently
            // from multiple CPU threads (as ops::parallel_for would do)
            // races on that queue. Since the actual math work is offloaded
            // to the GPU here anyway, running the per-head loop
            // sequentially on the calling thread is the correct tradeoff —
            // losing CPU-side head parallelism is expected once the GEMMs
            // themselves are no longer running on CPU.
            Tensor out ({n_h, T, d_h});
            auto per_head_gpu = [&] (int64_t h) {
                Tensor Qh = Tensor::from_ptr (
                    const_cast<float*> (Q.data_ptr ()) + h * T * d_h, {T, d_h});
                Tensor Kh = Tensor::from_ptr (
                    const_cast<float*> (K.data_ptr ()) + h * ctx_len * d_h, {ctx_len, d_h});
                Tensor Vh = Tensor::from_ptr (
                    const_cast<float*> (V.data_ptr ()) + h * ctx_len * d_h, {ctx_len, d_h});

                Tensor Kht = ops::transpose_last2 (Kh); // [d_h, ctx_len] — CPU (no IBackend transpose)
                Tensor scores ({T, ctx_len});
                compute::gemm (Qh, Kht, scores, scale, 0.f, false, false);

                if (causal) {
                    float* ps = scores.data_ptr ();
                    int past = ctx_len - T;
                    for (int qi = 0; qi < T; ++qi)
                        for (int ki = qi + past + 1; ki < ctx_len; ++ki)
                            ps[qi * ctx_len + ki] = -1e30f;
                }

                compute::softmax_inplace (scores);
                Tensor outh = Tensor::from_ptr (out.data_ptr () + h * T * d_h, {T, d_h});
                compute::gemm (scores, Vh, outh, 1.f, 0.f, false, false);
            };
            for (int64_t h = 0; h < n_h; ++h) per_head_gpu (h);
            return out;
        }

        Tensor out ({n_h, T, d_h});
        // --- CPU: tiled / online-softmax attention, per head, in parallel ---
        ops::parallel_for (n_h, [&] (int64_t h0, int64_t h1) {
            for (int64_t h = h0; h < h1; ++h) {
                float const* Qh = Q.data_ptr () + h * T * d_h;
                float const* Kh = K.data_ptr () + h * ctx_len * d_h;
                float const* Vh = V.data_ptr () + h * ctx_len * d_h;
                float* Oh = out.data_ptr () + h * T * d_h;
                flash_attn_head (Qh, Kh, Vh, Oh, T, ctx_len, d_h, scale, causal);
            }
        });
        return out;
    }


    // Merge [n_h, T, d_h] -> [T, n_h * d_h]
    static void merge_heads (Tensor const& x, Tensor& dst, int T, int n_h, int d_h) {
        float const* src = x.data_ptr ();
        float* out = dst.data_ptr ();
        int D = n_h * d_h;
        for (int h = 0; h < n_h; ++h)
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < d_h; ++j)
                    out[t * D + h * d_h + j] = src[h * T * d_h + t * d_h + j];
    }
};

} // namespace nf

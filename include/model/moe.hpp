#pragma once
// =============================================================================
// NanoForge — Mixture-of-Experts feed-forward
//
//   y = sum_{e in topk(x)} w_e * Expert_e(x)   [ + Shared(x) ]
//
// Router : logits = x Wr^T  [T, E];  p = softmax(logits) over ALL experts;
//          keep the k largest p (ties -> lower expert index);
//          optionally renormalise the k weights to sum to 1.
//          (softmax-then-renormalise == Mixtral's "top-k logits then softmax".)
// Experts: ordinary FeedForward blocks named {prefix}.experts.E.* so quantised /
//          f16 / mmap'd weights and every GEMM backend work unchanged.
// Shared : optional always-on dense MLP {prefix}.shared.* (added, weight 1), or
//          scaled per token by sigmoid(x . g) when {prefix}.shared_gate.weight
//          [1, d_model] exists (Qwen2-MoE).
//
// Execution is grouped by expert: all tokens routed to expert e are gathered
// into one [n_e, d] matrix and run through that expert once, so a prefill chunk
// amortises each expert's weights, and a decode token (T = 1) touches only its
// k experts — with mmap'd weights the other experts are never read.
// Experts are accumulated in ascending index order, so a token's output does
// not depend on what else is in the batch (bitwise, apart from GEMM tiling).
// =============================================================================
#include "feedforward.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace nf {

// Routing for T tokens. logits: [T, E] row-major. Writes idx/w as [T, k].
// Pure function (no tensors) so it can be unit-tested in isolation.
inline void moe_route (float const* logits, int T, int E, int k, bool norm_topk,
                       int* idx, float* w) {
    std::vector<float> p (E);
    std::vector<int> order (E);
    for (int t = 0; t < T; ++t) {
        float const* l = logits + (int64_t) t * E;
        float mx = l[0];
        for (int e = 1; e < E; ++e) mx = std::max (mx, l[e]);
        double sum = 0.0;
        for (int e = 0; e < E; ++e) {
            p[e] = std::exp (l[e] - mx);
            sum += p[e];
        }
        float const inv = (float) (1.0 / sum);
        for (int e = 0; e < E; ++e) p[e] *= inv;

        std::iota (order.begin (), order.end (), 0);
        std::partial_sort (order.begin (), order.begin () + k, order.end (),
                           [&] (int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        float s = 0.f;
        for (int j = 0; j < k; ++j) s += p[order[j]];
        float const norm = (norm_topk && s > 0.f) ? 1.f / s : 1.f;
        for (int j = 0; j < k; ++j) {
            idx[(int64_t) t * k + j] = order[j];
            w[(int64_t) t * k + j] = p[order[j]] * norm;
        }
    }
}

class MoEFeedForward {
public:
    Tensor* router{nullptr};
    std::vector<FeedForward> experts;
    FeedForward shared;
    Tensor* shared_gate{nullptr}; // optional [1, d_model] sigmoid gate on the shared MLP
    bool has_shared{false};
    int n_experts{0};
    int top_k{0};
    bool norm_topk{true};

    bool active () const { return n_experts > 0; }

    void bind (WeightMap& wm, std::string const& prefix, ModelConfig const& cfg) {
        n_experts = cfg.n_experts;
        top_k = cfg.n_experts_per_tok;
        norm_topk = cfg.moe_norm_topk;
        if (n_experts <= 0 || top_k < 1 || top_k > n_experts)
            throw std::runtime_error ("MoE: need 1 <= n_experts_per_tok <= n_experts");
        router = &wm.get (prefix + ".router.weight");
        if (router->ndim () != 2 || router->dim (0) != n_experts || router->dim (1) != cfg.d_model)
            throw std::runtime_error ("MoE: " + prefix + ".router.weight must be [n_experts=" +
                                      std::to_string (n_experts) + ", d_model=" +
                                      std::to_string (cfg.d_model) + "]");
        experts.assign (n_experts, FeedForward{});
        for (int e = 0; e < n_experts; ++e)
            experts[e].bind (wm, prefix + ".experts." + std::to_string (e), cfg);
        has_shared = wm.has (prefix + ".shared.fc1.weight");
        if (has_shared) shared.bind (wm, prefix + ".shared", cfg);
        if (has_shared && wm.has (prefix + ".shared_gate.weight")) {
            shared_gate = &wm.get (prefix + ".shared_gate.weight");
            if (shared_gate->numel () != cfg.d_model)
                throw std::runtime_error ("MoE: " + prefix + ".shared_gate.weight must have d_model elements");
        }
    }

    // x: [T, d_model] -> [T, d_model]
    Tensor forward (Tensor const& x) const {
        const int T = x.dim (0), D = x.dim (1), E = n_experts, K = top_k;

        Tensor logits = compute::linear (x, *router); // [T, E]
        std::vector<int> idx ((size_t) T * K);
        std::vector<float> wgt ((size_t) T * K);
        moe_route (logits.data_ptr (), T, E, K, norm_topk, idx.data (), wgt.data ());

        // Group (token, weight) pairs by expert.
        std::vector<std::vector<int>> tok (E);
        std::vector<std::vector<float>> tw (E);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < K; ++j) {
                int e = idx[(size_t) t * K + j];
                tok[e].push_back (t);
                tw[e].push_back (wgt[(size_t) t * K + j]);
            }

        Tensor out (Shape{T, D}); // zero-initialised accumulator
        float* o = out.data_ptr ();
        for (int e = 0; e < E; ++e) {
            const int n = (int) tok[e].size ();
            if (n == 0) continue;
            Tensor xe = Tensor::uninit (Shape{n, D});
            for (int i = 0; i < n; ++i)
                std::memcpy (xe.data_ptr () + (int64_t) i * D,
                             x.data_ptr () + (int64_t) tok[e][i] * D, sizeof (float) * D);
            Tensor ye = experts[e].forward (xe);
            for (int i = 0; i < n; ++i) {
                float* dst = o + (int64_t) tok[e][i] * D;
                float const* src = ye.data_ptr () + (int64_t) i * D;
                const float g = tw[e][i];
                for (int d = 0; d < D; ++d) dst[d] += g * src[d];
            }
        }
        if (has_shared) {
            Tensor s = shared.forward (x);
            if (shared_gate) { // s[t] *= sigmoid(x[t] . g)
                Tensor gf = (shared_gate->is_half () || shared_gate->is_quant ()) ? shared_gate->to_f32 () : *shared_gate;
                for (int t = 0; t < T; ++t) {
                    double z = 0;
                    for (int d = 0; d < D; ++d) z += (double) x.data_ptr ()[(int64_t) t * D + d] * gf.data_ptr ()[d];
                    const float g = (float) (1.0 / (1.0 + std::exp (-z)));
                    float* row = s.data_ptr () + (int64_t) t * D;
                    for (int d = 0; d < D; ++d) row[d] *= g;
                }
            }
            compute::add_inplace (out, s);
        }
        return out;
    }
};

} // namespace nf

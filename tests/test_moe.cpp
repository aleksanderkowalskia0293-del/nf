// =============================================================================
// NanoForge Tests — Mixture-of-Experts
//   1. moe_route(): top-k choice, renormalisation, tie-break, numerical safety
//   2. MoEFeedForward::forward() vs an independent double-precision reference
//      (gated SwiGLU + shared expert; plain ReLU + raw top-k probabilities)
//   3. Model level: E=1,k=1 MoE must equal the dense model bit-for-bit-ish;
//      forward_batch() == sequential forward() for a real MoE model
//   4. Validation / error paths
// =============================================================================
#include "transformer.hpp"
#include "moe.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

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

// ---------------------------------------------------------------------------
static void test_routing () {
    // Hand-checkable: logits ln(1), ln(2), ln(4), ln(1) -> p = 1/8, 2/8, 4/8, 1/8
    float l[4] = {0.f, std::log (2.f), std::log (4.f), 0.f};
    int idx[2];
    float w[2];
    moe_route (l, 1, 4, 2, /*norm*/ false, idx, w);
    CHECK (idx[0] == 2 && idx[1] == 1);
    CHECK (std::fabs (w[0] - 0.5f) < 1e-6f && std::fabs (w[1] - 0.25f) < 1e-6f);
    moe_route (l, 1, 4, 2, /*norm*/ true, idx, w);
    CHECK (std::fabs (w[0] - 2.f / 3.f) < 1e-6f && std::fabs (w[1] - 1.f / 3.f) < 1e-6f);

    // Tie -> lower index first (deterministic), weights equal.
    float t[4] = {1.f, 1.f, 1.f, 0.f};
    moe_route (t, 1, 4, 2, true, idx, w);
    CHECK (idx[0] == 0 && idx[1] == 1);
    CHECK (std::fabs (w[0] - 0.5f) < 1e-6f);

    // Huge logits must not overflow (max-subtraction).
    float big[3] = {1000.f, 999.f, -1000.f};
    moe_route (big, 1, 3, 2, true, idx, w);
    CHECK (std::isfinite (w[0]) && std::isfinite (w[1]) && idx[0] == 0 && idx[1] == 1);
    CHECK (std::fabs (w[0] + w[1] - 1.f) < 1e-6f);

    // k == E selects everyone; multi-token rows are independent.
    float two[6] = {0.f, 1.f, 2.f, 2.f, 1.f, 0.f};
    int i2[6];
    float w2[6];
    moe_route (two, 2, 3, 3, true, i2, w2);
    CHECK (i2[0] == 2 && i2[3] == 0);
    CHECK (std::fabs (w2[0] + w2[1] + w2[2] - 1.f) < 1e-6f);
}

// ---------------------------------------------------------------------------
static Tensor rand_tensor (Shape s, std::mt19937& rng, float sd) {
    std::normal_distribution<float> nd (0.f, sd);
    Tensor t (s);
    for (int64_t i = 0; i < t.numel (); ++i) t[i] = nd (rng);
    return t;
}

// Reference MLP on one row, in double. gate == nullptr -> plain act(x W1^T) W2^T.
static std::vector<double> ref_mlp (float const* x, Tensor const& W1, Tensor const* Wg,
                                    Tensor const& W2, Activation act) {
    const int ff = W1.dim (0), d = W1.dim (1);
    std::vector<double> h (ff);
    for (int j = 0; j < ff; ++j) {
        double a = 0;
        for (int k = 0; k < d; ++k) a += (double) x[k] * W1.at (j, k);
        if (Wg) {
            double g = 0;
            for (int k = 0; k < d; ++k) g += (double) x[k] * Wg->at (j, k);
            a *= g / (1.0 + std::exp (-g)); // silu(g) * up
        }
        else if (act == Activation::RELU)
            a = std::max (a, 0.0);
        h[j] = a;
    }
    std::vector<double> y (d, 0.0);
    for (int o = 0; o < d; ++o)
        for (int j = 0; j < ff; ++j) y[o] += h[j] * W2.at (o, j);
    return y;
}

struct ModuleCase {
    const char* name;
    Activation act;
    bool gated, shared, norm;
    int E, K, T;
    int D{24}, FF{40}; // widen to push the GEMMs onto the thread pool
    bool sgate{false}; // Qwen2-style sigmoid gate on the shared expert
};

static void run_module_case (ModuleCase const& c) {
    ModelConfig cfg;
    cfg.vocab_size = 16;
    cfg.d_model = c.D;
    cfg.d_ff = c.FF;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 4;
    cfg.n_layers = 1;
    cfg.max_seq_len = 32;
    cfg.activation = c.act;
    cfg.n_experts = c.E;
    cfg.n_experts_per_tok = c.K;
    cfg.moe_norm_topk = c.norm;
    cfg.check ();

    std::mt19937 rng (1234 + c.E * 7 + c.T);
    WeightMap wm = WeightMap::random_init (cfg);
    std::string p = "layers.0.ffn";
    wm.tensors[p + ".router.weight"] = rand_tensor ({c.E, cfg.d_model}, rng, 1.0f);
    for (int e = 0; e < c.E; ++e) {
        std::string ep = p + ".experts." + std::to_string (e);
        wm.tensors[ep + ".fc1.weight"] = rand_tensor ({cfg.d_ff, cfg.d_model}, rng, 0.4f);
        wm.tensors[ep + ".fc2.weight"] = rand_tensor ({cfg.d_model, cfg.d_ff}, rng, 0.4f);
        if (c.gated) wm.tensors[ep + ".gate.weight"] = rand_tensor ({cfg.d_ff, cfg.d_model}, rng, 0.4f);
    }
    if (c.shared) {
        wm.tensors[p + ".shared.fc1.weight"] = rand_tensor ({cfg.d_ff, cfg.d_model}, rng, 0.4f);
        wm.tensors[p + ".shared.fc2.weight"] = rand_tensor ({cfg.d_model, cfg.d_ff}, rng, 0.4f);
        if (c.gated) wm.tensors[p + ".shared.gate.weight"] = rand_tensor ({cfg.d_ff, cfg.d_model}, rng, 0.4f);
        if (c.sgate) wm.tensors[p + ".shared_gate.weight"] = rand_tensor ({1, cfg.d_model}, rng, 0.5f);
    }

    MoEFeedForward moe;
    moe.bind (wm, p, cfg);
    CHECK (moe.active () && moe.has_shared == c.shared);

    Tensor x = rand_tensor ({c.T, cfg.d_model}, rng, 1.0f);
    Tensor y = moe.forward (x);
    CHECK (y.dim (0) == c.T && y.dim (1) == cfg.d_model);

    Tensor logits = rand_tensor ({1, 1}, rng, 1.0f); // placeholder to keep types obvious
    (void) logits;
    double worst = 0, maxref = 0;
    for (int t = 0; t < c.T; ++t) {
        // reference routing (independent of moe_route's partial_sort)
        std::vector<double> lg (c.E), pr (c.E);
        for (int e = 0; e < c.E; ++e) {
            double s = 0;
            for (int k = 0; k < cfg.d_model; ++k)
                s += (double) x.at (t, k) * wm.get (p + ".router.weight").at (e, k);
            lg[e] = s;
        }
        double mx = *std::max_element (lg.begin (), lg.end ()), z = 0;
        for (int e = 0; e < c.E; ++e) z += (pr[e] = std::exp (lg[e] - mx));
        for (auto& v : pr) v /= z;
        std::vector<int> ord (c.E);
        for (int e = 0; e < c.E; ++e) ord[e] = e;
        std::stable_sort (ord.begin (), ord.end (), [&] (int a, int b) { return pr[a] > pr[b]; });
        double s = 0;
        for (int j = 0; j < c.K; ++j) s += pr[ord[j]];
        std::vector<double> ref (cfg.d_model, 0.0);
        for (int j = 0; j < c.K; ++j) {
            int e = ord[j];
            std::string ep = p + ".experts." + std::to_string (e);
            auto ye = ref_mlp (x.data_ptr () + (int64_t) t * cfg.d_model, wm.get (ep + ".fc1.weight"),
                               c.gated ? &wm.get (ep + ".gate.weight") : nullptr, wm.get (ep + ".fc2.weight"), c.act);
            double w = c.norm ? pr[e] / s : pr[e];
            for (int o = 0; o < cfg.d_model; ++o) ref[o] += w * ye[o];
        }
        if (c.shared) {
            auto ys = ref_mlp (x.data_ptr () + (int64_t) t * cfg.d_model, wm.get (p + ".shared.fc1.weight"),
                               c.gated ? &wm.get (p + ".shared.gate.weight") : nullptr,
                               wm.get (p + ".shared.fc2.weight"), c.act);
            double sg = 1.0;
            if (c.sgate) {
                double z = 0;
                for (int k = 0; k < cfg.d_model; ++k)
                    z += (double) x.at (t, k) * wm.get (p + ".shared_gate.weight").at (0, k);
                sg = 1.0 / (1.0 + std::exp (-z));
            }
            for (int o = 0; o < cfg.d_model; ++o) ref[o] += sg * ys[o];
        }
        for (int o = 0; o < cfg.d_model; ++o) {
            worst = std::max (worst, std::fabs (ref[o] - (double) y.at (t, o)));
            maxref = std::max (maxref, std::fabs (ref[o]));
        }
    }
    // f32 accumulation over d_ff terms: judge against the output's own scale.
    const double scale = std::max (1.0, maxref);
    std::cout << "  module [" << c.name << "] E=" << c.E << " k=" << c.K << " T=" << c.T
              << ": worst |err| " << worst << "  (max |y| " << maxref << ", rel " << worst / scale << ")\n";
    CHECK_MSG (worst / scale < 5e-5, c.name << " rel err " << worst / scale);

    // Batch independence: token t alone == token t inside the batch.
    if (c.T > 1) {
        double w2 = 0;
        for (int t = 0; t < c.T; ++t) {
            Tensor xt = Tensor::uninit ({1, cfg.d_model});
            std::copy (x.data_ptr () + (int64_t) t * cfg.d_model, x.data_ptr () + (int64_t) (t + 1) * cfg.d_model, xt.data_ptr ());
            Tensor yt = moe.forward (xt);
            for (int o = 0; o < cfg.d_model; ++o) w2 = std::max (w2, (double) std::fabs (yt.at (0, o) - y.at (t, o)));
        }
        CHECK_MSG (w2 / scale < 1e-5, "single vs batched token differ by " << w2 << " (rel " << w2 / scale << ")");
    }
}

// ---------------------------------------------------------------------------
static ModelConfig model_cfg () {
    ModelConfig c;
    c.vocab_size = 64;
    c.d_model = 32;
    c.d_ff = 48;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.n_layers = 2;
    c.max_seq_len = 64;
    c.pos_embedding = PosEmbedding::ROTARY;
    c.use_rms_norm = true;
    c.activation = Activation::RELU;
    c.temperature = 1.0f;
    return c;
}

static TransformerModel make_model (ModelConfig const& cfg, WeightMap&& wm) {
    TransformerModel m;
    m.init (cfg);
    m.wm = std::move (wm);
    m.bind_weights ();
    return m;
}

static void test_dense_equivalence () {
    ModelConfig dense = model_cfg ();
    WeightMap dw = WeightMap::random_init (dense);

    ModelConfig moe = dense;
    moe.n_experts = 1;
    moe.n_experts_per_tok = 1;
    WeightMap mw = WeightMap::random_init (moe);
    for (auto const& [k, v] : dw.tensors)
        if (k.find (".ffn.") == std::string::npos) mw.tensors[k] = v; // identical embeddings/attention/norms
    for (int l = 0; l < dense.n_layers; ++l) {
        std::string d = "layers." + std::to_string (l) + ".ffn.", m = d + "experts.0.";
        mw.tensors[m + "fc1.weight"] = dw.get (d + "fc1.weight");
        mw.tensors[m + "fc2.weight"] = dw.get (d + "fc2.weight");
    }
    TransformerModel a = make_model (dense, std::move (dw)), b = make_model (moe, std::move (mw));
    std::vector<int> toks = {5, 9, 3, 60, 17, 2, 2, 41};
    Tensor la = a.forward (toks, true), lb = b.forward (toks, true);
    double worst = 0;
    for (int64_t i = 0; i < la.numel (); ++i) worst = std::max (worst, (double) std::fabs (la[i] - lb[i]));
    std::cout << "  model E=1,k=1 vs dense: worst |dlogit| " << worst << "\n";
    CHECK_MSG (worst < 1e-4, "worst=" << worst);
}

static void test_model_batch_matches_sequential () {
    ModelConfig cfg = model_cfg ();
    cfg.n_experts = 6;
    cfg.n_experts_per_tok = 2;
    cfg.check ();
    TransformerModel bm = make_model (cfg, WeightMap::random_init (cfg));
    std::vector<std::vector<int>> toks = {{1, 2, 3, 4, 5, 6}, {7, 8, 9}, {10, 11, 12, 13}};
    std::vector<SequenceState> seqs;
    for (auto const& t : toks) seqs.emplace_back (cfg, (int) t.size () + 2);
    std::vector<TransformerModel> refs;
    for (size_t i = 0; i < toks.size (); ++i) refs.push_back (make_model (cfg, WeightMap::random_init (cfg)));

    // step 1: whole prompts (ragged prefill); step 2: nothing more to feed -> compare the prefill logits only
    std::vector<int> flat;
    std::vector<BatchSpan> spans;
    std::vector<Tensor> expect;
    for (size_t i = 0; i < toks.size (); ++i) {
        flat.insert (flat.end (), toks[i].begin (), toks[i].end ());
        spans.push_back ({&seqs[i], (int) toks[i].size (), true});
        expect.push_back (refs[i].forward (toks[i], true));
    }
    Tensor got = bm.forward_batch (flat, spans);
    double worst = 0;
    for (size_t r = 0; r < spans.size (); ++r)
        for (int v = 0; v < cfg.vocab_size; ++v)
            worst = std::max (worst, (double) std::fabs (got.at ((int) r, v) - expect[r][v]));
    std::cout << "  MoE model forward_batch vs sequential: worst |dlogit| " << worst << "\n";
    CHECK_MSG (worst < 1e-4, "worst=" << worst);

    // decode step for all three at once, then compare again
    std::vector<int> step = {20, 21, 22};
    std::vector<BatchSpan> sp2;
    for (size_t i = 0; i < toks.size (); ++i) sp2.push_back ({&seqs[i], 1, true});
    Tensor g2 = bm.forward_batch (step, sp2);
    worst = 0;
    for (size_t i = 0; i < toks.size (); ++i) {
        Tensor e = refs[i].forward ({step[i]}, true);
        for (int v = 0; v < cfg.vocab_size; ++v) worst = std::max (worst, (double) std::fabs (g2.at ((int) i, v) - e[v]));
    }
    std::cout << "  MoE model batched decode vs sequential: worst |dlogit| " << worst << "\n";
    CHECK_MSG (worst < 1e-4, "worst=" << worst);
}

static void test_validation () {
    ModelConfig c = model_cfg ();
    c.n_experts = 4;
    c.n_experts_per_tok = 5;
    bool threw = false;
    try {
        c.check ();
    }
    catch (std::exception const&) {
        threw = true;
    }
    CHECK (threw);
    c.n_experts_per_tok = 0;
    threw = false;
    try {
        c.check ();
    }
    catch (std::exception const&) {
        threw = true;
    }
    CHECK (threw);

    // Missing router / wrong router shape must fail loudly at bind time.
    c.n_experts_per_tok = 2;
    WeightMap wm = WeightMap::random_init (c);
    wm.tensors["layers.0.ffn.router.weight"] = Tensor ({3, c.d_model});
    MoEFeedForward moe;
    threw = false;
    try {
        moe.bind (wm, "layers.0.ffn", c);
    }
    catch (std::exception const&) {
        threw = true;
    }
    CHECK (threw);
    wm.tensors.erase ("layers.0.ffn.router.weight");
    threw = false;
    try {
        moe.bind (wm, "layers.0.ffn", c);
    }
    catch (std::exception const&) {
        threw = true;
    }
    CHECK (threw);
}

int main () {
    std::cout << "=== NanoForge MoE tests ===\n";
    test_routing ();
    run_module_case ({"swiglu+shared+renorm", Activation::SILU, true, true, true, 8, 2, 1});
    run_module_case ({"swiglu+shared+renorm", Activation::SILU, true, true, true, 8, 2, 13});
    run_module_case ({"relu raw-probs", Activation::RELU, false, false, false, 5, 3, 9});
    run_module_case ({"k==E", Activation::RELU, false, false, true, 3, 3, 4});
    run_module_case ({"qwen2 shared + sigmoid gate", Activation::SILU, true, true, false, 6, 2, 11, 24, 40, true});
    run_module_case ({"wide (threaded GEMMs)", Activation::SILU, true, true, true, 6, 2, 24, 512, 1024});
    run_module_case ({"wide decode T=1", Activation::SILU, true, false, true, 6, 2, 1, 512, 1024});
    test_dense_equivalence ();
    test_model_batch_matches_sequential ();
    test_validation ();
    std::cout << "\n"
              << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail ? 1 : 0;
}

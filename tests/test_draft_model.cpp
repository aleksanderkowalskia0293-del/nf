// =============================================================================
// NanoForge Tests — draft-model speculative decoding (library level)
//   * greedy output is IDENTICAL with and without a drafter, whatever the drafter
//     (same model / perturbed copy / different architecture / shorter context)
//   * acceptance statistics behave (self-drafting accepts everything)
//   * sampling stays lossless: first-token distribution matches plain sampling
//   * the draft cache re-syncs correctly across rejections and across calls
// =============================================================================
#include "transformer.hpp"
#include "draft_model.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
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

static ModelConfig base_cfg (int vocab = 48, int d = 32, int layers = 2, int ctx = 96) {
    ModelConfig c;
    c.vocab_size = vocab;
    c.d_model = d;
    c.d_ff = d * 2;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.n_layers = layers;
    c.max_seq_len = ctx;
    c.pos_embedding = PosEmbedding::ROTARY;
    c.use_rms_norm = true;
    c.activation = Activation::RELU;
    c.eos_token_id = -1; // never stop early: tests compare fixed-length outputs
    return c;
}

// random_init() weights are so small that every model just repeats one token
// (trivially "predictable" -> a meaningless speculative test). Scale them up so
// the greedy output is varied, then optionally add noise RELATIVE to each
// tensor's RMS: a stand-in for "the same model at lower precision".
static constexpr float kScale = 12.f;
static std::unique_ptr<TransformerModel> make (ModelConfig const& cfg, float rel_noise = 0.f, unsigned seed = 7) {
    auto m = std::make_unique<TransformerModel> ();
    m->init (cfg);
    m->wm = WeightMap::random_init (cfg);
    std::mt19937 r (seed);
    std::normal_distribution<float> nd (0.f, 1.f);
    for (auto& kv : m->wm.tensors) {
        Tensor& t = kv.second;
        if (t.ndim () < 2 || t.is_half () || t.is_quant ()) continue;
        double ss = 0;
        for (int64_t i = 0; i < t.numel (); ++i) {
            t[i] *= kScale;
            ss += (double) t[i] * t[i];
        }
        const float rms = (float) std::sqrt (ss / (double) t.numel ());
        if (rel_noise > 0.f)
            for (int64_t i = 0; i < t.numel (); ++i) t[i] += rel_noise * rms * nd (r);
    }
    m->bind_weights ();
    return m;
}

static int distinct (std::vector<int> const& v, size_t from) {
    std::vector<int> s (v.begin () + (long) from, v.end ());
    std::sort (s.begin (), s.end ());
    return (int) (std::unique (s.begin (), s.end ()) - s.begin ());
}

static GenerationConfig greedy_gc (int n, int spec) {
    GenerationConfig gc;
    gc.max_new_tokens = n;
    gc.do_sample = false;
    gc.spec_draft_tokens = spec;
    return gc;
}

struct DraftCase {
    const char* name;
    std::unique_ptr<TransformerModel> draft;
    bool expect_all_accepted;
};

static void test_greedy_identical () {
    ModelConfig tcfg = base_cfg ();
    const std::vector<int> prompt = {3, 9, 27, 5, 11, 40};

    auto ref = make (tcfg);
    auto expect = ref->generate (prompt, greedy_gc (60, 0)).token_ids;
    std::cout << "  reference output uses " << distinct (expect, prompt.size ()) << " distinct tokens of 60\n";
    CHECK_MSG (distinct (expect, prompt.size ()) >= 8, "test model is degenerate; the test would prove nothing");

    std::vector<DraftCase> cases;
    cases.push_back ({"same model", make (tcfg), true});
    cases.push_back ({"noisy copy (quant-like)", make (tcfg, 0.05f), false});
    cases.push_back ({"different architecture", make (base_cfg (48, 16, 1, 96)), false});
    cases.push_back ({"short draft context (24)", make (base_cfg (48, 32, 2, 24), 0.05f), false});

    for (auto& c : cases) {
        auto target = make (tcfg);
        target->set_drafter (DraftModelDrafter (c.draft.get ()));
        auto r = target->generate (prompt, greedy_gc (60, 6));
        std::cout << "  [" << c.name << "] accepted " << r.spec_accepted << "/" << r.spec_proposed
                  << " drafts, " << r.tokens_generated << " tokens in " << r.spec_passes << " passes\n";
        CHECK_MSG (r.token_ids == expect, c.name << ": output differs from the main model alone");
        CHECK (r.spec_proposed > 0 || std::string (c.name).find ("short") != std::string::npos);
        if (c.expect_all_accepted) {
            CHECK_MSG (r.spec_accepted == r.spec_proposed, "self-drafting must accept every draft");
            CHECK (r.spec_passes < r.tokens_generated); // real multi-token passes
        }
        // second call on the SAME objects: caches are reused/rolled back, output unchanged
        auto r2 = target->generate (prompt, greedy_gc (60, 6));
        CHECK_MSG (r2.token_ids == expect, c.name << ": second run differs");
        // different prompt that shares a prefix, then back again (draft cache must resync)
        std::vector<int> p2 = {3, 9, 27, 44, 1};
        auto e2 = make (tcfg)->generate (p2, greedy_gc (30, 0)).token_ids;
        CHECK_MSG (target->generate (p2, greedy_gc (30, 6)).token_ids == e2, c.name << ": prompt switch differs");
        CHECK_MSG (target->generate (prompt, greedy_gc (60, 6)).token_ids == expect, c.name << ": switch back differs");
    }
}

// Sampling must keep the main model's distribution (speculative_verify is exact
// for ANY draft). Compare the distribution of the first generated token.
static void test_sampling_distribution () {
    ModelConfig tcfg = base_cfg (12, 24, 1, 48);
    const std::vector<int> prompt = {2, 7, 1};
    auto plain = make (tcfg);
    auto spec = make (tcfg);
    auto draft = make (tcfg, 1.0f, 3); // deliberately poor (noise ~ signal): forces many rejections
    spec->set_drafter (DraftModelDrafter (draft.get ()));

    const int N = 3000;
    std::vector<int> h0 (tcfg.vocab_size, 0), h1 (tcfg.vocab_size, 0);
    GenerationConfig gc;
    gc.max_new_tokens = 2;
    gc.do_sample = true;
    gc.temperature = 1.0f;
    gc.top_k = 0;
    gc.top_p = 1.0f;
    for (int i = 0; i < N; ++i) {
        plain->rng.seed (1000 + i);
        gc.spec_draft_tokens = 0;
        ++h0[plain->generate (prompt, gc).token_ids[prompt.size ()]];
        spec->rng.seed (900000 + i); // independent stream
        gc.spec_draft_tokens = 4;
        ++h1[spec->generate (prompt, gc).token_ids[prompt.size ()]];
    }
    double tv = 0;
    for (int v = 0; v < tcfg.vocab_size; ++v) tv += std::fabs ((double) h0[v] - h1[v]) / N;
    tv *= 0.5;
    std::cout << "  first-token distribution, plain vs draft-model speculative: TV distance " << tv
              << "  (sampling noise floor ~" << std::sqrt (tcfg.vocab_size / (double) N) * 0.5 << ")\n";
    CHECK_MSG (tv < 0.06, "TV " << tv);
}

static void test_drafter_unit () {
    ModelConfig cfg = base_cfg (48, 32, 2, 20);
    auto m = make (cfg);
    DraftModelDrafter d (m.get ());
    std::vector<int> out;
    std::vector<int> toks = {1, 2, 3, 4, 5};
    d (toks, 4, out);
    CHECK (out.size () == 4);
    for (int t : out) CHECK (t >= 0 && t < cfg.vocab_size);
    // the draft cache now holds ctx + 3 of its own guesses (the 4th is never fed)
    CHECK ((int) m->cached_tokens_.size () == 5 + 3 && m->context_used () == 8);
    // same call again: deterministic and does not grow the cache
    std::vector<int> out2;
    d (toks, 4, out2);
    CHECK (out2 == out && m->context_used () == 8);
    // context accepted partially: [1 2 3 4 5] + out[0] + a DIFFERENT token
    std::vector<int> t2 = toks;
    t2.push_back (out[0]);
    t2.push_back ((out[1] + 1) % cfg.vocab_size);
    d (t2, 3, out2);
    CHECK (out2.size () == 3);
    // window nearly full: only as many guesses as fit, never an overflow
    std::vector<int> longctx (cfg.max_seq_len - 1, 5);
    d (longctx, 8, out2);
    CHECK (out2.size () <= 2 && !out2.empty ());
    std::vector<int> full (cfg.max_seq_len + 3, 5);
    d (full, 4, out2);
    CHECK (out2.empty ()); // context longer than the draft window: no draft, no crash
    d ({}, 4, out2);
    CHECK (out2.empty ());
}

int main () {
    std::cout << "=== NanoForge draft-model speculative tests ===\n";
    test_drafter_unit ();
    test_greedy_identical ();
    test_sampling_distribution ();
    std::cout << "\n"
              << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail ? 1 : 0;
}

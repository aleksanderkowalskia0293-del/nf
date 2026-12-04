// =============================================================================
// NanoForge Tests — speculative decoding (prompt-lookup drafting)
//
// The property under test is "speculation changes speed, never output":
//   * forward_all() rows == one-token-at-a-time forward() logits
//   * KVCache::truncate() rollback is exact (F32 / F16 / Q8_0)
//   * lookup_draft() picks the right earlier n-gram match
//   * speculative_verify() is distribution-exact for a point-mass draft
//     (chi-square vs. the filtered target distribution), incl. rejections
//   * greedy generate() with spec on == spec off, token for token, across
//     architectures / prompts / draft lengths — with the REAL lookup drafter
//     and with injected oracle / corrupted / garbage drafters, so accept,
//     partial-accept and full-reject paths are all forced, not hoped for
//   * stop conditions (EOS inside a draft, callback, max_new_tokens, context
//     full, stop strings, empty prompt, penalties/n-gram blocking) agree with
//     the plain loop, including the KV length left behind
//   * sampling: first-two-token joint distribution with speculation on is
//     statistically indistinguishable from plain sampling
//   * the C API (params round-trip, stats, output equality)
// =============================================================================
#ifndef NF_BUILD_DLL
#  define NF_BUILD_DLL
#endif
#include "transformer.hpp"
#include "tokenizer.hpp"
#include "nanoforge.h"
#include <iostream>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace nf;
using GenerationResult = TransformerModel::GenerationResult;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond)                                                  \
      do {                                                           \
          if (!(cond)) {                                             \
              std::cerr << "FAIL [" << __LINE__ << "]: " #cond "\n"; \
              ++g_fail;                                              \
          }                                                          \
          else                                                       \
              ++g_pass;                                              \
      } while (0)
#define CHECK_MSG(cond, msg)                                                         \
      do {                                                                           \
          if (!(cond)) {                                                             \
              std::cerr << "FAIL [" << __LINE__ << "]: " #cond " — " << msg << "\n"; \
              ++g_fail;                                                              \
          }                                                                          \
          else                                                                       \
              ++g_pass;                                                              \
      } while (0)

// ---------------------------------------------------------------------------
// Model factories (same architecture matrix as the batching tests)
// ---------------------------------------------------------------------------
static ModelConfig base_cfg () {
    ModelConfig c;
    c.vocab_size = 64;
    c.d_model = 32;
    c.d_ff = 64;
    c.n_heads = 2;
    c.n_kv_heads = 2;
    c.n_layers = 2;
    c.max_seq_len = 64;
    c.bos_token_id = 1;
    c.eos_token_id = 2;
    c.tie_embeddings = true;
    c.top_k = 0;
    c.top_p = 1.0f;
    c.temperature = 1.0f;
    return c;
}

static TransformerModel make_model (ModelConfig const& cfg) {
    TransformerModel m;
    m.init (cfg);
    m.wm = WeightMap::random_init (cfg);
    m.bind_weights ();
    return m;
}

struct NamedCfg {
    const char* name;
    ModelConfig cfg;
    float tol;
};

static std::vector<NamedCfg> arch_matrix () {
    std::vector<NamedCfg> v;
    v.push_back ({"mha/sinusoidal/ln/f32", base_cfg (), 1e-4f});
    {
        ModelConfig c = base_cfg ();
        c.n_heads = 4;
        c.n_kv_heads = 2;
        c.pos_embedding = PosEmbedding::ROTARY;
        c.use_rms_norm = true;
        c.activation = Activation::SILU;
        c.embedding_multiplier = 2.0f;
        c.attention_multiplier = 0.3f;
        c.residual_multiplier = 0.5f;
        c.logits_scaling = 2.0f;
        c.kv_cache_dtype = 1;
        v.push_back ({"gqa/rope/rms/silu/mup/f16", c, 1e-4f});
    }
    {
        ModelConfig c = base_cfg ();
        c.pos_embedding = PosEmbedding::LEARNED;
        c.pre_norm = false;
        c.kv_cache_dtype = 2;
        v.push_back ({"mha/learned/postnorm/q8_0", c, 1e-3f});
    }
    {
        ModelConfig c = base_cfg ();
        c.d_model = 24;
        c.n_heads = 3;
        c.n_kv_heads = 3;
        c.d_ff = 48;
        c.pos_embedding = PosEmbedding::ROTARY;
        v.push_back ({"mha3/rope/ln/f32", c, 1e-4f});
    }
    return v;
}

static float max_abs_diff (float const* a, float const* b, int n) {
    float m = 0.f;
    for (int i = 0; i < n; ++i) m = std::max (m, std::fabs (a[i] - b[i]));
    return m;
}

static std::vector<float> to_vec (Tensor const& t) {
    return std::vector<float> (t.data_ptr (), t.data_ptr () + t.numel ());
}

static GenerationConfig greedy_gc (int n) {
    GenerationConfig g;
    g.max_new_tokens = n;
    g.do_sample = false;
    return g;
}

// ===========================================================================
// 1. forward_all() == sequential forward()
// ===========================================================================
static void test_forward_all_matches_sequential () {
    for (auto& a : arch_matrix ()) {
        TransformerModel m = make_model (a.cfg);
        const int V = a.cfg.vocab_size;
        std::vector<int> toks = {1, 5, 9, 13, 7, 22, 3, 40, 11, 17};
        const int T = (int) toks.size ();

        // Reference: one token at a time.
        m.reset_kv_cache ();
        std::vector<std::vector<float>> ref;
        for (int t : toks) ref.push_back (to_vec (m.forward ({t})));

        // (a) whole sequence in one call from an empty cache.
        m.reset_kv_cache ();
        Tensor all = m.forward_all (toks);
        CHECK (all.dim (0) == T && all.dim (1) == V);
        CHECK (m.context_used () == T);
        float worst = 0.f;
        for (int i = 0; i < T; ++i)
            worst = std::max (worst, max_abs_diff (all.data_ptr () + (size_t) i * V, ref[i].data (), V));
        CHECK_MSG (worst <= a.tol, a.name << " (a) worst=" << worst);

        // (b) the speculative shape: prefill a prefix, then verify a chunk
        //     against a NON-EMPTY cache (T < ctx_len, causal offset path).
        m.reset_kv_cache ();
        m.forward (std::vector<int> (toks.begin (), toks.begin () + 4));
        std::vector<int> rest (toks.begin () + 4, toks.end ());
        Tensor chunk = m.forward_all (rest);
        CHECK (chunk.dim (0) == (int) rest.size ());
        worst = 0.f;
        for (int i = 0; i < (int) rest.size (); ++i)
            worst = std::max (worst, max_abs_diff (chunk.data_ptr () + (size_t) i * V, ref[4 + i].data (), V));
        CHECK_MSG (worst <= a.tol, a.name << " (b) worst=" << worst);

        // (c) forward() is still "last row of forward_all()".
        m.reset_kv_cache ();
        Tensor last = m.forward (toks);
        CHECK (last.numel () == V);
        CHECK (max_abs_diff (last.data_ptr (), all.data_ptr () + (size_t) (T - 1) * V, V) <= a.tol);
    }
}

// ===========================================================================
// 2. KV rollback via truncate() is exact
// ===========================================================================
static void test_kv_truncate_rollback () {
    for (auto& a : arch_matrix ()) {
        TransformerModel m = make_model (a.cfg);
        const int V = a.cfg.vocab_size;
        std::vector<int> A = {1, 5, 9, 13, 7, 22};
        std::vector<int> B = {3, 40, 11, 17, 29}; // "rejected draft"
        std::vector<int> C = {8, 4, 33};          // what really follows A

        m.reset_kv_cache ();
        m.forward (A);
        const int mark = m.context_used ();
        m.forward_all (B);
        CHECK (m.context_used () == mark + (int) B.size ());
        for (auto& c : m.kv_caches) c.truncate (mark);
        CHECK (m.context_used () == mark);
        std::vector<float> after = to_vec (m.forward_all (C));

        m.reset_kv_cache ();
        m.forward (A);
        std::vector<float> fresh = to_vec (m.forward_all (C));

        CHECK ((int) after.size () == (int) C.size () * V);
        // Same ops on the same data -> must match essentially bit for bit,
        // INCLUDING the Q8_0 cache whose per-row scales live beside the data.
        CHECK_MSG (max_abs_diff (after.data (), fresh.data (), (int) after.size ()) <= 1e-6f, a.name);
    }
    // Boundary behaviour.
    KVCache c (8, 2, 4, KVCacheDType::F32);
    std::vector<float> row (8, 1.f);
    for (int i = 0; i < 5; ++i) c.append (row.data (), row.data (), 1);
    c.truncate (9);
    CHECK (c.used == 5); // longer than used: no-op
    c.truncate (5);
    CHECK (c.used == 5);
    c.truncate (2);
    CHECK (c.used == 2);
    c.truncate (-3);
    CHECK (c.used == 0);
    c.append (row.data (), row.data (), 1); // usable again after rollback
    CHECK (c.used == 1);
}

// ===========================================================================
// 3. lookup_draft()
// ===========================================================================
static std::vector<int> LD (std::vector<int> seq, int maxd, int gmax = 3, int gmin = 2) {
    std::vector<int> out;
    TransformerModel::lookup_draft (seq, maxd, gmax, gmin, out);
    return out;
}

static void test_lookup_draft () {
    using V = std::vector<int>;
    CHECK (LD ({5, 6, 7, 8, 5, 6}, 3) == (V{7, 8, 5}));       // basic, capped by max_draft
    CHECK (LD ({5, 6, 7, 8, 5, 6}, 9) == (V{7, 8, 5, 6}));    // capped by available tokens
    CHECK (LD ({1, 2, 9, 1, 2, 7, 1, 2}, 3) == (V{7, 1, 2})); // most recent match wins
    // longest n-gram wins over a more recent shorter one:
    //   3-gram [4,1,2] matched at 0 -> continues with 3;  2-gram [1,2] would give 8.
    CHECK (LD ({4, 1, 2, 3, 9, 1, 2, 8, 4, 1, 2}, 2) == (V{3, 9}));
    CHECK (LD ({1, 2, 3, 4, 5}, 4).empty ());           // no repeat
    CHECK (LD ({1, 2, 3, 1}, 4, 3, 2).empty ());        // 1-gram below ngram_min
    CHECK (LD ({1, 2, 3, 1}, 4, 3, 1) == (V{2, 3, 1})); // ... but allowed at min=1
    CHECK (LD ({7, 7, 7, 7}, 5) == (V{7}));             // self-overlapping repeat
    CHECK (LD ({5, 6, 7, 8, 5, 6}, 0).empty ());        // max_draft = 0
    CHECK (LD ({5, 6, 7, 8, 5, 6}, 3, 3, 0).empty ());  // invalid ngram_min
    CHECK (LD ({}, 3).empty ());                        // degenerate inputs
    CHECK (LD ({4}, 3).empty ());
    // Output is always a real continuation: draft == seq[cont .. cont+k).
    std::mt19937 rng (7);
    for (int trial = 0; trial < 300; ++trial) {
        V s ((size_t) (2 + rng () % 40));
        for (auto& x : s) x = (int) (rng () % 5);
        V d = LD (s, 1 + (int) (rng () % 6));
        if (d.empty ()) continue;
        bool found = false;
        for (size_t st = 0; st + d.size () <= s.size () && !found; ++st)
            found = std::equal (d.begin (), d.end (), s.begin () + st);
        CHECK (found);
    }
}

// ===========================================================================
// 4. speculative_verify() — distribution exactness
// ===========================================================================
static void test_verify_distribution () {
    const int n = 8;
    const float lg[n] = {2.0f, 1.2f, 0.4f, -0.3f, 1.7f, 0.9f, -1.0f, 0.1f};
    struct Cfg {
        float temp, top_p;
        int top_k;
    };
    Cfg cfgs[] = {{0.9f, 0.95f, 5}, {1.3f, 1.0f, 0}, {0.7f, 0.8f, 0}};
    std::mt19937 rng (2024);

    for (auto const& cf : cfgs) {
        // Expected: the exact distribution sample() draws from.
        Tensor ref ({n});
        std::copy (lg, lg + n, ref.data_ptr ());
        CHECK (sampler::filter_probs (ref, cf.temp, cf.top_p, cf.top_k));
        std::vector<float> p (ref.data_ptr (), ref.data_ptr () + n);

        int outside = -1, top = 0;
        for (int i = 0; i < n; ++i) {
            if (p[i] == 0.f && outside < 0) outside = i;
            if (p[i] > p[top]) top = i;
        }
        std::vector<int> drafts = {top, 3, 5, -1, 999};
        if (outside >= 0) drafts.push_back (outside);

        for (int d : drafts) {
            const int N = 40000;
            std::vector<int> cnt (n, 0);
            int acc = 0;
            for (int i = 0; i < N; ++i) {
                Tensor t ({n});
                std::copy (lg, lg + n, t.data_ptr ());
                bool ok = false;
                int tok = sampler::speculative_verify (t, d, false, cf.temp, cf.top_p, cf.top_k, rng, ok);
                CHECK (tok >= 0 && tok < n);
                CHECK (ok == (tok == d));
                if (ok) ++acc;
                cnt[tok]++;
            }
            double chi = 0;
            for (int i = 0; i < n; ++i) {
                if (p[i] <= 0.f) {
                    CHECK (cnt[i] == 0);
                    continue;
                }
                double e = N * (double) p[i];
                chi += (cnt[i] - e) * (cnt[i] - e) / e;
            }
            CHECK_MSG (chi < 30.0, "chi2=" << chi << " draft=" << d << " temp=" << cf.temp);
            double pd = (d >= 0 && d < n) ? p[d] : 0.0;
            CHECK_MSG (std::fabs ((double) acc / N - pd) < 0.01, "accept rate " << (double) acc / N << " vs p=" << pd);
        }
    }

    // Greedy: deterministic, no RNG consumed.
    {
        Tensor t ({n});
        std::copy (lg, lg + n, t.data_ptr ());
        bool ok = false;
        std::mt19937 r1 (5), r2 (5);
        CHECK (sampler::speculative_verify (t, 0, true, 0.9f, 1.f, 0, r1, ok) == 0 && ok);
        Tensor t2 ({n});
        std::copy (lg, lg + n, t2.data_ptr ());
        CHECK (sampler::speculative_verify (t2, 5, true, 0.9f, 1.f, 0, r1, ok) == 0 && !ok);
        Tensor t3 ({n});
        std::copy (lg, lg + n, t3.data_ptr ()); // temperature <= 0 == greedy
        CHECK (sampler::speculative_verify (t3, 4, false, 0.f, 1.f, 0, r1, ok) == 0 && !ok);
        CHECK (r1 () == r2 ()); // RNG untouched
    }
}

// ===========================================================================
// 5. Greedy parity with the real lookup drafter
// ===========================================================================
static void expect_same (TransformerModel& m, GenerationResult const& base, int base_ctx,
                         GenerationResult const& got, std::string const& what) {
    CHECK_MSG (got.token_ids == base.token_ids, what << ": token_ids differ");
    CHECK_MSG (got.tokens_generated == base.tokens_generated, what << ": tokens_generated "
                                                                   << got.tokens_generated << " vs " << base.tokens_generated);
    CHECK_MSG (got.hit_eos == base.hit_eos, what << ": hit_eos");
    CHECK_MSG (got.text == base.text, what << ": text");
    CHECK_MSG (m.context_used () == base_ctx, what << ": KV length " << m.context_used () << " vs " << base_ctx);
}

static void test_greedy_parity_lookup () {
    std::vector<std::vector<int>> prompts = {
        {1, 5, 9}, {7}, {3, 4, 5, 3, 4, 5, 3, 4}, {20, 21, 22, 20, 21, 22, 20}, {}};
    long proposed = 0, accepted = 0, passes = 0, gen = 0;
    for (auto& a : arch_matrix ()) {
        TransformerModel m = make_model (a.cfg);
        for (auto& pr : prompts) {
            GenerationResult base = m.generate (pr, greedy_gc (24));
            int base_ctx = m.context_used ();
            for (int k : {1, 2, 4, 8}) {
                GenerationConfig g = greedy_gc (24);
                g.spec_draft_tokens = k;
                GenerationResult r = m.generate (pr, g); // dispatches to the speculative path
                expect_same (m, base, base_ctx, r,
                             std::string (a.name) + " |prompt|=" + std::to_string (pr.size ()) + " k=" + std::to_string (k));
                CHECK (r.spec_passes > 0 && r.spec_passes <= r.tokens_generated);
                CHECK (r.spec_accepted <= r.spec_proposed);
                proposed += r.spec_proposed;
                accepted += r.spec_accepted;
                passes += r.spec_passes;
                gen += r.tokens_generated;
            }
        }
    }
    std::cout << "    lookup drafter on random models: " << accepted << "/" << proposed
              << " drafts accepted, " << gen << " tokens in " << passes << " passes\n";
    CHECK (proposed > 0); // the drafting path really ran
    CHECK (accepted > 0); // ... and some drafts were really accepted
    CHECK (gen > passes); // ... which saved forward passes
}

// ===========================================================================
// 6. Injected drafters: force accept / partial accept / reject paths
// ===========================================================================
static TransformerModel::Drafter make_oracle (std::vector<int> const& B, int mode, int vocab, uint32_t seed = 11) {
    auto calls = std::make_shared<int> (0);
    auto rng = std::make_shared<std::mt19937> (seed);
    return [=] (std::vector<int> const& seq, int maxd, std::vector<int>& out) {
        out.clear ();
        int c = (*calls)++;
        if (mode == 3) { // garbage, random length
            int len = (int) ((*rng) () % (unsigned) (maxd + 1));
            for (int i = 0; i < len; ++i) out.push_back ((int) ((*rng) () % (unsigned) vocab));
            return;
        }
        size_t from = seq.size ();
        for (size_t i = from; i < B.size () && (int) (i - from) < maxd; ++i) out.push_back (B[i]);
        if (out.empty ()) return;
        auto wrong = [&] (int t) { return (t + 1) % vocab; };
        if (mode == 1) {
            size_t j = (size_t) c % out.size ();
            out[j] = wrong (out[j]);
        } // one bad token
        if (mode == 2) {
            for (auto& t : out) t = wrong (t);
        } // all bad
        if (mode == 4) {
            for (size_t j = out.size () / 2; j < out.size (); ++j) out[j] = wrong (out[j]);
        } // good prefix
    };
}

static void test_injected_drafters () {
    const char* mode_name[] = {"perfect", "one-bad", "all-bad", "garbage", "good-prefix"};
    for (auto& a : arch_matrix ()) {
        TransformerModel m = make_model (a.cfg);
        std::vector<int> P = {1, 5, 9, 13};
        GenerationResult base = m.generate (P, greedy_gc (30));
        int base_ctx = m.context_used ();
        for (int mode = 0; mode < 5; ++mode) {
            for (int k : {1, 3, 6}) {
                GenerationConfig g = greedy_gc (30);
                g.spec_draft_tokens = k;
                auto dr = make_oracle (base.token_ids, mode, a.cfg.vocab_size);
                GenerationResult r = m.generate_speculative (P, g, nullptr, dr);
                std::string what = std::string (a.name) + " " + mode_name[mode] + " k=" + std::to_string (k);
                expect_same (m, base, base_ctx, r, what);
                if (mode == 0 && base.tokens_generated >= 6) {
                    CHECK_MSG (r.spec_accepted == r.spec_proposed, what << " perfect drafts must all be accepted");
                    CHECK_MSG (r.spec_passes <= (base.tokens_generated + k) / (k + 1) + 1,
                               what << " passes=" << r.spec_passes);
                    CHECK (r.spec_passes < base.tokens_generated);
                }
                if (mode == 2) {
                    CHECK_MSG (r.spec_accepted == 0, what);
                    CHECK (r.spec_passes == r.tokens_generated); // every pass yields exactly the 1 correction
                }
                if (mode == 1 || mode == 4) CHECK (r.spec_accepted <= r.spec_proposed);
            }
        }
    }
}

// ===========================================================================
// 7. Stop conditions, penalties, edge cases agree with the plain loop
// ===========================================================================
static void test_stop_conditions () {
    ModelConfig cfg = base_cfg ();
    cfg.pos_embedding = PosEmbedding::ROTARY;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    std::vector<int> P = {1, 5, 9, 13};

    // --- EOS landing inside / at the end of a draft ----------------------------
    {
        TransformerModel m = make_model (cfg);
        GenerationResult probe = m.generate (P, greedy_gc (20));
        for (int idx : {1, 5, 8}) {
            if ((int) probe.token_ids.size () <= (int) P.size () + idx) continue;
            m.cfg.eos_token_id = probe.token_ids[P.size () + idx];
            GenerationResult base = m.generate (P, greedy_gc (20));
            int base_ctx = m.context_used ();
            CHECK (base.hit_eos);
            for (int k : {1, 3, 8}) {
                GenerationConfig g = greedy_gc (20);
                g.spec_draft_tokens = k;
                auto dr = make_oracle (base.token_ids, 0, cfg.vocab_size);
                // The oracle only knows the baseline (which already ends at EOS),
                // so it can draft THROUGH to the EOS token but not past it.
                GenerationResult r = m.generate_speculative (P, g, nullptr, dr);
                expect_same (m, base, base_ctx, r, "eos idx=" + std::to_string (idx) + " k=" + std::to_string (k));
                GenerationResult r2 = m.generate (P, g); // lookup drafter
                expect_same (m, base, base_ctx, r2, "eos(lookup) idx=" + std::to_string (idx) + " k=" + std::to_string (k));
            }
        }
        m.cfg.eos_token_id = 2;
    }

    // --- callback stop, max_new_tokens exactness ---------------------------------
    {
        TransformerModel m = make_model (cfg);
        GenerationResult base = m.generate (P, greedy_gc (30));
        for (int stop_after : {1, 2, 5, 9}) {
            for (int k : {1, 4, 8}) {
                auto run = [&] (bool spec) {
                    GenerationConfig g = greedy_gc (30);
                    int seen = 0;
                    std::vector<int> ids;
                    g.on_token = [&] (int id) { ids.push_back(id); return ++seen < stop_after; };
                    if (spec) g.spec_draft_tokens = k;
                    GenerationResult r = spec ? m.generate_speculative (P, g, nullptr, make_oracle (base.token_ids, 0, cfg.vocab_size))
                                              : m.generate (P, g);
                    return std::make_pair (r, ids);
                };
                auto plain = run (false);
                int pctx = m.context_used ();
                auto spec = run (true);
                CHECK (spec.second == plain.second); // identical callback stream
                expect_same (m, plain.first, pctx, spec.first,
                             "callback stop_after=" + std::to_string (stop_after) + " k=" + std::to_string (k));
            }
        }
        for (int mx : {1, 2, 7, 13}) {
            for (int k : {1, 3, 8}) {
                GenerationConfig g0 = greedy_gc (mx);
                GenerationResult b = m.generate (P, g0);
                int bctx = m.context_used ();
                GenerationConfig g = greedy_gc (mx);
                g.spec_draft_tokens = k;
                GenerationResult r = m.generate_speculative (P, g, nullptr, make_oracle (base.token_ids, 0, cfg.vocab_size));
                expect_same (m, b, bctx, r, "max_new=" + std::to_string (mx) + " k=" + std::to_string (k));
                CHECK (r.tokens_generated <= mx);
                GenerationResult r2 = m.generate (P, g);
                expect_same (m, b, bctx, r2, "max_new(lookup)=" + std::to_string (mx) + " k=" + std::to_string (k));
            }
        }
    }

    // --- context window fills up (drafts must be clamped, never overflow) -------
    {
        ModelConfig c2 = cfg;
        c2.max_seq_len = 24;
        TransformerModel m = make_model (c2);
        std::vector<int> longp = {1, 5, 9, 13, 7, 22, 3, 40, 11, 17, 5, 9, 13, 7, 22, 3, 40, 11}; // 18 tokens
        GenerationResult base = m.generate (longp, greedy_gc (20));
        int bctx = m.context_used ();
        CHECK (bctx <= c2.max_seq_len);
        for (int k : {1, 4, 8}) {
            GenerationConfig g = greedy_gc (20);
            g.spec_draft_tokens = k;
            GenerationResult r = m.generate_speculative (longp, g, nullptr, make_oracle (base.token_ids, 0, c2.vocab_size));
            expect_same (m, base, bctx, r, "ctx-full oracle k=" + std::to_string (k));
            GenerationResult r2 = m.generate (longp, g);
            expect_same (m, base, bctx, r2, "ctx-full lookup k=" + std::to_string (k));
        }
    }

    // --- empty prompt (BOS is the pending token) and 1-token prompt -----------
    {
        TransformerModel m = make_model (cfg);
        for (std::vector<int> pr : {std::vector<int>{}, std::vector<int>{9}}) {
            GenerationResult base = m.generate (pr, greedy_gc (16));
            int bctx = m.context_used ();
            for (int k : {2, 5}) {
                GenerationConfig g = greedy_gc (16);
                g.spec_draft_tokens = k;
                expect_same (m, base, bctx, m.generate (pr, g), "short prompt lookup");
                expect_same (m, base, bctx,
                             m.generate_speculative (pr, g, nullptr, make_oracle (base.token_ids, 0, cfg.vocab_size)),
                             "short prompt oracle");
            }
        }
    }

    // --- repetition penalties + n-gram blocking go through the same state ------
    {
        TransformerModel m = make_model (cfg);
        GenerationConfig g0 = greedy_gc (24);
        g0.repetition_penalty = 1.25f;
        g0.frequency_penalty = 0.3f;
        g0.presence_penalty = 0.2f;
        g0.no_repeat_ngram_size = 3;
        GenerationResult base = m.generate (P, g0);
        int bctx = m.context_used ();
        for (int k : {1, 4, 8}) {
            GenerationConfig g = g0;
            g.spec_draft_tokens = k;
            for (int mode : {0, 1, 4}) {
                expect_same (m, base, bctx,
                             m.generate_speculative (P, g, nullptr, make_oracle (base.token_ids, mode, cfg.vocab_size)),
                             "penalties oracle mode=" + std::to_string (mode) + " k=" + std::to_string (k));
            }
            expect_same (m, base, bctx, m.generate (P, g), "penalties lookup k=" + std::to_string (k));
        }
    }

    // --- stop strings (needs a tokenizer with real text) ------------------------
    {
        ModelConfig c3 = cfg;
        c3.vocab_size = 4 + 256;
        c3.max_seq_len = 96;
        TransformerModel m = make_model (c3);
        Tokenizer tok;
        tok.init_byte_vocab ();
        std::vector<int> p1 = tok.encode ("hello", true);
        GenerationResult probe = m.generate (p1, greedy_gc (30), &tok);
        if (probe.text.size () < 6) {
            std::cout << "    (baseline text too short for stop-string test, skipped)\n";
        }
        else {
            std::string stop = probe.text.substr (probe.text.size () - 2);
            GenerationConfig g0 = greedy_gc (30);
            g0.stop_strings = {stop};
            GenerationResult base = m.generate (p1, g0, &tok);
            int bctx = m.context_used ();
            CHECK (base.text.find (stop) == std::string::npos);
            for (int k : {1, 4, 8}) {
                GenerationConfig g = g0;
                g.spec_draft_tokens = k;
                expect_same (m, base, bctx,
                             m.generate_speculative (p1, g, &tok, make_oracle (probe.token_ids, 0, c3.vocab_size)),
                             "stop-string oracle k=" + std::to_string (k));
                expect_same (m, base, bctx, m.generate (p1, g, &tok), "stop-string lookup k=" + std::to_string (k));
            }
        }
    }
}

// ===========================================================================
// 8. Sampling: speculation must not change the output DISTRIBUTION
// ===========================================================================
// Two-sample chi-square on the joint of the first two generated tokens.
static double chi2_two_sample (std::map<int, int> const& A, std::map<int, int> const& B, int& df) {
    std::map<int, std::pair<int, int>> bins;
    for (auto& kv : A) bins[kv.first].first += kv.second;
    for (auto& kv : B) bins[kv.first].second += kv.second;
    double chi = 0;
    int nb = 0;
    int pa = 0, pb = 0; // sparse bins are pooled
    for (auto& kv : bins) {
        int a = kv.second.first, b = kv.second.second;
        if (a + b < 12) {
            pa += a;
            pb += b;
            continue;
        }
        chi += (double) (a - b) * (a - b) / (a + b);
        ++nb;
    }
    if (pa + pb > 0) {
        chi += (double) (pa - pb) * (pa - pb) / (pa + pb);
        ++nb;
    }
    df = std::max (1, nb - 1);
    return chi;
}

// A prompt {5,6,t,9,5,6} makes the lookup drafter propose `t` first. Search for a
// t the model itself finds plausible under the given sampling filter — otherwise
// p(draft) = 0 and the ACCEPT path would never be exercised by the test.
static std::vector<int> prompt_with_plausible_draft (TransformerModel& m, float temp, float top_p, int top_k) {
    std::vector<int> best;
    float best_p = 0.f;
    for (int t = 3; t < m.cfg.vocab_size; ++t) {
        std::vector<int> P = {5, 6, t, 9, 5, 6};
        m.reset_kv_cache ();
        m.forward (P);
        Tensor l = m.forward ({P.back ()}); // row 0 of the first speculative pass
        Tensor c ({m.cfg.vocab_size});
        std::copy (l.data_ptr (), l.data_ptr () + m.cfg.vocab_size, c.data_ptr ());
        if (!sampler::filter_probs (c, temp, top_p, top_k)) continue;
        if (c.data_ptr ()[t] > best_p) {
            best_p = c.data_ptr ()[t];
            best = P;
        }
    }
    return best;
}

static void sampling_equivalence (float temp, float top_p, int top_k, int N, const char* label) {
    ModelConfig cfg = base_cfg ();
    cfg.pos_embedding = PosEmbedding::ROTARY;
    TransformerModel m = make_model (cfg);
    std::vector<int> P = prompt_with_plausible_draft (m, temp, top_p, top_k);
    CHECK (!P.empty ());

    GenerationConfig g;
    g.do_sample = true;
    g.temperature = temp;
    g.top_p = top_p;
    g.top_k = top_k;
    g.max_new_tokens = 2;
    GenerationConfig gs = g;
    gs.spec_draft_tokens = 3;

    std::map<int, int> plain, spec;
    long proposed = 0, accepted = 0;
    for (int i = 0; i < N; ++i) {
        m.rng.seed (1000u + (uint32_t) i);
        GenerationResult r = m.generate (P, g);
        plain[r.token_ids[P.size ()] * 1000 + (r.token_ids.size () > P.size () + 1 ? r.token_ids[P.size () + 1] : -1)]++;
        m.rng.seed (900000u + (uint32_t) i);
        GenerationResult s = m.generate (P, gs);
        spec[s.token_ids[P.size ()] * 1000 + (s.token_ids.size () > P.size () + 1 ? s.token_ids[P.size () + 1] : -1)]++;
        proposed += s.spec_proposed;
        accepted += s.spec_accepted;
    }
    int df = 0;
    double chi = chi2_two_sample (plain, spec, df);
    std::cout << "    " << label << ": chi2=" << chi << " df=" << df
              << "  drafts accepted " << accepted << "/" << proposed << "\n";
    CHECK (proposed > 0);
    CHECK (accepted > 0 && accepted < proposed); // both accept and reject paths exercised
    CHECK_MSG (chi < 3.0 * df + 25.0, label << ": chi2=" << chi << " df=" << df);
}

static void test_sampling_equivalence () {
    sampling_equivalence (1.0f, 1.0f, 4, 6000, "top_k=4 T=1.0");
    sampling_equivalence (0.8f, 0.7f, 0, 5000, "top_p=0.7 T=0.8");
}

// Sampling is reproducible for a fixed seed, and a speculative run is a valid sequence.
static void test_sampling_reproducible () {
    ModelConfig cfg = base_cfg ();
    TransformerModel m = make_model (cfg);
    std::vector<int> P = {5, 6, 7, 5, 6, 7, 5, 6};
    GenerationConfig g;
    g.do_sample = true;
    g.temperature = 1.0f;
    g.top_k = 6;
    g.top_p = 0.95f;
    g.max_new_tokens = 30;
    g.spec_draft_tokens = 4;
    m.rng.seed (77);
    GenerationResult a = m.generate (P, g);
    m.rng.seed (77);
    GenerationResult b = m.generate (P, g);
    CHECK (a.token_ids == b.token_ids);
    for (int t : a.token_ids) CHECK (t >= 0 && t < cfg.vocab_size);
    CHECK (a.tokens_generated <= 30);
}

// ===========================================================================
// 9. C API
// ===========================================================================
static NfModelParams tiny_params () {
    NfModelParams p{};
    p.vocab_size = 64;
    p.d_model = 32;
    p.d_ff = 64;
    p.n_heads = 2;
    p.n_kv_heads = 2;
    p.n_layers = 2;
    p.max_seq_len = 64;
    p.bos_token_id = 1;
    p.eos_token_id = 2;
    p.pad_token_id = 0;
    p.temperature = 1.0f;
    p.top_p = 1.0f;
    p.top_k = 0;
    p.max_new_tokens = 24;
    p.use_sampling = 0;
    return p;
}

static void test_c_api () {
    auto p = tiny_params ();
    NfModel h = nf_create_model ();
    CHECK (nf_init_random (h, &p) == NF_OK);

    NfModelParams q{};
    CHECK (nf_get_params (h, &q) == NF_OK);
    CHECK (q.spec_draft_tokens == 0); // off by default, zero-init safe

    std::vector<std::vector<int32_t>> prompts = {{1, 5, 9}, {3, 4, 5, 3, 4, 5, 3, 4}, {7}};
    std::vector<std::vector<int32_t>> expect;
    for (auto& pr : prompts) {
        std::vector<int32_t> out (64);
        int32_t len = 64;
        CHECK (nf_generate_ids (h, pr.data (), (int32_t) pr.size (), out.data (), &len, 20, nullptr, nullptr) == NF_OK);
        out.resize (len);
        expect.push_back (out);
    }
    NfSpecStats st{};
    CHECK (nf_get_spec_stats (h, &st) == NF_OK);
    CHECK (st.passes == 0 && st.proposed == 0 && st.accepted == 0); // spec was off
    CHECK (st.generated == (int32_t) (expect.back ().size () - prompts.back ().size ()));

    // Turn it on; leave the n-gram fields zero to exercise the default mapping.
    NfModelParams sp{};
    nf_get_params (h, &sp);
    sp.spec_draft_tokens = 5;
    sp.spec_ngram_max = 0;
    sp.spec_ngram_min = 0;
    CHECK (nf_set_generation_params (h, &sp) == NF_OK);
    NfModelParams back{};
    nf_get_params (h, &back);
    CHECK (back.spec_draft_tokens == 5 && back.spec_ngram_max == 3 && back.spec_ngram_min == 2);

    long gen = 0, passes = 0;
    for (size_t i = 0; i < prompts.size (); ++i) {
        std::vector<int32_t> out (64);
        int32_t len = 64;
        CHECK (nf_generate_ids (h, prompts[i].data (), (int32_t) prompts[i].size (), out.data (), &len, 20, nullptr, nullptr) == NF_OK);
        out.resize (len);
        CHECK_MSG (out == expect[i], "C API output differs with speculation on, prompt " << i);
        NfSpecStats s2{};
        CHECK (nf_get_spec_stats (h, &s2) == NF_OK);
        CHECK (s2.passes > 0 && s2.accepted <= s2.proposed);
        CHECK (s2.generated == (int32_t) (out.size () - prompts[i].size ()));
        gen += s2.generated;
        passes += s2.passes;
    }
    CHECK (gen >= passes);
    CHECK (nf_get_spec_stats (nullptr, &st) == NF_ERR_INVALID_ARG);
    CHECK (nf_get_spec_stats (h, nullptr) == NF_ERR_INVALID_ARG);

    // Batch API ignores the setting (documented) and still matches.
    {
        std::vector<NfBatchItem> items (prompts.size ());
        std::memset (items.data (), 0, items.size () * sizeof (NfBatchItem));
        std::vector<std::vector<int32_t>> outs (prompts.size (), std::vector<int32_t> (64));
        for (size_t i = 0; i < prompts.size (); ++i) {
            items[i].prompt_ids = prompts[i].data ();
            items[i].n_prompt = (int32_t) prompts[i].size ();
            items[i].max_tokens = 20;
            items[i].out_ids = outs[i].data ();
            items[i].out_ids_cap = 64;
        }
        CHECK (nf_generate_batch (h, items.data (), (int32_t) items.size (), 4, 0, nullptr, nullptr) == NF_OK);
        for (size_t i = 0; i < prompts.size (); ++i) {
            std::vector<int32_t> got (outs[i].begin (), outs[i].begin () + items[i].out_len);
            CHECK_MSG (got == expect[i], "batch item " << i);
        }
    }
    nf_free_model (h);
}

int main () {
    std::cout << "=== NanoForge Speculative Decoding Tests ===\n";
    struct T {
        const char* name;
        void (*fn) ();
    };
    T tests[] = {
        {"forward_all_matches_sequential", test_forward_all_matches_sequential},
        {"kv_truncate_rollback", test_kv_truncate_rollback},
        {"lookup_draft", test_lookup_draft},
        {"verify_distribution", test_verify_distribution},
        {"greedy_parity_lookup", test_greedy_parity_lookup},
        {"injected_drafters", test_injected_drafters},
        {"stop_conditions", test_stop_conditions},
        {"sampling_equivalence", test_sampling_equivalence},
        {"sampling_reproducible", test_sampling_reproducible},
        {"c_api", test_c_api},
    };
    for (auto& t : tests) {
        int before = g_fail;
        std::cout << "  START " << t.name << "\n";
        try {
            t.fn ();
        }
        catch (std::exception const& e) {
            std::cerr << "FAIL: exception in " << t.name << ": " << e.what () << "\n";
            ++g_fail;
        }
        std::cout << "  " << (g_fail == before ? "ok   " : "FAIL ") << " " << t.name << "\n";
    }
    std::cout << "Results: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail > 0 ? 1 : 0;
}

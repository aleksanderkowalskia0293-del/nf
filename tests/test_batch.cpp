// =============================================================================
// NanoForge Tests — batched inference
//
// Everything here checks ONE property from different angles: running sequences
// together in a batch must give the same answers as running them one at a time.
//   * small-M GEMM kernel vs. a naive reference
//   * forward_batch() logits vs. forward() on a private model per sequence,
//     across architectures (MHA/GQA, sinusoidal/learned/RoPE, LN/RMS, pre/post
//     norm, MuP multipliers) and KV dtypes (f32/f16/q8_0), with ragged mixes of
//     prefill chunks and decode tokens in the same step
//   * generate_batch() vs. generate(): greedy equality, EOS / callback / stop
//     string / context-full / max_new handling, error isolation, continuous
//     batching, sampling reproducibility, KV isolation
//   * the C API (nf_generate_batch)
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
#include <fstream>
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32
#  include <windows.h>
#endif

using namespace nf;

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

// Cross-platform temp path helper (same approach as test_api.cpp)
static std::string tmp_path (const char* filename) {
#ifdef _WIN32
    char buf[512];
    DWORD len = GetTempPathA (sizeof (buf), buf);
    if (len == 0) return std::string (".\\") + filename;
    return std::string (buf) + filename;
#else
    return std::string ("/tmp/") + filename;
#endif
}

// ---------------------------------------------------------------------------
// Model factories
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
    { // Plain: MHA, sinusoidal PE, LayerNorm, GELU, f32 cache
        v.push_back ({"mha/sinusoidal/ln/f32", base_cfg (), 1e-4f});
    }
    { // Modern: GQA 4q/2kv, RoPE, RMSNorm, SiLU, MuP multipliers, f16 cache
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
    { // Learned PE, post-norm, q8_0 cache
        ModelConfig c = base_cfg ();
        c.pos_embedding = PosEmbedding::LEARNED;
        c.pre_norm = false;
        c.kv_cache_dtype = 2;
        v.push_back ({"mha/learned/postnorm/q8_0", c, 1e-3f});
    }
    { // RoPE + MHA + f32, non-power-of-two head count, odd d_head: 3 heads x 8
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

// ---------------------------------------------------------------------------
// 1. Small-M GEMM kernel
// ---------------------------------------------------------------------------
static void test_small_m_gemm () {
    std::mt19937 rng (7);
    std::normal_distribution<float> nd (0.f, 1.f);
    int Ms[] = {1, 2, 3, 4, 5, 8, 13, 16, 17};
    int Ks[] = {8, 13, 64, 100};
    int Ns[] = {8, 17, 300};
    float worst = 0.f;
    for (int M : Ms)
        for (int K : Ks)
            for (int N : Ns) {
                Tensor A ({M, K}), W ({N, K}), C ({M, N});
                for (int64_t i = 0; i < A.numel (); ++i) A[i] = nd (rng);
                for (int64_t i = 0; i < W.numel (); ++i) W[i] = nd (rng);
                for (int64_t i = 0; i < C.numel (); ++i) C[i] = nd (rng);
                std::vector<double> ref ((size_t) M * N);
                const float alpha = 0.75f, beta = 0.5f;
                for (int m = 0; m < M; ++m)
                    for (int n = 0; n < N; ++n) {
                        double s = 0;
                        for (int k = 0; k < K; ++k) s += (double) A.at (m, k) * W.at (n, k);
                        ref[(size_t) m * N + n] = alpha * s + beta * (double) C.at (m, n);
                    }
                ops::gemm (A, W, C, alpha, beta, false, true);
                for (int64_t i = 0; i < C.numel (); ++i)
                    worst = std::max (worst, (float) std::fabs ((double) C[i] - ref[(size_t) i]));
            }
    std::cout << "  small-M gemm: worst abs err " << worst << "\n";
    CHECK (worst < 1e-3f);
}

// ---------------------------------------------------------------------------
// 2. forward_batch == per-sequence forward(), ragged schedules
// ---------------------------------------------------------------------------
// A schedule is a list of steps; each step lists (sequence, n_tokens) pairs.
// Every sequence consumes its own token list front-to-back, so a step mixes
// prefill chunks (n > 1) and decode tokens (n == 1) arbitrarily.
using Step = std::vector<std::pair<int, int>>;

static void run_schedule (NamedCfg const& nc,
                          std::vector<std::vector<int>> const& toks,
                          std::vector<Step> const& steps,
                          const char* label) {
    const ModelConfig& cfg = nc.cfg;
    const int S = (int) toks.size ();

    TransformerModel bm = make_model (cfg);
    std::vector<TransformerModel> refs;
    refs.reserve (S);
    for (int i = 0; i < S; ++i) refs.push_back (make_model (cfg));

    std::vector<SequenceState> seqs;
    seqs.reserve (S);
    for (int i = 0; i < S; ++i) seqs.emplace_back (cfg, (int) toks[i].size ());
    std::vector<size_t> cur (S, 0);

    float worst = 0.f;
    int compared = 0;
    for (auto const& step : steps) {
        std::vector<int> flat;
        std::vector<BatchSpan> spans;
        std::vector<std::vector<float>> expect;
        for (auto const& [si, n] : step) {
            std::vector<int> chunk (toks[si].begin () + cur[si], toks[si].begin () + cur[si] + n);
            cur[si] += n;
            flat.insert (flat.end (), chunk.begin (), chunk.end ());
            spans.push_back ({&seqs[si], n, true});
            Tensor l = refs[si].forward (chunk, true);
            expect.emplace_back (l.data_ptr (), l.data_ptr () + l.numel ());
        }
        Tensor got = bm.forward_batch (flat, spans);
        CHECK (got.ndim () == 2 && got.dim (0) == (int) spans.size () && got.dim (1) == cfg.vocab_size);
        for (size_t r = 0; r < spans.size (); ++r) {
            worst = std::max (worst, max_abs_diff (got.data_ptr () + r * cfg.vocab_size,
                                                   expect[r].data (), cfg.vocab_size));
            ++compared;
        }
    }
    // KV state must agree with the number of tokens consumed.
    for (int i = 0; i < S; ++i) CHECK (seqs[i].used () == (int) cur[i]);
    std::cout << "  [" << nc.name << "] " << label << ": " << compared
              << " rows compared, worst |dlogit| " << worst << "\n";
    CHECK_MSG (worst < nc.tol, nc.name << " / " << label << " worst=" << worst);
}

static void test_forward_batch_matches_sequential () {
    std::mt19937 rng (11);
    auto rand_tokens = [&] (int n, int vocab) {
        std::vector<int> t (n);
        for (auto& x : t) x = 3 + (int) (rng () % (uint32_t) (vocab - 3));
        return t;
    };

    for (auto const& nc : arch_matrix ()) {
        const int V = nc.cfg.vocab_size;
        // Four sequences with very different lengths.
        std::vector<std::vector<int>> toks = {
            rand_tokens (9, V), rand_tokens (1, V), rand_tokens (17, V), rand_tokens (5, V)};

        // (a) everyone prefills together, then decodes in lock-step; sequences
        //     drop out of the batch as they run out of tokens.
        {
            std::vector<Step> st;
            st.push_back ({{0, 5}, {1, 1}, {2, 8}, {3, 3}}); // prefill
            std::vector<size_t> used = {5, 1, 8, 3};
            for (bool more = true; more;) {
                Step s;
                more = false;
                for (int i = 0; i < 4; ++i)
                    if (used[i] < toks[i].size ()) {
                        s.push_back ({i, 1});
                        ++used[i];
                        more = true;
                    }
                if (!s.empty ()) st.push_back (s);
            }
            run_schedule (nc, toks, st, "prefill+decode lockstep");
        }

        // (b) mixed ragged: sequence 0 is already decoding while 2 and 3 are
        //     still prefilling in chunks — the continuous-batching situation.
        //     (seq 0 has 9 tokens: 4 prefill + 5 single-token decodes.)
        {
            std::vector<Step> st = {
                {{0, 4}},
                {{0, 1}, {2, 6}},
                {{0, 1}, {2, 6}, {3, 2}},
                {{0, 1}, {2, 5}, {3, 3}, {1, 1}},
                {{0, 1}},
                {{0, 1}},
            };
            run_schedule (nc, toks, st, "mixed prefill chunks + decode");
        }

        // (c) a single sequence in a "batch" of one == plain forward()
        {
            std::vector<std::vector<int>> one = {rand_tokens (12, V)};
            std::vector<Step> st = {{{0, 7}}, {{0, 1}}, {{0, 1}}, {{0, 1}}, {{0, 1}}, {{0, 1}}};
            run_schedule (nc, one, st, "batch of one");
        }
    }
}

// ---------------------------------------------------------------------------
// 3. forward_batch() validation + no-mutation-on-error
// ---------------------------------------------------------------------------
static void test_forward_batch_validation () {
    auto cfg = base_cfg ();
    TransformerModel m = make_model (cfg);
    SequenceState a (cfg, 8), b (cfg, 8);

    auto throws = [&] (std::vector<int> t, std::vector<BatchSpan> sp) {
        try {
            m.forward_batch (t, sp);
        }
        catch (std::runtime_error const&) {
            return true;
        }
        return false;
    };
    CHECK (throws ({1, 2, 3}, {{&a, 2, true}}));             // token count mismatch
    CHECK (throws ({1, 2}, {{&a, 1, true}, {&a, 1, true}})); // duplicate sequence
    CHECK (throws ({1}, {{nullptr, 1, true}}));              // null sequence
    CHECK (throws ({1}, {{&a, 0, true}}));                   // zero-length span
    CHECK (throws ({}, {}));                                 // no spans
    std::vector<int> nine (9, 5);
    CHECK (throws (nine, {{&a, 9, true}})); // exceeds capacity (8)
    // A rejected call must leave every sequence untouched.
    CHECK (a.used () == 0 && b.used () == 0);

    // want_logits=false for every span -> empty result, but state advances.
    Tensor none = m.forward_batch ({4, 5, 6}, {{&a, 2, false}, {&b, 1, false}});
    CHECK (none.empty ());
    CHECK (a.used () == 2 && b.used () == 1);
}

// ---------------------------------------------------------------------------
// 4. generate_batch() == generate()
// ---------------------------------------------------------------------------
static GenerationConfig greedy_gc (int max_new) {
    GenerationConfig gc;
    gc.max_new_tokens = max_new;
    gc.do_sample = false;
    return gc;
}

static std::vector<std::vector<int>> test_prompts () {
    return {{1, 5, 9, 12}, {}, {7}, {1, 3, 3, 3, 8, 21, 40, 2 + 1, 17}, {30, 31}, {1, 5, 9, 12} /* duplicate prompt */};
}

static void test_generate_batch_greedy_matches_generate () {
    for (auto const& nc : arch_matrix ()) {
        // Reference: one generate() per prompt on the built-in cache.
        TransformerModel ref = make_model (nc.cfg);
        auto prompts = test_prompts ();
        std::vector<TransformerModel::GenerationResult> expect;
        for (auto const& p : prompts) expect.push_back (ref.generate (p, greedy_gc (12)));

        struct Cfg {
            int bs;
            int chunk;
        };
        for (Cfg c : {Cfg{1, 0}, Cfg{2, 0}, Cfg{3, 2}, Cfg{8, 0}, Cfg{8, 3}, Cfg{100, 1}}) {
            TransformerModel bm = make_model (nc.cfg);
            std::vector<BatchRequest> reqs;
            for (auto const& p : prompts) reqs.push_back ({p, greedy_gc (12)});
            BatchOptions opt;
            opt.max_batch_size = c.bs;
            opt.prefill_chunk = c.chunk;
            BatchStats stats;
            auto got = bm.generate_batch (reqs, nullptr, opt, &stats);

            bool all_equal = got.size () == prompts.size ();
            for (size_t i = 0; i < got.size () && all_equal; ++i) {
                bool eq = got[i].ok () && got[i].token_ids == expect[i].token_ids &&
                          got[i].tokens_generated == expect[i].tokens_generated &&
                          got[i].hit_eos == expect[i].hit_eos;
                if (!eq) {
                    std::cerr << "  mismatch [" << nc.name << " bs=" << c.bs << " chunk=" << c.chunk
                              << "] request " << i << "\n";
                    all_equal = false;
                }
            }
            CHECK_MSG (all_equal, nc.name << " bs=" << c.bs << " chunk=" << c.chunk);
            CHECK (stats.peak_batch <= c.bs);
            CHECK (stats.decode_tokens > 0);
            // The batch must NOT have touched the model's built-in conversation.
            CHECK (bm.context_used () == 0);
        }
        std::cout << "  [" << nc.name << "] generate_batch == generate() for "
                  << prompts.size () << " prompts x 6 batch shapes\n";
    }
}

// Batching must actually batch: steps ~= longest sequence, not the sum.
static void test_batch_actually_batches () {
    auto cfg = base_cfg ();
    TransformerModel m = make_model (cfg);
    std::vector<BatchRequest> reqs;
    for (int i = 0; i < 8; ++i) reqs.push_back ({{1, 5, (int) (10 + i)}, greedy_gc (10)});
    BatchOptions opt;
    opt.max_batch_size = 8;
    opt.prefill_chunk = 0;
    BatchStats st;
    m.generate_batch (reqs, nullptr, opt, &st);
    // 1 prefill step + 10 decode steps (at most; EOS may end some early),
    // never 8x that.
    std::cout << "  8 requests x 10 tokens: " << st.steps << " batched steps, peak batch "
              << st.peak_batch << "\n";
    CHECK (st.steps <= 11);
    CHECK (st.peak_batch == 8);

    // Continuous batching: batch size 2 over 5 requests still completes all.
    opt.max_batch_size = 2;
    std::vector<BatchRequest> five (reqs.begin (), reqs.begin () + 5);
    auto res = m.generate_batch (five, nullptr, opt, &st);
    bool all = true;
    for (auto const& r : res) all = all && r.ok ();
    CHECK (all);
    CHECK (st.peak_batch == 2);
}

// ---------------------------------------------------------------------------
// 5. Stop conditions, per request, in one batch
// ---------------------------------------------------------------------------
static void test_generate_batch_stop_conditions () {
    auto cfg = base_cfg ();
    // Probe with EOS disabled so the reference output is always the full 12
    // tokens whatever the random weights happen to produce.
    ModelConfig pcfg = cfg;
    pcfg.eos_token_id = -1;
    TransformerModel probe = make_model (pcfg);
    std::vector<int> prompt = {1, 5, 9};
    auto base = probe.generate (prompt, greedy_gc (12));
    CHECK (base.tokens_generated >= 6);

    // (a) EOS: pick a generated token that has not appeared earlier in the
    //     greedy output (otherwise EOS would fire at its first occurrence, which
    //     is earlier than the index we chose — and which tokens a random-weight
    //     model produces differs between standard libraries). Needs index >= 3
    //     so that (b)'s callback, which stops at 3 tokens, still comes first.
    int eos_idx = -1;
    for (int k = 3; k < base.tokens_generated && eos_idx < 0; ++k) {
        int tk = base.token_ids[prompt.size () + k];
        bool seen = false;
        for (int j = 0; j < k; ++j) seen = seen || base.token_ids[prompt.size () + j] == tk;
        if (!seen) eos_idx = k;
    }
    if (eos_idx < 0) {
        std::cout << "  (greedy output too repetitive to pick an EOS token, skipped)\n";
        return;
    }
    const int eos_tok = base.token_ids[prompt.size () + eos_idx];
    ModelConfig ecfg = cfg;
    ecfg.eos_token_id = eos_tok;
    TransformerModel em = make_model (ecfg);
    auto e_ref = em.generate (prompt, greedy_gc (12));

    // (b) callback declining after 3 tokens
    int cb_count_b = 0;
    GenerationConfig gcb = greedy_gc (12);
    gcb.on_token = [&] (int) { return ++cb_count_b < 3; };

    // (c) very small max_new_tokens
    GenerationConfig gcc = greedy_gc (2);

    // (d) too-long prompt rejected without hurting the others
    std::vector<int> too_long (cfg.max_seq_len + 1, 5);

    // (e) context full: prompt fills all but 4 slots, asks for 20.
    std::vector<int> nearly_full (cfg.max_seq_len - 4, 7);
    TransformerModel full_ref = make_model (ecfg);
    auto f_ref = full_ref.generate (nearly_full, greedy_gc (20));

    // (f) max_new_tokens == 0 returns the prompt untouched
    // (g) an out-of-range token id is rejected
    std::vector<BatchRequest> reqs = {
        {prompt, greedy_gc (12)},      // 0: runs to max_new (EOS id irrelevant here: ecfg used below)
        {prompt, gcb},                 // 1
        {prompt, gcc},                 // 2
        {too_long, greedy_gc (5)},     // 3
        {nearly_full, greedy_gc (20)}, // 4
        {prompt, greedy_gc (0)},       // 5
        {{1, 999999}, greedy_gc (3)},  // 6
    };
    BatchOptions opt;
    opt.max_batch_size = 4;
    opt.prefill_chunk = 5;
    auto res = em.generate_batch (reqs, nullptr, opt);

    CHECK (res[0].ok () && res[0].token_ids == e_ref.token_ids && res[0].hit_eos == e_ref.hit_eos);
    CHECK (res[0].hit_eos && res[0].tokens_generated == eos_idx + 1); // stopped on EOS
    CHECK (res[1].ok () && res[1].tokens_generated == 3 && cb_count_b == 3 && !res[1].hit_eos);
    CHECK (res[2].ok () && res[2].tokens_generated == 2);
    CHECK (!res[3].ok () && res[3].token_ids == too_long);
    CHECK (res[4].ok () && res[4].token_ids == f_ref.token_ids);
    // Ran out of context after at most 4 tokens (exactly 4 unless EOS came first),
    // and exactly as many as plain generate() produced.
    CHECK (res[4].tokens_generated == f_ref.tokens_generated);
    CHECK (res[4].tokens_generated == 4 || res[4].hit_eos);
    CHECK (res[5].ok () && res[5].tokens_generated == 0 && res[5].token_ids == prompt);
    CHECK (!res[6].ok ());
}

// stop strings need a tokenizer; use the byte-level one
static void test_generate_batch_stop_strings () {
    ModelConfig cfg = base_cfg ();
    cfg.vocab_size = 4 + 256;
    cfg.max_seq_len = 96;
    TransformerModel m = make_model (cfg);
    Tokenizer tok;
    tok.init_byte_vocab ();

    std::vector<int> p1 = tok.encode ("A", true);
    std::vector<int> p2 = tok.encode ("hello", true);

    auto base1 = m.generate (p1, greedy_gc (30), &tok);
    auto base2 = m.generate (p2, greedy_gc (30), &tok);
    if (base1.text.size () < 6 || base2.text.size () < 6) {
        std::cout << "  (baseline text too short for stop-string test, skipped)\n";
        return;
    }
    std::string stop1 = base1.text.substr (base1.text.size () - 2);
    GenerationConfig g1 = greedy_gc (30);
    g1.stop_strings = {stop1};
    GenerationConfig g2 = greedy_gc (30); // no stop for #2
    auto ref1 = m.generate (p1, g1, &tok);

    std::vector<BatchRequest> reqs = {{p1, g1}, {p2, g2}, {p1, g1}};
    BatchOptions opt;
    opt.max_batch_size = 3;
    auto res = m.generate_batch (reqs, &tok, opt);

    CHECK (res[0].ok () && res[0].text == ref1.text && res[0].token_ids == ref1.token_ids);
    CHECK (res[0].text.find (stop1) == std::string::npos); // stop trimmed from text
    CHECK (res[0].text.size () <= base1.text.size ());
    CHECK (res[1].text == base2.text); // unaffected neighbour
    CHECK (res[2].text == ref1.text);
}

// ---------------------------------------------------------------------------
// 6. Sampling: reproducible, and independent of batch shape
// ---------------------------------------------------------------------------
static void test_generate_batch_sampling_determinism () {
    auto cfg = base_cfg ();
    auto make_reqs = [&] {
        std::vector<BatchRequest> r;
        for (int i = 0; i < 5; ++i) {
            GenerationConfig gc;
            gc.max_new_tokens = 10;
            gc.do_sample = true;
            gc.temperature = 1.0f;
            gc.top_k = 20;
            gc.top_p = 0.95f;
            gc.repetition_penalty = 1.1f;
            gc.no_repeat_ngram_size = 3;
            r.push_back ({{1, (int) (4 + i), 9}, gc});
        }
        return r;
    };
    auto run = [&] (uint32_t seed, int bs, int chunk) {
        TransformerModel m = make_model (cfg);
        m.rng.seed (seed);
        BatchOptions opt;
        opt.max_batch_size = bs;
        opt.prefill_chunk = chunk;
        auto res = m.generate_batch (make_reqs (), nullptr, opt);
        std::vector<std::vector<int>> out;
        for (auto& r : res) out.push_back (r.token_ids);
        return out;
    };
    auto a = run (123, 5, 0);
    auto b = run (123, 5, 0);
    auto c = run (123, 1, 0); // different batch size, same seed
    auto d = run (123, 2, 1); // different chunking too
    auto e = run (124, 5, 0); // different seed
    CHECK (a == b);           // reproducible
    CHECK (a == c);           // independent of max_batch_size
    CHECK (a == d);           // independent of prefill chunking
    CHECK (a != e);           // seed actually matters
}

// ---------------------------------------------------------------------------
// 7. KV memory is per-sequence and right-sized
// ---------------------------------------------------------------------------
static void test_sequence_state_memory () {
    auto cfg = base_cfg ();
    cfg.max_seq_len = 1024;
    TransformerModel m = make_model (cfg);
    SequenceState small (cfg, 16);
    CHECK (small.capacity == 16);
    CHECK (small.bytes () * 64 == m.kv_cache_bytes ()); // 16 of 1024 tokens -> 1/64 the memory
    SequenceState clamp (cfg, 100000);
    CHECK (clamp.capacity == cfg.max_seq_len);
}

// ---------------------------------------------------------------------------
// 8. C API
// ---------------------------------------------------------------------------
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
    p.max_new_tokens = 8;
    p.use_sampling = 0;
    return p;
}

struct CbCtx {
    std::vector<int> per_item_count;
    int stop_item{-1};
    int stop_after{0};
};
static int batch_cb (void* ud, int32_t idx, int32_t, const char*) {
    auto* c = (CbCtx*) ud;
    if ((size_t) idx >= c->per_item_count.size ()) return 1;
    int n = ++c->per_item_count[idx];
    return !(idx == c->stop_item && n >= c->stop_after);
}

static void test_c_api_batch () {
    auto p = tiny_params ();
    NfModel h = nf_create_model ();
    CHECK (nf_init_random (h, &p) == NF_OK);

    // Reference via the existing single-prompt API.
    std::vector<std::vector<int32_t>> prompts = {{1, 5, 9}, {7}, {1, 3, 3, 8, 21, 40}, {30, 31}};
    std::vector<std::vector<int32_t>> expect;
    for (auto& pr : prompts) {
        std::vector<int32_t> out (64);
        int32_t len = 64;
        CHECK (nf_generate_ids (h, pr.data (), (int32_t) pr.size (), out.data (), &len, 6, nullptr, nullptr) == NF_OK);
        out.resize (len);
        expect.push_back (out);
    }

    const int n = (int) prompts.size ();
    std::vector<NfBatchItem> items (n + 2);
    std::memset (items.data (), 0, items.size () * sizeof (NfBatchItem));
    std::vector<std::vector<int32_t>> outs (n, std::vector<int32_t> (64));
    for (int i = 0; i < n; ++i) {
        items[i].prompt_ids = prompts[i].data ();
        items[i].n_prompt = (int32_t) prompts[i].size ();
        items[i].max_tokens = 6;
        items[i].out_ids = outs[i].data ();
        items[i].out_ids_cap = 64;
    }
    // items[n]: invalid (no prompt at all). items[n+1]: prompt too long.
    std::vector<int32_t> long_prompt (p.max_seq_len + 5, 5);
    items[n + 1].prompt_ids = long_prompt.data ();
    items[n + 1].n_prompt = (int32_t) long_prompt.size ();

    int before = nf_context_length (h);
    CbCtx cb;
    cb.per_item_count.assign (n + 2, 0);
    NfStatus st = nf_generate_batch (h, items.data (), (int32_t) items.size (), 3, 2, batch_cb, &cb);
    CHECK (st == NF_OK);
    CHECK (nf_context_length (h) == before); // built-in conversation untouched

    for (int i = 0; i < n; ++i) {
        CHECK (items[i].status == NF_OK);
        std::vector<int32_t> got (outs[i].begin (), outs[i].begin () + items[i].out_len);
        CHECK_MSG (got == expect[i], "item " << i);
        CHECK (items[i].n_total == (int32_t) expect[i].size ());
        CHECK (items[i].n_generated == items[i].n_total - (int32_t) prompts[i].size ());
        CHECK (cb.per_item_count[i] == items[i].n_generated);
    }
    CHECK (items[n].status == NF_ERR_INVALID_ARG);
    CHECK (items[n + 1].status == NF_ERR_CTX_FULL);

    // Callback can stop a single item without disturbing the others.
    for (int i = 0; i < n; ++i) { items[i].out_len = 0; }
    CbCtx cb2;
    cb2.per_item_count.assign (n + 2, 0);
    cb2.stop_item = 1;
    cb2.stop_after = 2;
    CHECK (nf_generate_batch (h, items.data (), n, 8, 0, batch_cb, &cb2) == NF_OK);
    CHECK (items[1].n_generated == 2 || (items[1].hit_eos && items[1].n_generated < 2));
    CHECK (items[0].n_generated == 6 || items[0].hit_eos);

    // Top-level argument validation.
    CHECK (nf_generate_batch (nullptr, items.data (), 1, 1, 0, nullptr, nullptr) == NF_ERR_INVALID_ARG);
    CHECK (nf_generate_batch (h, nullptr, 3, 1, 0, nullptr, nullptr) == NF_ERR_INVALID_ARG);
    CHECK (nf_generate_batch (h, nullptr, 0, 1, 0, nullptr, nullptr) == NF_OK); // empty batch is fine
    NfModel blank = nf_create_model ();
    CHECK (nf_generate_batch (blank, items.data (), 1, 1, 0, nullptr, nullptr) == NF_ERR_NOT_INIT);
    nf_free_model (blank);
    nf_free_model (h);
}

static void test_c_api_batch_text_and_stop () {
    auto p = tiny_params ();
    p.vocab_size = 4 + 256;
    p.max_seq_len = 96;
    NfModel h1 = nf_create_model ();
    CHECK (nf_init_random (h1, &p) == NF_OK);

    std::string nfw = tmp_path ("nf_batch_test.nfw");
    std::string tokp = tmp_path ("nf_batch_test.nft");
    std::string cfgp = nfw.substr (0, nfw.find_last_of ("/\\") + 1) + "config.json"; // loader looks beside the .nfw
    CHECK (nf_save_weights (h1, nfw.c_str ()) == NF_OK);
    {
        std::ofstream cf (cfgp);
        cf << "{\n  \"vocab_size\": " << p.vocab_size << ",\n  \"d_model\": " << p.d_model
           << ",\n  \"d_ff\": " << p.d_ff << ",\n  \"n_heads\": " << p.n_heads
           << ",\n  \"n_kv_heads\": " << p.n_kv_heads << ",\n  \"n_layers\": " << p.n_layers
           << ",\n  \"max_seq_len\": " << p.max_seq_len << ",\n  \"bos_token_id\": 1,\n"
           << "  \"eos_token_id\": 2,\n  \"pad_token_id\": 0,\n  \"tie_embeddings\": true,\n"
           << "  \"pos_embedding\": \"sinusoidal\"\n}\n";
    }
    {
        Tokenizer t;
        t.init_byte_vocab ();
        t.save (tokp);
    }

    NfModel h = nf_create_model ();
    CHECK (nf_load_weights (h, nfw.c_str (), tokp.c_str ()) == NF_OK);
    NfModelParams gp{};
    nf_get_params (h, &gp);
    gp.use_sampling = 0;
    gp.repetition_penalty = 1.0f;
    CHECK (nf_set_generation_params (h, &gp) == NF_OK);

    const char* texts[] = {"A", "hello"};
    char ref[2][1024] = {};
    for (int i = 0; i < 2; ++i)
        CHECK (nf_generate_text (h, texts[i], ref[i], sizeof (ref[i]), 30, nullptr, nullptr) == NF_OK);

    NfBatchItem items[2];
    std::memset (items, 0, sizeof (items));
    char outt[2][1024] = {};
    for (int i = 0; i < 2; ++i) {
        items[i].prompt = texts[i];
        items[i].max_tokens = 30;
        items[i].out_text = outt[i];
        items[i].out_text_cap = sizeof (outt[i]);
    }
    CHECK (nf_generate_batch (h, items, 2, 2, 0, nullptr, nullptr) == NF_OK);
    CHECK (std::string (outt[0]) == ref[0]);
    CHECK (std::string (outt[1]) == ref[1]);

    // Model-level stop strings apply to every item in the batch.
    std::string full (ref[0]);
    if (full.size () >= 4) {
        std::string stop = full.substr (full.size () - 2);
        const char* stops[] = {stop.c_str ()};
        CHECK (nf_set_stop_strings (h, stops, 1) == NF_OK);
        char one[1024] = {};
        CHECK (nf_generate_text (h, texts[0], one, sizeof (one), 30, nullptr, nullptr) == NF_OK);
        std::memset (outt, 0, sizeof (outt));
        CHECK (nf_generate_batch (h, items, 2, 2, 0, nullptr, nullptr) == NF_OK);
        CHECK (std::string (outt[0]) == std::string (one));
        CHECK (std::string (outt[0]).find (stop) == std::string::npos);
    }
    nf_free_model (h);
    nf_free_model (h1);
}

// ---------------------------------------------------------------------------
int main () {
    std::cout << "=== NanoForge Batching Tests ===\n";
    struct T {
        const char* name;
        void (*fn) ();
    };
    T tests[] = {
        {"small_m_gemm", test_small_m_gemm},
        {"forward_batch_matches_sequential", test_forward_batch_matches_sequential},
        {"forward_batch_validation", test_forward_batch_validation},
        {"generate_batch_greedy_matches_generate", test_generate_batch_greedy_matches_generate},
        {"batch_actually_batches", test_batch_actually_batches},
        {"generate_batch_stop_conditions", test_generate_batch_stop_conditions},
        {"generate_batch_stop_strings", test_generate_batch_stop_strings},
        {"generate_batch_sampling_determinism", test_generate_batch_sampling_determinism},
        {"sequence_state_memory", test_sequence_state_memory},
        {"c_api_batch", test_c_api_batch},
        {"c_api_batch_text_and_stop", test_c_api_batch_text_and_stop},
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

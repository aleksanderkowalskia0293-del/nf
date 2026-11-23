// Tests for the performance-oriented code paths: half-precision weights, the
// blocked prefill GEMM, KV prefix reuse, concurrent thread-pool callers and
// v3 (64-byte aligned) .nfw files.
//   usage: test_fast_paths [v3_f16_file.nfw]   (the file test is skipped without it)
#include "transformer.hpp"
#include <cstdio>
#include <cmath>
#include <random>
#include <thread>
#include <iostream>
using namespace nf;

static int g_pass = 0, g_fail = 0;
#define CHECK(c)                                           \
    do {                                                   \
        if (c)                                             \
            ++g_pass;                                      \
        else {                                             \
            ++g_fail;                                      \
            std::printf ("FAIL [%d]: %s\n", __LINE__, #c); \
        }                                                  \
    } while (0)

static void fill (Tensor& t, std::mt19937& r, float s) {
    std::normal_distribution<float> d (0.f, s);
    for (int64_t i = 0; i < t.numel (); ++i) t.data_ptr ()[i] = d (r);
}

static void test_gemm_paths () {
    std::mt19937 rng (7);
    struct S {
        int M, K, N;
    } shapes[] = {{1, 64, 300}, {1, 37, 300}, {3, 50, 40}, {20, 100, 130}, {40, 37, 70}, {5, 8, 9}, {33, 520, 41}};
    for (auto s : shapes) {
        Tensor A ({s.M, s.K}), W ({s.N, s.K});
        fill (A, rng, 1.f);
        fill (W, rng, 0.5f);
        // half copy of W, and the exact f32 values that half represents
        std::shared_ptr<uint16_t> hb (new uint16_t[W.numel ()], std::default_delete<uint16_t[]> ());
        simd::convert_f32_to_f16 (W.data_ptr (), hb.get (), W.numel ());
        Tensor Wq ({s.N, s.K});
        simd::convert_f16_to_f32 (hb.get (), Wq.data_ptr (), W.numel ());
        Tensor Wh = Tensor::from_half_ptr (hb.get (), {s.N, s.K}, hb);

        Tensor ref ({s.M, s.N});
        for (int m = 0; m < s.M; ++m)
            for (int n = 0; n < s.N; ++n) {
                double a = 0, b = 0;
                for (int k = 0; k < s.K; ++k) {
                    a += (double) A.data_ptr ()[m * s.K + k] * W.data_ptr ()[n * s.K + k];
                    b += (double) A.data_ptr ()[m * s.K + k] * Wq.data_ptr ()[n * s.K + k];
                }
                ref.data_ptr ()[m * s.N + n] = (float) a;
                (void) b;
            }
        Tensor refq ({s.M, s.N});
        for (int m = 0; m < s.M; ++m)
            for (int n = 0; n < s.N; ++n) {
                double b = 0;
                for (int k = 0; k < s.K; ++k) b += (double) A.data_ptr ()[m * s.K + k] * Wq.data_ptr ()[n * s.K + k];
                refq.data_ptr ()[m * s.N + n] = (float) b;
            }
        Tensor C1 ({s.M, s.N}), C2 ({s.M, s.N});
        ops::gemm (A, W, C1, 1.f, 0.f, false, true); // f32 (blocked path for M>16)
        ops::gemm_half_t (A, Wh, C2);                // half weights
        double e1 = 0, e2 = 0;
        for (int64_t i = 0; i < C1.numel (); ++i) {
            e1 = std::max (e1, (double) std::fabs (C1.data_ptr ()[i] - ref.data_ptr ()[i]));
            e2 = std::max (e2, (double) std::fabs (C2.data_ptr ()[i] - refq.data_ptr ()[i]));
        }
        std::printf ("  gemm M=%d K=%d N=%d: f32 err %.2e  half err %.2e\n", s.M, s.K, s.N, e1, e2);
        CHECK (e1 < 1e-3);
        CHECK (e2 < 1e-3);
    }
}

static void test_concurrent_pool () {
    auto work = [] (int seed, int* bad) {
        std::mt19937 rng (seed);
        Tensor A ({1, 64}), W ({512, 64});
        fill (A, rng, 1.f);
        fill (W, rng, 1.f);
        Tensor ref ({1, 512});
        for (int n = 0; n < 512; ++n) {
            double a = 0;
            for (int k = 0; k < 64; ++k) a += (double) A.data_ptr ()[k] * W.data_ptr ()[n * 64 + k];
            ref.data_ptr ()[n] = (float) a;
        }
        for (int it = 0; it < 300; ++it) {
            Tensor C ({1, 512});
            ops::gemm (A, W, C, 1.f, 0.f, false, true);
            for (int n = 0; n < 512; ++n)
                if (std::fabs (C.data_ptr ()[n] - ref.data_ptr ()[n]) > 1e-3f) {
                    ++*bad;
                    break;
                }
        }
    };
    int b1 = 0, b2 = 0, b3 = 0;
    std::thread t1 (work, 1, &b1), t2 (work, 2, &b2), t3 (work, 3, &b3);
    t1.join ();
    t2.join ();
    t3.join ();
    CHECK (b1 == 0 && b2 == 0 && b3 == 0);

    bool threw = false;
    try {
        ops::parallel_for (1000, [] (int64_t, int64_t) { throw std::runtime_error ("boom"); });
    }
    catch (std::runtime_error const&) {
        threw = true;
    }
    CHECK (threw);
}

static ModelConfig cfg0 () {
    ModelConfig c;
    c.vocab_size = 64;
    c.d_model = 32;
    c.d_ff = 64;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.n_layers = 2;
    c.max_seq_len = 96;
    c.bos_token_id = 1;
    c.eos_token_id = 63; // eos unlikely
    c.pos_embedding = PosEmbedding::ROTARY;
    c.use_rms_norm = true;
    c.activation = Activation::SILU;
    c.tie_embeddings = true;
    c.top_k = 0;
    c.top_p = 1.f;
    c.temperature = 1.f;
    c.do_sample = false;
    return c;
}
static TransformerModel make_model (ModelConfig const& c, bool half) {
    TransformerModel m;
    m.init (c);
    m.wm = WeightMap::random_init (c);
    if (half) {
        for (auto& kv : m.wm.tensors) {
            auto const& n = kv.first;
            Tensor& t = kv.second;
            auto ends = [&] (const char* s) { size_t l = std::strlen(s); return n.size() >= l && n.compare(n.size()-l, l, s) == 0; };
            if (t.ndim () == 2 && (n == "embed.weight" || ends ("_proj.weight") || ends (".fc1.weight") || ends (".fc2.weight"))) {
                std::shared_ptr<uint16_t> hb (new uint16_t[t.numel ()], std::default_delete<uint16_t[]> ());
                simd::convert_f32_to_f16 (t.data_ptr (), hb.get (), t.numel ());
                t = Tensor::from_half_ptr (hb.get (), t.shape, hb);
            }
        }
    }
    m.bind_weights ();
    return m;
}

static void test_prefix_reuse () {
    GenerationConfig gc;
    gc.max_new_tokens = 6;
    gc.do_sample = false;
    ModelConfig c = cfg0 ();
    TransformerModel a = make_model (c, false);
    std::vector<int> p1 = {1, 5, 9, 12, 7, 33, 20, 4, 8, 15};
    auto r1 = a.generate (p1, gc);
    std::vector<int> p2 = r1.token_ids;
    p2.push_back (11);
    p2.push_back (23);
    p2.push_back (3);
    auto r2 = a.generate (p2, gc); // reuses the cached prefix
    CHECK (a.cached_tokens_.size () > 0);
    TransformerModel b = make_model (c, false);
    auto r3 = b.generate (p2, gc); // fresh model, full prefill
    CHECK (r2.token_ids == r3.token_ids);
    // unrelated prompt after reuse
    std::vector<int> p3 = {1, 40, 41};
    CHECK (a.generate (p3, gc).token_ids == make_model (c, false).generate (p3, gc).token_ids);
    // generate() must not duplicate the last prompt token in the context
    TransformerModel d = make_model (c, false);
    d.generate (p1, gc);
    CHECK (d.cached_tokens_.size () == p1.size () + gc.max_new_tokens - 1);
}

static void test_half_model () {
    ModelConfig c = cfg0 ();
    TransformerModel f = make_model (c, false), h = make_model (c, true);
    std::vector<int> ids = {1, 5, 9, 12, 7, 33, 20, 4, 8, 15, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    Tensor lf = f.forward_all (ids, false), lh = h.forward_all (ids, false); // M=22 > 16: blocked path
    double e = 0, mx = 0;
    for (int64_t i = 0; i < lf.numel (); ++i) {
        e = std::max (e, (double) std::fabs (lf.data_ptr ()[i] - lh.data_ptr ()[i]));
        mx = std::max (mx, (double) std::fabs (lf.data_ptr ()[i]));
    }
    std::printf ("  half-weight model: max |dlogit| %.2e (max logit %.2e)\n", e, mx);
    CHECK (e < 5e-3);
    Tensor l1f = f.forward ({1, 5}, false), l1h = h.forward ({1, 5}, false); // M=1 f16 GEMV path
    e = 0;
    for (int64_t i = 0; i < l1f.numel (); ++i) e = std::max (e, (double) std::fabs (l1f.data_ptr ()[i] - l1h.data_ptr ()[i]));
    CHECK (e < 5e-3);
    GenerationConfig gc;
    gc.max_new_tokens = 5;
    gc.do_sample = false;
    CHECK (h.generate ({1, 5, 9}, gc).tokens_generated == 5);
}

static void test_v3_file (const char* path) {
    if (!path) {
        std::printf ("  (no v3 file given, skipped)\n");
        return;
    }
    WeightMap wm;
    wm.load (path, LoadMode::MMAP);
    Tensor& q = wm.get ("layers.0.attn.q_proj.weight");
    Tensor& nrm = wm.get ("layers.0.ln1.weight");
    CHECK (q.is_half ());
    CHECK (!nrm.is_half ());
    CHECK (((uintptr_t) q.half % 64) == 0);
    CHECK (q.dim (0) == 7 && q.dim (1) == 9);
    CHECK (std::fabs (simd::half_to_float_sw (q.half[0]) - 0.0f) < 1e9f);
    CHECK (nrm.numel () == 9);
    WeightMap wm2;
    wm2.load (path, LoadMode::FULL);
    CHECK (wm2.get ("layers.0.attn.q_proj.weight").is_half ());
    bool same = true;
    Tensor a = wm.get ("layers.0.attn.q_proj.weight").to_f32 (), b = wm2.get ("layers.0.attn.q_proj.weight").to_f32 ();
    for (int64_t i = 0; i < a.numel (); ++i) same &= a.data_ptr ()[i] == b.data_ptr ()[i];
    CHECK (same);
}

int main (int argc, char** argv) {
    std::printf ("=== fast-path tests ===\n");
    test_gemm_paths ();
    test_concurrent_pool ();
    test_prefix_reuse ();
    test_half_model ();
    test_v3_file (argc > 1 ? argv[1] : nullptr);
    std::printf ("Results: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}

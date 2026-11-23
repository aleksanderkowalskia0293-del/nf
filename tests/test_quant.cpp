// Tests for NFW v4 block-quantised weights (int8 / int4 / fp8 / fp4 / nf4).
//   usage: test_quant                       self-contained tests (writes temp .nfw files)
//          test_quant <file.nfw> <out.f32>  dump every tensor (name-sorted) dequantised to
//                                           f32, used to cross-check nfw_writer.py
#include "transformer.hpp"
#include "quant_gemm.hpp"
#include <cstdio>
#include <cmath>
#include <random>
#include <map>
#include <string>
#include <fstream>
#include <algorithm>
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

static const uint8_t kQ[] = {NFW_DTYPE_INT8, NFW_DTYPE_INT4, NFW_DTYPE_FP8_E4M3,
                             NFW_DTYPE_FP8_E5M2, NFW_DTYPE_FP4_E2M1, NFW_DTYPE_NF4};

static std::vector<float> randv (int64_t n, unsigned seed, float s) {
    std::mt19937 r (seed);
    std::normal_distribution<float> d (0.f, s);
    std::vector<float> v ((size_t) n);
    for (auto& x : v) x = d (r);
    return v;
}
static double rel_rms (const float* a, const float* b, int64_t n) {
    double e = 0, r = 0;
    for (int64_t i = 0; i < n; ++i) {
        e += (double) (a[i] - b[i]) * (a[i] - b[i]);
        r += (double) b[i] * b[i];
    }
    return std::sqrt (e / std::max (r, 1e-30));
}

// ---- minimal v4 writer (mirrors nfw_writer.py) -----------------------------
struct WT {
    std::string name;
    std::vector<int> dims;
    uint8_t dt;
    int group;
    std::vector<float> data;
};
static void write_v4 (const std::string& path, const std::vector<WT>& ts, int force_hdr_group = -1) {
    std::ofstream f (path, std::ios::binary);
    uint32_t hdr[4] = {NFW_MAGIC, NFW_VERSION4, (uint32_t) ts.size (), 0};
    f.write ((char*) hdr, 16);
    for (auto& t : ts) {
        uint16_t nl = (uint16_t) t.name.size ();
        f.write ((char*) &nl, 2);
        f.write (t.name.data (), nl);
        uint8_t nd = (uint8_t) t.dims.size ();
        f.write ((char*) &nd, 1);
        int64_t ne = 1;
        for (int d : t.dims) {
            int32_t v = d;
            f.write ((char*) &v, 4);
            ne *= d;
        }
        f.write ((char*) &ne, 8);
        f.write ((char*) &t.dt, 1);
        uint16_t g = (uint16_t) (force_hdr_group >= 0 ? force_hdr_group : (dtype_is_quant (t.dt) ? t.group : 0));
        f.write ((char*) &g, 2);
        uint8_t pad = (uint8_t) ((64 - ((int64_t) f.tellp () + 1) % 64) % 64);
        f.write ((char*) &pad, 1);
        for (int i = 0; i < pad; ++i) f.put (0);
        if (dtype_is_quant (t.dt)) {
            const int K = t.dims.back (), N = (int) (ne / K);
            std::vector<uint8_t> codes ((size_t) quant::code_bytes (t.dt, N, K), 0);
            std::vector<uint16_t> sc ((size_t) quant::scale_count (N, K, t.group));
            const int64_t rb = quant::row_bytes (t.dt, K), nb = quant::blocks_per_row (K, t.group);
            for (int r = 0; r < N; ++r)
                quant::quantize_row (t.dt, t.data.data () + (size_t) r * K, K, t.group, codes.data () + r * rb, sc.data () + r * nb);
            f.write ((char*) codes.data (), codes.size ());
            f.write ((char*) sc.data (), sc.size () * 2);
        }
        else if (t.dt == NFW_DTYPE_BF16) {
            for (float x : t.data) {
                uint32_t b;
                std::memcpy (&b, &x, 4);
                uint16_t h = (uint16_t) (b >> 16);
                f.write ((char*) &h, 2);
            }
        }
        else if (t.dt == NFW_DTYPE_F16) {
            for (float x : t.data) {
                uint16_t h = simd::float_to_half_sw (x);
                f.write ((char*) &h, 2);
            }
        }
        else
            f.write ((char*) t.data.data (), t.data.size () * 4);
    }
}

static void test_codecs () {
    // 1) fp8 / fp4 tables: spot values + monotone finite ordering of decoded codes
    const float* e4 = quant::fp8_e4m3_table ();
    const float* e5 = quant::fp8_e5m2_table ();
    CHECK (e4[0x38] == 1.0f);
    CHECK (e4[0x7E] == 448.0f);
    CHECK (std::isnan (e4[0x7F]));
    CHECK (e4[0xB8] == -1.0f);
    CHECK (e5[0x3C] == 1.0f);
    CHECK (e5[0x7B] == 57344.0f);
    CHECK (std::isinf (e5[0x7C]));
    CHECK (quant::fp4_table ()[7] == 6.0f && quant::fp4_table ()[15] == -6.0f);
    // 2) round trip error per format on gaussian data, odd K and group tails
    for (int K : {64, 70, 33})
        for (uint8_t dt : kQ) {
            const int N = 17, G = 32;
            auto w = randv ((int64_t) N * K, 1234u + K, 0.05f);
            std::vector<uint8_t> codes ((size_t) quant::code_bytes (dt, N, K), 0);
            std::vector<uint16_t> sc ((size_t) quant::scale_count (N, K, G));
            const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
            for (int r = 0; r < N; ++r) quant::quantize_row (dt, w.data () + (size_t) r * K, K, G, codes.data () + r * rb, sc.data () + r * nb);
            std::vector<float> back ((size_t) N * K);
            quant::dequant_rows (dt, codes.data (), sc.data (), K, G, 0, N, back.data ());
            double e = rel_rms (back.data (), w.data (), (int64_t) N * K);
            double lim = (dt == NFW_DTYPE_INT8) ? 0.01 : (dt == NFW_DTYPE_FP8_E4M3) ? 0.04
                                                     : (dt == NFW_DTYPE_FP8_E5M2)   ? 0.07
                                                                                    : 0.16;
            std::printf ("  codec %-9s K=%-3d rel-RMS %.4f\n", dtype_name (dt), K, e);
            CHECK (e < lim);
        }
}

static void test_load_and_gemm () {
    const int D = 70, V = 90, FF = 130, G = 32;
    auto E = randv ((int64_t) V * D, 1, 0.05f), Wq = randv ((int64_t) D * D, 2, 0.05f), Wf = randv ((int64_t) FF * D, 3, 0.05f);
    auto nrm = randv (D, 4, 1.f);
    for (uint8_t dt : kQ)
        for (int mode = 0; mode < 2; ++mode) {
            std::string path = "test_quant_tmp.nfw";
            write_v4 (path, {{"embed.weight", {V, D}, dt, G, E}, {"layers.0.attn.q_proj.weight", {D, D}, dt, G, Wq}, {"layers.0.ffn.fc1.weight", {FF, D}, dt, G, Wf}, {"layers.0.ln1.weight", {D}, NFW_DTYPE_BF16, 0, nrm}, {"layers.0.pos.weight", {D, D}, dt, G, Wq}}); // 2-D but NOT a linear-weight name -> must expand to f32
            WeightMap wm;
            wm.load (path, mode == 0 ? LoadMode::MMAP : LoadMode::FULL);
            Tensor& q = wm.get ("layers.0.attn.q_proj.weight");
            CHECK (q.is_quant () && q.qdtype == dt && q.qgroup == G && q.dim (0) == D && q.dim (1) == D);
            CHECK (!wm.get ("layers.0.pos.weight").is_quant ());
            CHECK (!wm.get ("layers.0.ln1.weight").is_quant ());
            // bf16 norm: exact for the top 16 bits
            {
                Tensor& n = wm.get ("layers.0.ln1.weight");
                double e = rel_rms (n.data_ptr (), nrm.data (), D);
                CHECK (e < 0.01);
            }
            Tensor ref = q.to_f32 ();
            double qerr = rel_rms (ref.data_ptr (), Wq.data (), (int64_t) D * D);
            CHECK (qerr < 0.2);
            // linear: quantised kernel must equal f32 linear on the dequantised matrix
            for (int M : {1, 3, 20}) {
                Tensor x ({M, D});
                auto xv = randv ((int64_t) M * D, 50 + M, 1.f);
                std::copy (xv.begin (), xv.end (), x.data_ptr ());
                Tensor yq = compute::linear (x, q), yr = compute::linear (x, ref);
                double e = rel_rms (yq.data_ptr (), yr.data_ptr (), yq.numel ());
                if (mode == 0) std::printf ("  linear %-9s M=%-2d  vs dequantised-f32 rel-RMS %.2e\n", dtype_name (dt), M, e);
                CHECK (e < 1e-5);
                Tensor yo = compute::linear (x, wm.get ("layers.0.ffn.fc1.weight"));
                CHECK (yo.dim (0) == M && yo.dim (1) == FF);
            }
            // embedding lookup == rows of dequantised table
            Tensor& et = wm.get ("embed.weight");
            Tensor ef = et.to_f32 ();
            std::vector<int> idx = {0, 5, V - 1, 5};
            Tensor eo = ops::embedding_lookup (et, idx);
            bool same = true;
            for (size_t i = 0; i < idx.size (); ++i)
                for (int c = 0; c < D; ++c) same &= (eo.data_ptr ()[i * D + c] == ef.data_ptr ()[(size_t) idx[i] * D + c]);
            CHECK (same);
            // row_slice of a quantised tensor == matching rows of the f32 copy
            Tensor sl = q.row_slice (7, 5), slf = sl.to_f32 ();
            bool ok = true;
            for (int i = 0; i < 5 * D; ++i) ok &= (slf.data_ptr ()[i] == ref.data_ptr ()[7 * D + i]);
            CHECK (ok);
            // quantised file is much smaller than f16
            wm = WeightMap ();
            std::remove (path.c_str ());
        }
}

static void test_stream_mode_and_size () {
    const int D = 64, V = 40, G = 32;
    auto E = randv ((int64_t) V * D, 11, 0.05f), W = randv ((int64_t) D * D, 12, 0.05f);
    std::string path = "test_quant_stream.nfw";
    write_v4 (path, {{"embed.weight", {V, D}, NFW_DTYPE_INT4, G, E},
                     {"layers.0.attn.q_proj.weight", {D, D}, NFW_DTYPE_INT4, G, W},
                     {"layers.1.attn.q_proj.weight", {D, D}, NFW_DTYPE_FP4_E2M1, G, W}});
    WeightMap wm;
    wm.load (path, LoadMode::STREAM);
    CHECK (wm.get ("embed.weight").is_quant ());
    CHECK (wm.get ("layers.0.attn.q_proj.weight").is_quant ());
    CHECK (wm.get ("layers.1.attn.q_proj.weight").qdtype == NFW_DTYPE_FP4_E2M1); // swaps layers
    CHECK (wm.total_params () == (int64_t) V * D + 2 * D * D);
    std::remove (path.c_str ());
    // size: int4 payload = N*K/2 + N*K/32*2 bytes
    CHECK (quant::payload_bytes (NFW_DTYPE_INT4, 64 * 64, 64, 32) == 64 * 32 + 64 * 2 * 2);
    CHECK (quant::payload_bytes (NFW_DTYPE_INT8, 64 * 64, 64, 32) == 64 * 64 + 64 * 2 * 2);
    CHECK (quant::payload_bytes (NFW_DTYPE_INT4, 3 * 5, 5, 32) == 10 + 3 * 1 * 2); // 3 rows * 3 bytes = 9 -> padded to 10
}

static void test_corrupt () {
    const int D = 64, G = 32;
    auto W = randv ((int64_t) D * D, 21, 0.05f);
    std::string path = "test_quant_bad.nfw";
    write_v4 (path, {{"layers.0.attn.q_proj.weight", {D, D}, NFW_DTYPE_INT8, G, W}});
    {
        std::ifstream f (path, std::ios::binary);
        std::string all ((std::istreambuf_iterator<char> (f)), {});
        all.resize (all.size () - 100);
        std::ofstream o (path, std::ios::binary);
        o.write (all.data (), all.size ());
    }
    bool threw = false;
    try {
        WeightMap wm;
        wm.load (path, LoadMode::MMAP);
    }
    catch (std::exception const&) {
        threw = true;
    }
    CHECK (threw);                                                                       // truncated payload rejected
    write_v4 (path, {{"layers.0.attn.q_proj.weight", {D, D}, NFW_DTYPE_INT8, G, W}}, 0); // header says group 0
    threw = false;
    try {
        WeightMap wm;
        wm.load (path, LoadMode::MMAP);
    }
    catch (std::exception const&) {
        threw = true;
    }
    CHECK (threw);
    std::remove (path.c_str ());
}

// ---- dedicated fused kernels vs. a double-precision reference ---------------------
// Codes are RANDOM BYTES (not quantiser output) so every code of every format is
// decoded; non-finite fp8 codes are rewritten to a finite neighbour.
static void test_fused_kernels () {
    if (!simd::qk_supported (NFW_DTYPE_INT8, 32, 32)) {
        std::printf ("  (fused kernels unsupported on this CPU: skipped)\n");
        return;
    }
    const int detected = simd::qk_isa_detected ();
    // every check runs once per kernel set this CPU can execute: AVX2+FMA (2), then AVX1 / Ivy Bridge (1)
    for (int isa = detected; isa >= 1; --isa) {
        simd::qk_isa_cap () = (isa == detected) ? 0 : isa;
        CHECK (simd::qk_isa () == isa);
        std::mt19937 rng (99);
        int combos = 0;
        for (uint8_t dt : kQ)
            for (int G : {32, 64})
                for (int K : {32, 64, 70, 96, 133, 256}) {
                    if (K < 32) continue;
                    for (int N : {1, 2, 3, 5, 8, 11}) {
                        const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
                        std::vector<uint8_t> codes ((size_t) quant::code_bytes (dt, N, K));
                        for (auto& c : codes) c = (uint8_t) rng ();
                        if (dt == NFW_DTYPE_FP8_E4M3 || dt == NFW_DTYPE_FP8_E5M2)
                            for (auto& c : codes) {
                                const float* t = dt == NFW_DTYPE_FP8_E4M3 ? quant::fp8_e4m3_table () : quant::fp8_e5m2_table ();
                                if (!std::isfinite (t[c])) c &= 0x77;
                            }
                        std::vector<uint16_t> sc ((size_t) (N * nb));
                        for (auto& v : sc) v = simd::float_to_half_sw (0.01f + (float) (rng () % 1000) * 1e-4f);
                        std::vector<float> wf ((size_t) N * K);
                        quant::dequant_rows (dt, codes.data (), sc.data (), K, G, 0, N, wf.data ());
                        // vectorised dequant must equal the scalar reference exactly (+0 and -0 compare equal:
                        // the fp4 table decodes code 8 as +0 where the reference gives -0)
                        std::vector<float> wv ((size_t) N * K);
                        simd::dequant_rows_fast (dt, codes.data (), sc.data (), K, G, 0, N, wv.data ());
                        bool same = true;
                        for (size_t i = 0; i < wf.size (); ++i) same &= (wf[i] == wv[i]);
                        CHECK (same);
                        for (int M : {1, 2, 3, 4, 5, 8}) {
                            auto A = randv ((int64_t) M * (K + 3), 7 + M, 1.f); // lda = K+3 (non-contiguous rows)
                            const int lda = K + 3, ldc = N + 2;
                            std::vector<float> C ((size_t) M * ldc, 0.5f); // += semantics, alpha 2
                            bool ok = (M == 1) ? simd::gemv_t_quant (A.data (), dt, codes.data (), sc.data (), C.data (), K, N, G, 2.f)
                                               : simd::gemm_smallm_quant (A.data (), lda, dt, codes.data (), sc.data (), C.data (), ldc, M, K, N, G, 2.f);
                            CHECK (ok);
                            for (int m = 0; m < M; ++m)
                                for (int n = 0; n < N; ++n) {
                                    double ref = 0, mag = 0;
                                    for (int k = 0; k < K; ++k) {
                                        double t = (double) A[(size_t) m * lda + k] * wf[(size_t) n * K + k];
                                        ref += t;
                                        mag += std::fabs (t);
                                    }
                                    ref = 0.5 + 2.0 * ref;
                                    double got = C[(size_t) m * ldc + n];
                                    if (!(std::fabs (got - ref) <= 1e-5 * (2.0 * mag + 1.0))) {
                                        std::printf ("  MISMATCH %s G=%d K=%d N=%d M=%d (m=%d n=%d): got %.6f ref %.6f\n", dtype_name (dt), G, K, N, M, m, n, got, ref);
                                        CHECK (false);
                                        m = M;
                                        break;
                                    }
                                }
                            ++combos;
                        }
                    }
                }
        // D5: groups that are a multiple of 8 (16, 48) and K < 32 now run fused; only G % 8 != 0 falls back
        CHECK (simd::qk_supported (NFW_DTYPE_INT8, 48, 64));
        CHECK (simd::qk_supported (NFW_DTYPE_INT8, 32, 16));
        CHECK (!simd::qk_supported (NFW_DTYPE_INT8, 12, 64));
        std::printf ("  fused kernels [%s]: %d (dtype,G,K,N,M) combinations checked\n", isa == 2 ? "AVX2+FMA" : "AVX1", combos);
    }
    simd::qk_isa_cap () = 0;
}

// ---- model-level: random tiny transformer, quantise its weight matrices in place --
static ModelConfig cfg0 () {
    ModelConfig c;
    c.vocab_size = 64;
    c.d_model = 64;
    c.d_ff = 128;
    c.n_heads = 4;
    c.n_kv_heads = 2;
    c.n_layers = 2;
    c.max_seq_len = 96;
    c.bos_token_id = 1;
    c.eos_token_id = 63;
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
static TransformerModel make_model (ModelConfig const& c, uint8_t qdt, int G) {
    TransformerModel m;
    m.init (c);
    m.wm = WeightMap::random_init (c);
    if (qdt)
        for (auto& kv : m.wm.tensors) {
            auto const& n = kv.first;
            Tensor& t = kv.second;
            auto ends = [&] (const char* x) { size_t l = std::strlen(x); return n.size() >= l && n.compare(n.size()-l, l, x) == 0; };
            if (t.ndim () == 2 && (n == "embed.weight" || ends ("_proj.weight") || ends (".fc1.weight") || ends (".fc2.weight") || ends (".gate.weight"))) {
                const int N = t.dim (0), K = t.dim (1);
                const int64_t rb = quant::row_bytes (qdt, K), nb = quant::blocks_per_row (K, G);
                std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) (quant::payload_bytes (qdt, (int64_t) N * K, K, G) + 1) / 2](), std::default_delete<uint16_t[]> ());
                uint8_t* codes = reinterpret_cast<uint8_t*> (buf.get ());
                uint16_t* scales = reinterpret_cast<uint16_t*> (codes + quant::code_bytes (qdt, N, K));
                for (int r = 0; r < N; ++r) quant::quantize_row (qdt, t.data_ptr () + (size_t) r * K, K, G, codes + r * rb, scales + r * nb);
                t = Tensor::from_quant_ptr (qdt, G, codes, scales, t.shape, buf);
            }
        }
    m.bind_weights ();
    return m;
}
static void test_model_level () {
    ModelConfig c = cfg0 ();
    TransformerModel f = make_model (c, 0, 32);
    std::vector<int> ids = {1, 5, 9, 12, 7, 33, 20, 4, 8, 15, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    Tensor lf = f.forward_all (ids, false);
    for (uint8_t dt : kQ) {
        TransformerModel q = make_model (c, dt, 32);
        CHECK (q.wm.get ("layers.0.attn.q_proj.weight").is_quant ());
        Tensor lq = q.forward_all (ids, false); // M=22: prefill path
        double e = rel_rms (lq.data_ptr (), lf.data_ptr (), lf.numel ());
        Tensor l1f = f.forward ({1, 5}, false), l1q = q.forward ({1, 5}, false); // M=1 decode path
        double e1 = rel_rms (l1q.data_ptr (), l1f.data_ptr (), l1f.numel ());
        std::printf ("  model %-9s logits rel-RMS vs f32: prefill %.3f  decode %.3f\n", dtype_name (dt), e, e1);
        double lim = (dt == NFW_DTYPE_INT8) ? 0.05 : (dt == NFW_DTYPE_FP8_E4M3) ? 0.12
                                                                                : 0.6;
        CHECK (e < lim && e1 < lim);
        for (int64_t i = 0; i < lq.numel (); ++i) CHECK (std::isfinite (lq.data_ptr ()[i]));
        GenerationConfig gc;
        gc.max_new_tokens = 5;
        gc.do_sample = false;
        CHECK (q.generate ({1, 5, 9}, gc).tokens_generated == 5);
    }
}

static int dump (const char* in, const char* out) {
    WeightMap wm;
    wm.load (in, LoadMode::FULL);
    std::vector<std::string> names;
    for (auto& kv : wm.tensors) names.push_back (kv.first);
    std::sort (names.begin (), names.end ());
    std::ofstream o (out, std::ios::binary);
    for (auto& n : names) {
        Tensor f = wm.get (n).to_f32 ();
        o.write ((char*) f.data_ptr (), f.numel () * 4);
        std::printf ("%s %lld\n", n.c_str (), (long long) f.numel ());
    }
    return 0;
}

int main (int argc, char** argv) {
    if (argc >= 3) return dump (argv[1], argv[2]);
    test_codecs ();
    test_load_and_gemm ();
    test_stream_mode_and_size ();
    test_corrupt ();
    test_fused_kernels ();
    test_model_level ();
    std::printf ("test_quant: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}

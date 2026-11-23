// Quantised-format correctness tests: D1 (ties), D2 (scale range), D3 (path tolerances), D4 (special codes),
// D5 (odd groups / small K), D6 (software f16), D7 (env overrides via `gemm` mode).
//   test_qformat                      all self-contained tests
//   test_qformat quant dt sfmt legacy in.f32 N K G out.bin     quantise (parity check vs nfw_writer.py)
//   test_qformat gemm                 gemm_quant_t vs double reference (run under NF_QGEMM=off etc.)
//   test_qformat --exhaustive         also sweeps all 2^32 f32 -> f16 patterns (slow)
#include "transformer.hpp"
#include "quant_gemm.hpp"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>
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
#define CHECKM(c, ...)                                     \
    do {                                                   \
        if (c)                                             \
            ++g_pass;                                      \
        else {                                             \
            ++g_fail;                                      \
            std::printf ("FAIL [%d]: %s  ", __LINE__, #c); \
            std::printf (__VA_ARGS__);                     \
            std::printf ("\n");                            \
        }                                                  \
    } while (0)

static const uint8_t kQ[] = {NFW_DTYPE_INT8, NFW_DTYPE_INT4, NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP8_E5M2, NFW_DTYPE_FP4_E2M1, NFW_DTYPE_NF4};
static uint32_t bits (float f) {
    uint32_t u;
    std::memcpy (&u, &f, 4);
    return u;
}
// The fused kernels exist only when the CPU+OS support them AND the environment (NF_QK_ISA=off, NF_F16C=off) does not disable them.
// Tests that call them directly must skip (not fail) otherwise: gemv_t_quant / gemm_smallm_quant then return false without writing.
static bool fused_ok () { return simd::qk_isa_detected () > 0; }
static uint16_t one_scale (uint8_t sf) { return sf == SFMT_POW2 ? 0x3F80 : 0x3C00; } // 1.0
static uint8_t zero_code (uint8_t dt) { return dt == NFW_DTYPE_INT4 ? 8 : dt == NFW_DTYPE_NF4 ? 7
                                                                                              : 0; }
static std::vector<uint8_t> const_row (uint8_t dt, int K, int lane, uint8_t code) { // all lanes zero except `lane`
    std::vector<uint8_t> c ((size_t) quant::row_bytes (dt, K), 0);
    for (int k = 0; k < K; ++k) {
        const uint8_t v = k == lane ? code : zero_code (dt);
        if (dtype_is_4bit (dt))
            c[k >> 1] |= (k & 1) ? (v << 4) : v;
        else
            c[k] = v;
    }
    return c;
}

// ---------------------------------------------------------------- D1: tie policy ----------------------
// independent brute-force reference: nearest finite code (negative-zero code excluded), ties -> even code
static int ref_code (uint8_t dt, double v) {
    const float* lut = dt == NFW_DTYPE_FP8_E4M3 ? quant::fp8_e4m3_table () : dt == NFW_DTYPE_FP8_E5M2 ? quant::fp8_e5m2_table ()
                                                                         : dt == NFW_DTYPE_FP4_E2M1   ? quant::fp4_table ()
                                                                                                      : quant::nf4_table ();
    const int nc = (dt == NFW_DTYPE_FP8_E4M3 || dt == NFW_DTYPE_FP8_E5M2) ? 256 : 16, nz = nc == 256 ? 0x80 : 8;
    int best = -1;
    double bd = 1e300;
    for (int i = 0; i < nc; ++i) {
        if (!std::isfinite (lut[i]) || (dt != NFW_DTYPE_NF4 && i == nz)) continue;
        const double d = std::fabs ((double) lut[i] - v);
        if (d < bd || (d == bd && !(best & 1) == false && !(i & 1))) {
            bd = d;
            best = i;
        }
        else if (d == bd && (best & 1) && !(i & 1))
            best = i;
    }
    return best;
}
static void test_ties () {
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2}) {
            const float div = quant::dtype_div (dt);
            std::vector<float> vals; // test points (scale is exactly 1 for amax == div)
            if (dt == NFW_DTYPE_INT8 || dt == NFW_DTYPE_INT4) {
                const int lo = dt == NFW_DTYPE_INT8 ? -127 : -8, hi = dt == NFW_DTYPE_INT8 ? 127 : 7;
                for (int k = lo; k < hi; ++k) {
                    vals.push_back (k + 0.5f);
                    vals.push_back (std::nextafter (k + 0.5f, 1e9f));
                    vals.push_back (std::nextafter (k + 0.5f, -1e9f));
                }
            }
            else {
                const quant::QGrid& g = quant::qgrid (dt);
                for (int i = 0; i + 1 < g.n; ++i) {
                    const float mid = (float) (((double) g.v[i] + (double) g.v[i + 1]) * 0.5);
                    vals.push_back (mid);
                    vals.push_back (std::nextafter (mid, 1e9f));
                    vals.push_back (std::nextafter (mid, -1e9f));
                }
                vals.push_back (1e-9f);
                vals.push_back (-1e-9f);
            }
            const size_t n0 = vals.size ();
            for (size_t i = 0; i < n0; ++i) vals.push_back (-vals[i]); // negative midpoints
            int bad = 0;
            int checked = 0;
            for (float v : vals) {
                if (std::fabs (v) > div) continue; // |v| > amax would change the block scale
                float x[32] = {div, v};
                uint8_t c[32] = {};
                uint16_t s;
                quant::quantize_row (dt, x, 2, 32, c, &s, sf);
                const int got = dtype_is_4bit (dt) ? (c[0] >> 4) : c[1];
                int want;
                if (dt == NFW_DTYPE_INT8)
                    want = (uint8_t) (int8_t) (int) std::max (-127.0, std::min (127.0, std::nearbyint ((double) v)));
                else if (dt == NFW_DTYPE_INT4)
                    want = (int) std::max (-8.0, std::min (7.0, std::nearbyint ((double) v))) + 8;
                else
                    want = ref_code (dt, v);
                ++checked;
                if (got != want) {
                    if (bad++ < 3) std::printf ("  D1 %s sf=%d v=%.9g got=%d want=%d\n", dtype_name (dt), sf, v, got, want);
                }
            }
            CHECKM (bad == 0, "%s sfmt=%d: %d/%d tie/midpoint mismatches", dtype_name (dt), sf, bad, checked);
            if (dtype_is_4bit (dt) && dt != NFW_DTYPE_INT4 || dt == NFW_DTYPE_FP8_E4M3 || dt == NFW_DTYPE_FP8_E5M2) {
                // signed zero: -0.0 -> negative-zero code (fp4: 8, fp8: 0x80); small negatives -> +0
                float x[32] = {div, -0.0f, +0.0f, -1e-9f};
                uint8_t c[32] = {};
                uint16_t s;
                quant::quantize_row (dt, x, 4, 32, c, &s, sf);
                auto at = [&] (int k) { return dtype_is_4bit (dt) ? ((k & 1) ? c[k >> 1] >> 4 : c[k >> 1] & 15) : c[k]; };
                CHECK (at (1) == (dt == NFW_DTYPE_NF4 ? 7 : quant::neg_zero_code (dt))); // nf4 has no -0 code
                CHECK (at (2) == (dt == NFW_DTYPE_NF4 ? 7 : 0));
                CHECK (at (3) == (dt == NFW_DTYPE_NF4 ? 7 : 0));
            }
        }
    float x[2] = {6.f, 0.75f};
    uint8_t c[1];
    uint16_t s;
    quant::quantize_row (NFW_DTYPE_FP4_E2M1, x, 2, 32, c, &s);
    CHECK ((c[0] >> 4) == 2); // issue example: 0.75 -> code 2
    quant::quantize_row (NFW_DTYPE_FP4_E2M1, x, 2, 32, c, &s, SFMT_F16, /*legacy=*/true);
    CHECK ((c[0] >> 4) == 1); // legacy mode keeps the old (lowest-index) behaviour
}

// ---------------------------------------------------------------- D2: scale range ---------------------
static void test_scale_range () {
    const float amaxs[] = {1e-30f, 1e-20f, 1e-7f, 1e-5f, 1e-3f, 0.1f, 1.f, 1e3f, 6e4f};
    struct B {
        uint8_t dt;
        double bound;
    } B[] = {{NFW_DTYPE_INT8, .0085}, {NFW_DTYPE_INT4, .16}, {NFW_DTYPE_FP8_E4M3, .04}, {NFW_DTYPE_FP8_E5M2, .08}, {NFW_DTYPE_FP4_E2M1, .20}, {NFW_DTYPE_NF4, .20}};
    for (auto& b : B)
        for (float a : amaxs) {
            std::mt19937 r (5);
            std::uniform_real_distribution<float> u (-1, 1);
            const int K = 4096, G = 32;
            std::vector<float> x (K), y (K);
            for (int k = 0; k < K; ++k) x[k] = u (r) * a * ((k % G) == 0 ? 1.f : 0.9f + 0.1f * u (r));
            for (int k = 0; k < K; k += G) x[k] = a;
            std::vector<uint8_t> c ((size_t) quant::row_bytes (b.dt, K));
            std::vector<uint16_t> s (K / G);
            quant::quantize_row (b.dt, x.data (), K, G, c.data (), s.data (), SFMT_POW2);
            quant::dequant_row (b.dt, c.data (), s.data (), K, G, y.data (), SFMT_POW2);
            double e = 0, n = 0;
            bool all_zero = false;
            for (int k0 = 0; k0 < K; k0 += G) {
                bool nz = false;
                for (int k = k0; k < k0 + G; ++k) nz |= y[k] != 0;
                all_zero |= !nz;
            }
            for (int k = 0; k < K; ++k) {
                e += (double) (x[k] - y[k]) * (x[k] - y[k]);
                n += (double) x[k] * x[k];
            }
            const double rr = std::sqrt (e / n);
            CHECKM (rr < b.bound && !all_zero, "%s amax=%g relRMS=%.4g (bound %.3g) all_zero_block=%d", dtype_name (b.dt), a, rr, b.bound, (int) all_zero);
        }
    // the f16 scale format keeps its documented limitation (existing v4 files are unchanged)
    float x[32];
    for (auto& v : x) v = 1e-5f;
    uint8_t c[32];
    uint16_t s;
    float y[32];
    quant::quantize_row (NFW_DTYPE_FP8_E5M2, x, 32, 32, c, &s, SFMT_F16);
    quant::dequant_row (NFW_DTYPE_FP8_E5M2, c, &s, 32, 32, y, SFMT_F16);
    CHECK (y[0] == 0.f);
    // pow2 scale encode: exact boundaries
    CHECK (quant::pow2_scale_encode (448.f, 448.f) == 0x3F80); // 2^0
    CHECK (quant::pow2_scale_encode (448.f * 1.0000001f, 448.f) == (uint16_t) ((1 + 127) << 7));
    CHECK (quant::pow2_scale_encode (0.f, 448.f) == 0x3F80);
    CHECK (quant::scale_to_f32 (quant::pow2_scale_encode (1e-30f, 57344.f), SFMT_POW2) > 0.f);
}

// ---------------------------------------------------------------- D4: special codes -------------------
static double spec_decode (uint8_t dt, int code, bool& is_nan, bool& neg) {
    static const double nf4[16] = {-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                                   -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
                                   0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0};
    static const double fp4m[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    is_nan = false;
    neg = false;
    switch (dt) {
        case NFW_DTYPE_INT8: return (int8_t) code;
        case NFW_DTYPE_INT4: return code - 8;
        case NFW_DTYPE_NF4: return nf4[code];
        case NFW_DTYPE_FP4_E2M1: neg = code & 8; return (neg ? -1 : 1) * fp4m[code & 7];
        case NFW_DTYPE_FP8_E4M3: {
            neg = code >> 7;
            int e = (code >> 3) & 15, m = code & 7;
            if (e == 15 && m == 7) {
                is_nan = true;
                return 0;
            }
            double v = e == 0 ? std::ldexp (m, -9) : std::ldexp (1 + m / 8.0, e - 7);
            return neg ? -v : v;
        }
        case NFW_DTYPE_FP8_E5M2: {
            neg = code >> 7;
            int e = (code >> 2) & 31, m = code & 3;
            if (e == 31) {
                if (m) {
                    is_nan = true;
                    return 0;
                }
                return neg ? -INFINITY : INFINITY;
            }
            double v = e == 0 ? std::ldexp (m, -16) : std::ldexp (1 + m / 4.0, e - 15);
            return neg ? -v : v;
        }
    }
    return 0;
}
static void test_special_codes () {
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2})
            for (int G : {32, 16}) {
                const int nc = dtype_is_4bit (dt) ? 16 : 256, K = 32, nb = K / G;
                std::vector<uint16_t> sc (nb, one_scale (sf));
                int bad = 0;
                for (int code = 0; code < nc; ++code) {
                    bool nan, neg;
                    const double want = spec_decode (dt, code, nan, neg);
                    for (int lane : {0, 1, 17, 31}) {
                        auto row = const_row (dt, K, lane, (uint8_t) code);
                        float ref[32], fast[32], fast1[32];
                        quant::dequant_row (dt, row.data (), sc.data (), K, G, ref, sf);
                        simd::qk_isa_cap () = 0;
                        simd::dequant_rows_fast (dt, row.data (), sc.data (), K, G, 0, 1, fast, sf);
                        simd::qk_isa_cap () = 1;
                        simd::dequant_rows_fast (dt, row.data (), sc.data (), K, G, 0, 1, fast1, sf);
                        simd::qk_isa_cap () = 0;
                        for (const float* p : {ref, fast, fast1}) {
                            const float got = p[lane];
                            bool ok = nan ? std::isnan (got) : (std::isinf (want) ? got == (float) want : (got == (float) want && std::signbit (got) == (neg && want == 0 ? true : want < 0)));
                            if (!ok && bad++ < 4) std::printf ("  D4 %s sf=%d G=%d code=%d lane=%d got=%g(0x%08x) want=%g\n", dtype_name (dt), sf, G, code, lane, got, bits (got), want);
                        }
                        // fused GEMV / small-M GEMM, one-hot x -> y == scale * value ; NaN must propagate
                        std::vector<float> x (K, 0.f);
                        x[lane] = 1.f;
                        float y = 0.f, c2[2 * 1] = {0, 0};
                        float A2[2 * 32] = {};
                        for (int k = 0; k < K; ++k) {
                            A2[k] = x[k];
                            A2[32 + k] = x[k];
                        }
                        for (int isa : {0, 1}) {
                            if (!fused_ok ()) break; // fused kernels disabled by environment / hardware
                            simd::qk_isa_cap () = isa;
                            y = 0.f;
                            c2[0] = c2[1] = 0.f;
                            const bool r1 = simd::gemv_t_quant (x.data (), dt, row.data (), sc.data (), &y, K, 1, G, 1.f, sf);
                            const bool r2 = simd::gemm_smallm_quant (A2, 32, dt, row.data (), sc.data (), c2, 1, 2, K, 1, G, 1.f, sf);
                            CHECK (r1 && r2); // the kernels must actually have run
                            for (float got : {y, c2[0], c2[1]}) {
                                bool ok = nan ? std::isnan (got) : (std::isinf (want) ? got == (float) want : got == (float) want);
                                if (!ok && bad++ < 4) std::printf ("  D4 fused %s isa=%d code=%d lane=%d got=%g want=%g\n", dtype_name (dt), isa, code, lane, got, want);
                            }
                        }
                        simd::qk_isa_cap () = 0;
                    }
                }
                CHECKM (bad == 0, "%s sfmt=%d G=%d: %d special-code mismatches", dtype_name (dt), sf, G, bad);
            }
}

// ---------------------------------------------------------------- D5 + D3 helpers ---------------------
struct QW {
    std::vector<uint8_t> codes;
    std::vector<uint16_t> sc;
    int N, K, G;
    uint8_t dt, sf;
};
static QW make_qw (uint8_t dt, uint8_t sf, int N, int K, int G, unsigned seed, float scale = 1.f) {
    QW q;
    q.N = N;
    q.K = K;
    q.G = G;
    q.dt = dt;
    q.sf = sf;
    const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
    q.codes.assign ((size_t) (N * rb), 0);
    q.sc.assign ((size_t) (N * nb), 0); // exact sizes: ASan sees any overrun
    std::mt19937 r (seed);
    std::normal_distribution<float> d (0, scale);
    std::vector<float> w (K);
    for (int n = 0; n < N; ++n) {
        for (auto& v : w) v = d (r);
        quant::quantize_row (dt, w.data (), K, G, &q.codes[(size_t) (n * rb)], &q.sc[(size_t) (n * nb)], sf);
    }
    return q;
}
// double-precision reference y[m][n] = sum_k A[m][k] * deq(W[n][k]); also sum |a*w| for normalisation
static void ref_gemm (const QW& q, const std::vector<float>& A, int M, std::vector<double>& y, std::vector<double>& mag) {
    const int64_t rb = quant::row_bytes (q.dt, q.K), nb = quant::blocks_per_row (q.K, q.G);
    y.assign ((size_t) M * q.N, 0);
    mag.assign ((size_t) M * q.N, 0);
    std::vector<float> w (q.K);
    for (int n = 0; n < q.N; ++n) {
        quant::dequant_row (q.dt, &q.codes[(size_t) (n * rb)], &q.sc[(size_t) (n * nb)], q.K, q.G, w.data (), q.sf);
        for (int m = 0; m < M; ++m) {
            double s = 0, a = 0;
            for (int k = 0; k < q.K; ++k) {
                const double t = (double) A[(size_t) m * q.K + k] * w[k];
                s += t;
                a += std::fabs (t);
            }
            y[(size_t) m * q.N + n] = s;
            mag[(size_t) m * q.N + n] = a;
        }
    }
}
static std::vector<float> rand_a (int M, int K, unsigned seed) {
    std::mt19937 r (seed);
    std::normal_distribution<float> d (0, 1);
    std::vector<float> a ((size_t) M * K);
    for (auto& v : a) v = d (r);
    return a;
}
static bool run_fused (const QW& q, const std::vector<float>& A, int M, int isa, std::vector<float>& C) {
    C.assign ((size_t) M * q.N, 0.f);
    simd::qk_isa_cap () = isa;
    bool ran;
    if (M == 1)
        ran = simd::gemv_t_quant (A.data (), q.dt, q.codes.data (), q.sc.data (), C.data (), q.K, q.N, q.G, 1.f, q.sf);
    else
        ran = simd::gemm_smallm_quant (A.data (), q.K, q.dt, q.codes.data (), q.sc.data (), C.data (), q.N, M, q.K, q.N, q.G, 1.f, q.sf);
    simd::qk_isa_cap () = 0;
    return ran;
}

static void test_odd_groups () { // D5: bounds-checked (build with -fsanitize=address,undefined)
    int combos = 0;
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2})
            for (int G : {16, 32, 64, 48})
                for (int K : {7, 31, 33, 100})
                    for (int M : {1, 2, 5}) {
                        QW q = make_qw (dt, sf, 5, K, G, 11 + K);
                        auto A = rand_a (M, K, 3);
                        CHECK (simd::qk_supported (dt, G, K) == fused_ok ()); // supported exactly when the fused kernels are available
                        std::vector<double> ref, mag;
                        ref_gemm (q, A, M, ref, mag);
                        for (int isa : {0, 1}) {
                            if (!fused_ok ()) break;
                            std::vector<float> C;
                            CHECK (run_fused (q, A, M, isa, C));
                            for (size_t i = 0; i < C.size (); ++i) {
                                const double err = std::fabs (C[i] - ref[i]) / std::max (mag[i], 1e-30);
                                CHECKM (err < 5e-6, "%s sf=%d G=%d K=%d M=%d isa=%d err=%.3g", dtype_name (dt), sf, G, K, M, isa, err);
                            }
                        }
                        // dequant path equals scalar dequant bit-for-bit
                        std::vector<float> a (5 * (size_t) K), b (5 * (size_t) K);
                        quant::dequant_rows (dt, q.codes.data (), q.sc.data (), K, G, 0, 5, a.data (), sf);
                        simd::dequant_rows_fast (dt, q.codes.data (), q.sc.data (), K, G, 0, 5, b.data (), sf);
                        bool same = true;
                        for (size_t i = 0; i < a.size (); ++i) same &= bits (a[i]) == bits (b[i]);
                        CHECKM (same, "dequant_rows_fast != scalar for %s sf=%d G=%d K=%d", dtype_name (dt), sf, G, K);
                        ++combos;
                    }
    std::printf ("  D5: %d (dtype,sfmt,G,K,M) combinations checked\n", combos);
    CHECK (!simd::qk_supported (NFW_DTYPE_INT8, 12, 64)); // G % 8 != 0 still uses the portable path
}

// XML Phase 1: scalar / SIMD agreement for K = 1..40 (K=1000 is covered by the D3 sweep). Exact-size buffers for ASan.
static void test_k_sweep () {
    int combos = 0;
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2})
            for (int G : {32, 16})
                for (int K = 1; K <= 40; ++K)
                    for (int M : {1, 3}) {
                        QW q = make_qw (dt, sf, 7, K, G, 900 + K);
                        auto A = rand_a (M, K, 5 + K);
                        std::vector<double> ref, mag;
                        ref_gemm (q, A, M, ref, mag);
                        for (int isa : {0, 1}) {
                            if (!fused_ok ()) break;
                            std::vector<float> C;
                            CHECK (run_fused (q, A, M, isa, C));
                            for (size_t i = 0; i < C.size (); ++i) {
                                const double err = std::fabs (C[i] - ref[i]) / std::max (mag[i], 1e-30);
                                CHECKM (err < 5e-6, "%s sf=%d G=%d K=%d M=%d isa=%d err=%.3g", dtype_name (dt), sf, G, K, M, isa, err);
                            }
                        }
                        std::vector<float> a (7 * (size_t) K), b (7 * (size_t) K);
                        quant::dequant_rows (dt, q.codes.data (), q.sc.data (), K, G, 0, 7, a.data (), sf);
                        simd::dequant_rows_fast (dt, q.codes.data (), q.sc.data (), K, G, 0, 7, b.data (), sf);
                        bool same = true;
                        for (size_t i = 0; i < a.size (); ++i) same &= bits (a[i]) == bits (b[i]);
                        CHECKM (same, "dequant_rows_fast != scalar for %s sf=%d G=%d K=%d", dtype_name (dt), sf, G, K);
                        ++combos;
                    }
    std::printf ("  K=1..40: %d (dtype,sfmt,G,K,M) combinations checked\n", combos);
}

static long ulp_gap (float a, float b) {
    int32_t x = (int32_t) bits (a), y = (int32_t) bits (b);
    if (x < 0) x = INT32_MIN - x;
    if (y < 0) y = INT32_MIN - y;
    return std::labs ((long) x - y);
}
static void test_path_tolerances () { // D3
    const int Ks[] = {1, 31, 32, 33, 1000, 4096}, Ms[] = {1, 2, 8, 9, 64};
    long worst_ulp = 0;
    double worst_err = 0;
    int avx_bitwise = 0, avx_total = 0, gemv_smallm_same = 0, gemv_smallm_tot = 0;
    for (uint8_t dt : kQ) {
        double fmt_worst = 0;
        long fmt_ulp = 0;
        for (int K : Ks)
            for (int M : Ms) {
                QW q = make_qw (dt, SFMT_F16, 16, K, 32, 100 + K);
                auto A = rand_a (M, K, 9);
                std::vector<double> ref, mag;
                ref_gemm (q, A, M, ref, mag);
                std::vector<float> p2, p1, pd ((size_t) M * 16), ps ((size_t) M * 16);
                // paths: avx2 fused (M<=8) / avx1 fused (M<=8); "dequant+dot" is the M>8 production strategy; scalar = NF_QGEMM=off arithmetic
                std::vector<float> w ((size_t) 16 * K);
                simd::dequant_rows_fast (dt, q.codes.data (), q.sc.data (), K, 32, 0, 16, w.data (), 0);
                std::vector<float> w0 ((size_t) 16 * K);
                quant::dequant_rows (dt, q.codes.data (), q.sc.data (), K, 32, 0, 16, w0.data (), 0);
                for (int m = 0; m < M; ++m)
                    for (int n = 0; n < 16; ++n) {
                        pd[(size_t) m * 16 + n] = simd::dot_f32 (&A[(size_t) m * K], &w[(size_t) n * K], K);
                        float s = 0.f;
                        for (int k = 0; k < K; ++k) s += A[(size_t) m * K + k] * w0[(size_t) n * K + k];
                        ps[(size_t) m * 16 + n] = s;
                    }
                std::vector<std::vector<float>*> paths = {&pd, &ps};
                const bool fused = fused_ok () && M <= 8;
                if (fused) {
                    CHECK (run_fused (q, A, M, 0, p2));
                    CHECK (run_fused (q, A, M, 1, p1));
                    paths.push_back (&p2);
                    paths.push_back (&p1);
                }
                // tolerance: normalised error vs double reference.  fp32 dot with 8-lane partial sums: <= (K/8 + 6) * 2^-24 * sum|a w|, x2 margin
                for (auto* p : paths)
                    for (size_t i = 0; i < p->size (); ++i) {
                        const double tol = 2.0 * (K / 8.0 + 6.0) * std::ldexp (1.0, -24);
                        const double err = std::fabs ((*p)[i] - ref[i]) / std::max (mag[i], 1e-30);
                        fmt_worst = std::max (fmt_worst, err);
                        CHECKM (err <= tol, "%s K=%d M=%d err=%.3g tol=%.3g", dtype_name (dt), K, M, err, tol);
                    }
                for (size_t a = 0; a < paths.size (); ++a)
                    for (size_t b = a + 1; b < paths.size (); ++b)
                        for (size_t i = 0; i < paths[a]->size (); ++i) {
                            const double d = std::fabs ((*paths[a])[i] - (*paths[b])[i]) / std::max (mag[i], 1e-30);
                            CHECK (d <= 4.0 * (K / 8.0 + 6.0) * std::ldexp (1.0, -24));
                            if (std::fabs (ref[i]) > 0.25 * mag[i]) fmt_ulp = std::max (fmt_ulp, ulp_gap ((*paths[a])[i], (*paths[b])[i])); // ULP only meaningful w/o cancellation
                        }
                if (fused) {
                    for (size_t i = 0; i < p2.size (); ++i) {
                        ++avx_total;
                        avx_bitwise += bits (p1[i]) == bits (p2[i]);
                    }
                }
                if (fused && M == 1 && K >= 32) {
                    QW q2 = q;
                    std::vector<float> g, s2;
                    auto A1 = A;
                    run_fused (q2, A1, 1, 0, g);
                    std::vector<float> A2 (A1);
                    A2.insert (A2.end (), A1.begin (), A1.end ());
                    run_fused (q2, A2, 2, 0, s2);
                    for (int n = 0; n < 16; ++n) {
                        ++gemv_smallm_tot;
                        gemv_smallm_same += bits (g[n]) == bits (s2[n]);
                    }
                }
            }
        std::printf ("  D3 %-9s worst normalised error %.2e   worst ULP gap (non-cancelling outputs) %ld\n", dtype_name (dt), fmt_worst, fmt_ulp);
        worst_err = std::max (worst_err, fmt_worst);
        worst_ulp = std::max (worst_ulp, fmt_ulp);
    }
    std::printf ("  D3 summary: worst normalised err %.2e, worst ULP gap %ld | avx1==avx2 bitwise: %d/%d outputs | gemv==smallm(M=2) bitwise: %d/%d\n",
                 worst_err, worst_ulp, avx_bitwise, avx_total, gemv_smallm_same, gemv_smallm_tot);
}

// ---------------------------------------------------------------- D6: software f16 -------------------
static void test_f16_software (bool exhaustive) {
    std::vector<uint16_t> in (65536);
    std::vector<float> hw (65536);
    for (int i = 0; i < 65536; ++i) in[i] = (uint16_t) i;
    simd::convert_f16_to_f32_f16c (in.data (), hw.data (), 65536);
    int bad = 0;
    for (int i = 0; i < 65536; ++i) bad += bits (simd::half_to_float_sw ((uint16_t) i)) != bits (hw[i]);
    CHECKM (bad == 0, "f16->f32 software vs hardware: %d/65536 differ", bad);
    // f32 -> f16: all f16-representable values + midpoints (+-1 ulp) + random patterns (all 2^32 with --exhaustive)
    std::vector<float> f;
    for (int i = 0; i < 65536; ++i) {
        float v = hw[i];
        if (!std::isnan (v)) {
            f.push_back (v);
            f.push_back (std::nextafter (v, 1e30f));
            f.push_back (std::nextafter (v, -1e30f));
        }
    }
    for (int i = 0; i + 1 < 65536; ++i) {
        float a = hw[i], b = hw[i + 1];
        if (std::isfinite (a) && std::isfinite (b)) {
            float m = (float) (((double) a + b) * 0.5);
            f.push_back (m);
            f.push_back (std::nextafter (m, 1e30f));
            f.push_back (std::nextafter (m, -1e30f));
        }
    }
    std::mt19937 r (1);
    for (int i = 0; i < (1 << 24); ++i) {
        uint32_t u = r ();
        float v;
        std::memcpy (&v, &u, 4);
        f.push_back (v);
    }
    auto sweep = [&] (const float* src, size_t n) { int b = 0; std::vector<uint16_t> o(n);
        simd::convert_f32_to_f16_f16c(src, o.data(), (int64_t)n);
        for (size_t i = 0; i < n; ++i) b += o[i] != simd::float_to_half_sw(src[i]); return b; };
    f.resize (f.size () & ~(size_t) 7);
    int b2 = sweep (f.data (), f.size ());
    CHECKM (b2 == 0, "f32->f16 software vs hardware: %d/%zu differ", b2, f.size ());
    if (exhaustive) {
        int64_t b3 = 0;
        std::vector<float> blk (1 << 20);
        for (uint64_t base = 0; base < (1ull << 32); base += blk.size ()) {
            for (size_t i = 0; i < blk.size (); ++i) {
                uint32_t u = (uint32_t) (base + i);
                std::memcpy (&blk[i], &u, 4);
            }
            b3 += sweep (blk.data (), blk.size ());
        }
        CHECKM (b3 == 0, "exhaustive f32->f16: %lld differ", (long long) b3);
    }
    std::printf ("  D6: %zu f32 inputs + 65536 f16 inputs compared (software == F16C, bit-exact incl. NaN)%s\n", f.size (), exhaustive ? " [exhaustive]" : "");
}

// ---------------------------------------------------------------- dispatch config (Phase 3) -----------
template <class F>
static std::string thrown (F f) {
    try {
        f ();
    }
    catch (const std::exception& e) {
        return e.what ();
    }
    return "";
}
static void test_dispatch_config () {
    using simd::parse_qgemm_env;
    auto c = parse_qgemm_env (nullptr, nullptr, nullptr, 2);
    CHECK (c.fused_on && c.max_m == 8 && c.isa_force == -1);
    c = parse_qgemm_env ("off", "64", "avx1", 2);
    CHECK (!c.fused_on && c.max_m == 64 && c.isa_force == 1);
    c = parse_qgemm_env ("auto", "1", "auto", 0);
    CHECK (c.fused_on && c.max_m == 1 && c.isa_force == -1);
    c = parse_qgemm_env ("on", "4096", "off", 0);
    CHECK (c.isa_force == 0 && c.max_m == 4096);
    CHECK (parse_qgemm_env ("", "", "", 1).max_m == 8); // empty == unset
    auto e1 = thrown ([] { parse_qgemm_env ("maybe", nullptr, nullptr, 2); });
    CHECK (e1.find ("NF_QGEMM") != std::string::npos && e1.find ("on | off") != std::string::npos);
    auto e2 = thrown ([] { parse_qgemm_env (nullptr, "abc", nullptr, 2); });
    CHECK (e2.find ("NF_QGEMM_MAX_M") != std::string::npos);
    auto e3 = thrown ([] { parse_qgemm_env (nullptr, "0", nullptr, 2); });
    CHECK (!e3.empty ());
    auto e4 = thrown ([] { parse_qgemm_env (nullptr, "8x", nullptr, 2); });
    CHECK (!e4.empty ());
    auto e5 = thrown ([] { parse_qgemm_env (nullptr, "5000", nullptr, 2); });
    CHECK (!e5.empty ());
    auto e6 = thrown ([] { parse_qgemm_env (nullptr, nullptr, "avx512", 2); });
    CHECK (e6.find ("NF_QK_ISA") != std::string::npos);
    auto e7 = thrown ([] { parse_qgemm_env (nullptr, nullptr, "avx2", 1); });
    CHECK (e7.find ("only supports kernel set avx1") != std::string::npos);
    auto e8 = thrown ([] { parse_qgemm_env (nullptr, nullptr, "avx1", 0); });
    CHECK (e8.find ("none") != std::string::npos);
    CHECK (thrown ([] { parse_qgemm_env (nullptr, nullptr, "off", 0); }).empty ()); // 'off' is always allowed
    // the chooser: M threshold + shape support (uses the live environment config)
    const auto& cfg = simd::qgemm_config ();
    if (cfg.fused_on && simd::qk_isa () > 0) {
        CHECK (simd::qgemm_choose (NFW_DTYPE_INT8, 32, 64, 1) == simd::QPath::Fused);
        CHECK (simd::qgemm_choose (NFW_DTYPE_INT8, 32, 64, cfg.max_m + 1) == simd::QPath::DequantGemm);
        CHECK (simd::qgemm_choose (NFW_DTYPE_INT8, 12, 64, 1) == simd::QPath::DequantGemm); // G % 8 != 0
    }
    else
        CHECK (simd::qgemm_choose (NFW_DTYPE_INT8, 32, 64, 1) == simd::QPath::DequantGemm);
}

// GPU backends get weights via Tensor::to_f32(); it and row_slice must carry the scale format.
static void test_tensor_sfmt () {
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2}) {
            const int N = 6, K = 70, G = 16;
            QW q = make_qw (dt, sf, N, K, G, 5, 1e-6f); // tiny weights: wrong scale format would be obvious
            const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
            std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) (quant::payload_bytes (dt, (int64_t) N * K, K, G) + 1) / 2](), std::default_delete<uint16_t[]> ());
            uint8_t* codes = reinterpret_cast<uint8_t*> (buf.get ());
            uint16_t* sc = reinterpret_cast<uint16_t*> (codes + quant::code_bytes (dt, N, K));
            std::memcpy (codes, q.codes.data (), q.codes.size ());
            std::memcpy (sc, q.sc.data (), q.sc.size () * 2);
            Tensor W = Tensor::from_quant_ptr (dt, G, codes, sc, Shape{N, K}, buf, sf);
            Tensor f = W.to_f32 ();
            std::vector<float> ref ((size_t) N * K);
            quant::dequant_rows (dt, q.codes.data (), q.sc.data (), K, G, 0, N, ref.data (), sf);
            bool same = true;
            for (size_t i = 0; i < ref.size (); ++i) same &= bits (f.data_ptr ()[i]) == bits (ref[i]);
            CHECKM (same, "to_f32 != reference for %s sf=%d", dtype_name (dt), sf);
            Tensor R = W.row_slice (2, 3);
            CHECK (R.qsfmt == sf && R.is_quant ()); // slice keeps the scale format
            Tensor rf = R.to_f32 ();
            bool same2 = true;
            for (int i = 0; i < 3 * K; ++i) same2 &= bits (rf.data_ptr ()[i]) == bits (ref[(size_t) 2 * K + i]);
            CHECKM (same2, "row_slice.to_f32 mismatch for %s sf=%d", dtype_name (dt), sf);
            // f16 scales at this magnitude flush to zero (documented D2 limitation); pow2 must not
            if (sf == SFMT_POW2) {
                bool nz = false;
                for (int i = 0; i < N * K; ++i) nz |= f.data_ptr ()[i] != 0.f;
                CHECK (nz);
            }
        }
}

// ---------------------------------------------------------------- D7: env overrides via gemm_quant_t --
static int gemm_mode () {
    int bad = 0, n = 0;
    double worst = 0;
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2})
            for (int G : {32, 48})
                for (int K : {31, 100, 1000})
                    for (int M : {1, 2, 8, 9, 33}) {
                        const int N = 70;
                        QW q = make_qw (dt, sf, N, K, G, 7 + K);
                        const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
                        std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) (quant::payload_bytes (dt, (int64_t) N * K, K, G) + 1) / 2](), std::default_delete<uint16_t[]> ());
                        uint8_t* codes = reinterpret_cast<uint8_t*> (buf.get ());
                        uint16_t* scales = reinterpret_cast<uint16_t*> (codes + quant::code_bytes (dt, N, K));
                        std::memcpy (codes, q.codes.data (), q.codes.size ());
                        std::memcpy (scales, q.sc.data (), q.sc.size () * 2);
                        (void) rb;
                        (void) nb;
                        Tensor W = Tensor::from_quant_ptr (dt, G, codes, scales, Shape{N, K}, buf, sf);
                        auto Av = rand_a (M, K, 21);
                        Tensor A = Tensor::uninit (Shape{M, K});
                        std::memcpy (A.data_ptr (), Av.data (), Av.size () * 4);
                        Tensor C = Tensor::uninit (Shape{M, N});
                        ops::gemm_quant_t (A, W, C);
                        std::vector<double> ref, mag;
                        ref_gemm (q, Av, M, ref, mag);
                        for (int i = 0; i < M * N; ++i) {
                            const double e = std::fabs (C.data_ptr ()[i] - ref[i]) / std::max (mag[i], 1e-30);
                            worst = std::max (worst, e);
                            bad += e > 2.0 * (K / 8.0 + 6.0) * std::ldexp (1.0, -24);
                        }
                        ++n;
                    }
    std::printf ("gemm_quant_t: %d configs, worst normalised error %.3e, %d outputs out of tolerance  [NF_QGEMM=%s NF_QK_ISA=%s NF_F16C=%s NF_QGEMM_MAX_M=%s]\n", n, worst, bad,
                 std::getenv ("NF_QGEMM") ? std::getenv ("NF_QGEMM") : "-", std::getenv ("NF_QK_ISA") ? std::getenv ("NF_QK_ISA") : "-",
                 std::getenv ("NF_F16C") ? std::getenv ("NF_F16C") : "-", std::getenv ("NF_QGEMM_MAX_M") ? std::getenv ("NF_QGEMM_MAX_M") : "-");
    return bad ? 1 : 0;
}

static int quant_mode (char** a) { // quant dt sfmt legacy in.f32 N K G out.bin
    const uint8_t dt = (uint8_t) std::atoi (a[0]), sf = (uint8_t) std::atoi (a[1]);
    const bool legacy = std::atoi (a[2]) != 0;
    const int N = std::atoi (a[4]), K = std::atoi (a[5]), G = std::atoi (a[6]);
    std::vector<float> x ((size_t) N * K);
    {
        std::ifstream f (a[3], std::ios::binary);
        f.read ((char*) x.data (), (std::streamsize) x.size () * 4);
        if (!f) return 2;
    }
    const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
    std::vector<uint8_t> codes ((size_t) quant::code_bytes (dt, N, K), 0);
    std::vector<uint16_t> sc ((size_t) (N * nb));
    for (int n = 0; n < N; ++n) quant::quantize_row (dt, &x[(size_t) n * K], K, G, &codes[(size_t) (n * rb)], &sc[(size_t) (n * nb)], sf, legacy);
    std::ofstream o (a[7], std::ios::binary);
    o.write ((char*) codes.data (), (std::streamsize) codes.size ());
    o.write ((char*) sc.data (), (std::streamsize) sc.size () * 2);
    return 0;
}

int real_main (int argc, char** argv) {
    if (argc >= 9 && !std::strcmp (argv[1], "quant")) return quant_mode (argv + 2);
    if (argc >= 2 && !std::strcmp (argv[1], "gemm")) return gemm_mode ();
    const bool exh = argc >= 2 && !std::strcmp (argv[1], "--exhaustive");
    std::printf ("kernel set: hardware %d, in use %d  (2 = AVX2+FMA+F16C, 1 = AVX1+F16C, 0 = none)%s\n", simd::qk_isa_hw (), simd::qk_isa (),
                 simd::qk_isa_hw () == 1 ? "  <-- AVX1-only hardware: the D3 avx2-vs-avx1 comparison degenerates to avx1-vs-avx1 here" : "");
    std::printf ("[D1] ties / signed zero\n");
    test_ties ();
    std::printf ("[D2] scale range\n");
    test_scale_range ();
    std::printf ("[D4] special codes\n");
    test_special_codes ();
    std::printf ("[D5] odd groups / small K\n");
    test_odd_groups ();
    std::printf ("[K1-40] scalar/SIMD agreement sweep\n");
    test_k_sweep ();
    std::printf ("[D3] path tolerances\n");
    test_path_tolerances ();
    std::printf ("[D6] software f16\n");
    test_f16_software (exh);
    std::printf ("[P3] dispatch config\n");
    test_dispatch_config ();
    std::printf ("[GPU-path] Tensor::to_f32 / row_slice scale format\n");
    test_tensor_sfmt ();
    std::printf ("test_qformat: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}

int main (int argc, char** argv) {
    try {
        return real_main (argc, argv);
    }
    catch (const std::exception& e) {
        std::fprintf (stderr, "error: %s\n", e.what ());
        return 3;
    }
}

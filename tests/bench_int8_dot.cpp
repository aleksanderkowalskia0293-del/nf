// Experiment: int8 weights x int8 activations with INTEGER dot products, versus the current fused float kernel, on the same machine.
// Kernels: SSSE3 (sign/maddubs/madd, 128-bit), AVX2 (same, 256-bit), AVX-VNNI (vpdpbusd, VEX) and AVX512-VNNI+VL (vpdpbusd, EVEX, 256-bit).
// The AVX2 / VNNI kernels are compiled with per-function target attributes (gcc / clang / icx / clang-cl; MSVC needs none) and run only if the
// CPU and OS report support at run time (CPUID + XGETBV); unsupported ones are listed as "n/a". -DNF_NO_VNNI drops the VNNI kernels if the
// compiler lacks the intrinsics (needs gcc >= 11 / clang >= 12 / recent icx). Activations are quantised per 32-block (q8, scale per block).
// Not used by the engine. Shows the speed gain AND the accuracy cost of integer arithmetic (activation quantisation, not saturation).
//   bench_int8_dot            smoke (N=K=512)      bench_int8_dot --full   (N=K=4096, min of 15 runs, single thread)
//   bench_int8_dot --full --threads 4     both kernels split over output columns across T threads (what the engine does)
#include "quant_gemm.hpp"
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <random>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#  include <intrin.h>
#endif
using namespace nf;

static void quant_act (const float* A, int M, int K, std::vector<int8_t>& q, std::vector<float>& sc) {
    const int nb = K / 32;
    q.assign ((size_t) M * K, 0);
    sc.assign ((size_t) M * nb, 0);
    for (int m = 0; m < M; ++m)
        for (int b = 0; b < nb; ++b) {
            const float* a = A + (size_t) m * K + b * 32;
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max (amax, std::fabs (a[i]));
            const float s = amax > 0 ? amax / 127.f : 1.f, inv = 1.f / s;
            sc[(size_t) m * nb + b] = s;
            for (int i = 0; i < 32; ++i) q[(size_t) m * K + b * 32 + i] = (int8_t) std::max (-127.f, std::min (127.f, std::nearbyint (a[i] * inv)));
        }
}
// |w| (u8, <= 127) x sign(w)*a (s8) -> pairwise s16 sums <= 2*127*127 = 32258 < 32767: maddubs cannot saturate (needs symmetric -127..127 data).
static void gemm_i8 (const int8_t* W, const uint16_t* ws, const int8_t* Aq, const float* as, float* C, int M, int K, int N, int ldc) {
    const int nb = K / 32;
    const __m128i ones = _mm_set1_epi16 (1);
    for (int n = 0; n < N; ++n) {
        const int8_t* w = W + (size_t) n * K;
        const uint16_t* s = ws + (size_t) n * nb;
        __m128 acc[8];
        for (int m = 0; m < M; ++m) acc[m] = _mm_setzero_ps ();
        for (int b = 0; b < nb; ++b) {
            const __m128i w0 = _mm_loadu_si128 ((const __m128i*) (w + b * 32)), w1 = _mm_loadu_si128 ((const __m128i*) (w + b * 32 + 16));
            const __m128i aw0 = _mm_sign_epi8 (w0, w0), aw1 = _mm_sign_epi8 (w1, w1); // |w|, reused for every activation row
            const float sw = simd::half_to_float_sw (s[b]);
            for (int m = 0; m < M; ++m) {
                const int8_t* a = Aq + (size_t) m * K + b * 32;
                const __m128i a0 = _mm_sign_epi8 (_mm_loadu_si128 ((const __m128i*) a), w0), a1 = _mm_sign_epi8 (_mm_loadu_si128 ((const __m128i*) (a + 16)), w1);
                const __m128i p = _mm_add_epi32 (_mm_madd_epi16 (_mm_maddubs_epi16 (aw0, a0), ones), _mm_madd_epi16 (_mm_maddubs_epi16 (aw1, a1), ones));
                acc[m] = _mm_add_ps (acc[m], _mm_mul_ps (_mm_cvtepi32_ps (p), _mm_set1_ps (sw * as[(size_t) m * nb + b])));
            }
        }
        for (int m = 0; m < M; ++m) {
            __m128 h = _mm_hadd_ps (acc[m], acc[m]);
            h = _mm_hadd_ps (h, h);
            C[(size_t) m * ldc + n] = _mm_cvtss_f32 (h);
        }
    }
}

// ---- runtime feature detection -------------------------------------------------------------------------------------------------------
static void cpuid2 (unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER)
    int x[4];
    __cpuidex (x, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __asm__ volatile ("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(sub));
#endif
}
static unsigned long long xcr0 () {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv (0); // clang / clang-cl / icx: _xgetbv needs a target attribute, so use inline asm instead
#else
    unsigned eax, edx;
    __asm__ volatile ("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((unsigned long long) edx << 32) | eax;
#endif
}
struct Feat {
    bool avx2 = false, avxvnni = false, avx512vnni = false;
};
static Feat detect () {
    Feat f;
    unsigned r[4], mx[4];
    cpuid2 (0, 0, mx);
    if (mx[0] < 7) return f;
    cpuid2 (1, 0, r);
    const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!osxsave || !avx) return f;
    const unsigned long long x = xcr0 ();
    const bool ymm = (x & 6) == 6, zmm = (x & 0xE6) == 0xE6;
    unsigned s0[4], s1[4] = {0, 0, 0, 0};
    cpuid2 (7, 0, s0);
    if (s0[0] >= 1) cpuid2 (7, 1, s1);
    f.avx2 = ymm && ((s0[1] >> 5) & 1);
    f.avxvnni = ymm && ((s1[0] >> 4) & 1);
    f.avx512vnni = zmm && ((s0[1] >> 16) & 1) && ((s0[1] >> 31) & 1) && ((s0[2] >> 11) & 1); // AVX512F + AVX512VL + AVX512_VNNI
    return f;
}

// ---- 256-bit kernels: one 32-weight block per step. |w| (u8) x sign(w)*a (s8) as above; DOT(aw, a) returns 8 int32 partial sums. -------------
#if defined(__GNUC__) || defined(__clang__)
#  define NF_TGT(x) __attribute__ ((target (x)))
#else
#  define NF_TGT(x)
#endif
#define NF_DEFINE_GEMM_I8_256(NAME, TGT, DOT)                                                                                           \
    NF_TGT (TGT)                                                                                                                        \
    static void NAME (const int8_t* W, const uint16_t* ws, const int8_t* Aq, const float* as, float* C, int M, int K, int N, int ldc) { \
        const int nb = K / 32;                                                                                                          \
        const __m256i ones = _mm256_set1_epi16 (1), zero = _mm256_setzero_si256 ();                                                     \
        (void) ones;                                                                                                                    \
        (void) zero;                                                                                                                    \
        for (int n = 0; n < N; ++n) {                                                                                                   \
            const int8_t* w = W + (size_t) n * K;                                                                                       \
            const uint16_t* s = ws + (size_t) n * nb;                                                                                   \
            __m256 acc[8];                                                                                                              \
            for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps ();                                                                  \
            for (int b = 0; b < nb; ++b) {                                                                                              \
                const __m256i w0 = _mm256_loadu_si256 ((const __m256i*) (w + b * 32));                                                  \
                const __m256i aw = _mm256_sign_epi8 (w0, w0);                                                                           \
                const float sw = simd::half_to_float_sw (s[b]);                                                                         \
                for (int m = 0; m < M; ++m) {                                                                                           \
                    const __m256i a = _mm256_sign_epi8 (_mm256_loadu_si256 ((const __m256i*) (Aq + (size_t) m * K + b * 32)), w0);      \
                    const __m256i p = DOT (aw, a);                                                                                      \
                    acc[m] = _mm256_fmadd_ps (_mm256_cvtepi32_ps (p), _mm256_set1_ps (sw * as[(size_t) m * nb + b]), acc[m]);           \
                }                                                                                                                       \
            }                                                                                                                           \
            for (int m = 0; m < M; ++m) {                                                                                               \
                __m128 h = _mm_add_ps (_mm256_castps256_ps128 (acc[m]), _mm256_extractf128_ps (acc[m], 1));                             \
                h = _mm_hadd_ps (h, h);                                                                                                 \
                h = _mm_hadd_ps (h, h);                                                                                                 \
                C[(size_t) m * ldc + n] = _mm_cvtss_f32 (h);                                                                            \
            }                                                                                                                           \
        }                                                                                                                               \
    }
#define NF_DOT_AVX2(aw, a) _mm256_madd_epi16 (_mm256_maddubs_epi16 ((aw), (a)), ones)
NF_DEFINE_GEMM_I8_256 (gemm_i8_avx2, "avx2,fma", NF_DOT_AVX2)
#ifndef NF_NO_VNNI
#  define NF_DOT_AVXVNNI(aw, a) _mm256_dpbusd_avx_epi32 (zero, (aw), (a))
#  define NF_DOT_AVX512VNNI(aw, a) _mm256_dpbusd_epi32 (zero, (aw), (a))
NF_DEFINE_GEMM_I8_256 (gemm_i8_avxvnni, "avx2,fma,avxvnni", NF_DOT_AVXVNNI)
NF_DEFINE_GEMM_I8_256 (gemm_i8_avx512vnni, "avx2,fma,avx512f,avx512vl,avx512vnni", NF_DOT_AVX512VNNI)
#endif
int main (int argc, char** argv) {
    bool full = false;
    int T = 1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp (argv[i], "--full"))
            full = true;
        else if (!std::strcmp (argv[i], "--threads") && i + 1 < argc)
            T = std::max (1, std::atoi (argv[++i]));
    }
    const int N = full ? 4096 : 512, K = full ? 4096 : 512, G = 32, reps = full ? 15 : 3;
    std::mt19937 r (1);
    std::normal_distribution<float> nd (0, 1);
    const int64_t rb = K, nb = K / G;
    std::vector<uint8_t> codes ((size_t) N * rb);
    std::vector<uint16_t> sc ((size_t) N * nb);
    std::vector<float> w (K);
    for (int n = 0; n < N; ++n) {
        for (auto& v : w) v = nd (r);
        quant::quantize_row (NFW_DTYPE_INT8, w.data (), K, G, &codes[(size_t) n * rb], &sc[(size_t) n * nb]);
    }
    const Feat feat = detect ();
    std::printf ("### int8 weights x int8 activations (integer dot products) vs current fused float kernel\n");
    std::printf ("* CPU features (runtime): AVX2=%d AVX-VNNI=%d AVX512-VNNI(+VL)=%d\n", (int) feat.avx2, (int) feat.avxvnni, (int) feat.avx512vnni);
    std::printf ("* N=K=%d, group 32, %d thread(s), min of %d runs; kernel set in use: %d (2 = AVX2+FMA, 1 = AVX1, 0 = none)\n\n", N, T, reps, simd::qk_isa ());
    std::printf ("| M | kernel | ms | speedup vs float fused | norm. error |\n|---|---|---|---|---|\n");
    for (int M : {1, 2, 8}) {
        std::vector<float> A ((size_t) M * K);
        for (auto& v : A) v = nd (r);
        std::vector<int8_t> aq;
        std::vector<float> as;
        quant_act (A.data (), M, K, aq, as);
        std::vector<float> Cf ((size_t) M * N), Ci ((size_t) M * N);
        auto bench = [&] (auto fn) { double best = 1e9; for (int i = 0; i < reps; ++i) { auto t0 = std::chrono::steady_clock::now(); fn(); best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); } return best; };
        std::atomic<bool> fused_ran (true);
        // split the N output columns over T threads (each chunk is a contiguous slice of weight rows)
        auto par = [&] (auto fn) {
            if (T == 1) {
                fn (0, N);
                return;
            }
            std::vector<std::thread> th;
            const int chunk = (N + T - 1) / T;
            for (int t = 0; t < T; ++t) {
                const int n0 = t * chunk, n1 = std::min (N, n0 + chunk);
                if (n0 < n1) th.emplace_back ([&fn, n0, n1] { fn (n0, n1); });
            }
            for (auto& x : th) x.join ();
        };
        const double tf = bench ([&] {
            std::fill (Cf.begin (), Cf.end (), 0.f);
            par ([&] (int n0, int n1) {
                const uint8_t* c = codes.data () + (size_t) n0 * rb;
                const uint16_t* sc0 = sc.data () + (size_t) n0 * nb;
                const int nn = n1 - n0;
                const bool ok = (M == 1) ? simd::gemv_t_quant (A.data (), NFW_DTYPE_INT8, c, sc0, Cf.data () + n0, K, nn, G, 1.f)
                                         : simd::gemm_smallm_quant (A.data (), K, NFW_DTYPE_INT8, c, sc0, Cf.data () + n0, N, M, K, nn, G, 1.f);
                if (!ok) fused_ran = false;
            });
        });
        struct Kern {
            const char* name;
            bool ok;
            void (*fn) (const int8_t*, const uint16_t*, const int8_t*, const float*, float*, int, int, int, int);
        };
        const Kern kerns[] = {
            {"int8 dot SSSE3 (128-bit)", true, gemm_i8},
            {"int8 dot AVX2 (256-bit)", feat.avx2, gemm_i8_avx2},
#ifndef NF_NO_VNNI
            {"int8 dot AVX-VNNI", feat.avx2 && feat.avxvnni, gemm_i8_avxvnni},
            {"int8 dot AVX512-VNNI+VL", feat.avx2 && feat.avx512vnni, gemm_i8_avx512vnni},
#endif
        };
        // normalised error vs a double reference (exact activations), first 256 output columns
        auto err_of = [&] (const std::vector<float>& C) {
            double e = 0;
            std::vector<float> wd (K);
            for (int n = 0; n < std::min (N, 256); ++n) {
                quant::dequant_row (NFW_DTYPE_INT8, &codes[(size_t) n * rb], &sc[(size_t) n * nb], K, G, wd.data ());
                for (int m = 0; m < M; ++m) {
                    double sdot = 0, a = 0;
                    for (int k = 0; k < K; ++k) {
                        const double t = (double) A[(size_t) m * K + k] * wd[k];
                        sdot += t;
                        a += std::fabs (t);
                    }
                    e = std::max (e, std::fabs (C[(size_t) m * N + n] - sdot) / a);
                }
            }
            return e;
        };
        if (!fused_ran)
            std::printf ("| %d | float fused | (unavailable) | - | - |\n", M);
        else
            std::printf ("| %d | float fused | %.3f | 1.00x | %.2e |\n", M, tf, err_of (Cf));
        for (const Kern& kn : kerns) {
            if (!kn.ok) {
                std::printf ("| %d | %s | n/a (CPU/OS) | - | - |\n", M, kn.name);
                continue;
            }
            const double ti = bench ([&] {
                par ([&] (int n0, int n1) { kn.fn ((const int8_t*) codes.data () + (size_t) n0 * rb, sc.data () + (size_t) n0 * nb, aq.data (), as.data (), Ci.data () + n0, M, K, n1 - n0, N); });
            });
            std::printf ("| %d | %s | %.3f | %.2fx | %.2e |\n", M, kn.name, ti, fused_ran ? tf / ti : 0.0, err_of (Ci));
        }
    }
    return 0;
}

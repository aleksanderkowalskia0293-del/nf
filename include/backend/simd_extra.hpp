#pragma once
// =============================================================================
// NanoForge — extra SIMD kernels (generated from one template for AVX2+FMA and
// AVX1; see the two variants below).
//
//   dot_f32 / axpy_f32      vectorised dot product / axpy with 4 accumulators —
//                           the attention inner loops used strict-FP scalar
//                           reductions that the compiler cannot vectorise.
//   gemm_blocked_t          prefill GEMM on weights in model layout, no packing.
//   exp_sub_sum_f32 & co.   vector exp (AVX2) for softmax / SiLU / GELU.
//
// Everything is runtime-dispatched via cpu_features(), same as simd_gemm.hpp.
// =============================================================================
#include "simd_gemm.hpp"
#include "f16c.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#  define NF_TARGET_AVX1_ONLY __attribute__ ((target ("avx")))
#else
#  define NF_TARGET_AVX1_ONLY
#endif

namespace nf {
namespace simd {

#if NF_X86
#  define NF_FMA(a, b, c) _mm256_fmadd_ps ((a), (b), (c))

// ---------------------------------------------------------------- avx2
NF_TARGET_AVX2_FMA
inline float hsum256_avx2 (__m256 v) {
    __m128 lo = _mm256_castps256_ps128 (v);
    __m128 hi = _mm256_extractf128_ps (v, 1);
    __m128 s = _mm_add_ps (lo, hi);
    s = _mm_hadd_ps (s, s);
    s = _mm_hadd_ps (s, s);
    return _mm_cvtss_f32 (s);
}

// 4 independent accumulators -> hides FMA/add latency (the old kernels had 1).
NF_TARGET_AVX2_FMA
inline float dot_f32_avx2 (const float* a, const float* b, int n) {
    __m256 c0 = _mm256_setzero_ps (), c1 = c0, c2 = c0, c3 = c0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        c0 = NF_FMA (_mm256_loadu_ps (a + i), _mm256_loadu_ps (b + i), c0);
        c1 = NF_FMA (_mm256_loadu_ps (a + i + 8), _mm256_loadu_ps (b + i + 8), c1);
        c2 = NF_FMA (_mm256_loadu_ps (a + i + 16), _mm256_loadu_ps (b + i + 16), c2);
        c3 = NF_FMA (_mm256_loadu_ps (a + i + 24), _mm256_loadu_ps (b + i + 24), c3);
    }
    for (; i + 8 <= n; i += 8)
        c0 = NF_FMA (_mm256_loadu_ps (a + i), _mm256_loadu_ps (b + i), c0);
    float s = hsum256_avx2 (_mm256_add_ps (_mm256_add_ps (c0, c1), _mm256_add_ps (c2, c3)));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// y[i] += w * x[i]
NF_TARGET_AVX2_FMA
inline void axpy_f32_avx2 (float* y, float w, const float* x, int n) {
    const __m256 wv = _mm256_set1_ps (w);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps (y + i, NF_FMA (wv, _mm256_loadu_ps (x + i), _mm256_loadu_ps (y + i)));
    for (; i < n; ++i) y[i] += w * x[i];
}

// ---------------------------------------------------------------------------
// Cache-blocked GEMM for the "weights in model layout" case  (prefill / M > 16)
//     C[M,N] += alpha * A[M,K] * W[N,K]^T          (A row stride lda, W row stride ldw)
//
// No per-call packing of W (the old path re-packed the ENTIRE weight matrix,
// single threaded, on every call). W is walked in 4-row groups; for each K
// block (KC floats) the group stays in L1 while it is multiplied against all M
// rows of A (the A block, M x KC, stays in L2). 2 A-rows x 4 W-rows = 8
// independent accumulators per step.
// Single-threaded over the [0,N) slice it is given — ops::gemm splits N across
// the pool, so every thread streams its own slab of W exactly once.
// ---------------------------------------------------------------------------
NF_TARGET_AVX2_FMA
inline void gemm_blocked_t_avx2 (const float* A, int lda, const float* W, size_t ldw,
                                 float* C, int ldc, int M, int K, int N, float alpha) {
    constexpr int KC = 512;
    const __m128 alpha4 = _mm_set1_ps (alpha);
    for (int kb = 0; kb < K; kb += KC) {
        const int kc = std::min (KC, K - kb);
        const int kc8 = kc & ~7;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            const float* w0 = W + (size_t) (n + 0) * ldw + kb;
            const float* w1 = W + (size_t) (n + 1) * ldw + kb;
            const float* w2 = W + (size_t) (n + 2) * ldw + kb;
            const float* w3 = W + (size_t) (n + 3) * ldw + kb;
            for (int m = 0; m < M; m += 2) {
                const bool two = (m + 1 < M);
                const float* a0 = A + (size_t) m * lda + kb;
                const float* a1 = two ? a0 + lda : a0;
                __m256 c00 = _mm256_setzero_ps (), c01 = c00, c02 = c00, c03 = c00;
                __m256 c10 = c00, c11 = c00, c12 = c00, c13 = c00;
                int k = 0;
                for (; k < kc8; k += 8) {
                    const __m256 x0 = _mm256_loadu_ps (a0 + k);
                    const __m256 x1 = _mm256_loadu_ps (a1 + k);
                    __m256 wv = _mm256_loadu_ps (w0 + k);
                    c00 = NF_FMA (x0, wv, c00);
                    c10 = NF_FMA (x1, wv, c10);
                    wv = _mm256_loadu_ps (w1 + k);
                    c01 = NF_FMA (x0, wv, c01);
                    c11 = NF_FMA (x1, wv, c11);
                    wv = _mm256_loadu_ps (w2 + k);
                    c02 = NF_FMA (x0, wv, c02);
                    c12 = NF_FMA (x1, wv, c12);
                    wv = _mm256_loadu_ps (w3 + k);
                    c03 = NF_FMA (x0, wv, c03);
                    c13 = NF_FMA (x1, wv, c13);
                }
                // 4 horizontal sums at once: [s0,s1,s2,s3]
                __m256 h = _mm256_hadd_ps (_mm256_hadd_ps (c00, c01), _mm256_hadd_ps (c02, c03));
                __m128 r0 = _mm_add_ps (_mm256_castps256_ps128 (h), _mm256_extractf128_ps (h, 1));
                __m256 g = _mm256_hadd_ps (_mm256_hadd_ps (c10, c11), _mm256_hadd_ps (c12, c13));
                __m128 r1 = _mm_add_ps (_mm256_castps256_ps128 (g), _mm256_extractf128_ps (g, 1));
                if (kc8 < kc) { // K tail (scalar)
                    float t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0};
                    for (int kk = kc8; kk < kc; ++kk) {
                        t0[0] += a0[kk] * w0[kk];
                        t0[1] += a0[kk] * w1[kk];
                        t0[2] += a0[kk] * w2[kk];
                        t0[3] += a0[kk] * w3[kk];
                        t1[0] += a1[kk] * w0[kk];
                        t1[1] += a1[kk] * w1[kk];
                        t1[2] += a1[kk] * w2[kk];
                        t1[3] += a1[kk] * w3[kk];
                    }
                    r0 = _mm_add_ps (r0, _mm_loadu_ps (t0));
                    r1 = _mm_add_ps (r1, _mm_loadu_ps (t1));
                }
                float* c = C + (size_t) m * ldc + n;
                _mm_storeu_ps (c, _mm_add_ps (_mm_loadu_ps (c), _mm_mul_ps (r0, alpha4)));
                if (two) {
                    float* c1p = c + ldc;
                    _mm_storeu_ps (c1p, _mm_add_ps (_mm_loadu_ps (c1p), _mm_mul_ps (r1, alpha4)));
                }
            }
        }
        for (; n < N; ++n) { // N tail: plain dots
            const float* w = W + (size_t) n * ldw + kb;
            for (int m = 0; m < M; ++m)
                C[(size_t) m * ldc + n] += alpha * dot_f32_avx2 (A + (size_t) m * lda + kb, w, kc);
        }
    }
}
#  undef NF_FMA
#  define NF_FMA(a, b, c) _mm256_add_ps (_mm256_mul_ps ((a), (b)), (c))

// ---------------------------------------------------------------- avx1
NF_TARGET_AVX1_ONLY
inline float hsum256_avx1 (__m256 v) {
    __m128 lo = _mm256_castps256_ps128 (v);
    __m128 hi = _mm256_extractf128_ps (v, 1);
    __m128 s = _mm_add_ps (lo, hi);
    s = _mm_hadd_ps (s, s);
    s = _mm_hadd_ps (s, s);
    return _mm_cvtss_f32 (s);
}

// 4 independent accumulators -> hides FMA/add latency (the old kernels had 1).
NF_TARGET_AVX1_ONLY
inline float dot_f32_avx1 (const float* a, const float* b, int n) {
    __m256 c0 = _mm256_setzero_ps (), c1 = c0, c2 = c0, c3 = c0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        c0 = NF_FMA (_mm256_loadu_ps (a + i), _mm256_loadu_ps (b + i), c0);
        c1 = NF_FMA (_mm256_loadu_ps (a + i + 8), _mm256_loadu_ps (b + i + 8), c1);
        c2 = NF_FMA (_mm256_loadu_ps (a + i + 16), _mm256_loadu_ps (b + i + 16), c2);
        c3 = NF_FMA (_mm256_loadu_ps (a + i + 24), _mm256_loadu_ps (b + i + 24), c3);
    }
    for (; i + 8 <= n; i += 8)
        c0 = NF_FMA (_mm256_loadu_ps (a + i), _mm256_loadu_ps (b + i), c0);
    float s = hsum256_avx1 (_mm256_add_ps (_mm256_add_ps (c0, c1), _mm256_add_ps (c2, c3)));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// y[i] += w * x[i]
NF_TARGET_AVX1_ONLY
inline void axpy_f32_avx1 (float* y, float w, const float* x, int n) {
    const __m256 wv = _mm256_set1_ps (w);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps (y + i, NF_FMA (wv, _mm256_loadu_ps (x + i), _mm256_loadu_ps (y + i)));
    for (; i < n; ++i) y[i] += w * x[i];
}

// ---------------------------------------------------------------------------
// Cache-blocked GEMM for the "weights in model layout" case  (prefill / M > 16)
//     C[M,N] += alpha * A[M,K] * W[N,K]^T          (A row stride lda, W row stride ldw)
//
// No per-call packing of W (the old path re-packed the ENTIRE weight matrix,
// single threaded, on every call). W is walked in 4-row groups; for each K
// block (KC floats) the group stays in L1 while it is multiplied against all M
// rows of A (the A block, M x KC, stays in L2). 2 A-rows x 4 W-rows = 8
// independent accumulators per step.
// Single-threaded over the [0,N) slice it is given — ops::gemm splits N across
// the pool, so every thread streams its own slab of W exactly once.
// ---------------------------------------------------------------------------
NF_TARGET_AVX1_ONLY
inline void gemm_blocked_t_avx1 (const float* A, int lda, const float* W, size_t ldw,
                                 float* C, int ldc, int M, int K, int N, float alpha) {
    constexpr int KC = 512;
    const __m128 alpha4 = _mm_set1_ps (alpha);
    for (int kb = 0; kb < K; kb += KC) {
        const int kc = std::min (KC, K - kb);
        const int kc8 = kc & ~7;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            const float* w0 = W + (size_t) (n + 0) * ldw + kb;
            const float* w1 = W + (size_t) (n + 1) * ldw + kb;
            const float* w2 = W + (size_t) (n + 2) * ldw + kb;
            const float* w3 = W + (size_t) (n + 3) * ldw + kb;
            for (int m = 0; m < M; m += 2) {
                const bool two = (m + 1 < M);
                const float* a0 = A + (size_t) m * lda + kb;
                const float* a1 = two ? a0 + lda : a0;
                __m256 c00 = _mm256_setzero_ps (), c01 = c00, c02 = c00, c03 = c00;
                __m256 c10 = c00, c11 = c00, c12 = c00, c13 = c00;
                int k = 0;
                for (; k < kc8; k += 8) {
                    const __m256 x0 = _mm256_loadu_ps (a0 + k);
                    const __m256 x1 = _mm256_loadu_ps (a1 + k);
                    __m256 wv = _mm256_loadu_ps (w0 + k);
                    c00 = NF_FMA (x0, wv, c00);
                    c10 = NF_FMA (x1, wv, c10);
                    wv = _mm256_loadu_ps (w1 + k);
                    c01 = NF_FMA (x0, wv, c01);
                    c11 = NF_FMA (x1, wv, c11);
                    wv = _mm256_loadu_ps (w2 + k);
                    c02 = NF_FMA (x0, wv, c02);
                    c12 = NF_FMA (x1, wv, c12);
                    wv = _mm256_loadu_ps (w3 + k);
                    c03 = NF_FMA (x0, wv, c03);
                    c13 = NF_FMA (x1, wv, c13);
                }
                // 4 horizontal sums at once: [s0,s1,s2,s3]
                __m256 h = _mm256_hadd_ps (_mm256_hadd_ps (c00, c01), _mm256_hadd_ps (c02, c03));
                __m128 r0 = _mm_add_ps (_mm256_castps256_ps128 (h), _mm256_extractf128_ps (h, 1));
                __m256 g = _mm256_hadd_ps (_mm256_hadd_ps (c10, c11), _mm256_hadd_ps (c12, c13));
                __m128 r1 = _mm_add_ps (_mm256_castps256_ps128 (g), _mm256_extractf128_ps (g, 1));
                if (kc8 < kc) { // K tail (scalar)
                    float t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0};
                    for (int kk = kc8; kk < kc; ++kk) {
                        t0[0] += a0[kk] * w0[kk];
                        t0[1] += a0[kk] * w1[kk];
                        t0[2] += a0[kk] * w2[kk];
                        t0[3] += a0[kk] * w3[kk];
                        t1[0] += a1[kk] * w0[kk];
                        t1[1] += a1[kk] * w1[kk];
                        t1[2] += a1[kk] * w2[kk];
                        t1[3] += a1[kk] * w3[kk];
                    }
                    r0 = _mm_add_ps (r0, _mm_loadu_ps (t0));
                    r1 = _mm_add_ps (r1, _mm_loadu_ps (t1));
                }
                float* c = C + (size_t) m * ldc + n;
                _mm_storeu_ps (c, _mm_add_ps (_mm_loadu_ps (c), _mm_mul_ps (r0, alpha4)));
                if (two) {
                    float* c1p = c + ldc;
                    _mm_storeu_ps (c1p, _mm_add_ps (_mm_loadu_ps (c1p), _mm_mul_ps (r1, alpha4)));
                }
            }
        }
        for (; n < N; ++n) { // N tail: plain dots
            const float* w = W + (size_t) n * ldw + kb;
            for (int m = 0; m < M; ++m)
                C[(size_t) m * ldc + n] += alpha * dot_f32_avx1 (A + (size_t) m * lda + kb, w, kc);
        }
    }
}
#  undef NF_FMA

// ---------------------------------------------------------------------------
// AVX2 vector exp (Cephes polynomial, ~1-2 ulp). Inputs below ~-87 return exactly 0
// so masked (-inf) attention scores contribute nothing.
// ---------------------------------------------------------------------------
NF_TARGET_AVX2_FMA
inline __m256 exp256_ps (__m256 xin) {
    const __m256 hi = _mm256_set1_ps (88.3762626647949f);
    const __m256 lo = _mm256_set1_ps (-88.3762626647949f);
    __m256 x = _mm256_min_ps (_mm256_max_ps (xin, lo), hi);
    __m256 fx = _mm256_fmadd_ps (x, _mm256_set1_ps (1.44269504088896341f), _mm256_set1_ps (0.5f));
    fx = _mm256_floor_ps (fx);
    x = _mm256_fnmadd_ps (fx, _mm256_set1_ps (0.693359375f), x);
    x = _mm256_fnmadd_ps (fx, _mm256_set1_ps (-2.12194440e-4f), x);
    __m256 z = _mm256_mul_ps (x, x);
    __m256 y = _mm256_set1_ps (1.9875691500E-4f);
    y = _mm256_fmadd_ps (y, x, _mm256_set1_ps (1.3981999507E-3f));
    y = _mm256_fmadd_ps (y, x, _mm256_set1_ps (8.3334519073E-3f));
    y = _mm256_fmadd_ps (y, x, _mm256_set1_ps (4.1665795894E-2f));
    y = _mm256_fmadd_ps (y, x, _mm256_set1_ps (1.6666665459E-1f));
    y = _mm256_fmadd_ps (y, x, _mm256_set1_ps (5.0000001201E-1f));
    y = _mm256_fmadd_ps (y, z, x);
    y = _mm256_add_ps (y, _mm256_set1_ps (1.0f));
    __m256i n = _mm256_cvtps_epi32 (fx);
    n = _mm256_slli_epi32 (_mm256_add_epi32 (n, _mm256_set1_epi32 (0x7f)), 23);
    y = _mm256_mul_ps (y, _mm256_castsi256_ps (n));
    __m256 keep = _mm256_cmp_ps (xin, _mm256_set1_ps (-87.0f), _CMP_GT_OQ);
    return _mm256_and_ps (y, keep);
}

// x[i] = exp(x[i] - m); returns sum (deterministic order).
NF_TARGET_AVX2_FMA
inline float exp_sub_sum_avx2 (float* x, int n, float m) {
    const __m256 mv = _mm256_set1_ps (m);
    __m256 acc = _mm256_setzero_ps ();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 e = exp256_ps (_mm256_sub_ps (_mm256_loadu_ps (x + i), mv));
        _mm256_storeu_ps (x + i, e);
        acc = _mm256_add_ps (acc, e);
    }
    float s = hsum256_avx2 (acc);
    for (; i < n; ++i) {
        x[i] = std::exp (x[i] - m);
        s += x[i];
    }
    return s;
}

NF_TARGET_AVX2_FMA
inline void silu_avx2 (float* x, int64_t n) {
    const __m256 one = _mm256_set1_ps (1.0f), zero = _mm256_setzero_ps ();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps (x + i);
        __m256 e = exp256_ps (_mm256_sub_ps (zero, v));
        _mm256_storeu_ps (x + i, _mm256_div_ps (v, _mm256_add_ps (one, e)));
    }
    for (; i < n; ++i) x[i] = x[i] / (1.f + std::exp (-x[i]));
}

// h[i] *= silu(g[i])      (SwiGLU: one pass instead of silu_inplace + multiply_inplace)
NF_TARGET_AVX2_FMA
inline void silu_mul_avx2 (float* h, const float* g, int64_t n) {
    const __m256 one = _mm256_set1_ps (1.0f), zero = _mm256_setzero_ps ();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps (g + i);
        __m256 e = exp256_ps (_mm256_sub_ps (zero, v));
        __m256 s = _mm256_div_ps (v, _mm256_add_ps (one, e));
        _mm256_storeu_ps (h + i, _mm256_mul_ps (_mm256_loadu_ps (h + i), s));
    }
    for (; i < n; ++i) h[i] *= g[i] / (1.f + std::exp (-g[i]));
}

// tanh-approximation GELU, tanh(u) = 1 - 2/(exp(2u)+1)
NF_TARGET_AVX2_FMA
inline void gelu_avx2 (float* x, int64_t n) {
    const __m256 c1 = _mm256_set1_ps (0.7978845608028654f), c2 = _mm256_set1_ps (0.044715f);
    const __m256 half = _mm256_set1_ps (0.5f), one = _mm256_set1_ps (1.0f), two = _mm256_set1_ps (2.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps (x + i);
        __m256 v3 = _mm256_mul_ps (_mm256_mul_ps (v, v), v);
        __m256 u = _mm256_mul_ps (c1, _mm256_fmadd_ps (c2, v3, v));
        __m256 e = exp256_ps (_mm256_mul_ps (two, u));
        __m256 t = _mm256_sub_ps (one, _mm256_div_ps (two, _mm256_add_ps (e, one)));
        _mm256_storeu_ps (x + i, _mm256_mul_ps (_mm256_mul_ps (half, v), _mm256_add_ps (one, t)));
    }
    for (; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.f + std::tanh (0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}

#endif // NF_X86

// ---------------------------------------------------------------------------
// Runtime-dispatched front-ends (scalar fallbacks keep non-x86 / no-AVX working)
// ---------------------------------------------------------------------------
inline bool simd_avx2_fma () {
    auto const& f = cpu_features ();
    return f.avx2 && f.fma;
}
inline bool simd_avx1 () { return cpu_features ().avx1; }

inline float dot_f32 (const float* a, const float* b, int n) {
#if NF_X86
    if (simd_avx2_fma ()) return dot_f32_avx2 (a, b, n);
    if (simd_avx1 ()) return dot_f32_avx1 (a, b, n);
#endif
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void axpy_f32 (float* y, float w, const float* x, int n) {
#if NF_X86
    if (simd_avx2_fma ()) {
        axpy_f32_avx2 (y, w, x, n);
        return;
    }
    if (simd_avx1 ()) {
        axpy_f32_avx1 (y, w, x, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) y[i] += w * x[i];
}

// C[M,N] += alpha * A[M,K] * W[N,K]^T over the given N slice. Returns false if no
// AVX path exists (caller falls back).
inline bool gemm_blocked_t (const float* A, int lda, const float* W, size_t ldw,
                            float* C, int ldc, int M, int K, int N, float alpha) {
#if NF_X86
    if (simd_avx2_fma ()) {
        gemm_blocked_t_avx2 (A, lda, W, ldw, C, ldc, M, K, N, alpha);
        return true;
    }
    if (simd_avx1 ()) {
        gemm_blocked_t_avx1 (A, lda, W, ldw, C, ldc, M, K, N, alpha);
        return true;
    }
#endif
    (void) A;
    (void) lda;
    (void) W;
    (void) ldw;
    (void) C;
    (void) ldc;
    (void) M;
    (void) K;
    (void) N;
    (void) alpha;
    return false;
}

// x[i] = exp(x[i]-m), returns the sum. Deterministic (fixed summation order).
inline float exp_sub_sum_f32 (float* x, int n, float m) {
#if NF_X86
    if (simd_avx2_fma ()) return exp_sub_sum_avx2 (x, n, m);
#endif
    float s = 0.f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp (x[i] - m);
        s += x[i];
    }
    return s;
}

inline void silu_f32 (float* x, int64_t n) {
#if NF_X86
    if (simd_avx2_fma ()) {
        silu_avx2 (x, n);
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] / (1.f + std::exp (-x[i]));
}

inline void silu_mul_f32 (float* h, const float* g, int64_t n) {
#if NF_X86
    if (simd_avx2_fma ()) {
        silu_mul_avx2 (h, g, n);
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) h[i] *= g[i] / (1.f + std::exp (-g[i]));
}

inline void gelu_f32 (float* x, int64_t n) {
#if NF_X86
    if (simd_avx2_fma ()) {
        gelu_avx2 (x, n);
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.f + std::tanh (0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}

} // namespace simd
} // namespace nf

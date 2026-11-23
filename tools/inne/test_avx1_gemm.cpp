// Validate AVX1 kernels directly (bypassing CPU detection) since this
// sandbox doesn't have a real Ivy Bridge CPU to test against natively.
// Calls gemv_avx1_row / microkernel_avx1_1x8 / gemm_avx1 explicitly and
// compares against the scalar reference implementation.
#include "model/tensor.hpp"
#include "model/ops.hpp"
#include "backend/simd_gemm.hpp"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

using namespace nf;

static int pass = 0, fail = 0;
#define CHECK(label, cond)                  \
    do {                                    \
        if (cond) { ++pass; }               \
        else {                              \
            printf ("  FAIL  %s\n", label); \
            ++fail;                         \
        }                                   \
    } while (0)

void fill_random (Tensor& t, std::mt19937& rng) {
    std::normal_distribution<float> dist (0.f, 1.f);
    for (int64_t i = 0; i < t.numel (); ++i) t[i] = dist (rng);
}

void ref_gemm (Tensor const& A, Tensor const& B, Tensor& C,
               float alpha, bool transA, bool transB) {
    int M = transA ? A.dim (1) : A.dim (0);
    int K = transA ? A.dim (0) : A.dim (1);
    int N = transB ? B.dim (0) : B.dim (1);
    int lda = A.dim (1), ldb = B.dim (1);
    C.zero ();
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k) {
                float a = transA ? A.data_ptr ()[k * lda + i] : A.data_ptr ()[i * lda + k];
                float b = transB ? B.data_ptr ()[j * ldb + k] : B.data_ptr ()[k * ldb + j];
                acc += a * b;
            }
            C.at (i, j) = alpha * acc;
        }
}

// --- Direct AVX1 GEMM test (bypasses cpu_features() runtime check) -------
void test_gemm_avx1_direct (int M, int K, int N, bool transA, bool transB,
                            const char* label) {
    std::mt19937 rng (7);
    Shape sa = transA ? Shape{K, M} : Shape{M, K};
    Shape sb = transB ? Shape{N, K} : Shape{K, N};
    Tensor A (sa), B (sb);
    fill_random (A, rng);
    fill_random (B, rng);

    Tensor C_ref ({M, N});
    ref_gemm (A, B, C_ref, 1.0f, transA, transB);

    Tensor C_avx1 ({M, N});
    C_avx1.zero ();
    int lda = A.dim (1), ldb = B.dim (1), ldc = N;
    bool ok_call = simd::gemm_avx1 (A.data_ptr (), B.data_ptr (), C_avx1.data_ptr (),
                                    M, K, N, lda, ldb, ldc, 1.0f, transA, transB);

    float max_diff = 0.f;
    for (int64_t i = 0; i < C_ref.numel (); ++i)
        max_diff = std::max (max_diff, std::fabs (C_ref[i] - C_avx1[i]));

    bool ok = ok_call && max_diff < 1e-3f;
    printf ("  %-30s M=%-4d K=%-4d N=%-4d  called=%d  max_diff=%.6f  %s\n",
            label, M, K, N, ok_call, max_diff, ok ? "PASS" : "FAIL");
    CHECK (label, ok);
}

// --- Direct AVX1 GEMV test ------------------------------------------------
void test_gemv_avx1_direct (int K, int N, bool transB, const char* label) {
    std::mt19937 rng (11);
    std::normal_distribution<float> dist (0.f, 1.f);

    std::vector<float> a (K), c_ref (N, 0.f), c_avx1 (N, 0.f);
    for (auto& v : a) v = dist (rng);

    int ldb = transB ? K : N;
    std::vector<float> B ((size_t) K * N);
    for (auto& v : B) v = dist (rng);

    // Scalar reference
    for (int n = 0; n < N; ++n) {
        float s = 0.f;
        for (int k = 0; k < K; ++k)
            s += a[k] * (transB ? B[n * K + k] : B[k * N + n]);
        c_ref[n] = s;
    }

    simd::gemv_avx1_row (a.data (), B.data (), c_avx1.data (), K, N, ldb, 1.0f, transB);

    float max_diff = 0.f;
    for (int n = 0; n < N; ++n)
        max_diff = std::max (max_diff, std::fabs (c_ref[n] - c_avx1[n]));

    bool ok = max_diff < 1e-3f;
    printf ("  %-30s K=%-5d N=%-5d transB=%d  max_diff=%.6f  %s\n",
            label, K, N, transB, max_diff, ok ? "PASS" : "FAIL");
    CHECK (label, ok);
}

int main () {
    printf ("=== AVX1 Kernel Direct Tests (bypassing CPU runtime check) ===\n\n");

    printf ("-- gemm_avx1 (full matrix path) --\n");
    test_gemm_avx1_direct (8, 8, 8, false, false, "8x8x8 exact");
    test_gemm_avx1_direct (16, 16, 16, false, false, "16x16x16 exact");
    test_gemm_avx1_direct (7, 13, 11, false, false, "7x13x11 odd");
    test_gemm_avx1_direct (33, 17, 25, false, false, "33x17x25 odd");
    test_gemm_avx1_direct (32, 32, 32, true, false, "transA");
    test_gemm_avx1_direct (32, 32, 32, false, true, "transB");
    test_gemm_avx1_direct (32, 32, 32, true, true, "transA+transB");
    test_gemm_avx1_direct (128, 512, 512, false, true, "QK^T-like");

    printf ("\n-- gemv_avx1_row (M=1 decode path) --\n");
    test_gemv_avx1_direct (64, 64, false, "64x64 noT");
    test_gemv_avx1_direct (64, 64, true, "64x64 transB");
    test_gemv_avx1_direct (2560, 2560, false, "2560x2560 noT (Granite-like)");
    test_gemv_avx1_direct (2560, 2560, true, "2560x2560 transB (Granite-like)");
    test_gemv_avx1_direct (2560, 10240, true, "2560x10240 transB (FFN-like)");
    test_gemv_avx1_direct (17, 33, false, "17x33 odd noT");
    test_gemv_avx1_direct (17, 33, true, "17x33 odd transB");

    printf ("\nResults: %d passed, %d failed\n", pass, fail);
    return fail > 0 ? 1 : 0;
}

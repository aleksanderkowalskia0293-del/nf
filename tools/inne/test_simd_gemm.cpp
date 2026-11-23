// Verify AVX2 GEMM produces identical results to scalar reference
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

// Reference scalar GEMM (independent implementation for cross-check)
void ref_gemm (Tensor const& A, Tensor const& B, Tensor& C,
               float alpha, bool transA, bool transB) {
    int M = transA ? A.dim (1) : A.dim (0);
    int K = transA ? A.dim (0) : A.dim (1);
    int N = transB ? B.dim (0) : B.dim (1);
    int lda = A.dim (1), ldb = B.dim (1);

    C.zero ();
    for (int i = 0; i < M; ++i) {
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
}

void test_case (int M, int K, int N, bool transA, bool transB, const char* label) {
    std::mt19937 rng (42);

    Shape sa = transA ? Shape{K, M} : Shape{M, K};
    Shape sb = transB ? Shape{N, K} : Shape{K, N};

    Tensor A (sa), B (sb);
    fill_random (A, rng);
    fill_random (B, rng);

    Tensor C_ref ({M, N});
    Tensor C_simd ({M, N});

    ref_gemm (A, B, C_ref, 1.0f, transA, transB);
    ops::gemm (A, B, C_simd, 1.0f, 0.0f, transA, transB);

    float max_diff = 0.f, max_rel = 0.f;
    for (int64_t i = 0; i < C_ref.numel (); ++i) {
        float diff = std::fabs (C_ref[i] - C_simd[i]);
        float rel = diff / (std::fabs (C_ref[i]) + 1e-6f);
        max_diff = std::max (max_diff, diff);
        max_rel = std::max (max_rel, rel);
    }

    bool ok = max_diff < 1e-3f;
    printf ("  %-40s M=%-4d K=%-4d N=%-4d  max_diff=%.6f  %s\n",
            label, M, K, N, max_diff, ok ? "PASS" : "FAIL");
    CHECK (label, ok);
}

int main () {
    printf ("=== SIMD GEMM Correctness Tests ===\n");
    printf ("Active kernel: %s\n\n", simd::active_kernel_name ());

    auto const& f = simd::cpu_features ();
    printf ("CPU features: AVX2=%d FMA=%d AVX512F=%d\n\n",
            f.avx2, f.fma, f.avx512f);

    // Exact multiples of 8 (no tail handling needed)
    test_case (8, 8, 8, false, false, "8x8x8 exact");
    test_case (16, 16, 16, false, false, "16x16x16 exact");
    test_case (64, 64, 64, false, false, "64x64x64 exact");

    // Non-multiples of 8 (tests tail/remainder handling)
    test_case (7, 13, 11, false, false, "7x13x11 odd");
    test_case (33, 17, 25, false, false, "33x17x25 odd");
    test_case (1, 64, 64, false, false, "1x64x64 single row");
    test_case (100, 100, 3, false, false, "100x100x3 narrow N");

    // Transpose variants
    test_case (32, 32, 32, true, false, "transA");
    test_case (32, 32, 32, false, true, "transB");
    test_case (32, 32, 32, true, true, "transA+transB");

    // Realistic transformer shapes
    test_case (128, 512, 512, false, true, "attention QK^T-like");
    test_case (128, 512, 2048, false, true, "FFN up-proj-like");
    test_case (1, 2560, 2560, false, true, "Granite single-token decode");
    test_case (1, 2560, 10240, false, true, "Granite FFN single-token");

    // Edge cases
    test_case (2, 4, 4, false, false, "tiny 2x4x4");
    test_case (1, 1, 1, false, false, "1x1x1 scalar");

    printf ("\nResults: %d passed, %d failed\n", pass, fail);
    return fail > 0 ? 1 : 0;
}

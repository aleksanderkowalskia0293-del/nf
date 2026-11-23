#include "model/tensor.hpp"
#include "model/ops.hpp"
#include "backend/simd_gemm.hpp"
#include <cstdio>
#include <chrono>
#include <random>

using namespace nf;

void bench (int M, int K, int N, const char* label, int iters = 20) {
    std::mt19937 rng (1);
    std::normal_distribution<float> dist (0.f, 1.f);

    Tensor A ({M, K}), B ({K, N}), C ({M, N});
    for (int64_t i = 0; i < A.numel (); ++i) A[i] = dist (rng);
    for (int64_t i = 0; i < B.numel (); ++i) B[i] = dist (rng);

    // Warmup
    ops::gemm (A, B, C, 1.f, 0.f, false, false);

    auto t0 = std::chrono::steady_clock::now ();
    for (int i = 0; i < iters; ++i)
        ops::gemm (A, B, C, 1.f, 0.f, false, false);
    auto t1 = std::chrono::steady_clock::now ();

    double ms = std::chrono::duration<double, std::milli> (t1 - t0).count () / iters;
    double gflops = (2.0 * M * K * N) / (ms * 1e6);

    printf ("  %-30s M=%-5d K=%-5d N=%-5d  %.3f ms  %.2f GFLOPS\n",
            label, M, K, N, ms, gflops);
}

int main () {
    printf ("=== GEMM Performance Benchmark ===\n");
    printf ("Kernel: %s\n\n", simd::active_kernel_name ());

    printf ("-- Granite 3B single-token decode shapes --\n");
    bench (1, 2560, 2560, "q/k/v/o_proj");
    bench (1, 2560, 10240, "ffn up/gate_proj");
    bench (1, 10240, 2560, "ffn down_proj");

    printf ("\n-- Batch/prefill shapes --\n");
    bench (128, 2560, 2560, "q_proj prefill-128");
    bench (128, 2560, 10240, "ffn prefill-128");

    printf ("\n-- Generic square --\n");
    bench (512, 512, 512, "512^3");
    bench (1024, 1024, 1024, "1024^3");

    return 0;
}

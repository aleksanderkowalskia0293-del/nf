// Before/after benchmark of the fused quantised kernels. Uses ONLY APIs present in the original tree and in the current one, so the same
// source builds against both (-I of either tree) and the two result tables can be compared directly.
//   bench_fused_compare [--threads T] [--reps R]      N=K=4096, group 32, median/min/max over R runs (default 15), columns split over T threads
#include "quant_gemm.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
using namespace nf;

int main (int argc, char** argv) {
    int T = 1, reps = 15;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp (argv[i], "--threads") && i + 1 < argc)
            T = std::max (1, std::atoi (argv[++i]));
        else if (!std::strcmp (argv[i], "--reps") && i + 1 < argc)
            reps = std::max (3, std::atoi (argv[++i]));
    }
    const int N = 4096, K = 4096, G = 32;
    std::mt19937 r (1);
    std::normal_distribution<float> nd (0, 1);
    std::printf ("### fused kernel benchmark: N=K=%d, group %d, %d thread(s), %d runs; kernel set in use: %d (2 = AVX2+FMA, 1 = AVX1, 0 = none)\n\n", N, G, T, reps, simd::qk_isa ());
    std::printf ("| format | M | median ms | min ms | max ms | spread %% |\n|---|---|---|---|---|---|\n");
    const uint8_t dts[] = {NFW_DTYPE_INT8, NFW_DTYPE_INT4, NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP8_E5M2, NFW_DTYPE_FP4_E2M1, NFW_DTYPE_NF4};
    for (uint8_t dt : dts) {
        const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
        std::vector<uint8_t> codes ((size_t) (N * rb + 2));
        std::vector<uint16_t> sc ((size_t) (N * nb));
        std::vector<float> w (K);
        for (int n = 0; n < N; ++n) {
            for (auto& v : w) v = nd (r);
            quant::quantize_row (dt, w.data (), K, G, &codes[(size_t) (n * rb)], &sc[(size_t) (n * nb)]);
        }
        for (int M : {1, 2, 8}) {
            std::vector<float> A ((size_t) M * K), C ((size_t) M * N);
            for (auto& v : A) v = nd (r);
            std::vector<double> t;
            for (int rep = 0; rep < reps + 2; ++rep) {
                std::fill (C.begin (), C.end (), 0.f);
                const auto t0 = std::chrono::steady_clock::now ();
                auto work = [&] (int n0, int n1) {
                    const uint8_t* c = codes.data () + (size_t) (n0 * rb);
                    const uint16_t* s = sc.data () + (size_t) (n0 * nb);
                    const int nn = n1 - n0;
                    if (M == 1)
                        simd::gemv_t_quant (A.data (), dt, c, s, C.data () + n0, K, nn, G, 1.f);
                    else
                        simd::gemm_smallm_quant (A.data (), K, dt, c, s, C.data () + n0, N, M, K, nn, G, 1.f);
                };
                if (T == 1)
                    work (0, N);
                else {
                    std::vector<std::thread> th;
                    const int chunk = (N + T - 1) / T;
                    for (int i = 0; i < T; ++i) {
                        const int a = i * chunk, b = std::min (N, a + chunk);
                        if (a < b) th.emplace_back (work, a, b);
                    }
                    for (auto& x : th) x.join ();
                }
                const double ms = std::chrono::duration<double, std::milli> (std::chrono::steady_clock::now () - t0).count ();
                if (rep >= 2) t.push_back (ms);
            }
            std::sort (t.begin (), t.end ());
            std::printf ("| %s | %d | %.3f | %.3f | %.3f | %.1f |\n", dtype_name (dt), M, t[t.size () / 2], t.front (), t.back (), 100.0 * (t.back () - t.front ()) / t[t.size () / 2]);
        }
    }
    return 0;
}

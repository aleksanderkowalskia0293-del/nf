// Benchmark: fused quantised GEMV / small-M GEMM kernels vs. the previous
// "scalar dequantise a block, then f32 kernel" path, plus f16 / f32 baselines.
//   usage: bench_quant_gemv [N=4096] [K=4096] [iters=20]
#include "ops.hpp"
#include "quant_gemm.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace nf;
using Clock = std::chrono::steady_clock;

template <class F>
static double time_ms (F&& f, int iters) {
    f (); // warm up / fault pages in
    auto t0 = Clock::now ();
    for (int i = 0; i < iters; ++i) f ();
    return std::chrono::duration<double, std::milli> (Clock::now () - t0).count () / iters;
}

// The path gemm_quant_t used before the dedicated kernels existed.
static void gemm_quant_old (Tensor const& A, Tensor const& W, Tensor& C) {
    const int M = A.dim (0), K = A.dim (1), N = W.dim (0);
    float* pC = C.data_ptr ();
    const float* pA = A.data_ptr ();
    std::fill (pC, pC + (int64_t) M * N, 0.f);
    auto const& feat = simd::cpu_features ();
    const bool avx2 = feat.avx2 && feat.fma;
    auto run = [&] (int64_t n0, int64_t n1) {
        int rows = std::max (4, (int) ((64 * 1024) / K) & ~3);
        static thread_local std::vector<float> blk;
        blk.resize ((size_t) rows * K);
        for (int64_t r = n0; r < n1; r += rows) {
            int nr = (int) std::min<int64_t> (rows, n1 - r);
            quant::dequant_rows (W.qdtype, W.qcodes, W.qscales, K, W.qgroup, r, nr, blk.data ());
            if (M >= 2 && M <= 16) {
                if (avx2)
                    simd::gemm_smallm_t_avx2 (pA, K, blk.data (), K, pC + r, N, M, K, nr, 1.f);
                else
                    simd::gemm_smallm_t_avx1 (pA, K, blk.data (), K, pC + r, N, M, K, nr, 1.f);
            }
            else
                for (int m = 0; m < M; ++m)
                    for (int i = 0; i < nr; ++i) pC[(size_t) m * N + r + i] += simd::dot_f32 (pA + (size_t) m * K, blk.data () + (size_t) i * K, K);
        }
    };
    ops::parallel_for (N, run);
}

int main (int argc, char** argv) {
    const int N = argc > 1 ? atoi (argv[1]) : 4096, K = argc > 2 ? atoi (argv[2]) : 4096, iters = argc > 3 ? atoi (argv[3]) : 20;
    std::printf ("W[%d,%d]  fused kernels supported: %s   (GB/s counts weight bytes read)\n", N, K,
                 simd::qk_supported (NFW_DTYPE_INT8, 32, K) ? "yes" : "NO");
    std::mt19937 rng (1);
    std::normal_distribution<float> nd (0.f, 0.05f);
    Tensor Wf = Tensor::uninit ({N, K});
    for (int64_t i = 0; i < Wf.numel (); ++i) Wf.data_ptr ()[i] = nd (rng);
    std::vector<uint16_t> w16 ((size_t) N * K);
    simd::convert_f32_to_f16 (Wf.data_ptr (), w16.data (), Wf.numel ());
    Tensor W16 = Tensor::from_half_ptr (w16.data (), Wf.shape, nullptr);

    std::printf ("%-10s %3s | %10s %8s | %10s %8s | %7s\n", "format", "M", "old ms", "GB/s", "fused ms", "GB/s", "speedup");
    for (int M : {1, 4, 8}) {
        Tensor A = Tensor::uninit ({M, K});
        for (int64_t i = 0; i < A.numel (); ++i) A.data_ptr ()[i] = nd (rng) * 20;
        Tensor C = Tensor::uninit ({M, N});
        double t32 = time_ms ([&] { ops::gemm (A, Wf, C, 1.f, 0.f, false, true); }, iters);
        double t16 = time_ms ([&] { ops::gemm_half_t (A, W16, C); }, iters);
        std::printf ("%-10s %3d | %10.3f %8.1f | %10s %8s | (baseline f32)\n", "f32", M, t32, (double) N * K * 4 / t32 / 1e6, "", "");
        std::printf ("%-10s %3d | %10.3f %8.1f | %10s %8s | (baseline f16 kernels)\n", "f16", M, t16, (double) N * K * 2 / t16 / 1e6, "", "");
        for (uint8_t dt : {NFW_DTYPE_INT8, NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP8_E5M2, NFW_DTYPE_INT4, NFW_DTYPE_FP4_E2M1, NFW_DTYPE_NF4}) {
            const int G = 32;
            const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
            std::vector<uint8_t> buf ((size_t) quant::payload_bytes (dt, (int64_t) N * K, K, G) + 8);
            uint8_t* codes = buf.data ();
            uint16_t* scales = (uint16_t*) (codes + quant::code_bytes (dt, N, K));
            for (int r = 0; r < N; ++r) quant::quantize_row (dt, Wf.data_ptr () + (size_t) r * K, K, G, codes + r * rb, scales + r * nb);
            Tensor Wq = Tensor::from_quant_ptr (dt, G, codes, scales, Wf.shape, nullptr);
            Tensor C2 = Tensor::uninit ({M, N});
            double told = time_ms ([&] { gemm_quant_old (A, Wq, C); }, iters);
            double tnew = time_ms ([&] { ops::gemm_quant_t (A, Wq, C2); }, iters);
            double err = 0, ref = 0;
            for (int64_t i = 0; i < C.numel (); ++i) {
                double d = C.data_ptr ()[i] - C2.data_ptr ()[i];
                err += d * d;
                ref += (double) C.data_ptr ()[i] * C.data_ptr ()[i];
            }
            const double bytes = (double) quant::payload_bytes (dt, (int64_t) N * K, K, G);
            std::printf ("%-10s %3d | %10.3f %8.1f | %10.3f %8.1f | %6.1fx   (rel diff %.1e)\n", dtype_name (dt), M, told, bytes / told / 1e6, tnew, bytes / tnew / 1e6, told / tnew, std::sqrt (err / std::max (ref, 1e-30)));
        }
    }
    return 0;
}

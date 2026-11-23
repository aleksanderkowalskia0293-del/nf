// =============================================================================
// test_opencl_backend — numerical check of the OpenCL kernels, driven through
// the real OpenCLBackend (host dispatch + KernelManager + kernel sources).
//
//   * gemm            : all four transA/transB variants, tile-edge and odd
//                       sizes, beta == 0 and beta != 0 (triple-buffered K loop)
//   * gemm (M == 1)  : decode shape, routed to the dedicated GEMV kernel
//   * sdp_attention   : fused flash kernel, incl. ctx_len != T (KV cache),
//                       causal / non-causal, d_h up to MAX_DH
//
// References are computed on the host in double precision (the CPU backend's
// ops::sdp_attention only supports ctx_len == T, so it can't serve as one).
//
// Exit codes: 0 = pass, 1 = mismatch, 77 = SKIPPED (no usable OpenCL device;
// CMake maps 77 to "skipped" via SKIP_RETURN_CODE).
// =============================================================================
#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace nf;
using namespace nf::backend;

static std::mt19937 g_rng (12345);

static Tensor rnd (Shape s) {
    Tensor t (s);
    std::normal_distribution<float> d (0.f, 1.f);
    for (int64_t i = 0; i < t.numel (); ++i) t[i] = d (g_rng);
    return t;
}

// Tensor copies are VIEWS (shared storage), so a plain `Tensor C = C0;` would
// alias C0 and let the backend overwrite the reference's input. Deep copy.
static Tensor clone (Tensor const& t) {
    Tensor c (t.shape);
    std::copy (t.data_ptr (), t.data_ptr () + t.numel (), c.data_ptr ());
    return c;
}

// max |a-b| / max(1, max|b|)
static double rel_err (Tensor const& a, Tensor const& b) {
    double m = 0, scale = 1;
    for (int64_t i = 0; i < b.numel (); ++i) scale = std::max (scale, (double) std::fabs (b[i]));
    for (int64_t i = 0; i < a.numel (); ++i) m = std::max (m, (double) std::fabs (a[i] - b[i]));
    return m / scale;
}

static Tensor ref_gemm (Tensor const& A, Tensor const& B, Tensor const& C0,
                        float alpha, float beta, bool tA, bool tB) {
    const int M = tA ? A.dim (1) : A.dim (0);
    const int K = tA ? A.dim (0) : A.dim (1);
    const int N = tB ? B.dim (0) : B.dim (1);
    Tensor C ({M, N});
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double acc = 0;
            for (int k = 0; k < K; ++k) {
                double a = tA ? A.at (k, i) : A.at (i, k);
                double b = tB ? B.at (j, k) : B.at (k, j);
                acc += a * b;
            }
            C.at (i, j) = (float) (alpha * acc + (beta == 0.f ? 0.0 : beta * C0.at (i, j)));
        }
    return C;
}

static Tensor ref_attn (Tensor const& Q, Tensor const& K, Tensor const& V, bool causal) {
    const int nh = Q.dim (0), T = Q.dim (1), dh = Q.dim (2), ctx = K.dim (1);
    Tensor o ({nh, T, dh});
    std::vector<double> sc (ctx);
    for (int h = 0; h < nh; ++h)
        for (int i = 0; i < T; ++i) {
            double mx = -1e300;
            for (int j = 0; j < ctx; ++j) {
                if (causal && j > i + ctx - T) {
                    sc[j] = -1e300;
                    continue;
                }
                double a = 0;
                for (int d = 0; d < dh; ++d) a += (double) Q.at (h, i, d) * K.at (h, j, d);
                sc[j] = a / std::sqrt ((double) dh);
                mx = std::max (mx, sc[j]);
            }
            double sum = 0;
            for (int j = 0; j < ctx; ++j) {
                sc[j] = sc[j] < -1e299 ? 0.0 : std::exp (sc[j] - mx);
                sum += sc[j];
            }
            for (int d = 0; d < dh; ++d) {
                double a = 0;
                for (int j = 0; j < ctx; ++j) a += sc[j] * V.at (h, j, d);
                o.data_ptr ()[((int64_t) h * T + i) * dh + d] = (float) (a / sum);
            }
        }
    return o;
}

int main () {
    OpenCLBackend ocl;
    if (!ocl.try_init ()) {
        std::printf ("[SKIP] no usable OpenCL device (%s)\n", ocl.device_info ().c_str ());
        return 77;
    }
    std::printf ("device: %s\n", ocl.device_info ().c_str ());

    int failures = 0, checks = 0;
    const double tol = 2e-4; // fp32 accumulation vs double reference

    struct G {
        int M, N, K;
        bool tA, tB;
    };
    const G gemm_cases[] = {
        // decode shape -> GEMV kernel (K % 4 == 0 and not, N % 4 == 0 and not)
        {1, 512, 300, false, true},
        {1, 7, 5, false, true},
        {1, 257, 4097, false, true},
        {1, 2048, 1024, false, true},
        {1, 1, 1, false, true},
        // M == 1 but NOT the GEMV route (falls to the tiled kernel)
        {1, 64, 64, false, false},
        {1, 33, 70, true, false},
        // tiled, triple-buffered kernel: every transpose variant
        {40, 50, 70, false, false},
        {40, 50, 70, true, false},
        {40, 50, 70, false, true},
        {40, 50, 70, true, true},
        // tile-edge / odd sizes, K shorter and longer than the ring depth
        {32, 32, 31, false, true},
        {33, 31, 65, false, false},
        {64, 64, 64, false, true},
        {16, 300, 128, false, true},
        {3, 5, 2, false, true},
        {17, 100, 200, true, true},
        {70, 45, 33, false, false},
        {96, 96, 160, false, true},
    };
    for (G const& c : gemm_cases) {
        Tensor A = rnd (c.tA ? Shape ({c.K, c.M}) : Shape ({c.M, c.K}));
        Tensor B = rnd (c.tB ? Shape ({c.N, c.K}) : Shape ({c.K, c.N}));
        for (float beta : {0.f, 0.5f}) {
            Tensor C0 = rnd ({c.M, c.N});
            Tensor C = clone (C0);
            ocl.gemm (A, B, C, 0.7f, beta, c.tA, c.tB);
            double e = rel_err (C, ref_gemm (A, B, C0, 0.7f, beta, c.tA, c.tB));
            ++checks;
            if (e > tol) {
                ++failures;
                std::printf ("[FAIL] gemm M=%d N=%d K=%d tA=%d tB=%d beta=%.1f  rel_err=%.3g\n",
                             c.M, c.N, c.K, c.tA, c.tB, beta, e);
            }
        }
    }

    struct F {
        int nh, T, ctx, dh;
        bool causal;
    };
    const F attn_cases[] = {
        {2, 1, 70, 64, false}, // decode against a cache
        {2, 1, 300, 128, false},
        {1, 1, 1, 32, false},
        {2, 33, 33, 64, true},    // prefill, ctx == T
        {4, 5, 200, 128, true},   // chunked prefill with prior context
        {2, 130, 130, 128, true}, // several KV tiles, masked tiles skipped
        {2, 7, 200, 80, true},    // d_h not a multiple of 4
        {2, 4, 64, 33, true},
        {2, 3, 129, 256, false}, // d_h == MAX_DH
    };
    for (F const& f : attn_cases) {
        Tensor Q = rnd ({f.nh, f.T, f.dh}), K = rnd ({f.nh, f.ctx, f.dh}), V = rnd ({f.nh, f.ctx, f.dh});
        Tensor out = ocl.sdp_attention (Q, K, V, f.causal);
        double e = rel_err (out, ref_attn (Q, K, V, f.causal));
        ++checks;
        if (e > tol * 10) {
            ++failures;
            std::printf ("[FAIL] attention nh=%d T=%d ctx=%d dh=%d causal=%d  rel_err=%.3g\n",
                         f.nh, f.T, f.ctx, f.dh, f.causal, e);
        }
    }

    std::printf ("%d/%d checks passed\n", checks - failures, checks);
    return failures ? 1 : 0;
}

// =============================================================================
// bench_stream_gemv — correctness test + decode-shape benchmark
//
//   g++ -O3 -std=c++17 -mavx -Iinclude tools/inne/bench_stream_gemv.cpp -o bench_sg
//   ./bench_sg            # test + bench
//   ./bench_sg quick      # smaller pool (if RAM is tight)
//   ./bench_sg test       # correctness only (use with -fsanitize=address,undefined)
//
// The benchmark rotates through a POOL of distinct weight matrices whose total
// size is far above the last-level cache, so every call streams from DRAM like
// a real decode step does (each layer's weights are cold when its turn comes).
// Benchmarking one matrix in a loop would just measure L3 and prove nothing.
// =============================================================================
#include "model/tensor.hpp"
#include "model/ops.hpp"
#include "backend/simd_gemm.hpp"
#include "backend/stream_gemv.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace nf;
using clk = std::chrono::steady_clock;

static float* alloc_aligned (size_t n_floats, size_t byte_off) {
    void* p = nullptr;
    if (posix_memalign (&p, 64, n_floats * 4 + 64 + byte_off) != 0) return nullptr;
    return reinterpret_cast<float*> (reinterpret_cast<char*> (p) + byte_off);
}
static void free_aligned (float* p, size_t byte_off) {
    std::free (reinterpret_cast<char*> (p) - byte_off);
}


// f32 -> f16 (round-to-nearest-even) via F16C; bench-only helper.
__attribute__ ((target ("f16c"))) static void f32_to_f16 (float const* src, uint16_t* dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128 (reinterpret_cast<__m128i*> (dst + i),
                          _mm256_cvtps_ph (_mm256_loadu_ps (src + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; ++i)
        dst[i] = (uint16_t) _mm_extract_epi16 (_mm_cvtps_ph (_mm_set_ss (src[i]), _MM_FROUND_TO_NEAREST_INT), 0);
}
__attribute__ ((target ("f16c"))) static float f16_to_f32_1 (uint16_t h) { return _mm_cvtss_f32 (_mm_cvtph_ps (_mm_cvtsi32_si128 (h))); }

// ------------------------------------------------------------------ correctness
static bool check (float const* got, std::vector<double> const& ref,
                   std::vector<double> const& mag, int N, const char* tag) {
    for (int n = 0; n < N; ++n) {
        // error bound scaled by sum|terms| (fp32 reassociation error)
        double tol = 1e-5 * mag[n] + 1e-6;
        if (std::abs ((double) got[n] - ref[n]) > tol) {
            std::printf ("  FAIL %s n=%d got=%g ref=%g tol=%g\n", tag, n, got[n], ref[n], tol);
            return false;
        }
    }
    return true;
}

static int run_tests () {
    std::mt19937 rng (7);
    std::normal_distribution<float> nd (0.f, 1.f);
    struct Shape {
        int K, N;
    };
    // Odd sizes on purpose: K % 16, K % 8, N % 4 tails, tiny K, K < 16, etc.
    const Shape shapes[] = {{8, 8}, {9, 5}, {15, 7}, {16, 4}, {17, 13}, {31, 6}, {37, 259}, {100, 1023}, {257, 129}, {2560, 64}, {2560, 257}};
    auto const& f = simd::cpu_features ();
    int fails = 0, runs = 0;
    for (auto s : shapes) {
        std::vector<float> W ((size_t) s.N * s.K), x (s.K), y0 (s.N);
        for (auto& v : W) v = nd (rng);
        for (auto& v : x) v = nd (rng);
        for (auto& v : y0) v = nd (rng); // tests the "+=" accumulate semantic
        const float alpha = 0.37f;
        std::vector<double> ref (s.N), mag (s.N);
        for (int n = 0; n < s.N; ++n) {
            double a = y0[n], m = std::abs ((double) y0[n]);
            for (int k = 0; k < s.K; ++k) {
                double t = (double) alpha * x[k] * W[(size_t) n * s.K + k];
                a += t;
                m += std::abs (t);
            }
            ref[n] = a;
            mag[n] = m;
        }
        for (int isa = 1; isa <= 2; ++isa) {
            if (isa == 2 && !(f.avx2 && f.fma)) continue;
            for (int b = 1; b <= 3; ++b)
                for (int l = 0; l <= 2; ++l) {
                    simd::StreamCfg c;
                    c.buffering = b;
                    c.l1_hint = l;
                    auto fn = simd::select_stream_kernel (isa == 2, c);
                    std::vector<float> y = y0;
                    fn (x.data (), W.data (), y.data (), s.K, s.N, (size_t) s.K, alpha, 128);
                    char tag[64];
                    std::snprintf (tag, 64, "K=%d N=%d isa=%d b=%d l=%d", s.K, s.N, isa, b, l);
                    ++runs;
                    if (!check (y.data (), ref, mag, s.N, tag)) ++fails;
                }
        }
    }
    // float16 weights kernel: reference uses the *rounded* weights, so the only
    // difference vs the f32 path is summation order, not quantisation.
    if (simd::cpu_has_f16c ()) {
        for (auto s : shapes) {
            std::vector<float> W ((size_t) s.N * s.K), Wr (W.size ()), x (s.K), y0 (s.N);
            std::vector<uint16_t> W16 (W.size ());
            for (auto& v : W) v = nd (rng);
            for (auto& v : x) v = nd (rng);
            for (auto& v : y0) v = nd (rng);
            f32_to_f16 (W.data (), W16.data (), W.size ());
            for (size_t i = 0; i < W.size (); ++i) Wr[i] = f16_to_f32_1 (W16[i]);
            std::vector<double> ref (s.N), mag (s.N);
            for (int n = 0; n < s.N; ++n) {
                double a = y0[n], m = std::abs ((double) y0[n]);
                for (int k = 0; k < s.K; ++k) {
                    double t = 0.5 * x[k] * Wr[(size_t) n * s.K + k];
                    a += t;
                    m += std::abs (t);
                }
                ref[n] = a;
                mag[n] = m;
            }
            std::vector<float> y = y0;
            simd::stream_gemv_t_f16 (x.data (), W16.data (), y.data (), s.K, s.N, (size_t) s.K, 0.5f);
            char tag[64];
            std::snprintf (tag, 64, "f16 K=%d N=%d", s.K, s.N);
            ++runs;
            if (!check (y.data (), ref, mag, s.N, tag)) ++fails;
            if (f.avx2 && f.fma) { // also exercise the AVX1 f16 instantiation
                y = y0;
                simd::gemv_t_stream_f16_avx1 (x.data (), W16.data (), y.data (), s.K, s.N, (size_t) s.K, 0.5f);
                std::snprintf (tag, 64, "f16/avx1 K=%d N=%d", s.K, s.N);
                ++runs;
                if (!check (y.data (), ref, mag, s.N, tag)) ++fails;
            }
        }
    }
    // Strided ldw > K (padded rows) — prefetch addressing must still be right.
    {
        const int K = 100, N = 37, ldw = 128;
        std::vector<float> W ((size_t) N * ldw), x (K), y (N, 0.f);
        for (auto& v : W) v = nd (rng);
        for (auto& v : x) v = nd (rng);
        std::vector<double> ref (N), mag (N);
        for (int n = 0; n < N; ++n) {
            double a = 0, m = 0;
            for (int k = 0; k < K; ++k) {
                double t = (double) x[k] * W[(size_t) n * ldw + k];
                a += t;
                m += std::abs (t);
            }
            ref[n] = a;
            mag[n] = m;
        }
        simd::StreamCfg c;
        auto fn = simd::select_stream_kernel (f.avx2 && f.fma, c);
        fn (x.data (), W.data (), y.data (), K, N, ldw, 1.f, 128);
        ++runs;
        if (!check (y.data (), ref, mag, N, "ldw=128")) ++fails;
    }

    // --- Integration: compute::linear (new) must equal matmul(x, W^T) (old path)
    //     for decode (M=1), the small-batch scalar path (M=2,3), and prefill (M>=4).
    //     N>=256 exercises the threaded branch; N<256 the single-slice branch.
    {
        struct S {
            int M, K, N;
        };
        const S ss[] = {{1, 2560, 512}, {1, 100, 300}, {1, 37, 259}, {1, 64, 100}, {1, 2560, 2560}, {2, 96, 300}, {3, 96, 40}, {4, 96, 300}, {7, 130, 333}, {16, 256, 64}};
        for (auto q : ss) {
            Tensor x ({q.M, q.K}), W ({q.N, q.K});
            for (int64_t i = 0; i < x.numel (); ++i) x[i] = nd (rng);
            for (int64_t i = 0; i < W.numel (); ++i) W[i] = nd (rng);
            Tensor yo = ops::matmul (x, ops::transpose_last2 (W)); // old: copy + gemm
            Tensor yn ({q.M, q.N});
            ops::gemm (x, W, yn, 1.f, 0.f, false, true); // new: transB in place
            std::vector<double> ref (yo.numel ()), mag (yo.numel (), 1.0);
            for (int64_t i = 0; i < yo.numel (); ++i) {
                ref[i] = yo[i];
                mag[i] = std::abs ((double) yo[i]) + std::sqrt ((double) q.K);
            }
            char tag[64];
            std::snprintf (tag, 64, "linear M=%d K=%d N=%d", q.M, q.K, q.N);
            ++runs;
            if (!check (yn.data_ptr (), ref, mag, (int) yo.numel (), tag)) ++fails;
        }
    }
    // --- Thread-slice emulation: ops::gemm hands each worker an arbitrary
    //     [n0,n1) slab. The look-ahead prefetch pointers run past the slab end
    //     into a neighbour's rows; results must be unaffected.
    {
        const int K = 193, N = 1000;
        std::vector<float> W ((size_t) N * K), x (K), yf (N, 0.f), ys (N, 0.f);
        for (auto& v : W) v = nd (rng);
        for (auto& v : x) v = nd (rng);
        simd::stream_gemv_t (x.data (), W.data (), yf.data (), K, N, K, 1.f);
        const int cuts[] = {0, 101, 230, 231, 515, 999, 1000};
        for (int i = 0; i + 1 < 7; ++i)
            simd::stream_gemv_t (x.data (), W.data () + (size_t) cuts[i] * K, ys.data () + cuts[i],
                                 K, cuts[i + 1] - cuts[i], K, 1.f);
        std::vector<double> ref (yf.begin (), yf.end ()), mag (N, 1.0);
        ++runs;
        if (!check (ys.data (), ref, mag, N, "slices")) ++fails;
    }
    std::printf ("correctness: %d runs, %d failures\n\n", runs, fails);
    return fails;
}

// ------------------------------------------------------------------ benchmark
struct Pool {
    int P, K, N;
    size_t off;
    std::vector<float*> W;
    Pool (int P_, int K_, int N_, size_t off_) : P (P_), K (K_), N (N_), off (off_) {
        std::mt19937 rng (1);
        std::uniform_real_distribution<float> u (-1.f, 1.f);
        const size_t n = (size_t) K * N;
        for (int i = 0; i < P; ++i) {
            float* p = alloc_aligned (n, off);
            if (!p) {
                std::printf ("alloc failed\n");
                std::exit (1);
            }
            if (i == 0)
                for (size_t j = 0; j < n; ++j) p[j] = u (rng);
            else
                std::memcpy (p, W[0], n * 4);
            W.push_back (p);
        }
    }
    ~Pool () {
        for (auto p : W) free_aligned (p, off);
    }
    double bytes () const { return (double) K * N * 4; }
};

template <class F>
static double time_pool (Pool& pool, int reps, F&& fn) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r)
        for (int i = 0; i < pool.P; ++i) {
            auto t0 = clk::now ();
            fn (pool.W[i]);
            auto t1 = clk::now ();
            if (r > 0 || pool.P > 1) t.push_back (std::chrono::duration<double, std::milli> (t1 - t0).count ());
        }
    std::sort (t.begin (), t.end ());
    return t[t.size () / 2]; // median ms
}

static float g_sink;
static void roofline_read (float const* W, size_t n) {
    // pure streaming read, 4 independent chains: the practical ceiling for 1 thread
    __m256 a0 = _mm256_setzero_ps (), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i + 32 <= n; i += 32) {
        a0 = _mm256_add_ps (a0, _mm256_loadu_ps (W + i));
        a1 = _mm256_add_ps (a1, _mm256_loadu_ps (W + i + 8));
        a2 = _mm256_add_ps (a2, _mm256_loadu_ps (W + i + 16));
        a3 = _mm256_add_ps (a3, _mm256_loadu_ps (W + i + 24));
    }
    alignas (32) float t[8];
    _mm256_store_ps (t, _mm256_add_ps (_mm256_add_ps (a0, a1), _mm256_add_ps (a2, a3)));
    g_sink += t[0] + t[7];
}

static void bench_shape (const char* label, int K, int N, int P, int reps, size_t off) {
    Pool pool (P, K, N, off);
    std::vector<float> x (K), y (N);
    for (int i = 0; i < K; ++i) x[i] = 0.001f * (i % 97);
    auto const& f = simd::cpu_features ();
    const bool avx2 = f.avx2 && f.fma;

    std::printf ("== %s  [N=%d, K=%d]  %.1f MB/matrix  pool=%d (%.2f GB)  W misalign=%zuB\n",
                 label, N, K, pool.bytes () / 1e6, P, pool.bytes () * P / 1e9, off);
    std::printf ("   %-52s %9s %8s\n", "variant", "ms/call", "GB/s");
    auto row = [&] (const char* name, double ms) {
        std::printf ("   %-52s %9.3f %8.1f\n", name, ms, pool.bytes () / (ms * 1e6));
    };

    // The model today: materialise W^T every token, then GEMV on the copy.
    {
        Tensor xt ({1, K});
        std::memcpy (xt.data_ptr (), x.data (), K * 4);
        Tensor yt ({1, N});
        double ms = time_pool (pool, reps, [&] (float* w) {
            Tensor Wt = Tensor::from_ptr (w, {N, K});
            Tensor WT = ops::transpose_last2 (Wt);
            ops::gemm (xt, WT, yt, 1.f, 0.f, false, false);
        });
        row ("OLD  transpose_last2 + gemv (what the model does)", ms);
    }
    row ("ROOF pure streaming read (1 thread, no FMA work)",
         time_pool (pool, reps, [&] (float* w) { roofline_read (w, (size_t) K * N); }));

    if (avx2)
        row ("OLD  gemv transB, 1 FMA chain/row (no transpose)",
             time_pool (pool, reps, [&] (float* w) {
                std::fill(y.begin(), y.end(), 0.f);
                simd::gemv_avx2_row(x.data(), w, y.data(), K, N, K, 1.f, true); }));

    struct V {
        int b, l;
        const char* name;
    };
    const V vs[] = {
        {1, 0, "NEW  4x2 chains, hw-prefetch only (single buf)"},
        {1, 1, "NEW  + L1 stage T0"},
        {1, 2, "NEW  + L1 stage NTA"},
        {2, 0, "NEW  double buf: next group -> L2"},
        {2, 1, "NEW  double buf + L1 T0"},
        {3, 0, "NEW  triple buf: g+1 -> L2, g+2 -> L3"},
        {3, 1, "NEW  triple buf + L1 T0"},
        {3, 2, "NEW  triple buf + L1 NTA"},
    };
    for (auto v : vs) {
        simd::StreamCfg c;
        c.buffering = v.b;
        c.l1_hint = v.l;
        auto fn = simd::select_stream_kernel (avx2, c);
        row (v.name, time_pool (pool, reps, [&] (float* w) {
            std::fill(y.begin(), y.end(), 0.f);
            fn(x.data(), w, y.data(), K, N, (size_t)K, 1.f, 128); }));
    }

    if (simd::cpu_has_f16c ()) {
        // Half-size pool holding the SAME weights as f16 (half the bytes/token).
        const size_t n = (size_t) K * N;
        std::vector<uint16_t*> h (P);
        for (int i = 0; i < P; ++i) {
            void* p = nullptr;
            if (posix_memalign (&p, 64, n * 2 + 64)) return;
            h[i] = (uint16_t*) p;
            if (i == 0)
                f32_to_f16 (pool.W[0], h[0], n);
            else
                std::memcpy (h[i], h[0], n * 2);
        }
        std::vector<double> t;
        for (int r = 0; r < reps; ++r)
            for (int i = 0; i < P; ++i) {
                std::fill (y.begin (), y.end (), 0.f);
                auto t0 = clk::now ();
                simd::stream_gemv_t_f16 (x.data (), h[i], y.data (), K, N, (size_t) K, 1.f);
                auto t1 = clk::now ();
                t.push_back (std::chrono::duration<double, std::milli> (t1 - t0).count ());
            }
        std::sort (t.begin (), t.end ());
        double ms = t[t.size () / 2];
        std::printf ("   %-52s %9.3f %8.1f   (%.1f GB/s of f32-equivalent weights)\n",
                     "NEW  f16 weights in RAM, F16C convert", ms, pool.bytes () / 2 / (ms * 1e6),
                     pool.bytes () / (ms * 1e6));
        for (auto p : h) std::free (p);
    }
    std::printf ("\n");
}

int main (int argc, char** argv) {
    const bool quick = argc > 1 && !std::strcmp (argv[1], "quick");
    std::printf ("kernel dispatch: %s\n", simd::active_kernel_name ());
    std::printf ("hw threads: %d (bench is single-thread by design: per-thread slab behaviour)\n\n", ops::hw_threads ());
    if (run_tests () != 0) return 1;
    if (argc > 1 && !std::strcmp (argv[1], "test")) return 0; // tests only (CI / sanitizers)

    const int P = quick ? 6 : 14;
    bench_shape ("FFN up/gate (Granite-3B)", 2560, 10240, P, 3, 0);
    bench_shape ("FFN down", 10240, 2560, P, 3, 0);
    bench_shape ("attn q/o proj", 2560, 2560, quick ? 24 : 56, 3, 0);
    bench_shape ("lm_head (vocab 49155)", 2560, 49155, 2, 5, 0);

    // Alignment: `new float[]` for large blocks / raw file offsets are NOT 64B
    // aligned. 16B offset => ~half of the 32B loads straddle a cache line.
    bench_shape ("FFN up/gate, MISALIGNED W (16B off)", 2560, 10240, P, 3, 16);
    return g_sink == 12345.f; // keep roofline loop alive
}

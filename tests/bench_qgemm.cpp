// Quantised GEMM benchmark (Phase 1 baseline / Phase 3 tables): median, min, max over >= 11 timed runs per cell.
//   bench_qgemm            smoke mode (tiny, 3 runs; what ctest runs)
//   bench_qgemm --full     N=K=4096, 11 runs after 2 warm-ups, markdown tables on stdout
// Run it under each environment you want to compare, e.g.
//   bench_qgemm --full                       default dispatch (fused for M <= 8, dequantise+GEMM above)
//   NF_QGEMM=off bench_qgemm --full          portable path only
//   NF_QK_ISA=avx1 bench_qgemm --full        force the AVX1 kernels on an AVX2 machine
//   NF_QGEMM_MAX_M=64 bench_qgemm --full     fused kernels for every M in the table
// GPU (end to end through compute::linear, i.e. what the engine really does, host<->device copies of activations included):
//   bench_qgemm --full --gpu opencl          f32 weights cached on the device (default engine path)
//   NF_GPU_PACKED=1 bench_qgemm --full --gpu opencl     packed weights decoded on the device (M <= NF_GPU_PACKED_MAX_M, default 16)
//   ... --gpu sycl  likewise. Optional: NF_GPU_PACKED_LS=16|32|64 work-group size of the packed OpenCL kernel.
#include "transformer.hpp"
#include "quant_gemm.hpp"
#include "backend.hpp"
#include <algorithm>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
using namespace nf;

int main (int argc, char** argv) {
    bool full = false;
    std::string gpu;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp (argv[i], "--full"))
            full = true;
        else if (!std::strcmp (argv[i], "--gpu") && i + 1 < argc)
            gpu = argv[++i];
    }
    if (!gpu.empty ()) {
        auto& reg = backend::BackendRegistry::instance ();
        bool ok = true;
        if (gpu == "opencl")
            ok = reg.try_opencl ();
        else if (gpu == "sycl")
            ok = reg.try_sycl ();
        else if (gpu == "cpu")
            reg.set_cpu ();
        else {
            std::fprintf (stderr, "--gpu opencl|sycl|cpu\n");
            return 2;
        }
        if (!ok) {
            std::printf ("backend '%s' unavailable -> UNVALIDATED\n", gpu.c_str ());
            return 2;
        }
        std::printf ("* GPU mode: %s\n", backend::active_backend ().device_info ().c_str ());
    }
    if (!gpu.empty () && gpu != "cpu" && full) {
        // Ramp the GPU clocks up before anything is timed: on a shared / cloud GPU (Colab T4) the first ~second of work runs at idle clocks and
        // made the first benchmark step look 1.3-1.5x slower than the identical later ones. Large f32 GEMMs for ~0.6 s (at least 5 runs).
        const int WN = 4096, WK = 4096;
        Tensor Wf = Tensor::uninit (Shape{WN, WK});
        for (int64_t i = 0; i < Wf.numel (); ++i) Wf.data_ptr ()[i] = 0.001f * (float) (i % 97);
        Tensor Aw = Tensor::uninit (Shape{64, WK});
        for (int64_t i = 0; i < Aw.numel (); ++i) Aw.data_ptr ()[i] = 0.01f * (float) (i % 13);
        const auto t0 = std::chrono::steady_clock::now ();
        int it = 0;
        while (it < 5 || std::chrono::duration<double> (std::chrono::steady_clock::now () - t0).count () < 0.6) {
            Tensor R = compute::linear (Aw, Wf);
            (void) R;
            ++it;
        }
        std::printf ("* GPU warm-up: %d large GEMMs in %.2f s\n", it, std::chrono::duration<double> (std::chrono::steady_clock::now () - t0).count ());
    }
    const int N = full ? 4096 : 512, K = full ? 4096 : 512, G = 32, reps = full ? 11 : 3, warm = full ? 2 : 1;
    const char* envs[] = {"NF_QGEMM", "NF_QGEMM_MAX_M", "NF_QK_ISA", "NF_F16C"};
    std::printf ("### Quantised GEMM benchmark (%s)\n\n", full ? "full" : "smoke");
    std::printf ("* N=K=%d, group %d, %d timed runs (median / min / max), %d warm-ups, hardware threads: %u\n", N, G, reps, warm, std::thread::hardware_concurrency ());
    std::printf ("* detected kernel set: %d (2 = AVX2+FMA+F16C, 1 = AVX1+F16C, 0 = none), in use: %d\n", simd::qk_isa_hw (), simd::qk_isa ());
    std::printf ("* env:");
    for (const char* e : envs) std::printf (" %s=%s", e, std::getenv (e) ? std::getenv (e) : "-");
    std::printf ("\n");
#if defined(_MSC_VER)
    std::printf ("* compiler: MSVC-compatible %d\n", (int) _MSC_VER);
#else
    std::printf ("* compiler: %s\n", __VERSION__);
#endif
#if defined(__AVX2__)
    std::printf ("* compiled with AVX2 enabled for the host code\n");
#elif defined(__AVX__)
    std::printf ("* compiled with AVX enabled for the host code\n");
#endif
    std::printf ("\n| format | M | path | median ms | min ms | max ms | spread %% | packed GB/s (median) |\n|---|---|---|---|---|---|---|---|\n");
    const uint8_t dts[] = {NFW_DTYPE_INT8, NFW_DTYPE_INT4, NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP8_E5M2, NFW_DTYPE_FP4_E2M1, NFW_DTYPE_NF4};
    for (uint8_t dt : dts) {
        const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
        std::shared_ptr<uint16_t> buf (new uint16_t[(size_t) (quant::payload_bytes (dt, (int64_t) N * K, K, G) + 1) / 2](), std::default_delete<uint16_t[]> ());
        uint8_t* codes = reinterpret_cast<uint8_t*> (buf.get ());
        uint16_t* scales = reinterpret_cast<uint16_t*> (codes + quant::code_bytes (dt, N, K));
        std::mt19937 r (1);
        std::normal_distribution<float> nd (0, 1);
        std::vector<float> w (K);
        for (int n = 0; n < N; ++n) {
            for (auto& v : w) v = nd (r);
            quant::quantize_row (dt, w.data (), K, G, codes + n * rb, scales + n * nb);
        }
        Tensor W = Tensor::from_quant_ptr (dt, G, codes, scales, Shape{N, K}, buf, SFMT_F16);
        const double packed_bytes = (double) (rb * N + nb * N * 2);
        for (int M : {1, 2, 8, 9, 64}) {
            Tensor A = Tensor::uninit (Shape{M, K});
            for (int64_t i = 0; i < A.numel (); ++i) A.data_ptr ()[i] = nd (r);
            Tensor C = Tensor::uninit (Shape{M, N});
            std::vector<double> t;
            for (int i = 0; i < warm + reps; ++i) {
                const auto a = std::chrono::steady_clock::now ();
                if (gpu.empty ())
                    ops::gemm_quant_t (A, W, C);
                else {
                    Tensor R = compute::linear (A, W);
                    (void) R;
                }
                const double ms = std::chrono::duration<double, std::milli> (std::chrono::steady_clock::now () - a).count ();
                if (i >= warm) t.push_back (ms);
            }
            std::sort (t.begin (), t.end ());
            const double med = t[t.size () / 2];
            const bool fused = simd::qgemm_choose (dt, G, K, M) == simd::QPath::Fused;
            const char* pe = std::getenv ("NF_GPU_PACKED");
            const int pm = std::getenv ("NF_GPU_PACKED_MAX_M") ? std::atoi (std::getenv ("NF_GPU_PACKED_MAX_M")) : 4096;
            const char* pw = std::getenv ("NF_GPU_WEIGHTS");
            const bool full_pk = pw && std::string (pw) == "packed";
            const bool gpu_packed = !gpu.empty () && ((full_pk && (M <= pm || gpu == "sycl")) || (!(pe && std::string (pe) == "0") && M <= pm));
            std::printf ("| %s | %d | %s | %.3f | %.3f | %.3f | %.1f | %.2f |\n", dtype_name (dt), M, !gpu.empty () ? (gpu_packed ? "gpu packed" : "gpu f32") : (fused ? "fused" : "dequant+gemm"), med, t.front (), t.back (),
                         100.0 * (t.back () - t.front ()) / med, packed_bytes / (med * 1e6));
        }
    }
    if (!gpu.empty ()) {
        const std::string c = backend::active_backend ().capabilities ();
        const size_t p = c.find ("packed quant gemm");
        if (p != std::string::npos) std::printf ("\n%s\n", c.substr (p, c.find ('\n', p) - p).c_str ());
    }
    return 0;
}

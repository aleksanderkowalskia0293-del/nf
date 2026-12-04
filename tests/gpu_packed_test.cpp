// Packed-decode GPU GEMM: correctness + A/B benchmark against an f32-resident-weight kernel of identical structure.
//   gpu_packed_test emu                          host emulation of the SYCL/OpenCL lane algorithm (any CPU)
//   gpu_packed_test opencl [platform] [device] [--bench]       (build with -DNF_USE_OPENCL ... -lOpenCL)
//   gpu_packed_test sycl [--bench]                              (build with -DNF_USE_SYCL and a SYCL compiler)
// Exit: 0 pass, 1 failures, 2 backend unavailable.
#include "quant.hpp"
#include "gpu_packed_decode.hpp"
#if defined(NF_USE_OPENCL)
#  include "opencl_packed_gemm.hpp"
#endif
#if defined(NF_USE_SYCL)
#  include "sycl_packed_gemm.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>
using namespace nf;

static const uint8_t kQ[] = {NFW_DTYPE_INT8, NFW_DTYPE_INT4, NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP8_E5M2, NFW_DTYPE_FP4_E2M1, NFW_DTYPE_NF4};
static int kind_of (uint8_t dt) {
    switch (dt) {
        case NFW_DTYPE_INT8: return pk::K_INT8;
        case NFW_DTYPE_INT4: return pk::K_INT4;
        case NFW_DTYPE_FP8_E4M3: return pk::K_E4M3;
        case NFW_DTYPE_FP8_E5M2: return pk::K_E5M2;
        case NFW_DTYPE_FP4_E2M1: return pk::K_FP4;
        default: return pk::K_NF4;
    }
}
using RunFn = std::function<void (uint8_t, uint8_t, int, int, int, const std::vector<uint8_t>&, const std::vector<uint16_t>&, const std::vector<float>&, int, std::vector<float>&)>;
static int g_bad = 0, g_chk = 0;
static uint32_t bits (float f) {
    uint32_t u;
    std::memcpy (&u, &f, 4);
    return u;
}

// Host emulation: identical lane striping + tree-reduction order as the kernels.
static void emu_run (uint8_t dt, uint8_t sf, int G, int N, int K, const std::vector<uint8_t>& c, const std::vector<uint16_t>& s,
                     const std::vector<float>& X, int M, std::vector<float>& Y) {
    const int kind = kind_of (dt);
    const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
    Y.assign ((size_t) M * N, 0.f);
    for (int n = 0; n < N; ++n)
        for (int m0 = 0; m0 < M; m0 += pk::MT) {
            float part[pk::LS][pk::MT];
            for (int l = 0; l < pk::LS; ++l) pk::lane_partial (kind, sf, &c[(size_t) (n * rb)], &s[(size_t) (n * nb)], quant::nf4_table (), X.data (), M, m0, K, G, l, part[l]);
            for (int i = 0; i < pk::MT && m0 + i < M; ++i) {
                float red[pk::LS];
                for (int l = 0; l < pk::LS; ++l) red[l] = part[l][i];
                for (int st = pk::LS / 2; st > 0; st >>= 1)
                    for (int l = 0; l < st; ++l) red[l] += red[l + st];
                Y[(size_t) (m0 + i) * N + n] = red[0];
            }
        }
}

static void check_gemm (const char* name, const RunFn& run, double tol) {
    double worst = 0;
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2})
            for (int G : {32, 48, 16})
                for (int K : {31, 100, 1000})
                    for (int M : {1, 2, 9, 17}) {
                        const int N = 70;
                        const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
                        std::vector<uint8_t> c ((size_t) (rb * N));
                        std::vector<uint16_t> s ((size_t) (nb * N));
                        std::mt19937 r (7 + K);
                        std::normal_distribution<float> nd (0, 1);
                        std::vector<float> w (K), X ((size_t) M * K), Y;
                        for (int n = 0; n < N; ++n) {
                            for (auto& v : w) v = nd (r);
                            quant::quantize_row (dt, w.data (), K, G, &c[(size_t) (n * rb)], &s[(size_t) (n * nb)], sf);
                        }
                        for (auto& v : X) v = nd (r);
                        run (dt, sf, G, N, K, c, s, X, M, Y);
                        for (int n = 0; n < N; ++n) {
                            quant::dequant_row (dt, &c[(size_t) (n * rb)], &s[(size_t) (n * nb)], K, G, w.data (), sf);
                            for (int m = 0; m < M; ++m) {
                                double sum = 0, mag = 0;
                                for (int k = 0; k < K; ++k) {
                                    const double t = (double) X[(size_t) m * K + k] * w[k];
                                    sum += t;
                                    mag += std::fabs (t);
                                }
                                const double e = std::fabs (Y[(size_t) m * N + n] - sum) / std::max (mag, 1e-30);
                                worst = std::max (worst, e);
                                ++g_chk;
                                if (!(e <= tol)) {
                                    if (g_bad++ < 6) std::printf ("  FAIL %s %s sf=%d G=%d K=%d M=%d n=%d err=%.3g\n", name, dtype_name (dt), sf, G, K, M, n, e);
                                }
                            }
                        }
                    }
    std::printf ("  %-7s GEMM vs double reference: worst normalised error %.3e (tol %.0e)\n", name, worst, tol);
}

// Every code of every format through the GEMM (one-hot x, scale 1.0): value, NaN, inf and zero must match quant.hpp's table.
static void check_codes (const char* name, const RunFn& run) {
    for (uint8_t dt : kQ)
        for (uint8_t sf : {SFMT_F16, SFMT_POW2}) {
            const int nc = dtype_is_4bit (dt) ? 16 : 256, K = 32, G = 32;
            const int64_t rb = quant::row_bytes (dt, K);
            std::vector<uint8_t> c ((size_t) (rb * nc), 0);
            std::vector<uint16_t> s ((size_t) nc, sf ? 0x3F80 : 0x3C00);
            std::vector<float> X (3 * K, 0.f), Y;
            for (int n = 0; n < nc; ++n)
                for (int k = 0; k < K; ++k) {
                    if (dtype_is_4bit (dt))
                        c[(size_t) (n * rb + (k >> 1))] |= (uint8_t) ((k & 1) ? (n << 4) : n);
                    else
                        c[(size_t) (n * rb + k)] = (uint8_t) n;
                }
            X[0 * K + 0] = 1.f;
            X[1 * K + 1] = 1.f;
            X[2 * K + 31] = 1.f;
            run (dt, sf, G, nc, K, c, s, X, 3, Y);
            int bad = 0;
            for (int n = 0; n < nc; ++n) {
                float ref[32];
                quant::dequant_row (dt, &c[(size_t) (n * rb)], &s[(size_t) n], K, G, ref, sf);
                for (int m = 0; m < 3; ++m) {
                    const float want = ref[m == 0 ? 0 : m == 1 ? 1
                                                               : 31],
                                got = Y[(size_t) m * nc + n];
                    ++g_chk;
                    // one-hot x: other lanes contribute x=0 * finite = 0; a NaN code anywhere in the row makes the output NaN (0*NaN), inf*0 = NaN too
                    const bool row_nan = std::isnan (ref[0]) || std::isnan (ref[1]) || std::isnan (ref[31]) || std::isinf (ref[0]) || std::isinf (ref[1]) || std::isinf (ref[31]);
                    const bool ok = row_nan ? std::isnan (got) || (std::isinf (want) && got == want) : got == want;
                    if (!ok && bad++ < 3) std::printf ("  FAIL %s codes %s sf=%d code=%d m=%d got=%g want=%g\n", name, dtype_name (dt), sf, n, m, got, want);
                }
            }
            g_bad += bad;
        }
    std::printf ("  %-7s special/all-code decode: %s\n", name, g_bad ? "FAILURES above" : "ok (every code, both scale formats)");
}

#if defined(NF_USE_OPENCL)
static const char* kF32Cl = R"CLC(
#define LS 64
#define VK 8
#define MT 8
__kernel __attribute__((reqd_work_group_size(LS,1,1))) void gemm_f32(__global const float* W, __global const float* X, __global float* Y, int M, int K, int N) {
    const int n = get_group_id(0), m0 = get_group_id(1) * MT, l = get_local_id(0);
    float acc[MT]; for (int i = 0; i < MT; ++i) acc[i] = 0.f;
    for (int k = l * VK; k < K; k += LS * VK)
        for (int i = 0; i < MT; ++i) { int m = m0 + i; if (m >= M) break; for (int j = 0; j < VK; ++j) if (k + j < K) acc[i] += X[(long)m * K + k + j] * W[(long)n * K + k + j]; }
    __local float red[MT * LS];
    const int mc = min(MT, M - m0);
    for (int i = 0; i < mc; ++i) red[i * LS + l] = acc[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = LS / 2; s > 0; s >>= 1) { if (l < s) for (int i = 0; i < mc; ++i) red[i * LS + l] += red[i * LS + l + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (l == 0) for (int i = 0; i < mc; ++i) Y[(long)(m0 + i) * N + n] = red[i * LS];
}
)CLC";
static void bench_opencl (backend::OpenCLPackedGemm& g) {
    cl_int e;
    const char* src = kF32Cl;
    cl_program p = clCreateProgramWithSource (g.ctx, 1, &src, nullptr, &e);
    NF_CL_CHECK (e);
    NF_CL_CHECK (clBuildProgram (p, 1, &g.dev, "-cl-std=CL1.2", nullptr, nullptr));
    cl_kernel kf = clCreateKernel (p, "gemm_f32", &e);
    NF_CL_CHECK (e);
    std::printf ("  bench N=K=4096, median of 21 device-timed launches (weights and activations resident on device); packed ms for LS = lanes per work-group\n");
    std::printf ("  %-9s %3s | packed LS=16  LS=32  LS=64 | best | f32 ms  best speedup | MB packed vs f32\n", "format", "M");
    for (uint8_t dt : {NFW_DTYPE_INT8, NFW_DTYPE_INT4, NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP4_E2M1})
        for (int M : {1, 8}) {
            const int N = 4096, K = 4096, G = 32;
            const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
            std::vector<uint8_t> c ((size_t) (rb * N));
            std::vector<uint16_t> s ((size_t) (nb * N));
            std::vector<float> w (K), X ((size_t) M * K, 0.5f), Wf ((size_t) N * K);
            std::mt19937 r (1);
            std::normal_distribution<float> nd (0, 1);
            for (int n = 0; n < N; ++n) {
                for (auto& v : w) v = nd (r);
                quant::quantize_row (dt, w.data (), K, G, &c[(size_t) (n * rb)], &s[(size_t) (n * nb)], SFMT_F16);
                quant::dequant_row (dt, &c[(size_t) (n * rb)], &s[(size_t) (n * nb)], K, G, &Wf[(size_t) n * K]);
            }
            auto pw = g.upload (dt, SFMT_F16, G, N, K, c.data (), s.data ());
            cl_mem bx = clCreateBuffer (g.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, X.size () * 4, X.data (), &e), by = clCreateBuffer (g.ctx, CL_MEM_WRITE_ONLY, (size_t) M * N * 4, nullptr, &e),
                   bw = clCreateBuffer (g.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, Wf.size () * 4, Wf.data (), &e);
            double best = 1e30;
            int bestls = 0;
            double med[3];
            int idx = 0;
            g.set_m1_nc (1); // baseline sweep: one column per work-group
            for (int ls : {16, 32, 64}) {
                g.set_ls (ls);
                std::vector<double> tp;
                for (int rep = 0; rep < 21; ++rep) tp.push_back (g.launch (pw, bx, M, by));
                std::sort (tp.begin (), tp.end ());
                med[idx++] = tp[10];
                if (tp[10] < best) {
                    best = tp[10];
                    bestls = ls;
                }
            }
            // M == 1: several columns per work-group share the activation load
            double b2 = 1e30;
            int bl2 = 0, bn2 = 0;
            if (M == 1)
                for (int nc : {2, 4, 8})
                    for (int ls : {16, 32, 64}) {
                        g.set_ls (ls);
                        g.set_m1_nc (nc);
                        std::vector<double> tp;
                        for (int rep = 0; rep < 21; ++rep) tp.push_back (g.launch (pw, bx, M, by));
                        std::sort (tp.begin (), tp.end ());
                        if (tp[10] < b2) {
                            b2 = tp[10];
                            bl2 = ls;
                            bn2 = nc;
                        }
                    }
            g.set_ls (64);
            g.set_m1_nc (0);
            std::vector<double> tf;
            for (int rep = 0; rep < 21; ++rep) {
                int Mi = M, Ki = K, Ni = N;
                clSetKernelArg (kf, 0, sizeof bw, &bw);
                clSetKernelArg (kf, 1, sizeof bx, &bx);
                clSetKernelArg (kf, 2, sizeof by, &by);
                clSetKernelArg (kf, 3, 4, &Mi);
                clSetKernelArg (kf, 4, 4, &Ki);
                clSetKernelArg (kf, 5, 4, &Ni);
                size_t gs[2] = {(size_t) N * 64, (size_t) ((M + 7) / 8)}, ls[2] = {64, 1};
                cl_event ev;
                clEnqueueNDRangeKernel (g.q, kf, 2, nullptr, gs, ls, 0, nullptr, &ev);
                clWaitForEvents (1, &ev);
                cl_ulong t0, t1;
                clGetEventProfilingInfo (ev, CL_PROFILING_COMMAND_START, 8, &t0, nullptr);
                clGetEventProfilingInfo (ev, CL_PROFILING_COMMAND_END, 8, &t1, nullptr);
                clReleaseEvent (ev);
                tf.push_back ((t1 - t0) * 1e-6);
            }
            std::sort (tf.begin (), tf.end ());
            std::printf ("  %-9s %3d | %9.3f %6.3f %6.3f | LS=%-3d| %7.3f  %6.2fx        | %7.1f vs %7.1f", dtype_name (dt), M, med[0], med[1], med[2], bestls, tf[10], tf[10] / best, pw.bytes / 1048576.0, Wf.size () * 4 / 1048576.0);
            if (M == 1) std::printf ("   | NC sweep best: NC=%d LS=%d -> %.3f ms (%.2fx vs f32)", bn2, bl2, b2, tf[10] / b2);
            std::printf ("\n");
            g.release (pw);
            clReleaseMemObject (bx);
            clReleaseMemObject (by);
            clReleaseMemObject (bw);
        }
}
#endif

#if defined(NF_USE_SYCL)
static void bench_sycl (backend::SyclPackedGemm& g) {
    std::printf ("  bench N=K=4096, median of 21 launches (%s)\n  %-9s %3s | packed ms  f32 ms  speedup | packed GB/s | MB packed vs f32\n", g.profiling ? "device timestamps" : "HOST timing, includes launch overhead", "format", "M");
    for (uint8_t dt : {NFW_DTYPE_INT8, NFW_DTYPE_INT4, NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP4_E2M1})
        for (int M : {1, 8}) {
            const int N = 4096, K = 4096, G = 32;
            const int64_t rb = quant::row_bytes (dt, K), nb = quant::blocks_per_row (K, G);
            std::vector<uint8_t> c ((size_t) (rb * N));
            std::vector<uint16_t> s ((size_t) (nb * N));
            std::vector<float> w (K), X ((size_t) M * K, 0.5f), Wf ((size_t) N * K);
            std::mt19937 r (1);
            std::normal_distribution<float> nd (0, 1);
            for (int n = 0; n < N; ++n) {
                for (auto& v : w) v = nd (r);
                quant::quantize_row (dt, w.data (), K, G, &c[(size_t) (n * rb)], &s[(size_t) (n * nb)], SFMT_F16);
                quant::dequant_row (dt, &c[(size_t) (n * rb)], &s[(size_t) (n * nb)], K, G, &Wf[(size_t) n * K]);
            }
            auto pw = g.upload (dt, SFMT_F16, G, N, K, c.data (), s.data ());
            sycl::buffer<float, 1> bx (X.data (), sycl::range<1> (X.size ())), bw (Wf.data (), sycl::range<1> (Wf.size ())), by (sycl::range<1> ((size_t) M * N));
            std::vector<double> tp, tf;
            for (int rep = 0; rep < 21; ++rep) {
                tp.push_back (g.launch (pw, bx, M, by));
                tf.push_back (g.launch_f32 (bw, bx, M, N, K, by));
            }
            std::sort (tp.begin (), tp.end ());
            std::sort (tf.begin (), tf.end ());
            std::printf ("  %-9s %3d | %8.3f  %7.3f  %6.2fx | %10.1f  | %7.1f vs %7.1f\n", dtype_name (dt), M, tp[10], tf[10], tf[10] / tp[10], pw.bytes / (tp[10] * 1e6), pw.bytes / 1048576.0, Wf.size () * 4 / 1048576.0);
            g.release (pw);
        }
}
#endif

int main (int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "emu";
    bool bench = false;
    std::vector<int> nums;
    std::string sel; // sel: cpu | gpu
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp (argv[i], "--bench"))
            bench = true;
        else if (!std::strcmp (argv[i], "cpu") || !std::strcmp (argv[i], "gpu"))
            sel = argv[i];
        else
            nums.push_back (std::atoi (argv[i]));
    }
    if (mode == "emu") {
        std::printf ("host emulation of the lane algorithm\n");
        check_gemm ("emu", emu_run, 2e-6);
        check_codes ("emu", emu_run);
    }
#if defined(NF_USE_OPENCL)
    else if (mode == "opencl") {
        try {
            // usage: opencl [gpu|cpu | <platform> <device>] [--bench]; all devices are listed first
            int plat = nums.size () > 0 ? nums[0] : 0, dev = nums.size () > 1 ? nums[1] : 0;
            const auto all = backend::OpenCLPackedGemm::enumerate ();
            for (auto& i : all) std::printf ("  opencl device [%d %d] (%s): %s  [%s]\n", i.p, i.d, (i.type & CL_DEVICE_TYPE_GPU) ? "gpu" : (i.type & CL_DEVICE_TYPE_CPU) ? "cpu"
                                                                                                                                                                         : "other",
                                             i.name.c_str (), i.version.c_str ());
            if (!sel.empty ()) {
                const cl_device_type want = sel == "gpu" ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_CPU;
                bool found = false;
                for (auto& i : all)
                    if ((i.type & want) && !found) {
                        plat = i.p;
                        dev = i.d;
                        found = true;
                    }
                if (!found) {
                    std::printf ("no OpenCL %s device found -> UNVALIDATED\n", sel.c_str ());
                    return 2;
                }
            }
            backend::OpenCLPackedGemm g (plat, dev);
            std::printf ("OpenCL device: %s\n  %s\n", g.device_name.c_str (), g.caps ().c_str ());
            RunFn run = [&] (uint8_t dt, uint8_t sf, int G, int N, int K, const std::vector<uint8_t>& c, const std::vector<uint16_t>& s, const std::vector<float>& X, int M, std::vector<float>& Y) {
                auto w = g.upload(dt, sf, G, N, K, c.data(), s.data()); Y.assign((size_t)M * N, 0.f); g.run(w, X.data(), M, Y.data()); g.release(w); };
            check_gemm ("opencl", run, 1e-5);
            check_codes ("opencl", run);
            if (bench) bench_opencl (g);
        }
        catch (const std::exception& e) {
            std::printf ("OpenCL unavailable / failed: %s -> UNVALIDATED\n", e.what ());
            return 2;
        }
    }
#endif
#if defined(NF_USE_SYCL)
    else if (mode == "sycl") {
        try {
            // usage: sycl [cpu|gpu|<index>] [--bench]. All devices are listed (GPUs first, then CPUs/others); with no selector the first
            // one on which a queue can be created is used, so an old GPU the SYCL runtime rejects falls through to the CPU device.
            std::vector<sycl::device> devs;
            std::vector<std::string> kinds;
            for (auto t : {sycl::info::device_type::gpu, sycl::info::device_type::cpu, sycl::info::device_type::accelerator})
                for (auto& d : sycl::device::get_devices (t)) {
                    devs.push_back (d);
                    kinds.push_back (t == sycl::info::device_type::gpu ? "gpu" : t == sycl::info::device_type::cpu ? "cpu"
                                                                                                                   : "accel");
                }
            // Several OpenCL runtimes can be installed side by side (e.g. a legacy OpenCL 1.2 CPU runtime next to the modern oneAPI 3.0 one).
            // Legacy 1.x devices cannot consume the SPIR-V that DPC++ emits, so they are only used when selected explicitly by index.
            std::vector<bool> legacy;
            for (auto& d : devs) {
                std::string v;
                try {
                    v = d.get_info<sycl::info::device::version> ();
                }
                catch (...) {
                }
                legacy.push_back (v.find ("OpenCL 1.") != std::string::npos);
            }
            for (size_t i = 0; i < devs.size (); ++i) {
                std::string v;
                try {
                    v = devs[i].get_info<sycl::info::device::version> () + " / driver " + devs[i].get_info<sycl::info::device::driver_version> ();
                }
                catch (...) {
                }
                std::printf ("  sycl device [%zu] (%s)%s: %s  [%s]\n", i, kinds[i].c_str (), legacy[i] ? " LEGACY" : "", backend::SyclPackedGemm::describe (devs[i]).c_str (), v.c_str ());
            }
            std::unique_ptr<backend::SyclPackedGemm> gp;
            std::string errs;
            for (int pass = 0; pass < 2 && !gp; ++pass) // pass 0: modern devices only; pass 1: anything (legacy last)
                for (size_t i = 0; i < devs.size () && !gp; ++i) {
                    if (!nums.empty () && (size_t) nums[0] != i) continue;
                    if (!sel.empty () && kinds[i] != sel) continue;
                    if (nums.empty () && pass == 0 && legacy[i]) continue;
                    try {
                        gp.reset (new backend::SyclPackedGemm (devs[i]));
                        std::printf ("using device [%zu]\n", i);
                    }
                    catch (const std::exception& e) {
                        errs += "  device [" + std::to_string (i) + "]: " + e.what () + "\n";
                    }
                }
            if (!gp) {
                std::printf ("no usable SYCL device:\n%s -> UNVALIDATED\n", errs.c_str ());
                std::fflush (stdout);
                std::_Exit (2);
            }
            backend::SyclPackedGemm& g = *gp;
            std::printf ("SYCL device: %s\n  %s\n", backend::SyclPackedGemm::describe (g.q.get_device ()).c_str (), g.caps ().c_str ());
            std::printf ("  kernel image compatible with this device: %s\n", g.kernels_compatible () ? "yes" : "NO");
            if (!g.kernels_compatible () || std::getenv ("NF_SYCL_DIAG")) g.diagnose ();
            if (!g.kernels_compatible ()) {
                std::printf ("  The executable has no device image this device can load. Check that the target is built with plain -fsycl (JIT SPIR-V),\n"
                             "  not an AOT-only -fsycl-targets list that excludes this device -> UNVALIDATED\n");
                std::fflush (stdout);
                std::_Exit (2);
            }
            RunFn run = [&] (uint8_t dt, uint8_t sf, int G, int N, int K, const std::vector<uint8_t>& c, const std::vector<uint16_t>& s, const std::vector<float>& X, int M, std::vector<float>& Y) {
                auto w = g.upload(dt, sf, G, N, K, c.data(), s.data()); Y.assign((size_t)M * N, 0.f); g.run(w, X.data(), M, Y.data()); g.release(w); };
            check_gemm ("sycl", run, 1e-5);
            check_codes ("sycl", run);
            std::printf ("  timing source: %s\n", g.profiling ? "device timestamps" : "HOST clock (device timestamps unavailable on this runtime; includes launch overhead)");
            if (bench) bench_sycl (g);
            // Report and leave without running the SYCL runtime's teardown: in the 20261115 newer-hardware run this process produced NO stdout
            // (piped, fully buffered) yet exited 0, so an unflushed result looked like a pass. Flush explicitly, then skip destructors.
            std::printf ("%s: %d outputs checked, %d failures -> %s\n", mode.c_str (), g_chk, g_bad, g_bad ? "FAIL" : "PASS");
            std::fflush (stdout);
            std::fflush (stderr);
            std::_Exit (g_bad ? 1 : 0);
        }
        catch (const std::exception& e) {
            // Skip destructors: unwinding SYCL buffers/queues after a failed submit can hit R6025 (pure virtual call) inside the runtime.
            std::printf ("SYCL unavailable / failed: %s -> UNVALIDATED\n", e.what ());
            std::fflush (stdout);
            std::_Exit (2);
        }
    }
#endif
    else {
        std::printf ("mode '%s' not available in this build (emu%s%s)\n", mode.c_str (),
#if defined(NF_USE_OPENCL)
                     ", opencl",
#else
                     "",
#endif
#if defined(NF_USE_SYCL)
                     ", sycl"
#else
                     ""
#endif
        );
        return 2;
    }
    std::printf ("%s: %d outputs checked, %d failures -> %s\n", mode.c_str (), g_chk, g_bad, g_bad ? "FAIL" : "PASS");
    return g_bad ? 1 : 0;
}

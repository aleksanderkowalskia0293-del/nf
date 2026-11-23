// Correctness (and optional timing) of the opt-in OpenCL kernel gemm_nt (include/backend/opencl_gemm_nt.hpp) against a double reference.
//   test_gemm_nt            : correctness over odd shapes, both tile variants (BM 32 / 64), beta 0 and beta != 0
//   test_gemm_nt --bench    : also times N=K=4096 for M = 2, 8, 32, 64 (device-timestamped when the queue supports profiling)
// Exit codes: 0 pass, 1 fail, 77 no OpenCL device (ctest SKIP).
#include "opencl_gemm_nt.hpp"
#include <CL/cl.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>
#include <string>
#include <algorithm>

static int g_bad = 0, g_chk = 0;
int main (int argc, char** argv) {
    bool bench = argc > 1 && !std::strcmp (argv[1], "--bench");
    cl_uint np = 0;
    clGetPlatformIDs (0, nullptr, &np);
    if (!np) {
        std::printf ("no OpenCL platform -> SKIPPED\n");
        return 77;
    }
    std::vector<cl_platform_id> ps (np);
    clGetPlatformIDs (np, ps.data (), nullptr);
    cl_device_id dev = nullptr;
    for (int pass = 0; pass < 2 && !dev; ++pass)
        for (auto p : ps) {
            cl_device_id d;
            if (clGetDeviceIDs (p, pass == 0 ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_ALL, 1, &d, nullptr) == CL_SUCCESS) {
                dev = d;
                break;
            }
        }
    if (!dev) {
        std::printf ("no OpenCL device -> SKIPPED\n");
        return 77;
    }
    char nm[256] = {0};
    clGetDeviceInfo (dev, CL_DEVICE_NAME, sizeof nm, nm, nullptr);
    std::printf ("device: %s\n", nm);
    cl_int err;
    cl_context ctx = clCreateContext (nullptr, 1, &dev, nullptr, nullptr, &err);
    cl_command_queue q = clCreateCommandQueue (ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    if (!ctx || !q) {
        std::printf ("context/queue failed -> SKIPPED\n");
        return 77;
    }
    cl_kernel kern[2];
    cl_program prog[2];
    for (int i = 0; i < 2; ++i) {
        const char* src = nf::backend::opencl::GEMM_NT_SOURCE;
        size_t len = std::strlen (src);
        prog[i] = clCreateProgramWithSource (ctx, 1, &src, &len, &err);
        std::string opt = std::string ("-DBM=") + (i ? "64" : "32") + " -DBN=64";
        if (clBuildProgram (prog[i], 1, &dev, opt.c_str (), nullptr, nullptr) != CL_SUCCESS) {
            char log[8192] = {0};
            clGetProgramBuildInfo (prog[i], dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, nullptr);
            std::printf ("BUILD FAILED (BM=%d):\n%s\n", i ? 64 : 32, log);
            return 1;
        }
        kern[i] = clCreateKernel (prog[i], "gemm_nt", &err);
    }
    std::mt19937 rng (1234);
    std::uniform_real_distribution<float> U (-1.f, 1.f);
    auto run = [&] (int bi, int M, int N, int K, float alpha, float beta, const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, double* ms) {
        const int BM = bi ? 64 : 32, BN = 64;
        cl_mem a = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, A.size () * 4, (void*) A.data (), &err);
        cl_mem b = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, B.size () * 4, (void*) B.data (), &err);
        cl_mem c = clCreateBuffer (ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, C.size () * 4, C.data (), &err);
        cl_kernel k = kern[bi];
        clSetKernelArg (k, 0, 4, &M);
        clSetKernelArg (k, 1, 4, &N);
        clSetKernelArg (k, 2, 4, &K);
        clSetKernelArg (k, 3, 4, &alpha);
        clSetKernelArg (k, 4, 4, &beta);
        clSetKernelArg (k, 5, sizeof a, &a);
        clSetKernelArg (k, 6, sizeof b, &b);
        clSetKernelArg (k, 7, sizeof c, &c);
        size_t loc[2] = {16, 16}, glob[2] = {((size_t (N) + BN - 1) / BN) * 16, ((size_t (M) + BM - 1) / BM) * 16};
        cl_event ev;
        err = clEnqueueNDRangeKernel (q, k, 2, nullptr, glob, loc, 0, nullptr, &ev);
        if (err != CL_SUCCESS) {
            std::printf ("enqueue failed %d\n", err);
            std::exit (1);
        }
        clFinish (q);
        if (ms) {
            cl_ulong t0 = 0, t1 = 0;
            clGetEventProfilingInfo (ev, CL_PROFILING_COMMAND_START, 8, &t0, nullptr);
            clGetEventProfilingInfo (ev, CL_PROFILING_COMMAND_END, 8, &t1, nullptr);
            *ms = (t1 - t0) * 1e-6;
        }
        clEnqueueReadBuffer (q, c, CL_TRUE, 0, C.size () * 4, C.data (), 0, nullptr, nullptr);
        clReleaseEvent (ev);
        clReleaseMemObject (a);
        clReleaseMemObject (b);
        clReleaseMemObject (c);
    };
    const int Ms[] = {2, 3, 7, 16, 31, 32, 33, 64, 65, 100};
    const int Ns[] = {1, 17, 64, 65, 130};
    const int Ks[] = {1, 15, 16, 17, 100};
    for (int bi = 0; bi < 2; ++bi)
        for (int M : Ms)
            for (int N : Ns)
                for (int K : Ks)
                    for (int mode = 0; mode < 2; ++mode) {
                        std::vector<float> A ((size_t) M * K), B ((size_t) N * K), C ((size_t) M * N), C0;
                        for (auto& v : A) v = U (rng);
                        for (auto& v : B) v = U (rng);
                        const float alpha = mode ? 0.5f : 1.f, beta = mode ? 0.25f : 0.f;
                        for (auto& v : C) v = mode ? U (rng) : std::nanf (""); // beta == 0 must never read C
                        C0 = C;
                        run (bi, M, N, K, alpha, beta, A, B, C, nullptr);
                        for (int i = 0; i < M; ++i)
                            for (int j = 0; j < N; ++j) {
                                double r = 0, s = 0;
                                for (int k = 0; k < K; ++k) {
                                    double p = (double) A[(size_t) i * K + k] * B[(size_t) j * K + k];
                                    r += p;
                                    s += std::fabs (p);
                                }
                                double ref = alpha * r + (beta == 0.f ? 0.0 : (double) beta * C0[(size_t) i * N + j]);
                                double err_n = std::fabs (C[(size_t) i * N + j] - ref) / (alpha * s + std::fabs (beta * (mode ? C0[(size_t) i * N + j] : 0.f)) + 1e-30);
                                ++g_chk;
                                if (!(err_n < 1e-5)) {
                                    if (g_bad++ < 10) std::printf ("FAIL bm=%d M=%d N=%d K=%d mode=%d at (%d,%d): got %g ref %g\n", bi ? 64 : 32, M, N, K, mode, i, j, C[(size_t) i * N + j], ref);
                                }
                            }
                    }
    if (bench) {
        const int N = 4096, K = 4096;
        std::vector<float> B ((size_t) N * K);
        for (auto& v : B) v = U (rng);
        std::printf ("bench N=K=4096 (min of 5 device-timed launches)\n  M | ms | GFLOP/s (useful 2*M*N*K)\n");
        for (int M : {2, 8, 32, 64}) {
            std::vector<float> A ((size_t) M * K), C ((size_t) M * N);
            for (auto& v : A) v = U (rng);
            double best = 1e30;
            for (int r = 0; r < 5; ++r) {
                double ms = 0;
                run (M <= 32 ? 0 : 1, M, N, K, 1.f, 0.f, A, B, C, &ms);
                best = std::min (best, ms);
            }
            std::printf ("%3d | %9.3f | %8.2f\n", M, best, 2.0 * M * N * K / (best * 1e6));
        }
    }
    std::printf ("gemm_nt: %d outputs checked, %d failures -> %s\n", g_chk, g_bad, g_bad ? "FAIL" : "PASS");
    return g_bad ? 1 : 0;
}

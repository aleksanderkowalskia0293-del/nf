// OpenCL packed-weight GEMM:  Y[M,N] = X[M,K] * W[N,K]^T with W kept PACKED in device memory (codes + scales), decoded
// in registers.  No f32 copy of W exists anywhere.  One work-group = one output column n x MT rows of M; 64 lanes split K
// (coalesced reads of the weight row), local-memory tree reduction.  Meant for M <= ~16 (decode / small batch); larger M
// should keep using the dequantise path.  Standalone (raw OpenCL C API); build with -lOpenCL.
#pragma once
#include "quant.hpp"
#include "gpu_packed_decode.hpp"
#include <CL/cl.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <unordered_map>
#include <algorithm>
#include <cstdlib>

namespace nf {
namespace backend {

inline const char* kPackedCl = R"CLC(
#ifndef MT
#define MT 8
#endif
#ifndef LS
#define LS 64          // lanes per work-group (set with -DLS= by the host; smaller groups cut barrier overhead for small K)
#endif
#define VK 8
#if KIND==5
__constant float NF4T[16] = { NF4_TABLE };
#endif
inline float scale_of(__global const ushort* s, int i) {
#if SFMT==1
    return as_float(((uint)s[i]) << 16);
#else
    return vload_half(i, (const __global half*)s);
#endif
}
inline int code_at(__global const uchar* r, int k) {
#if KIND==1 || KIND==4 || KIND==5
    uchar b = r[k >> 1]; return (k & 1) ? (b >> 4) : (b & 15);
#else
    return r[k];
#endif
}
inline float dec(int c) {
#if KIND==0
    return (float)(char)c;
#elif KIND==1
    return (float)(c - 8);
#elif KIND==5
    return NF4T[c];
#elif KIND==4
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float v = mag[c & 7]; return (c & 8) ? as_float(as_uint(v) | 0x80000000u) : v;
#elif KIND==2
    int e = (c >> 3) & 15, m = c & 7; bool neg = (c & 0x80) != 0;
    if (e == 15 && m == 7) return as_float(neg ? 0xFFC00000u : 0x7FC00000u);
    float v = e == 0 ? (float)m * ldexp(1.0f, -9) : (float)(8 + m) * ldexp(1.0f, e - 10);
    return neg ? -v : v;
#else
    int e = (c >> 2) & 31, m = c & 3; bool neg = (c & 0x80) != 0;
    if (e == 31) return m ? as_float(neg ? 0xFFC00000u : 0x7FC00000u) : as_float(neg ? 0xFF800000u : 0x7F800000u);
    float v = e == 0 ? (float)m * ldexp(1.0f, -16) : (float)(4 + m) * ldexp(1.0f, e - 17);
    return neg ? -v : v;
#endif
}
// ---- vector decode of 8 consecutive weights (k % 8 == 0, k + 8 <= K): one vector load per lane instead of 8 byte loads ----
#if KIND==4
__constant float FP4M[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
#endif
#define SEL_U(a, b, cond) select((a), (b), as_uint8(cond))
inline float8 dec8(__global const uchar* cr, int k) {
#if KIND==0
    return convert_float8(vload8(0, (__global const char*)(cr + k)));
#elif KIND==2
    uint8 c = convert_uint8(vload8(0, cr + k));
    uint8 e = (c >> 3) & 15u, m = c & 7u, sgn = (c & 0x80u) << 24;
    float8 nrm = as_float8(((e + 120u) << 23) | (m << 20));
    float8 sub = convert_float8(m) * 0.001953125f;                       // 2^-9
    uint8 vb = as_uint8(select(nrm, sub, e == 0u)) | sgn;
    return as_float8(SEL_U(vb, (uint8)(0x7FC00000u) | sgn, (e == 15u) & (m == 7u)));   // 0x7F/0xFF -> NaN
#elif KIND==3
    uint8 c = convert_uint8(vload8(0, cr + k));
    uint8 e = (c >> 2) & 31u, m = c & 3u, sgn = (c & 0x80u) << 24;
    float8 nrm = as_float8(((e + 112u) << 23) | (m << 21));
    float8 sub = convert_float8(m) * 1.52587890625e-05f;                 // 2^-16
    uint8 vb = as_uint8(select(nrm, sub, e == 0u)) | sgn;
    return as_float8(SEL_U(vb, (uint8)(0x7F800000u) | (m << 21) | sgn, e == 31u));       // inf / NaN
#else
    uint4 u = convert_uint4(vload4(0, cr + (k >> 1)));
    uint8 c = (uint8)(u.s0 & 15u, u.s0 >> 4, u.s1 & 15u, u.s1 >> 4, u.s2 & 15u, u.s2 >> 4, u.s3 & 15u, u.s3 >> 4);
  #if KIND==1
    return convert_float8(c) - 8.0f;
  #elif KIND==4
    uint8 m = c & 7u;
    float8 mag = (float8)(FP4M[m.s0], FP4M[m.s1], FP4M[m.s2], FP4M[m.s3], FP4M[m.s4], FP4M[m.s5], FP4M[m.s6], FP4M[m.s7]);
    return as_float8(as_uint8(mag) | ((c & 8u) << 28));                  // sign bit OR: code 8 -> -0.0
  #else
    return (float8)(NF4T[c.s0], NF4T[c.s1], NF4T[c.s2], NF4T[c.s3], NF4T[c.s4], NF4T[c.s5], NF4T[c.s6], NF4T[c.s7]);
  #endif
#endif
}

// Work-group = LS lanes; it computes NC output columns x MT output rows. Each lane strides over K reading 8 weights per column
// per step and reuses ONE vector load of the activations for all NC columns (activation bytes are 4x the int8 weight bytes at M=1).
#ifndef NC
#define NC 1
#endif
__kernel __attribute__((reqd_work_group_size(LS, 1, 1)))
void qgemm(__global const uchar* codes, __global const ushort* scales, __global const float* X, __global float* Y,
           int M, int K, int N, int G, int rb, int nb)
{
    const int n0 = get_group_id(0) * NC, m0 = get_group_id(1) * MT, l = get_local_id(0);
    const int g8 = (G & 7) == 0;
    float acc[NC][MT];
    for (int c = 0; c < NC; ++c) for (int i = 0; i < MT; ++i) acc[c][i] = 0.f;
    for (int k = l * VK; k < K; k += LS * VK) {
        const int full = g8 && (k + VK <= K);
        float w[NC][VK];
        for (int c = 0; c < NC; ++c) {
            const int n = n0 + c;
            if (n >= N) { for (int j = 0; j < VK; ++j) w[c][j] = 0.f; continue; }
            __global const uchar* cr = codes + (long)n * rb;
            __global const ushort* sr = scales + (long)n * nb;
            if (full) {                                          // vector path: one scale for the 8 elements, one vector load
                const float8 wv = dec8(cr, k) * scale_of(sr, k / G);
                w[c][0] = wv.s0; w[c][1] = wv.s1; w[c][2] = wv.s2; w[c][3] = wv.s3; w[c][4] = wv.s4; w[c][5] = wv.s5; w[c][6] = wv.s6; w[c][7] = wv.s7;
            } else {                                             // tail / odd group sizes: scalar path
                const float s0 = g8 ? scale_of(sr, k / G) : 0.f;
                for (int j = 0; j < VK; ++j) { int kj = k + j; w[c][j] = kj < K ? dec(code_at(cr, kj)) * (g8 ? s0 : scale_of(sr, kj / G)) : 0.f; }
            }
        }
        for (int i = 0; i < MT; ++i) {
            const int m = m0 + i; if (m >= M) break;
            if (full) {
                const float8 xv = vload8(0, X + (long)m * K + k);
                for (int c = 0; c < NC; ++c) {
                    acc[c][i] += xv.s0 * w[c][0]; acc[c][i] += xv.s1 * w[c][1]; acc[c][i] += xv.s2 * w[c][2]; acc[c][i] += xv.s3 * w[c][3];
                    acc[c][i] += xv.s4 * w[c][4]; acc[c][i] += xv.s5 * w[c][5]; acc[c][i] += xv.s6 * w[c][6]; acc[c][i] += xv.s7 * w[c][7];
                }
            } else {
                for (int j = 0; j < VK; ++j) if (k + j < K) { const float xs = X[(long)m * K + k + j]; for (int c = 0; c < NC; ++c) acc[c][i] += xs * w[c][j]; }
            }
        }
    }
    __local float red[NC * MT * LS];
    const int mc = min(MT, M - m0);                       // live rows; one tree reduction for all of them (same per-output order)
    for (int c = 0; c < NC; ++c) for (int i = 0; i < mc; ++i) red[(c * MT + i) * LS + l] = acc[c][i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = LS / 2; s > 0; s >>= 1) {
        if (l < s) for (int c = 0; c < NC; ++c) for (int i = 0; i < mc; ++i) red[(c * MT + i) * LS + l] += red[(c * MT + i) * LS + l + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0) for (int c = 0; c < NC; ++c) { const int n = n0 + c; if (n < N) for (int i = 0; i < mc; ++i) Y[(long)(m0 + i) * N + n] = red[(c * MT + i) * LS]; }
}

// Decode a whole packed matrix [N,K] to f32 (scratch for long prompts: decode ONCE, then a normal GEMM, instead of once per 8 input rows).
__kernel void unpack(__global const uchar* codes, __global const ushort* scales, __global float* W, int K, int G, int rb, int nb)
{
    const int k = get_global_id(0) * VK, n = get_global_id(1);
    __global const uchar* cr = codes + (long)n * rb;
    __global const ushort* sr = scales + (long)n * nb;
    __global float* o = W + (long)n * K;
    if ((G & 7) == 0 && k + VK <= K) vstore8(dec8(cr, k) * scale_of(sr, k / G), 0, o + k);
    else for (int kj = k; kj < min(k + VK, K); ++kj) o[kj] = dec(code_at(cr, kj)) * scale_of(sr, kj / G);
}
)CLC";

#define NF_CL_CHECK(x)                                                                                         \
    do {                                                                                                       \
        cl_int e_ = (x);                                                                                       \
        if (e_ != CL_SUCCESS) throw std::runtime_error (std::string (#x) + " failed: " + std::to_string (e_)); \
    } while (0)

struct PackedWeightCL {
    cl_mem codes{nullptr}, scales{nullptr};
    int kind{0}, sfmt{0}, N{0}, K{0}, G{0};
    int64_t rb{0}, nb{0}, bytes{0};
};

class OpenCLPackedGemm {
public:
    cl_platform_id plat{};
    cl_device_id dev{};
    cl_context ctx{};
    cl_command_queue q{};
    std::string device_name;
    bool owns_{true};
    int ls_{64}; // lanes per work-group used by kernels built after set_ls()
    void set_ls (int v) { ls_ = v; }
    int m1_nc_{0}; // output columns per work-group for M == 1 (activation load shared across them); 0 = auto:
                   // 4 for int4 (measured win on Intel HD 4000), 1 otherwise (fp8/fp4/nf4 lose to register pressure at NC=4)
    void set_m1_nc (int v) { m1_nc_ = v; }
    // Borrow an existing context/queue/device (used by OpenCLBackend); nothing is released on destruction except kernels.
    OpenCLPackedGemm (cl_context c, cl_command_queue queue, cl_device_id d) : dev (d), ctx (c), q (queue), owns_ (false) {
        char nm[256] = {};
        clGetDeviceInfo (dev, CL_DEVICE_NAME, sizeof nm, nm, nullptr);
        device_name = nm;
    }
    OpenCLPackedGemm (int platform_idx = 0, int device_idx = 0) {
        cl_uint np = 0;
        NF_CL_CHECK (clGetPlatformIDs (0, nullptr, &np));
        std::vector<cl_platform_id> ps (np);
        NF_CL_CHECK (clGetPlatformIDs (np, ps.data (), nullptr));
        if (platform_idx >= (int) np) throw std::runtime_error ("no such OpenCL platform");
        plat = ps[platform_idx];
        cl_uint nd = 0;
        NF_CL_CHECK (clGetDeviceIDs (plat, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd));
        std::vector<cl_device_id> ds (nd);
        NF_CL_CHECK (clGetDeviceIDs (plat, CL_DEVICE_TYPE_ALL, nd, ds.data (), nullptr));
        if (device_idx >= (int) nd) throw std::runtime_error ("no such OpenCL device");
        dev = ds[device_idx];
        cl_int e;
        ctx = clCreateContext (nullptr, 1, &dev, nullptr, nullptr, &e);
        NF_CL_CHECK (e);
        q = clCreateCommandQueue (ctx, dev, CL_QUEUE_PROFILING_ENABLE, &e);
        NF_CL_CHECK (e);
        char nm[256] = {};
        clGetDeviceInfo (dev, CL_DEVICE_NAME, sizeof nm, nm, nullptr);
        device_name = nm;
    }
    ~OpenCLPackedGemm () {
        for (auto& u : unpack_) clReleaseKernel (u.second);
        if (scratch_) clReleaseMemObject (scratch_);
        for (auto& kv : kernels_) {
            clReleaseKernel (kv.second.first);
            clReleaseProgram (kv.second.second);
        }
        if (owns_) {
            clReleaseCommandQueue (q);
            clReleaseContext (ctx);
        }
    }

    struct DevInfo {
        int p{0}, d{0};
        cl_device_type type{0};
        std::string name, version;
    };
    // All OpenCL platforms/devices on this machine (indices usable as `gpu_packed_test opencl <platform> <device>`).
    static std::vector<DevInfo> enumerate () {
        std::vector<DevInfo> out;
        cl_uint np = 0;
        if (clGetPlatformIDs (0, nullptr, &np) != CL_SUCCESS || np == 0) return out;
        std::vector<cl_platform_id> ps (np);
        clGetPlatformIDs (np, ps.data (), nullptr);
        for (cl_uint p = 0; p < np; ++p) {
            cl_uint nd = 0;
            if (clGetDeviceIDs (ps[p], CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
            std::vector<cl_device_id> ds (nd);
            clGetDeviceIDs (ps[p], CL_DEVICE_TYPE_ALL, nd, ds.data (), nullptr);
            for (cl_uint d = 0; d < nd; ++d) {
                DevInfo i;
                i.p = (int) p;
                i.d = (int) d;
                char b[256] = {};
                clGetDeviceInfo (ds[d], CL_DEVICE_TYPE, sizeof i.type, &i.type, nullptr);
                clGetDeviceInfo (ds[d], CL_DEVICE_NAME, sizeof b, b, nullptr);
                i.name = b;
                char v[128] = {};
                clGetDeviceInfo (ds[d], CL_DEVICE_VERSION, sizeof v, v, nullptr);
                i.version = v;
                out.push_back (i);
            }
        }
        return out;
    }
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
    PackedWeightCL upload (uint8_t dt, uint8_t sfmt, int G, int N, int K, const uint8_t* codes, const uint16_t* scales) {
        PackedWeightCL w;
        w.kind = kind_of (dt);
        w.sfmt = sfmt;
        w.N = N;
        w.K = K;
        w.G = G;
        w.rb = quant::row_bytes (dt, K);
        w.nb = quant::blocks_per_row (K, G);
        const size_t cb = (size_t) (w.rb * N), sb = (size_t) (w.nb * N) * 2;
        cl_int e;
        w.codes = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, cb, (void*) codes, &e);
        NF_CL_CHECK (e);
        w.scales = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sb, (void*) scales, &e);
        NF_CL_CHECK (e);
        w.bytes = (int64_t) (cb + sb);
        return w;
    }
    void release (PackedWeightCL& w) {
        if (w.codes) clReleaseMemObject (w.codes);
        if (w.scales) clReleaseMemObject (w.scales);
        w = {};
    }

    // Y[M,N] (host) = X[M,K] (host) * W^T.  Returns kernel time in ms (device profiling).
    double run (const PackedWeightCL& w, const float* X, int M, float* Y) {
        cl_int e;
        cl_mem bx = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof (float) * (size_t) M * w.K, (void*) X, &e);
        NF_CL_CHECK (e);
        cl_mem by = clCreateBuffer (ctx, CL_MEM_WRITE_ONLY, sizeof (float) * (size_t) M * w.N, nullptr, &e);
        NF_CL_CHECK (e);
        double ms = launch (w, bx, M, by);
        NF_CL_CHECK (clEnqueueReadBuffer (q, by, CL_TRUE, 0, sizeof (float) * (size_t) M * w.N, Y, 0, nullptr, nullptr));
        clReleaseMemObject (bx);
        clReleaseMemObject (by);
        return ms;
    }
    // n weights, one input: x is uploaded once, all kernels are queued, and there is ONE wait (in-order queue).
    bool async_ = false; // launch_nc enqueues without waiting
    void run_multi (const PackedWeightCL* const* w, int n, const float* X, int M, float* const* Y) {
        cl_int e;
        cl_mem bx = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof (float) * (size_t) M * w[0]->K, (void*) X, &e);
        NF_CL_CHECK (e);
        cl_mem by[4] = {nullptr, nullptr, nullptr, nullptr};
        int nc[4];
        for (int i = 0; i < n; ++i) {
            by[i] = clCreateBuffer (ctx, CL_MEM_WRITE_ONLY, sizeof (float) * (size_t) M * w[i]->N, nullptr, &e);
            NF_CL_CHECK (e);
            nc[i] = (M == 1) ? (m1_nc_ > 0 ? m1_nc_ : tuned_nc (*w[i], bx, by[i])) : 1; // tuning (first call only) runs synchronously
        }
        async_ = true;
        try {
            for (int i = 0; i < n; ++i) launch_nc (*w[i], bx, M, by[i], nc[i]);
        }
        catch (...) {
            async_ = false;
            throw;
        }
        async_ = false;
        // The LAST read is blocking (in-order queue: it completes after everything before it), the same wait the single-call path uses, instead of
        // clFinish: clFinish is the suspected cause of the slow grouped calls on NVIDIA; not yet measured.
        for (int i = 0; i < n; ++i)
            NF_CL_CHECK (clEnqueueReadBuffer (q, by[i], i == n - 1 ? CL_TRUE : CL_FALSE, 0, sizeof (float) * (size_t) M * w[i]->N, Y[i], 0, nullptr, nullptr));
        clReleaseMemObject (bx);
        for (int i = 0; i < n; ++i) clReleaseMemObject (by[i]);
    }
    // Kernel only, device buffers already resident (for benchmarking).
    // M == 1 (decode): columns per work-group. NF_GPU_PACKED_NC=1|2|4|8 forces one; otherwise it is MEASURED once per (format, N, K) on the actual
    // device (the best value differs by GPU: Intel HD 4000 liked 4 only for int4; a Tesla T4 was fastest at 4 for int8 as well). The built-in
    // default (4 for int4, else 1) is kept unless another candidate is at least 10% faster. NF_GPU_PACKED_NC_TUNE=0 disables the measurement.
    std::unordered_map<uint64_t, int> nc_tuned_;
    int tuned_nc (const PackedWeightCL& w, cl_mem bx, cl_mem by) {
        const int def = (w.kind == pk::K_INT4 ? 4 : 1);
        static const bool tune = [] { const char* e = std::getenv ("NF_GPU_PACKED_NC_TUNE"); return !(e && e[0] == '0'); }();
        if (!tune) return def;
        const uint64_t key = ((uint64_t) (uint32_t) w.kind << 56) ^ ((uint64_t) (uint32_t) w.sfmt << 48) ^ ((uint64_t) (uint32_t) w.N << 24) ^ (uint64_t) (uint32_t) w.K;
        auto it = nc_tuned_.find (key);
        if (it != nc_tuned_.end ()) return it->second;
        double best_ms = 1e30, def_ms = 1e30;
        int best = def;
        const int cands[4] = {1, 2, 4, 8};
        for (int nc : cands) {
            double ms = 1e30;
            try {
                launch_nc (w, bx, 1, by, nc);                                                 // warm-up: builds the kernel
                for (int r = 0; r < 3; ++r) ms = std::min (ms, launch_nc (w, bx, 1, by, nc)); // device-profiled kernel time
            }
            catch (...) {
                continue;
            } // e.g. this NC does not build on this device
            if (nc == def) def_ms = ms;
            if (ms < best_ms) {
                best_ms = ms;
                best = nc;
            }
        }
        if (!(best_ms < 0.9 * def_ms)) best = def;
        nc_tuned_[key] = best;
        if (const char* v = std::getenv ("NF_GPU_GEMM_VERBOSE"))
            if (v[0] == '1') std::fprintf (stderr, "[packed-nc-tune] kind=%d N=%d K=%d default NC=%d %.4f ms, best %.4f ms -> NC=%d\n", w.kind, w.N, w.K, def, def_ms, best_ms, best);
        return best;
    }
    double launch (const PackedWeightCL& w, cl_mem bx, int M, cl_mem by) {
        const int nc = (M == 1) ? (m1_nc_ > 0 ? m1_nc_ : tuned_nc (w, bx, by)) : 1; // M == 1: one row, several columns per work-group
        return launch_nc (w, bx, M, by, nc);
    }
    double launch_nc (const PackedWeightCL& w, cl_mem bx, int M, cl_mem by, int nc) {
        const int mt = (M == 1) ? 1 : pk::MT;
        cl_kernel k = kernel (w.kind, w.sfmt, mt, nc);
        int Mi = M, Ki = w.K, Ni = w.N, Gi = w.G, rb = (int) w.rb, nb = (int) w.nb;
        NF_CL_CHECK (clSetKernelArg (k, 0, sizeof (cl_mem), &w.codes));
        NF_CL_CHECK (clSetKernelArg (k, 1, sizeof (cl_mem), &w.scales));
        NF_CL_CHECK (clSetKernelArg (k, 2, sizeof (cl_mem), &bx));
        NF_CL_CHECK (clSetKernelArg (k, 3, sizeof (cl_mem), &by));
        NF_CL_CHECK (clSetKernelArg (k, 4, 4, &Mi));
        NF_CL_CHECK (clSetKernelArg (k, 5, 4, &Ki));
        NF_CL_CHECK (clSetKernelArg (k, 6, 4, &Ni));
        NF_CL_CHECK (clSetKernelArg (k, 7, 4, &Gi));
        NF_CL_CHECK (clSetKernelArg (k, 8, 4, &rb));
        NF_CL_CHECK (clSetKernelArg (k, 9, 4, &nb));
        size_t gs[2] = {(size_t) ((w.N + nc - 1) / nc) * (size_t) ls_, (size_t) ((M + mt - 1) / mt)}, ls[2] = {(size_t) ls_, 1};
        if (async_) {
            NF_CL_CHECK (clEnqueueNDRangeKernel (q, k, 2, nullptr, gs, ls, 0, nullptr, nullptr));
            return 0.0;
        }
        cl_event ev;
        const auto h0 = std::chrono::steady_clock::now ();
        NF_CL_CHECK (clEnqueueNDRangeKernel (q, k, 2, nullptr, gs, ls, 0, nullptr, &ev));
        NF_CL_CHECK (clWaitForEvents (1, &ev));
        const double host_ms = std::chrono::duration<double, std::milli> (std::chrono::steady_clock::now () - h0).count ();
        // Device timestamps need a queue created with CL_QUEUE_PROFILING_ENABLE; the engine's queue has none (the 20261219 Colab run returned
        // garbage ~1.8e13 ms here and the NC measurement never switched). Use them only if the query succeeds and is plausible, else host time.
        cl_ulong t0 = 0, t1 = 0;
        const bool prof = clGetEventProfilingInfo (ev, CL_PROFILING_COMMAND_START, 8, &t0, nullptr) == CL_SUCCESS &&
                          clGetEventProfilingInfo (ev, CL_PROFILING_COMMAND_END, 8, &t1, nullptr) == CL_SUCCESS && t1 > t0 && (t1 - t0) < 100000000000ull;
        clReleaseEvent (ev);
        return prof ? (double) (t1 - t0) * 1e-6 : host_ms;
    }
    // Capabilities worth reporting per device (Phase-4 requirement)
    std::string caps () const {
        char buf[512];
        size_t wg = 0;
        cl_ulong lm = 0;
        cl_uint cu = 0;
        char ext[4096] = {};
        clGetDeviceInfo (dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof wg, &wg, nullptr);
        clGetDeviceInfo (dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof lm, &lm, nullptr);
        clGetDeviceInfo (dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, nullptr);
        clGetDeviceInfo (dev, CL_DEVICE_EXTENSIONS, sizeof ext - 1, ext, nullptr);
        std::snprintf (buf, sizeof buf, "CUs=%u max_wg=%zu local_mem=%llu KB fp16=%s subgroups=%s", cu, wg, (unsigned long long) (lm / 1024),
                       std::strstr (ext, "cl_khr_fp16") ? "yes" : "no", std::strstr (ext, "cl_khr_subgroups") || std::strstr (ext, "cl_intel_subgroups") ? "yes" : "no");
        return buf;
    }
    std::string kernel_info (int kind, int sfmt, int mt = pk::MT, int nc = 1) { // register / local-memory use as reported by the driver
        cl_kernel k = kernel (kind, sfmt, mt, nc);
        size_t wg = 0;
        cl_ulong lm = 0, pm = 0;
        char b[256];
        clGetKernelWorkGroupInfo (k, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, nullptr);
        clGetKernelWorkGroupInfo (k, dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lm, &lm, nullptr);
        clGetKernelWorkGroupInfo (k, dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, nullptr);
        std::snprintf (b, sizeof b, "kernel max_wg=%zu local=%llu B private=%llu B", wg, (unsigned long long) lm, (unsigned long long) pm);
        return b;
    }

    // W decoded to f32 in a reused scratch buffer (queued on the in-order queue, not waited for). The buffer is owned by this object.
    cl_mem unpack (const PackedWeightCL& w) {
        const size_t need = (size_t) w.N * w.K * sizeof (float);
        if (need > scratch_cap_) {
            if (scratch_) clReleaseMemObject (scratch_);
            scratch_cap_ = 0;
            cl_int e;
            scratch_ = clCreateBuffer (ctx, CL_MEM_READ_WRITE, need, nullptr, &e);
            NF_CL_CHECK (e);
            scratch_cap_ = need;
        }
        kernel (w.kind, w.sfmt); // builds the program that also holds "unpack"
        const long long key = (long long) (w.kind * 2 + w.sfmt);
        auto it = unpack_.find (key);
        if (it == unpack_.end ()) {
            const long long qkey = (long long) (w.kind * 2 + w.sfmt) | ((long long) ls_ << 8) | ((long long) pk::MT << 24) | ((long long) 1 << 32);
            cl_int e;
            cl_kernel u = clCreateKernel (kernels_.at (qkey).second, "unpack", &e);
            NF_CL_CHECK (e);
            it = unpack_.emplace (key, u).first;
        }
        cl_kernel u = it->second;
        const int rb = (int) w.rb, nb = (int) w.nb;
        NF_CL_CHECK (clSetKernelArg (u, 0, sizeof (cl_mem), &w.codes));
        NF_CL_CHECK (clSetKernelArg (u, 1, sizeof (cl_mem), &w.scales));
        NF_CL_CHECK (clSetKernelArg (u, 2, sizeof (cl_mem), &scratch_));
        NF_CL_CHECK (clSetKernelArg (u, 3, sizeof (int), &w.K));
        NF_CL_CHECK (clSetKernelArg (u, 4, sizeof (int), &w.G));
        NF_CL_CHECK (clSetKernelArg (u, 5, sizeof (int), &rb));
        NF_CL_CHECK (clSetKernelArg (u, 6, sizeof (int), &nb));
        const size_t gs[2] = {(size_t) (w.K + pk::VK - 1) / pk::VK, (size_t) w.N};
        NF_CL_CHECK (clEnqueueNDRangeKernel (q, u, 2, nullptr, gs, nullptr, 0, nullptr, nullptr));
        return scratch_;
    }

private:
    std::map<long long, cl_kernel> unpack_;
    cl_mem scratch_ = nullptr;
    size_t scratch_cap_ = 0;
    std::map<long long, std::pair<cl_kernel, cl_program>> kernels_;
    cl_kernel kernel (int kind, int sfmt, int mt = pk::MT, int nc = 1) {
        const long long key = (long long) (kind * 2 + sfmt) | ((long long) ls_ << 8) | ((long long) mt << 24) | ((long long) nc << 32);
        auto it = kernels_.find (key);
        if (it != kernels_.end ()) return it->second.first;
        std::string nf4;
        {
            char b[64];
            const float* t = quant::nf4_table ();
            for (int i = 0; i < 16; ++i) {
                std::snprintf (b, sizeof b, "%.9ef%s", t[i], i < 15 ? "," : "");
                nf4 += b;
            }
        }
        std::string opts = "-cl-std=CL1.2 -DKIND=" + std::to_string (kind) + " -DSFMT=" + std::to_string (sfmt) + " -DMT=" + std::to_string (mt) + " -DNC=" + std::to_string (nc) + " -DLS=" + std::to_string (ls_) + " -DNF4_TABLE=" + nf4;
        const char* src = kPackedCl;
        cl_int e;
        cl_program p = clCreateProgramWithSource (ctx, 1, &src, nullptr, &e);
        NF_CL_CHECK (e);
        e = clBuildProgram (p, 1, &dev, opts.c_str (), nullptr, nullptr);
        if (e != CL_SUCCESS) {
            size_t n = 0;
            clGetProgramBuildInfo (p, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log (n, 0);
            clGetProgramBuildInfo (p, dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
            throw std::runtime_error ("OpenCL build failed:\n" + log);
        }
        cl_kernel k = clCreateKernel (p, "qgemm", &e);
        NF_CL_CHECK (e);
        kernels_[key] = {k, p};
        return k;
    }
};

} // namespace backend
} // namespace nf

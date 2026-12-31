// Decode (one query row) attention against a DEVICE-RESIDENT copy of the KV cache. OpenCL 1.2.
// Only the rows written since the last call are uploaded; Q goes up and the result comes back, with one wait per call.
//   kv_seg   : one work-item per (head, 32 keys): scores, the segment's max m, sum of exp(s - m) and the weighted sum of V.
//   kv_merge : one work-item per (head, 16 dims): combines the segments (exact softmax: each rescaled by exp(m_s - M)).
// d_head must be a multiple of 16 and at most 256.
#pragma once
#include <CL/cl.h>
#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <string>

namespace nf {
namespace backend {

static constexpr char KV_ATTN_SOURCE[] =
    "#define SEG 32\n"
    "#define D16 (D / 16)\n"
    "#define STRIDE (D + 2)\n"
    "__kernel void kv_seg(const int ctx, const int d_kv, const int rep, const float scale,\n"
    "    __global const float* Q, __global const float* K, __global const float* V, __global float* P) {\n"
    "    const int h = get_global_id(0), s = get_global_id(1), n_seg = get_global_size(1);\n"
    "    const int base = s * SEG, n = min(SEG, ctx - base);\n"
    "    const size_t off = (size_t)(h / rep) * D;\n"
    "    float16 q[D16], acc[D16];\n"
    "    for (int j = 0; j < D16; ++j) { q[j] = vload16(j, Q + (size_t)h * D); acc[j] = (float16)(0.0f); }\n"
    "    float sc[SEG]; float m = -MAXFLOAT;\n"
    "    for (int c = 0; c < n; ++c) {\n"
    "        __global const float* kr = K + (size_t)(base + c) * d_kv + off;\n"
    "        float16 a = (float16)(0.0f);\n"
    "        for (int j = 0; j < D16; ++j) a += vload16(j, kr) * q[j];\n"
    "        const float8 a8 = a.lo + a.hi; const float4 a4 = a8.lo + a8.hi; const float2 a2 = a4.lo + a4.hi;\n"
    "        sc[c] = scale * (a2.x + a2.y);\n"
    "        m = fmax(m, sc[c]);\n"
    "    }\n"
    "    float sum = 0.0f;\n"
    "    for (int c = 0; c < n; ++c) {\n"
    "        const float e = exp(sc[c] - m);\n"
    "        sum += e;\n"
    "        __global const float* vr = V + (size_t)(base + c) * d_kv + off;\n"
    "        for (int j = 0; j < D16; ++j) acc[j] += e * vload16(j, vr);\n"
    "    }\n"
    "    __global float* p = P + ((size_t)h * n_seg + s) * STRIDE;\n"
    "    p[0] = m; p[1] = sum;\n"
    "    for (int j = 0; j < D16; ++j) vstore16(acc[j], j, p + 2);\n"
    "}\n"
    "__kernel void kv_merge(const int n_seg, __global const float* P, __global float* O) {\n"
    "    const int h = get_global_id(0), j = get_global_id(1);\n"
    "    __global const float* p = P + (size_t)h * n_seg * STRIDE;\n"
    "    float M = -MAXFLOAT;\n"
    "    for (int s = 0; s < n_seg; ++s) M = fmax(M, p[(size_t)s * STRIDE]);\n"
    "    float sum = 0.0f; float16 a = (float16)(0.0f);\n"
    "    for (int s = 0; s < n_seg; ++s) {\n"
    "        __global const float* r = p + (size_t)s * STRIDE;\n"
    "        const float w = exp(r[0] - M);\n"
    "        sum += w * r[1];\n"
    "        a += w * vload16(j, r + 2);\n"
    "    }\n"
    "    vstore16(a / sum, j, O + (size_t)h * D);\n"
    "}\n";

class OpenCLKVAttention {
public:
    OpenCLKVAttention (cl_context ctx, cl_command_queue q) : ctx_ (ctx), q_ (q) {}
    ~OpenCLKVAttention () {
        for (auto& kv : progs_) {
            if (kv.second.seg) clReleaseKernel (kv.second.seg);
            if (kv.second.merge) clReleaseKernel (kv.second.merge);
            if (kv.second.prog) clReleaseProgram (kv.second.prog);
        }
        for (cl_mem m : {bQ_, bP_, bO_})
            if (m) clReleaseMemObject (m);
    }
    OpenCLKVAttention (const OpenCLKVAttention&) = delete;

    // Device copy of one KVCache (owned by the cache through a shared_ptr).
    struct Mirror {
        cl_context ctx = nullptr;
        cl_mem K = nullptr, V = nullptr;
        int cap = 0, synced = 0, d_kv = 0;
        ~Mirror () {
            if (K) clReleaseMemObject (K);
            if (V) clReleaseMemObject (V);
        }
    };

    bool run (std::shared_ptr<void>& slot, const float* Q, const float* K, const float* V, int ctx_len, int capacity, int d_kv, int first_dirty,
              int n_heads, int n_kv_heads, int d_head, float scale, float* out) {
        if (ctx_len < 1 || d_head % 16 || d_head < 16 || d_head > 256 || n_kv_heads < 1 || n_heads % n_kv_heads || d_kv != n_kv_heads * d_head) return false;
        Prog* pr = program (d_head);
        if (!pr) return false;
        auto m = std::static_pointer_cast<Mirror> (slot);
        if (!m || m->ctx != ctx_ || m->d_kv != d_kv || ctx_len > m->cap) {
            auto nm = std::make_shared<Mirror> ();
            nm->ctx = ctx_;
            nm->d_kv = d_kv;
            nm->cap = std::max (ctx_len, std::min (std::max (capacity, ctx_len), std::max (1024, ctx_len * 2))); // grows geometrically
            cl_int e1, e2;
            const size_t bytes = (size_t) nm->cap * d_kv * sizeof (float);
            nm->K = clCreateBuffer (ctx_, CL_MEM_READ_ONLY, bytes, nullptr, &e1);
            nm->V = clCreateBuffer (ctx_, CL_MEM_READ_ONLY, bytes, nullptr, &e2);
            if (e1 != CL_SUCCESS || e2 != CL_SUCCESS) return false;
            m = nm;
            slot = m;
        }
        // Rows below both the last synced length and the first row written since then are still valid on the device.
        const int from = std::max (0, std::min (std::min (m->synced, first_dirty), ctx_len));
        const int n_seg = (ctx_len + 31) / 32;
        const size_t qb = (size_t) n_heads * d_head * sizeof (float);
        const size_t pb = (size_t) n_heads * n_seg * (d_head + 2) * sizeof (float);
        if (!fit (bQ_, cQ_, qb) || !fit (bO_, cO_, qb) || !fit (bP_, cP_, pb)) return false;
        m->synced = 0; // a failure below must not leave the mirror looking valid
        cl_int e = CL_SUCCESS;
        if (from < ctx_len) {
            const size_t off = (size_t) from * d_kv * sizeof (float), len = (size_t) (ctx_len - from) * d_kv * sizeof (float);
            e |= clEnqueueWriteBuffer (q_, m->K, CL_FALSE, off, len, K + (size_t) from * d_kv, 0, nullptr, nullptr);
            e |= clEnqueueWriteBuffer (q_, m->V, CL_FALSE, off, len, V + (size_t) from * d_kv, 0, nullptr, nullptr);
        }
        e |= clEnqueueWriteBuffer (q_, bQ_, CL_FALSE, 0, qb, Q, 0, nullptr, nullptr);
        const int rep = n_heads / n_kv_heads;
        cl_kernel s = pr->seg, g = pr->merge;
        clSetKernelArg (s, 0, sizeof (int), &ctx_len);
        clSetKernelArg (s, 1, sizeof (int), &d_kv);
        clSetKernelArg (s, 2, sizeof (int), &rep);
        clSetKernelArg (s, 3, sizeof (float), &scale);
        clSetKernelArg (s, 4, sizeof (cl_mem), &bQ_);
        clSetKernelArg (s, 5, sizeof (cl_mem), &m->K);
        clSetKernelArg (s, 6, sizeof (cl_mem), &m->V);
        clSetKernelArg (s, 7, sizeof (cl_mem), &bP_);
        const size_t g1[2] = {(size_t) n_heads, (size_t) n_seg};
        e |= clEnqueueNDRangeKernel (q_, s, 2, nullptr, g1, nullptr, 0, nullptr, nullptr);
        clSetKernelArg (g, 0, sizeof (int), &n_seg);
        clSetKernelArg (g, 1, sizeof (cl_mem), &bP_);
        clSetKernelArg (g, 2, sizeof (cl_mem), &bO_);
        const size_t g2[2] = {(size_t) n_heads, (size_t) d_head / 16};
        e |= clEnqueueNDRangeKernel (q_, g, 2, nullptr, g2, nullptr, 0, nullptr, nullptr);
        e |= clEnqueueReadBuffer (q_, bO_, CL_TRUE, 0, qb, out, 0, nullptr, nullptr);
        if (e != CL_SUCCESS) {
            clFinish (q_); // nothing may still be reading the host arrays when we return
            return false;
        }
        m->synced = ctx_len;
        return true;
    }

private:
    struct Prog {
        cl_program prog = nullptr;
        cl_kernel seg = nullptr, merge = nullptr;
    };
    Prog* program (int d_head) {
        auto it = progs_.find (d_head);
        if (it != progs_.end ()) return it->second.merge ? &it->second : nullptr;
        Prog& p = progs_[d_head];
        const char* src = KV_ATTN_SOURCE;
        cl_int e;
        p.prog = clCreateProgramWithSource (ctx_, 1, &src, nullptr, &e);
        if (e != CL_SUCCESS) return nullptr;
        const std::string opt = "-cl-std=CL1.2 -DD=" + std::to_string (d_head);
        if (clBuildProgram (p.prog, 0, nullptr, opt.c_str (), nullptr, nullptr) != CL_SUCCESS) return nullptr;
        p.seg = clCreateKernel (p.prog, "kv_seg", &e);
        if (e != CL_SUCCESS) return nullptr;
        p.merge = clCreateKernel (p.prog, "kv_merge", &e);
        return e == CL_SUCCESS ? &p : nullptr;
    }
    bool fit (cl_mem& m, size_t& cap, size_t need) {
        if (need <= cap) return true;
        if (m) clReleaseMemObject (m);
        cl_int e;
        m = clCreateBuffer (ctx_, CL_MEM_READ_WRITE, need * 2, nullptr, &e);
        cap = (e == CL_SUCCESS) ? need * 2 : 0;
        if (e != CL_SUCCESS) m = nullptr;
        return e == CL_SUCCESS;
    }
    cl_context ctx_;
    cl_command_queue q_;
    std::map<int, Prog> progs_;
    cl_mem bQ_ = nullptr, bP_ = nullptr, bO_ = nullptr;
    size_t cQ_ = 0, cP_ = 0, cO_ = 0;
};

}
} // namespace nf::backend

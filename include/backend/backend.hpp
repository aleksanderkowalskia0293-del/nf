#pragma once
// =============================================================================
// NanoForge — Backend Abstraction
// Separates compute backend from model logic.
// CPU backend uses the ops.hpp kernels (see ibackend.hpp).
// GPU backends provide the same interface over OpenCL/SYCL.
// =============================================================================
#include "ibackend.hpp"
#include <sstream>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <atomic>
#include <chrono>
#include <map>
#include "gpu_profile.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>

#ifndef NF_BACKEND_HPP
#  define NF_BACKEND_HPP
#endif

// NOTE: these GPU backend headers must be included here, at true global
// scope (before `namespace nf { namespace backend {` opens below), even
// though their contents live in nf::backend. Each of them pulls in its own
// system headers (<CL/cl.h>, <sycl/sycl.hpp>, <optional>, <unordered_map>,
// ...); if this include happened while already nested inside
// namespace nf::backend, those system headers' own internal declarations
// would be textually nested inside nf::backend as well, which some standard
// library implementations don't tolerate. See ibackend.hpp's header comment.
#if defined(NF_USE_OPENCL)
#  include "opencl_kernel_manager.hpp"
#endif
#if defined(NF_USE_OPENCL)
#  include "opencl_packed_gemm.hpp"
#  include "opencl_kv_attention.hpp"
#endif

#if defined(NF_USE_SYCL)
#  include "sycl_backend.hpp"
#endif

namespace nf {
namespace backend {


// ---------------------------------------------------------------------------
// OpenCLBackend  — wraps KernelManager + dispatches real OpenCL kernels
// ---------------------------------------------------------------------------
class OpenCLBackend : public IBackend {
    bool available_{false};
    std::string info_{"OpenCL: not initialised"};
    CpuBackend fallback_;
#if defined(NF_USE_OPENCL)
    // mutable: gemm_kernel()/softmax_kernel()/attention_kernel() lazily
    // build+cache on first use, called from OpenCLBackend's const dispatch_*
    // methods (mirrors the same lazy-cache-from-const-method pattern used by
    // SYCLBackend::allocations_).
    mutable KernelManager kernel_manager_;

    // Device-resident copies of model weights, keyed by the weight tensor's
    // storage object. A weak_ptr validates every hit, so a freed weight whose
    // address gets reused can never alias a stale device buffer. (Before this,
    // EVERY gemm re-uploaded the whole weight matrix over PCIe.)
    struct WeightBuf {
        std::weak_ptr<TensorStorage> owner;
        cl_mem buf{nullptr};
        int64_t numel{0};
        const float* host{nullptr};
    };
    mutable std::unordered_map<const TensorStorage*, WeightBuf> weight_cache_;
    mutable std::mutex weight_mtx_;

    // Packed (quantised) weights resident on the device, opt-in via NF_GPU_PACKED=1 (see gemm_quant_weight).
    struct PackedEntry {
        std::weak_ptr<void> owner;
        bool has_owner{false};
        const uint8_t* codes{nullptr};
        const uint16_t* scales{nullptr};
        PackedWeightCL w;
    };
    mutable std::unique_ptr<OpenCLPackedGemm> packed_;
    mutable std::unordered_map<const uint8_t*, PackedEntry> packed_cache_;
    mutable std::mutex packed_mtx_;
    mutable std::atomic<uint64_t> packed_calls_{0}, packed_fail_{0};
    mutable std::atomic<uint64_t> unpack_calls_{0}; // long prompts decoded once to scratch, then a normal GEMM

    void release_weights () const {
        {
            std::lock_guard<std::mutex> lk (packed_mtx_);
            if (packed_)
                for (auto& kv : packed_cache_) packed_->release (kv.second.w);
            packed_cache_.clear ();
        }
        std::lock_guard<std::mutex> lk (weight_mtx_);
        for (auto& kv : weight_cache_)
            if (kv.second.buf) clReleaseMemObject (kv.second.buf);
        weight_cache_.clear ();
    }

    cl_mem weight_buffer (Tensor const& W, cl_context ctx) const {
        std::lock_guard<std::mutex> lk (weight_mtx_);
        auto it = weight_cache_.find (W.storage.get ());
        if (it != weight_cache_.end ()) {
            WeightBuf& e = it->second;
            if (!e.owner.expired () && e.numel == W.numel () && e.host == W.data_ptr ()) return e.buf;
            if (e.buf) clReleaseMemObject (e.buf);
            weight_cache_.erase (it);
        }
        for (auto i = weight_cache_.begin (); i != weight_cache_.end ();) { // drop dead entries
            if (i->second.owner.expired ()) {
                if (i->second.buf) clReleaseMemObject (i->second.buf);
                i = weight_cache_.erase (i);
            }
            else
                ++i;
        }
        cl_int err = CL_SUCCESS;
        cl_mem b = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   W.numel () * sizeof (float), const_cast<float*> (W.data_ptr ()), &err);
        if (!b || err != CL_SUCCESS) return nullptr;
        weight_cache_[W.storage.get ()] = WeightBuf{W.storage, b, W.numel (), W.data_ptr ()};
        return b;
    }
#endif

public:
#if defined(NF_USE_OPENCL)
    ~OpenCLBackend () override { release_weights (); }
#endif

    // Packed-decode path for quantised weights (decode / small batch). ON by default (NF_GPU_PACKED=0 disables), M <= NF_GPU_PACKED_MAX_M (default 4096,
    // launched in chunks of 64 rows so that no single kernel runs long). Default raised from 16: with a 333-token prompt on a T4 it took 3.0 s and
    // 0.72 GB peak, against 4.7 s and 1.71 GB at 16 (the f32 path copied 196 weights). NF_GPU_PACKED_MAX_M=16 restores the old split.
    // Default since 20261225: on a Tesla T4 the 200-token run took 4.3 s packed vs 6.1 s f32 with 0.70 vs 2.37 GB peak RAM; on a UHD 620 26.0 vs 35.6 s.
    // Weights are uploaded ONCE as codes+scales (no f32 copy). Larger M and everything else returns false -> existing f32 path.
#if defined(NF_USE_OPENCL)
    // Looks up (or uploads) the packed device copy of W. packed_mtx_ must be held and packed_ must exist.
    auto packed_entry (Tensor const& W, int N, int K) const {
        auto it = packed_cache_.find (W.qcodes);
        const bool hit = it != packed_cache_.end () && it->second.scales == W.qscales && it->second.w.N == N && it->second.w.K == K &&
                         (!it->second.has_owner || !it->second.owner.expired ());
        if (!hit) {
            if (it != packed_cache_.end ()) {
                packed_->release (it->second.w);
                packed_cache_.erase (it);
            }
            for (auto i = packed_cache_.begin (); i != packed_cache_.end ();) // drop entries whose weights were freed
                if (i->second.has_owner && i->second.owner.expired ()) {
                    packed_->release (i->second.w);
                    i = packed_cache_.erase (i);
                }
                else
                    ++i;
            PackedEntry e;
            e.owner = W.q_owner;
            e.has_owner = (bool) W.q_owner;
            e.codes = W.qcodes;
            e.scales = W.qscales;
            e.w = packed_->upload (W.qdtype, W.qsfmt, W.qgroup, N, K, W.qcodes, W.qscales);
            it = packed_cache_.emplace (W.qcodes, std::move (e)).first;
        }
        return it;
    }

    bool gemm_quant_multi (Tensor const& x, Tensor const* const* W, Tensor* const* C, int count) const override {
        static const bool enabled = [] { const char* e = std::getenv ("NF_GPU_PACKED"); return !(e && std::string (e) == "0"); }();
        static const int max_m = [] { const char* e = std::getenv ("NF_GPU_PACKED_MAX_M"); int v = e ? std::atoi (e) : 4096; return v < 1 ? 4096 : v; }();
        static const int min_m = [] { const char* e = std::getenv ("NF_GPU_PACKED_MIN_M"); int v = e ? std::atoi (e) : 1; return v < 1 ? 1 : v; }();
        // OpenCL: grouping is OPT-IN (NF_GEMV_GROUP=1). Tesla T4, 200 tokens (20261228): 0.54 ms per group against 0.077 ms per single call, 9.8 s vs
        // 5.3 s end to end. The SYCL backend does gain from grouping and keeps it on.
        static const bool group = [] { const char* e = std::getenv ("NF_GEMV_GROUP"); return e && std::string (e) == "1"; }();
        if (!group) return false;
        if (!enabled || !available_ || count < 2 || count > 4 || x.ndim () != 2 || !x.data_ptr ()) return false;
        const int M = x.dim (0), K = x.dim (1);
        if (M < min_m || M > max_m) return false;
        for (int i = 0; i < count; ++i)
            if (!W[i]->is_quant () || W[i]->ndim () != 2 || W[i]->dim (1) != K || C[i]->dim (0) != M || C[i]->dim (1) != W[i]->dim (0) || !C[i]->data_ptr ()) return false;
        GpuOpProfile::Scope prof_scope ("gemm_quant_multi", (int64_t) M * C[0]->dim (1));
        try {
            std::lock_guard<std::mutex> lk (packed_mtx_);
            if (!packed_) return false; // the first single call creates and configures it
            decltype (packed_entry (*W[0], 0, 0)->second.w) ws[4];
            const std::remove_reference_t<decltype (ws[0])>* wp[4];
            for (int i = 0; i < count; ++i) {
                ws[i] = packed_entry (*W[i], W[i]->dim (0), K)->second.w;
                wp[i] = &ws[i];
            }
            for (int r0 = 0; r0 < M; r0 += 64) {
                float* y[4];
                for (int i = 0; i < count; ++i) y[i] = C[i]->data_ptr () + (size_t) r0 * C[i]->dim (1);
                packed_->run_multi (wp, count, x.data_ptr () + (size_t) r0 * K, M - r0 < 64 ? M - r0 : 64, y);
            }
            packed_calls_ += count;
            return true;
        }
        catch (std::exception const&) {
            ++packed_fail_;
            return false;
        }
    }
#endif

#if defined(NF_USE_OPENCL)
    bool sdp_attention_scaled (Tensor const& Q, Tensor const& K, Tensor const& V, bool causal, float scale, Tensor& out) const override {
        if (!available_) return false;
        GpuOpProfile::Scope prof_scope ("attention_scaled", K.numel ());
        return dispatch_attention (Q, K, V, causal, out, scale);
    }
    // Measured on a discrete GPU only (Tesla T4: decode at 1900 context 0.063 -> 0.013 s per token with the device KV cache). On an integrated GPU,
    // which shares memory with the CPU, it is unmeasured: opt in with NF_GPU_KV_ATTN=1 / NF_GPU_FUSED_ATTN=1.
    bool offload_attention_by_default () const override {
        static const bool discrete = [this] {
            cl_device_id d = available_ ? kernel_manager_.device () : nullptr;
            cl_device_type type = 0;
            cl_bool unified = CL_TRUE;
            if (!d || clGetDeviceInfo (d, CL_DEVICE_TYPE, sizeof (type), &type, nullptr) != CL_SUCCESS) return false;
            if (clGetDeviceInfo (d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof (unified), &unified, nullptr) != CL_SUCCESS) return false;
            return (type & CL_DEVICE_TYPE_GPU) != 0 && unified == CL_FALSE;
        }();
        return discrete;
    }
    bool kv_decode_attention (std::shared_ptr<void>& mirror, const float* Q, const float* K, const float* V, int ctx_len, int capacity, int d_kv,
                              int first_dirty, int n_heads, int n_kv_heads, int d_head, float scale, float* out) const override {
        if (!available_) return false;
        GpuOpProfile::Scope prof_scope ("kv_attention", (int64_t) ctx_len * d_kv);
        std::lock_guard<std::mutex> lk (kv_mtx_);
        if (!kv_attn_) {
            if (!kernel_manager_.context () || !kernel_manager_.queue ()) return false;
            kv_attn_ = std::make_unique<OpenCLKVAttention> (kernel_manager_.context (), kernel_manager_.queue ());
        }
        return kv_attn_->run (mirror, Q, K, V, ctx_len, capacity, d_kv, first_dirty, n_heads, n_kv_heads, d_head, scale, out);
    }
    mutable std::mutex kv_mtx_;
    mutable std::unique_ptr<OpenCLKVAttention> kv_attn_; // destroyed before the kernel manager's context (declared after it)
#endif

#if defined(NF_USE_OPENCL)
    // Long prompts (M >= NF_GPU_UNPACK_MIN_M, default 64): the packed kernel decodes the weights again for every 8 rows. Decode them once into a
    // device scratch buffer and use the register-blocked GEMM instead (Tesla T4, 1884-token prompt: packed calls took 7 s of 9.5 s GPU time).
    // NF_GPU_UNPACK=1 / 0 forces it; unset = on for discrete GPUs. packed_mtx_ is held. false -> the caller runs the packed kernel.
    bool unpack_gemm (const PackedWeightCL& w, Tensor const& x, Tensor& C, int M, int N, int K) const {
        const char* v = std::getenv ("NF_GPU_UNPACK");
        if (v ? v[0] != '1' : !offload_attention_by_default ()) return false;
        const char* mm = std::getenv ("NF_GPU_UNPACK_MIN_M");
        if (M < (mm ? std::atoi (mm) : 64)) return false;
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        cl_mem wf = nullptr;
        try {
            wf = packed_->unpack (w);
        }
        catch (std::exception const&) {
            return false; // e.g. the matrix does not fit in device memory
        }
        for (int r0 = 0; r0 < M; r0 += 256) { // bounded kernel duration
            const int m = M - r0 < 256 ? M - r0 : 256, bm = m <= 32 ? 32 : 64;
            cl_kernel k = kernel_manager_.gemm_nt_kernel (bm);
            if (!k) return false;
            cl_int e1, e2;
            cl_mem a = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t) m * K * sizeof (float),
                                       (void*) (x.data_ptr () + (size_t) r0 * K), &e1);
            cl_mem c = clCreateBuffer (ctx, CL_MEM_READ_WRITE, (size_t) m * N * sizeof (float), nullptr, &e2);
            bool ok = e1 == CL_SUCCESS && e2 == CL_SUCCESS;
            if (ok) {
                const float alpha = 1.f, beta = 0.f;
                clSetKernelArg (k, 0, sizeof (int), &m);
                clSetKernelArg (k, 1, sizeof (int), &N);
                clSetKernelArg (k, 2, sizeof (int), &K);
                clSetKernelArg (k, 3, sizeof (float), &alpha);
                clSetKernelArg (k, 4, sizeof (float), &beta);
                clSetKernelArg (k, 5, sizeof (cl_mem), &a);
                clSetKernelArg (k, 6, sizeof (cl_mem), &wf);
                clSetKernelArg (k, 7, sizeof (cl_mem), &c);
                const size_t local[2] = {16, 16};
                const size_t global[2] = {(size_t) (N + 63) / 64 * 16, (size_t) (m + bm - 1) / bm * 16};
                ok = clEnqueueNDRangeKernel (q, k, 2, nullptr, global, local, 0, nullptr, nullptr) == CL_SUCCESS &&
                     clEnqueueReadBuffer (q, c, CL_TRUE, 0, (size_t) m * N * sizeof (float), C.data_ptr () + (size_t) r0 * N, 0, nullptr, nullptr) == CL_SUCCESS;
            }
            if (a) clReleaseMemObject (a);
            if (c) clReleaseMemObject (c);
            if (!ok) return false;
        }
        return true;
    }
#endif

    bool gemm_quant_weight (Tensor const& x, Tensor const& W, Tensor& C) const override {
        GpuOpProfile::Scope prof_scope ("gemm_quant_weight", C.numel ());
#if defined(NF_USE_OPENCL)
        static const bool enabled = [] { const char* e = std::getenv("NF_GPU_PACKED"); return !(e && std::string(e) == "0"); }();
        static const int max_m = [] { const char* e = std::getenv("NF_GPU_PACKED_MAX_M"); int v = e ? std::atoi(e) : 4096; return v < 1 ? 4096 : v; }();
        if (!enabled || !available_ || !W.is_quant () || x.ndim () != 2 || W.ndim () != 2 || C.ndim () != 2) return false;
        const int M = x.dim (0), K = x.dim (1), N = W.dim (0);
        static const int min_m = [] { const char* e = std::getenv("NF_GPU_PACKED_MIN_M"); int v = e ? std::atoi(e) : 1; return v < 1 ? 1 : v; }(); // 2 = leave M == 1 to the (faster) f32 GEMV
        if (M < min_m || M > max_m || W.dim (1) != K || C.dim (0) != M || C.dim (1) != N || !x.data_ptr () || !C.data_ptr ()) return false;
        try {
            std::lock_guard<std::mutex> lk (packed_mtx_);
            if (!packed_) packed_.reset (new OpenCLPackedGemm (kernel_manager_.context (), kernel_manager_.queue (), kernel_manager_.device ()));
            {
                static const int ls = [] { const char* e = std::getenv("NF_GPU_PACKED_LS"); int v = e ? std::atoi(e) : 64; return (v == 16 || v == 32 || v == 64 || v == 128) ? v : 64; }();
                packed_->set_ls (ls);
            }
            {
                static const int nc = [] { const char* e = std::getenv("NF_GPU_PACKED_NC"); int v = e ? std::atoi(e) : 0; return (v == 1 || v == 2 || v == 4 || v == 8) ? v : 0; }();
                packed_->set_m1_nc (nc);
            }
            auto it = packed_entry (W, N, K);
            if (unpack_gemm (it->second.w, x, C, M, N, K)) {
                ++unpack_calls_;
                return true;
            }
            for (int r0 = 0; r0 < M; r0 += 64) // bounded kernel duration (Windows GPU watchdog) and the validated row range per launch
                packed_->run (it->second.w, x.data_ptr () + (size_t) r0 * K, M - r0 < 64 ? M - r0 : 64, C.data_ptr () + (size_t) r0 * N);
            ++packed_calls_;
            return true;
        }
        catch (const std::exception&) {
            ++packed_fail_;
            return false;
        } // any device error -> f32 path
#else
        (void) x;
        (void) W;
        (void) C;
        return false;
#endif
    }

    void gemm_weight (Tensor const& x, Tensor const& W, Tensor& C) const override {
        GpuOpProfile::Scope prof_scope (x.numel () == W.shape[1] ? "gemm_weight M=1" : "gemm_weight M>1", C.numel ());
#if defined(NF_USE_OPENCL)
        if (available_ && dispatch_gemm (x, W, C, 1.f, 0.f, false, true, /*b_is_weight=*/true)) return;
#endif
        fallback_.gemm (x, W, C, 1.f, 0.f, false, true);
    }

    BackendType type () const override { return BackendType::OPENCL; }
    bool is_available () const override { return available_; }
    std::string device_info () const override { return info_; }

    std::string capabilities () const override {
        std::ostringstream oss;
        oss << "OpenCL backend; " << (available_ ? "ready" : "not initialised");
        // Per-op dispatch, matching the dispatch_* methods below: each op
        // routes to a real OpenCL kernel for the shapes it supports and
        // silently falls back to CPU per-call otherwise, not just when the
        // backend as a whole is unavailable.
#if defined(NF_USE_OPENCL)
        const std::string dev = available_ ? device_kind () : std::string ("CPU");
        oss << "\n  gemm            : " << (available_ ? (dev + " (OpenCL kernel: triple-buffered local-memory tiles, 2D, any transA/transB; M==1 decode uses a dedicated GEMV kernel — else CPU fallback)") : "CPU (fallback — backend not initialised)")
            << "\n  layer_norm      : " << (available_ ? (dev + " (OpenCL kernel)") : "CPU (fallback — backend not initialised)")
            << "\n  softmax_inplace : " << (available_ ? (dev + " (OpenCL kernel)") : "CPU (fallback — backend not initialised)")
            << "\n  gelu_inplace    : " << (available_ ? (dev + " (OpenCL kernel)") : "CPU (fallback — backend not initialised)")
            << "\n  add_inplace     : " << (available_ ? (dev + " (OpenCL kernel)") : "CPU (fallback — backend not initialised)")
            << "\n  packed quant gemm: " << (std::getenv ("NF_GPU_PACKED") && std::string (std::getenv ("NF_GPU_PACKED")) == "0" ? "off (NF_GPU_PACKED=0)" : "ENABLED") << " (" << unpack_calls_.load () << " unpacked GEMMs, " << packed_calls_.load () << " packed launches, " << packed_fail_.load () << " fallbacks)"
            << "\n  attention (fused): " << (available_ ? (dev + " (fused flash_attention kernel: QK^T + online softmax + weighted-V in one launch)") : "CPU (fallback — backend not initialised)");
#else
        oss << "\n  (compiled without NF_USE_OPENCL — all ops CPU)";
#endif
        return oss.str ();
    }

    // Human-readable classification of the currently selected OpenCL
    // device's type (GPU / CPU / accelerator / device), shared by
    // device_info() and capabilities() so both report the same thing.
    std::string device_kind () const {
#if defined(NF_USE_OPENCL)
        cl_device_type t = kernel_manager_.device_type ();
        if (t & CL_DEVICE_TYPE_GPU) return "GPU";
        if (t & CL_DEVICE_TYPE_CPU) return "CPU";
        if (t & CL_DEVICE_TYPE_ACCELERATOR) return "accelerator";
        return "device";
#else
        return "CPU";
#endif
    }

    bool try_init () {
#if defined(NF_USE_OPENCL)
        if (!kernel_manager_.init ()) {
            available_ = false;
            info_ = "OpenCL initialization failed";
            return false;
        }

        cl_device_id device = nullptr;
        size_t size = 0;
        clGetCommandQueueInfo (kernel_manager_.queue (), CL_QUEUE_DEVICE, sizeof (device), &device, &size);
        if (device) {
            char name[256] = {0};
            char vendor[256] = {0};
            clGetDeviceInfo (device, CL_DEVICE_NAME, sizeof (name), name, nullptr);
            clGetDeviceInfo (device, CL_DEVICE_VENDOR, sizeof (vendor), vendor, nullptr);
            const std::string kind = device_kind ();
            info_ = std::string ("OpenCL: ") + name + " (" + vendor + ") [" + kind + "] (gemm/softmax/layer_norm/gelu/add/attention on " + kind + ")";
            available_ = true;
        }
        else {
            info_ = "OpenCL: device information unavailable";
            available_ = false;
        }
#else
        available_ = false;
        info_ = "OpenCL support not compiled in (define NF_USE_OPENCL)";
#endif
        return available_;
    }

    Tensor to_device (Tensor const& t) const override { return t; }
    Tensor to_host (Tensor const& t) const override { return t; }

    void gemm (Tensor const& A, Tensor const& B, Tensor& C,
               float alpha, float beta, bool tA, bool tB) const override {
        GpuOpProfile::Scope prof_scope ("gemm", C.numel ());
#if defined(NF_USE_OPENCL)
        if (available_ && dispatch_gemm (A, B, C, alpha, beta, tA, tB)) return;
#endif
        fallback_.gemm (A, B, C, alpha, beta, tA, tB);
    }
    void layer_norm (Tensor const& x, Tensor const& w, Tensor const& b,
                     Tensor& out, float eps) const override {
        GpuOpProfile::Scope prof_scope ("layer_norm", x.numel ());
#if defined(NF_USE_OPENCL)
        if (available_ && !gpu_too_small (x.numel ()) && dispatch_layer_norm (x, w, b, out, eps)) return;
#endif
        fallback_.layer_norm (x, w, b, out, eps);
    }
    void softmax_inplace (Tensor& t) const override {
        GpuOpProfile::Scope prof_scope ("softmax", t.numel ());
#if defined(NF_USE_OPENCL)
        if (available_ && !gpu_too_small (t.numel ()) && dispatch_softmax (t)) return;
#endif
        fallback_.softmax_inplace (t);
    }
    void gelu_inplace (Tensor& t) const override {
        GpuOpProfile::Scope prof_scope ("gelu", t.numel ());
#if defined(NF_USE_OPENCL)
        if (available_ && !gpu_too_small (t.numel ()) && dispatch_gelu (t)) return;
#endif
        fallback_.gelu_inplace (t);
    }
    void add_inplace (Tensor& dst, Tensor const& src) const override {
        GpuOpProfile::Scope prof_scope ("add", dst.numel ());
#if defined(NF_USE_OPENCL)
        if (available_ && !gpu_too_small (dst.numel ()) && dispatch_add_inplace (dst, src)) return;
#endif
        fallback_.add_inplace (dst, src);
    }

    // Fused scaled-dot-product attention. Not part of IBackend (ops.hpp's
    // sdp_attention is a free function, not a virtual method), but exposed
    // here so callers that already hold an OpenCLBackend can opt into the
    // fused GPU path directly; falls back to ops::sdp_attention on CPU.
    // Q, K, V: [n_h, T_or_ctx_len, d_h] batched (3D) layout — matches the
    // per-head view layout ops::sdp_attention's batched path builds via
    // Tensor::from_ptr.
    Tensor sdp_attention (Tensor const& Q, Tensor const& K, Tensor const& V, bool causal) const override {
        GpuOpProfile::Scope prof_scope ("attention", K.numel ());
#if defined(NF_USE_OPENCL)
        if (available_) {
            Tensor out;
            if (dispatch_attention (Q, K, V, causal, out)) return out;
        }
#endif
        return ops::sdp_attention (Q, K, V, causal);
    }

private:
#if defined(NF_USE_OPENCL)
    // Real dispatch through the OpenCL kernels built by KernelManager.
    // Returns false (falls back to CPU) on any setup failure or shape the
    // kernel doesn't support, rather than throwing, matching the pattern
    // used by the SYCL backend.
    //
    // NOTE: the compiled `gemm` kernel (opencl_kernels.hpp) is
    // C = alpha*op(A)*op(B) + beta*C for row-major, tightly-packed A/B/C —
    // transA/transB select one of four precompiled program variants
    // (NN/NT/TN/TT), each built lazily on first use. Non-contiguous strides
    // (views) still fall back to CPU rather than silently computing the
    // wrong thing, since the kernel assumes tightly-packed rows.
    bool dispatch_gemm (Tensor const& A, Tensor const& B, Tensor& C,
                        float alpha, float beta, bool tA, bool tB,
                        bool b_is_weight = false) const {
        if (A.ndim () != 2 || B.ndim () != 2 || C.ndim () != 2) return false;

        int M = tA ? A.dim (1) : A.dim (0);
        int K = tA ? A.dim (0) : A.dim (1);
        int N = tB ? B.dim (0) : B.dim (1);
        int K_b = tB ? B.dim (1) : B.dim (0);
        if (K_b != K || C.dim (0) != M || C.dim (1) != N) return false;

        // Decode shape (one row of activations x model-layout weights): the
        // tiled gemm would waste 31/32 of every tile, so use the dedicated
        // memory-bound GEMV kernel. Falls through to the tiled kernel if the
        // GEMV kernel can't be built or dispatched.
        if (M == 1 && !tA && tB && dispatch_gemv (A, B, C, alpha, beta, b_is_weight)) return true;

        // C = A * B^T with weights (M > 1): choose between the generic tiled kernel and the register-blocked kernel (opencl_gemm_nt.hpp).
        // The better one is device dependent (UHD 620: v2 is 37x faster; Tesla T4: the tiled kernel is up to 1.7x faster), so by default the
        // choice is MEASURED once per (M bucket, N, K) on the actual device. NF_GPU_GEMM = old | v2 | auto (default).
        if (!tA && tB && M > 1) {
            const int mode = gemm_mode ();
            if (mode == 1) {
                if (dispatch_gemm_nt (A, B, C, alpha, beta, M, N, K, b_is_weight)) return true;
            }
            else if (mode == 2) {
                const int pick = gemm_pick (A, B, C, alpha, beta, M, N, K, b_is_weight);
                if (pick == 2) return true; // the measurement itself produced a valid C
                if (pick == 1 && dispatch_gemm_nt (A, B, C, alpha, beta, M, N, K, b_is_weight)) return true;
            }
        }
        return dispatch_gemm_tiled (A, B, C, alpha, beta, tA, tB, b_is_weight, M, N, K);
    }

    bool dispatch_gemm_tiled (Tensor const& A, Tensor const& B, Tensor& C, float alpha, float beta, bool tA, bool tB, bool b_is_weight,
                              int M, int N, int K) const {
        cl_kernel k = kernel_manager_.gemm_kernel (tA, tB);
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        if (!k || !ctx || !q) return false;

        cl_int err = CL_SUCCESS;
        cl_mem bufA = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      A.numel () * sizeof (float), const_cast<float*> (A.data_ptr ()), &err);
        // Model weights stay resident on the device (uploaded once); everything
        // else is uploaded per call as before.
        cl_mem bufB = b_is_weight
                          ? weight_buffer (B, ctx)
                          : clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                            B.numel () * sizeof (float), const_cast<float*> (B.data_ptr ()), &err);
        cl_mem bufC = clCreateBuffer (ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                      C.numel () * sizeof (float), C.data_ptr (), &err);
        if (!bufA || !bufB || !bufC) {
            if (bufA) clReleaseMemObject (bufA);
            if (bufB && !b_is_weight) clReleaseMemObject (bufB);
            if (bufC) clReleaseMemObject (bufC);
            return false;
        }

        // Kernel signature: gemm(M, N, K, alpha, beta, A, B, C)
        clSetKernelArg (k, 0, sizeof (int), &M);
        clSetKernelArg (k, 1, sizeof (int), &N);
        clSetKernelArg (k, 2, sizeof (int), &K);
        clSetKernelArg (k, 3, sizeof (float), &alpha);
        clSetKernelArg (k, 4, sizeof (float), &beta);
        clSetKernelArg (k, 5, sizeof (cl_mem), &bufA);
        clSetKernelArg (k, 6, sizeof (cl_mem), &bufB);
        clSetKernelArg (k, 7, sizeof (cl_mem), &bufC);

        // Work-group size is fixed at (RTS, RTS) = (8, 8) via
        // reqd_work_group_size in the kernel source (see TS/WPT/RTS in
        // opencl_kernels.hpp); each thread covers a 4x4 output block, so
        // global size must be a multiple of TS=32 along each dim.
        constexpr size_t kTile = 32;
        constexpr size_t kThreadsPerDim = 8; // TS / WPT
        size_t local[2] = {kThreadsPerDim, kThreadsPerDim};
        size_t global[2] = {
            ((static_cast<size_t> (M) + kTile - 1) / kTile) * kThreadsPerDim,
            ((static_cast<size_t> (N) + kTile - 1) / kTile) * kThreadsPerDim};
        err = clEnqueueNDRangeKernel (q, k, 2, nullptr, global, local, 0, nullptr, nullptr);
        bool ok = (err == CL_SUCCESS);
        if (ok) {
            err = clEnqueueReadBuffer (q, bufC, CL_TRUE, 0, C.numel () * sizeof (float), C.data_ptr (), 0, nullptr, nullptr);
            ok = (err == CL_SUCCESS);
        }

        clReleaseMemObject (bufA);
        if (!b_is_weight) clReleaseMemObject (bufB);
        clReleaseMemObject (bufC);
        return ok;
    }

    // NF_GPU_GEMM: old = always the tiled kernel, v2 = always the register-blocked kernel, auto (default) = measure both once per shape class.
    static int gemm_mode () {
        static const int mode = [] {
            const char* e = std::getenv ("NF_GPU_GEMM");
            if (!e) return 2;
            const std::string s (e);
            return s == "old" ? 0 : s == "v2" ? 1
                                              : 2;
        }();
        return mode;
    }

    mutable std::unordered_map<uint64_t, int> gemm_tune_; // key -> 0 tiled / 1 v2
    mutable std::mutex gemm_tune_mtx_;

    // Returns 0 = use the tiled kernel, 1 = use v2, 2 = both were just run (warm-up + 2 timed runs each) and C holds a valid result.
    // Needs beta == 0 (a second run would otherwise accumulate into C): with beta != 0 and no recorded choice it returns 0.
    // Host wall-clock timing of the whole dispatch (same upload/readback overhead for both kernels), minimum of 2 runs after a warm-up run
    // that absorbs lazy kernel builds and the weight upload. v2 is chosen only if it is at least 10% faster.
    int gemm_pick (Tensor const& A, Tensor const& B, Tensor& C, float alpha, float beta, int M, int N, int K, bool b_is_weight) const {
        const uint64_t key = ((uint64_t) (M <= 8 ? 0 : M <= 32 ? 1
                                                               : 2)
                              << 62) ^
                             ((uint64_t) (uint32_t) N << 31) ^ (uint64_t) (uint32_t) K;
        {
            std::lock_guard<std::mutex> lk (gemm_tune_mtx_);
            auto it = gemm_tune_.find (key);
            if (it != gemm_tune_.end ()) return it->second;
        }
        if (beta != 0.0f) return 0;
        auto run_tiled = [&] { return dispatch_gemm_tiled (A, B, C, alpha, beta, false, true, b_is_weight, M, N, K); };
        auto run_v2 = [&] { return dispatch_gemm_nt (A, B, C, alpha, beta, M, N, K, b_is_weight); };
        auto best_of_2 = [&] (auto&& f, double& best) {
            best = 1e30;
            for (int r = 0; r < 2; ++r) {
                const auto t0 = std::chrono::steady_clock::now ();
                if (!f ()) return false;
                const auto t1 = std::chrono::steady_clock::now ();
                best = std::min (best, std::chrono::duration<double, std::milli> (t1 - t0).count ());
            }
            return true;
        };
        if (!run_tiled ()) return 0; // not runnable on the GPU at all: the caller's own tiled attempt reports it
        int pick = 0;
        double t_old = 0, t_v2 = 0;
        if (run_v2 () && best_of_2 (run_tiled, t_old) && best_of_2 (run_v2, t_v2)) pick = (t_v2 < 0.9 * t_old) ? 1 : 0;
        {
            std::lock_guard<std::mutex> lk (gemm_tune_mtx_);
            gemm_tune_[key] = pick;
        }
        if (const char* v = std::getenv ("NF_GPU_GEMM_VERBOSE"))
            if (v[0] == '1') std::fprintf (stderr, "[gemm-tune] M=%d N=%d K=%d tiled %.3f ms, v2 %.3f ms -> %s\n", M, N, K, t_old, t_v2, pick ? "v2" : "tiled");
        return 2;
    }

    bool dispatch_gemm_nt (Tensor const& A, Tensor const& B, Tensor& C, float alpha, float beta, int M, int N, int K, bool b_is_weight) const {
        cl_kernel k = kernel_manager_.gemm_nt_kernel (M <= 32 ? 32 : 64);
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        if (!k || !ctx || !q) return false;
        const int BM = M <= 32 ? 32 : 64, BN = 64;
        cl_int err = CL_SUCCESS;
        cl_mem bufA = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, A.numel () * sizeof (float), const_cast<float*> (A.data_ptr ()), &err);
        cl_mem bufB = b_is_weight ? weight_buffer (B, ctx)
                                  : clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, B.numel () * sizeof (float), const_cast<float*> (B.data_ptr ()), &err);
        cl_mem bufC = clCreateBuffer (ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, C.numel () * sizeof (float), C.data_ptr (), &err);
        if (!bufA || !bufB || !bufC) {
            if (bufA) clReleaseMemObject (bufA);
            if (bufB && !b_is_weight) clReleaseMemObject (bufB);
            if (bufC) clReleaseMemObject (bufC);
            return false;
        }
        clSetKernelArg (k, 0, sizeof (int), &M);
        clSetKernelArg (k, 1, sizeof (int), &N);
        clSetKernelArg (k, 2, sizeof (int), &K);
        clSetKernelArg (k, 3, sizeof (float), &alpha);
        clSetKernelArg (k, 4, sizeof (float), &beta);
        clSetKernelArg (k, 5, sizeof (cl_mem), &bufA);
        clSetKernelArg (k, 6, sizeof (cl_mem), &bufB);
        clSetKernelArg (k, 7, sizeof (cl_mem), &bufC);
        size_t local[2] = {16, 16};
        size_t global[2] = {((size_t (N) + BN - 1) / BN) * 16, ((size_t (M) + BM - 1) / BM) * 16};
        err = clEnqueueNDRangeKernel (q, k, 2, nullptr, global, local, 0, nullptr, nullptr);
        bool ok = (err == CL_SUCCESS);
        if (ok) {
            err = clEnqueueReadBuffer (q, bufC, CL_TRUE, 0, C.numel () * sizeof (float), C.data_ptr (), 0, nullptr, nullptr);
            ok = (err == CL_SUCCESS);
        }
        clReleaseMemObject (bufA);
        if (!b_is_weight) clReleaseMemObject (bufB);
        clReleaseMemObject (bufC);
        return ok;
    }

    // y[1,N] = alpha * x[1,K] . W[N,K]^T + beta * y   (A = x, B = W stored
    // [N, K], C = y). Precondition (checked by dispatch_gemm): M == 1,
    // !transA, transB, tightly-packed 2D tensors.
    bool dispatch_gemv (Tensor const& A, Tensor const& B, Tensor& C,
                        float alpha, float beta, bool b_is_weight = false) const {
        const int N = B.dim (0);
        const int K = B.dim (1);
        if (N <= 0 || K <= 0 || A.numel () != K || C.numel () != N) return false;

        cl_kernel k = kernel_manager_.gemv_kernel ();
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        if (!k || !ctx || !q) return false;

        cl_int err = CL_SUCCESS;
        cl_mem bufX = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      A.numel () * sizeof (float), const_cast<float*> (A.data_ptr ()), &err);
        cl_mem bufW = b_is_weight
                          ? weight_buffer (B, ctx)
                          : clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                            B.numel () * sizeof (float), const_cast<float*> (B.data_ptr ()), &err);
        cl_mem bufY = clCreateBuffer (ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                      C.numel () * sizeof (float), C.data_ptr (), &err);
        if (!bufX || !bufW || !bufY) {
            if (bufX) clReleaseMemObject (bufX);
            if (bufW && !b_is_weight) clReleaseMemObject (bufW);
            if (bufY) clReleaseMemObject (bufY);
            return false;
        }

        // Kernel signature: gemv_t(N, K, alpha, beta, x, W, y)
        clSetKernelArg (k, 0, sizeof (int), &N);
        clSetKernelArg (k, 1, sizeof (int), &K);
        clSetKernelArg (k, 2, sizeof (float), &alpha);
        clSetKernelArg (k, 3, sizeof (float), &beta);
        clSetKernelArg (k, 4, sizeof (cl_mem), &bufX);
        clSetKernelArg (k, 5, sizeof (cl_mem), &bufW);
        clSetKernelArg (k, 6, sizeof (cl_mem), &bufY);

        // 64 threads per work-group, 4 output rows per work-group (GV_WG /
        // GV_ROWS in opencl_kernels.hpp).
        constexpr size_t kWg = 64;
        constexpr size_t kRows = 4;
        size_t local = kWg;
        size_t global = ((static_cast<size_t> (N) + kRows - 1) / kRows) * kWg;
        err = clEnqueueNDRangeKernel (q, k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        bool ok = (err == CL_SUCCESS);
        if (ok) {
            err = clEnqueueReadBuffer (q, bufY, CL_TRUE, 0, C.numel () * sizeof (float), C.data_ptr (), 0, nullptr, nullptr);
            ok = (err == CL_SUCCESS);
        }
        clReleaseMemObject (bufX);
        if (!b_is_weight) clReleaseMemObject (bufW);
        clReleaseMemObject (bufY);
        return ok;
    }

    bool dispatch_softmax (Tensor& t) const {
        cl_kernel k = kernel_manager_.softmax_kernel ();
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        if (!k || !ctx || !q) return false;
        if (t.ndim () < 1) return false;

        int64_t D = t.dim (t.ndim () - 1);
        int64_t rows = t.numel () / D;

        cl_int err = CL_SUCCESS;
        cl_mem buf = clCreateBuffer (ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     t.numel () * sizeof (float), t.data_ptr (), &err);
        if (!buf) return false;

        int r = static_cast<int> (rows);
        int c = static_cast<int> (D);
        // Kernel signature: softmax_inplace(x, rows, cols)
        clSetKernelArg (k, 0, sizeof (cl_mem), &buf);
        clSetKernelArg (k, 1, sizeof (int), &r);
        clSetKernelArg (k, 2, sizeof (int), &c);

        // One work-group (256 threads) per row — matches layer_norm's
        // launch geometry and the kernel's get_group_id(0)-based row
        // indexing (softmax_inplace's block reduction needs the full
        // 256-thread group cooperating on a single row, not one thread
        // per row).
        size_t local = 256;
        size_t global = static_cast<size_t> (rows) * 256;
        err = clEnqueueNDRangeKernel (q, k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        bool ok = (err == CL_SUCCESS);
        if (ok) {
            err = clEnqueueReadBuffer (q, buf, CL_TRUE, 0, t.numel () * sizeof (float), t.data_ptr (), 0, nullptr, nullptr);
            ok = (err == CL_SUCCESS);
        }
        clReleaseMemObject (buf);
        return ok;
    }

    // layer_norm: matches ops::layer_norm — normalises over the last
    // dimension, one work-group per row.
    bool dispatch_layer_norm (Tensor const& x, Tensor const& w, Tensor const& b,
                              Tensor& out, float eps) const {
        cl_kernel k = kernel_manager_.layer_norm_kernel ();
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        if (!k || !ctx || !q) return false;
        if (x.ndim () < 1) return false;

        int64_t D = x.dim (x.ndim () - 1);
        int64_t rows = x.numel () / D;
        if (w.numel () != D || b.numel () != D) return false;
        if (out.numel () != x.numel ()) out = nf::like (x);

        cl_int err = CL_SUCCESS;
        cl_mem bufX = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      x.numel () * sizeof (float), const_cast<float*> (x.data_ptr ()), &err);
        cl_mem bufW = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      w.numel () * sizeof (float), const_cast<float*> (w.data_ptr ()), &err);
        cl_mem bufB = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      b.numel () * sizeof (float), const_cast<float*> (b.data_ptr ()), &err);
        cl_mem bufOut = clCreateBuffer (ctx, CL_MEM_WRITE_ONLY,
                                        out.numel () * sizeof (float), nullptr, &err);
        if (!bufX || !bufW || !bufB || !bufOut) {
            if (bufX) clReleaseMemObject (bufX);
            if (bufW) clReleaseMemObject (bufW);
            if (bufB) clReleaseMemObject (bufB);
            if (bufOut) clReleaseMemObject (bufOut);
            return false;
        }

        int r = static_cast<int> (rows);
        int c = static_cast<int> (D);
        // Kernel signature: layer_norm(x, w, b, out, rows, cols, eps)
        clSetKernelArg (k, 0, sizeof (cl_mem), &bufX);
        clSetKernelArg (k, 1, sizeof (cl_mem), &bufW);
        clSetKernelArg (k, 2, sizeof (cl_mem), &bufB);
        clSetKernelArg (k, 3, sizeof (cl_mem), &bufOut);
        clSetKernelArg (k, 4, sizeof (int), &r);
        clSetKernelArg (k, 5, sizeof (int), &c);
        clSetKernelArg (k, 6, sizeof (float), &eps);

        // One work-group (256 threads) per row.
        size_t local = 256;
        size_t global = static_cast<size_t> (rows) * 256;
        cl_int enq_err = clEnqueueNDRangeKernel (q, k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        bool ok = (enq_err == CL_SUCCESS);
        if (ok) {
            enq_err = clEnqueueReadBuffer (q, bufOut, CL_TRUE, 0, out.numel () * sizeof (float), out.data_ptr (), 0, nullptr, nullptr);
            ok = (enq_err == CL_SUCCESS);
        }
        clReleaseMemObject (bufX);
        clReleaseMemObject (bufW);
        clReleaseMemObject (bufB);
        clReleaseMemObject (bufOut);
        return ok;
    }

    bool dispatch_gelu (Tensor& t) const {
        cl_kernel k = kernel_manager_.gelu_kernel ();
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        if (!k || !ctx || !q) return false;

        int64_t n = t.numel ();
        if (n == 0) return true;

        cl_int err = CL_SUCCESS;
        cl_mem buf = clCreateBuffer (ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     n * sizeof (float), t.data_ptr (), &err);
        if (!buf) return false;

        int ni = static_cast<int> (n);
        clSetKernelArg (k, 0, sizeof (cl_mem), &buf);
        clSetKernelArg (k, 1, sizeof (int), &ni);

        size_t local = 256;
        size_t global = ((static_cast<size_t> (n) + local - 1) / local) * local;
        err = clEnqueueNDRangeKernel (q, k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        bool ok = (err == CL_SUCCESS);
        if (ok) {
            err = clEnqueueReadBuffer (q, buf, CL_TRUE, 0, n * sizeof (float), t.data_ptr (), 0, nullptr, nullptr);
            ok = (err == CL_SUCCESS);
        }
        clReleaseMemObject (buf);
        return ok;
    }

    bool dispatch_add_inplace (Tensor& dst, Tensor const& src) const {
        if (dst.numel () != src.numel ()) return false;
        cl_kernel k = kernel_manager_.add_inplace_kernel ();
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        if (!k || !ctx || !q) return false;

        int64_t n = dst.numel ();
        if (n == 0) return true;

        cl_int err = CL_SUCCESS;
        cl_mem bufDst = clCreateBuffer (ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                        n * sizeof (float), dst.data_ptr (), &err);
        cl_mem bufSrc = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                        n * sizeof (float), const_cast<float*> (src.data_ptr ()), &err);
        if (!bufDst || !bufSrc) {
            if (bufDst) clReleaseMemObject (bufDst);
            if (bufSrc) clReleaseMemObject (bufSrc);
            return false;
        }

        int ni = static_cast<int> (n);
        clSetKernelArg (k, 0, sizeof (cl_mem), &bufDst);
        clSetKernelArg (k, 1, sizeof (cl_mem), &bufSrc);
        clSetKernelArg (k, 2, sizeof (int), &ni);

        size_t local = 256;
        size_t global = ((static_cast<size_t> (n) + local - 1) / local) * local;
        err = clEnqueueNDRangeKernel (q, k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        bool ok = (err == CL_SUCCESS);
        if (ok) {
            err = clEnqueueReadBuffer (q, bufDst, CL_TRUE, 0, n * sizeof (float), dst.data_ptr (), 0, nullptr, nullptr);
            ok = (err == CL_SUCCESS);
        }
        clReleaseMemObject (bufDst);
        clReleaseMemObject (bufSrc);
        return ok;
    }

    // Fused scaled-dot-product attention. Q, K, V must be 3D [n_h, T_or_ctx_len, d_h]
    // (batched/per-head layout — see sdp_attention's public wrapper above).
    // d_h must fit within the kernel's MAX_DH (256); larger head dims fall
    // back to CPU. Writes attention OUTPUT directly (not intermediate
    // scores), matching ops::sdp_attention's batched-path result shape
    // [n_h, T, d_h].
    bool dispatch_attention (Tensor const& Q, Tensor const& K, Tensor const& V,
                             bool causal, Tensor& out, float custom_scale = 0.f) const {
        if (Q.ndim () != 3 || K.ndim () != 3 || V.ndim () != 3) return false;
        int n_h = Q.dim (0);
        int T = Q.dim (1);
        int d_h = Q.dim (2);
        int ctx_len = K.dim (1);
        if (K.dim (0) != n_h || V.dim (0) != n_h) return false;
        if (K.dim (2) != d_h || V.dim (2) != d_h || V.dim (1) != ctx_len) return false;
        constexpr int kMaxDh = 256;
        if (d_h <= 0 || d_h > kMaxDh) return false;
        if (n_h <= 0 || T <= 0 || ctx_len <= 0) return false;

        cl_kernel k = kernel_manager_.flash_attention_kernel ();
        cl_context ctx = kernel_manager_.context ();
        cl_command_queue q = kernel_manager_.queue ();
        if (!k || !ctx || !q) return false;

        out = Tensor ({n_h, T, d_h});

        cl_int err = CL_SUCCESS;
        cl_mem bufQ = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      Q.numel () * sizeof (float), const_cast<float*> (Q.data_ptr ()), &err);
        cl_mem bufK = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      K.numel () * sizeof (float), const_cast<float*> (K.data_ptr ()), &err);
        cl_mem bufV = clCreateBuffer (ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      V.numel () * sizeof (float), const_cast<float*> (V.data_ptr ()), &err);
        cl_mem bufOut = clCreateBuffer (ctx, CL_MEM_WRITE_ONLY,
                                        out.numel () * sizeof (float), nullptr, &err);
        if (!bufQ || !bufK || !bufV || !bufOut) {
            if (bufQ) clReleaseMemObject (bufQ);
            if (bufK) clReleaseMemObject (bufK);
            if (bufV) clReleaseMemObject (bufV);
            if (bufOut) clReleaseMemObject (bufOut);
            return false;
        }

        float scale = custom_scale != 0.f ? custom_scale : 1.0f / std::sqrt (static_cast<float> (d_h));
        int causal_i = causal ? 1 : 0;
        // Kernel signature: flash_attention(n_h, T, ctx_len, d_h, scale, causal, Q, K, V, out)
        clSetKernelArg (k, 0, sizeof (int), &n_h);
        clSetKernelArg (k, 1, sizeof (int), &T);
        clSetKernelArg (k, 2, sizeof (int), &ctx_len);
        clSetKernelArg (k, 3, sizeof (int), &d_h);
        clSetKernelArg (k, 4, sizeof (float), &scale);
        clSetKernelArg (k, 5, sizeof (int), &causal_i);
        clSetKernelArg (k, 6, sizeof (cl_mem), &bufQ);
        clSetKernelArg (k, 7, sizeof (cl_mem), &bufK);
        clSetKernelArg (k, 8, sizeof (cl_mem), &bufV);
        clSetKernelArg (k, 9, sizeof (cl_mem), &bufOut);

        // One work-group of KV_TILE(64) threads per (head, query-row).
        constexpr size_t kKvTile = 64;
        size_t local[2] = {kKvTile, 1};
        size_t global[2] = {static_cast<size_t> (n_h) * kKvTile, static_cast<size_t> (T)};
        err = clEnqueueNDRangeKernel (q, k, 2, nullptr, global, local, 0, nullptr, nullptr);
        bool ok = (err == CL_SUCCESS);
        if (ok) {
            err = clEnqueueReadBuffer (q, bufOut, CL_TRUE, 0, out.numel () * sizeof (float), out.data_ptr (), 0, nullptr, nullptr);
            ok = (err == CL_SUCCESS);
        }
        clReleaseMemObject (bufQ);
        clReleaseMemObject (bufK);
        clReleaseMemObject (bufV);
        clReleaseMemObject (bufOut);
        return ok;
    }
#endif // NF_USE_OPENCL
};

#if !defined(NF_USE_SYCL)
// Minimal SYCLBackend stub when SYCL support is not compiled in, so
// references to SYCLBackend (e.g. in try_sycl()) still compile. Implements
// IBackend so it can be assigned to the registry's active_ pointer.
class SYCLBackend : public IBackend {
    bool available_{false};
    std::string info_{"SYCL: not initialised"};
    CpuBackend fallback_;

public:
    BackendType type () const override { return BackendType::SYCL; }
    bool is_available () const override { return available_; }
    std::string device_info () const override { return info_; }

    bool try_init () {
        available_ = false;
        info_ = "SYCL support not compiled in (define NF_USE_SYCL)";
        return false;
    }

    // Transfers
    Tensor to_device (Tensor const& t) const override { return fallback_.to_device (t); }
    Tensor to_host (Tensor const& t) const override { return fallback_.to_host (t); }

    // Core ops delegate to CPU fallback
    void gemm (Tensor const& A, Tensor const& B, Tensor& C,
               float alpha, float beta, bool tA, bool tB) const override {
        fallback_.gemm (A, B, C, alpha, beta, tA, tB);
    }
    void layer_norm (Tensor const& x, Tensor const& w, Tensor const& b,
                     Tensor& out, float eps) const override {
        fallback_.layer_norm (x, w, b, out, eps);
    }
    void softmax_inplace (Tensor& t) const override { fallback_.softmax_inplace (t); }
    void gelu_inplace (Tensor& t) const override { fallback_.gelu_inplace (t); }
    void add_inplace (Tensor& dst, Tensor const& src) const override { fallback_.add_inplace (dst, src); }

    // No SYCL toolchain compiled in — always the CPU flash-attention path.
    Tensor sdp_attention (Tensor const& Q, Tensor const& K, Tensor const& V, bool causal) const override {
        return ops::sdp_attention (Q, K, V, causal);
    }

    // Optional capabilities
    std::vector<std::string> available_devices () const override { return {}; }
    std::string capabilities () const override { return {}; }
    bool supports_usm () const override { return false; }
    void synchronize () const override {}
};
#endif

// ---------------------------------------------------------------------------
// BackendRegistry  — singleton selector
// ---------------------------------------------------------------------------
class BackendRegistry {
    std::shared_ptr<IBackend> active_;

public:
    static BackendRegistry& instance () {
        static BackendRegistry reg;
        return reg;
    }

    BackendRegistry () : active_ (std::make_shared<CpuBackend> ()) {}

    IBackend& get () { return *active_; }

    void set_cpu () {
        active_ = std::make_shared<CpuBackend> ();
    }

    bool try_opencl () {
        auto b = std::make_shared<OpenCLBackend> ();
        if (b->try_init ()) {
            active_ = b;
            return true;
        }
        return false;
    }

    bool try_sycl () {
        auto b = std::make_shared<SYCLBackend> ();
        if (b->try_init ()) {
            active_ = b;
            return true;
        }
        return false;
    }

    // Auto-select best available backend
    void auto_select () {
        if (try_sycl ()) return;
        if (try_opencl ()) return;
        set_cpu ();
    }
};

inline IBackend& active_backend () {
    return BackendRegistry::instance ().get ();
}

} // namespace backend
} // namespace nf

#pragma once
// =============================================================================
// NanoForge — compute routing
//
// Thin wrappers around ops::* that route through the active GPU backend
// (nf::backend::active_backend()) when one is selected, and call ops::*
// directly otherwise.
//
// Deliberate scope: only ops that IBackend actually implements are routed
// here — gemm, layer_norm, softmax_inplace, gelu_inplace, add_inplace.
// add_bias_inplace, transpose_last2, and bmm have no IBackend equivalent
// and always run on CPU regardless of the active backend; extending
// IBackend for those is a separate decision, not folded into this pass.
//
// IMPORTANT — CPU is intentionally excluded from GPU routing:
// when BackendRegistry's active backend is BackendType::CPU (the default,
// and what auto_select() falls back to if no GPU is available), every
// function below calls ops::* directly rather than going through
// active_backend(). This is deliberate, not an oversight: IBackend's CPU
// path (CpuBackend) is functionally identical to calling ops:: directly,
// but adds a virtual-call indirection and (for gemm/layer_norm/etc.) an
// is_available() branch for no benefit. Routing is only meaningful once a
// GPU backend (OpenCL/SYCL) is active, so that's the only case this checks.
// =============================================================================
#include "tensor.hpp"
#include "ops.hpp"
#include "backend.hpp"
#include <unordered_map>
#include <memory>
#include <mutex>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace nf {
namespace compute {

// True once a non-CPU backend has been selected via BackendRegistry
// (try_opencl(), try_sycl(), or auto_select() successfully picking one).
// Cheap: a virtual call + enum compare, safe to call per-op.
inline bool gpu_active () {
    return nf::backend::active_backend ().type () != nf::backend::BackendType::CPU;
}

inline void gemm (Tensor const& A, Tensor const& B, Tensor& C,
                  float alpha = 1.f, float beta = 0.f,
                  bool transA = false, bool transB = false) {
    if (gpu_active ()) {
        nf::backend::active_backend ().gemm (A, B, C, alpha, beta, transA, transB);
    }
    else {
        ops::gemm (A, B, C, alpha, beta, transA, transB);
    }
}

// Convenience: C = A * B (no transpose), matching ops::matmul's contract.
inline Tensor matmul (Tensor const& A, Tensor const& B) {
    Tensor C ({A.dim (0), B.dim (1)});
    gemm (A, B, C, 1.f, 0.f, false, false);
    return C;
}

// Linear layer exactly as weights are stored in the model file:
//   out[M,N] = x[M,K] * W[N,K]^T
// Passes transB=true so the weight matrix is read IN PLACE. The previous
// pattern, matmul(x, ops::transpose_last2(W)), materialised a full
// transposed copy of W (single-threaded, strided writes, fresh zeroed
// allocation) on EVERY call — i.e. every weight matrix, every token.
namespace detail {
// Memory accounting for the persistent host f32 copies below. NF_MEM_REPORT=1 prints the total when the process exits
// (diagnostic for "why is peak RAM 3.5 GB for a 0.7 GB model": compare with the KV cache size printed by nf_cli).
inline void gpu_f32_weight_account (size_t bytes) {
    struct Report {
        std::atomic<size_t> total{0};
        std::atomic<size_t> count{0};
        ~Report () {
            if (const char* e = std::getenv ("NF_MEM_REPORT"))
                if (e[0] == '1')
                    std::fprintf (stderr, "[mem] gpu_f32_weight: %zu host f32 weight copies, %.1f MB\n", count.load (), total.load () / 1048576.0);
        }
    };
    static Report r;
    r.total += bytes;
    ++r.count;
}
// GPU backends only understand f32. Half weights are expanded ONCE and the f32
// copy is kept (keyed by the weight's storage object, validated through a
// weak_ptr so a recycled address can never alias a dead tensor).
inline Tensor const& gpu_f32_weight (Tensor const& W) {
    struct Entry {
        std::weak_ptr<TensorStorage> owner;
        Tensor f32;
    };
    static std::mutex mtx;
    static std::unordered_map<TensorStorage const*, Entry> cache;
    std::lock_guard<std::mutex> lk (mtx);
    auto it = cache.find (W.storage.get ());
    if (it != cache.end () && !it->second.owner.expired () && it->second.f32.numel () == W.numel ())
        return it->second.f32;
    for (auto i = cache.begin (); i != cache.end ();) // drop dead entries
        i = i->second.owner.expired () ? cache.erase (i) : std::next (i);
    Entry e{W.storage, W.to_f32 ()};
    gpu_f32_weight_account (e.f32.numel () * sizeof (float));
    return (cache[W.storage.get ()] = std::move (e)).f32;
}
} // namespace detail

inline void add_inplace (Tensor& dst, Tensor const& src) {
    if (gpu_active ()) {
        nf::backend::active_backend ().add_inplace (dst, src);
    }
    else {
        ops::add_inplace (dst, src);
    }
}

inline Tensor linear (Tensor const& x, Tensor const& W) {
    // Every kernel zero-fills C (beta == 0) before accumulating, so the
    // allocation itself does not need to be zeroed.
    Tensor C = Tensor::uninit (Shape{x.dim (0), W.dim (0)});
    if (gpu_active ()) {
        // Quantised weights: backends that can decode packed weights on the device (NF_GPU_PACKED=1, small M) skip the f32 copy.
        if (W.is_quant ()) {
            auto& be = nf::backend::active_backend ();
            if (be.gemm_quant_weight (x, W, C)) return C;
            // Full packed mode: this backend promises to handle every batch size, so never build the persistent f32 copy.
            // (Reached only for shapes it declined, e.g. a device error; the CPU path keeps results correct without the copy.)
            if (be.packed_weights_complete ()) {
                ops::gemm_quant_t (x, W, C);
                return C;
            }
        }
        Tensor const& Wf = (W.is_half () || W.is_quant ()) ? detail::gpu_f32_weight (W) : W;
        nf::backend::active_backend ().gemm_weight (x, Wf, C);
    }
    else if (W.is_quant ()) {
        ops::gemm_quant_t (x, W, C);
    }
    else if (W.is_half ()) {
        ops::gemm_half_t (x, W, C);
    }
    else {
        ops::gemm (x, W, C, 1.f, 0.f, false, true);
    }
    return C;
}

// Several linear layers applied to the SAME input. With quantised weights on a GPU the backend can share one upload of x and one wait.
// OFF by default: NF_GEMV_GROUP=1 enables it. No gain was measured on a Tesla T4 (20261228: SYCL within run-to-run noise, OpenCL clearly
// slower, 0.53 ms per group against 0.07-0.09 ms per single call). Kept to be re-measured on other GPUs, e.g. datacenter parts.
// When off, or not handled by the backend, this is exactly n calls of linear().
inline void linear_group (Tensor const& x, Tensor const* const* W, Tensor* out, int n) {
    static const bool group = [] { const char* e = std::getenv ("NF_GEMV_GROUP"); return e && std::string (e) == "1"; }();
    if (group && n > 1 && n <= 4 && gpu_active ()) {
        bool quant = true;
        for (int i = 0; i < n; ++i) quant = quant && W[i]->is_quant ();
        if (quant) {
            Tensor* C[4];
            for (int i = 0; i < n; ++i) {
                out[i] = Tensor::uninit (Shape{x.dim (0), W[i]->dim (0)});
                C[i] = &out[i];
            }
            if (nf::backend::active_backend ().gemm_quant_multi (x, W, C, n)) return;
        }
    }
    for (int i = 0; i < n; ++i) out[i] = linear (x, *W[i]);
}

// h *= silu(g) in one pass (SwiGLU).
// (IBackend has no SiLU, so this always runs on CPU like ops::silu_inplace did.)
inline void silu_mul_inplace (Tensor& h, Tensor const& g) { ops::silu_mul_inplace (h, g); }

// dst = dst * scale + src (residual with multiplier), CPU.
inline void scale_add_inplace (Tensor& dst, float scale, Tensor const& src) {
    if (scale == 1.f) {
        add_inplace (dst, src);
        return;
    }
    ops::scale_add_inplace (dst, scale, src);
}

inline void layer_norm (Tensor const& x, Tensor const& w, Tensor const& b,
                        Tensor& out, float eps) {
    if (gpu_active ()) {
        nf::backend::active_backend ().layer_norm (x, w, b, out, eps);
    }
    else {
        ops::layer_norm (x, w, b, out, eps);
    }
}

inline void softmax_inplace (Tensor& t) {
    if (gpu_active ()) {
        nf::backend::active_backend ().softmax_inplace (t);
    }
    else {
        ops::softmax_inplace (t);
    }
}

inline void gelu_inplace (Tensor& t) {
    if (gpu_active ()) {
        nf::backend::active_backend ().gelu_inplace (t);
    }
    else {
        ops::gelu_inplace (t);
    }
}

} // namespace compute
} // namespace nf

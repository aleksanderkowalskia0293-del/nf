#pragma once
// =============================================================================
// NanoForge — SYCL 2020 backend
// Implements a portable heterogeneous backend using SYCL 2020 APIs with
// device discovery, queue management, event synchronization, USM allocation,
// and a set of basic accelerated kernels. The backend is designed to work
// with Intel oneAPI DPC++, AdaptiveCpp (hipSYCL), and other SYCL 2020
// implementations where the compiler exposure is available.
// =============================================================================

#include "tensor.hpp"
#include "ops.hpp"
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <unordered_map>
#include <utility>
#include <vector>
#include <atomic>
#include <mutex>

#if defined(NF_USE_SYCL)
#  include <sycl/sycl.hpp>
#  include "sycl_packed_gemm.hpp"
#  include "gpu_profile.hpp"
#endif

namespace nf {
namespace backend {

struct IBackend;
enum class BackendType;
class CpuBackend;

#if defined(NF_USE_SYCL)

namespace {

inline std::string to_lower (std::string value) {
    std::transform (value.begin (), value.end (), value.begin (), [] (unsigned char c) {
        return static_cast<char> (std::tolower (c));
    });
    return value;
}

inline std::string sanitize (std::string value) {
    if (value.empty ()) return "unknown";
    value.erase (std::remove_if (value.begin (), value.end (), [] (unsigned char c) {
                     return c == '\n' || c == '\r' || c == '\t';
                 }),
                 value.end ());
    return value;
}

} // namespace

// detail (not anonymous): AllocKey/AllocKeyHash are used as the type of a
// SYCLBackend member (allocations_ below), and SYCLBackend has external
// linkage. A member whose type has internal (anonymous-namespace) linkage
// while the enclosing class has external linkage is well-formed but flagged
// by -Wsubobject-linkage since it can cause ODR surprises across
// translation units; a named namespace avoids the warning and the risk.
namespace detail {

// Identifies a distinct device-buffer slot: same underlying TensorStorage
// but a different offset (e.g. a row-slice view) must NOT collide with the
// buffer used for the parent tensor or another slice.
struct AllocKey {
    TensorStorage* storage{nullptr};
    int64_t offset{0};

    bool operator== (AllocKey const& o) const {
        return storage == o.storage && offset == o.offset;
    }
};

struct AllocKeyHash {
    size_t operator() (AllocKey const& k) const {
        size_t h1 = std::hash<void const*> () (k.storage);
        size_t h2 = std::hash<int64_t> () (k.offset);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

} // namespace detail

class SYCLBackend : public IBackend {
public:
    struct DeviceDescriptor {
        std::string name;
        std::string vendor;
        std::string driver_version;
        bool is_cpu{false};
        bool is_gpu{false};
        bool is_accelerator{false};
        std::string type_string;
    };

    struct USMAllocation {
        sycl::queue* queue{nullptr};
        void* ptr{nullptr};
        std::size_t bytes{0};
        int64_t elements{0};  // element count this buffer was sized for
        bool uploaded{false}; // weights only: the host data has been copied in once (see gemm_weight)

        USMAllocation () = default;
        USMAllocation (sycl::queue* q, std::size_t n) : queue (q), bytes (n) {}
        ~USMAllocation () {
            if (ptr && queue) {
                try {
                    sycl::free (ptr, *queue);
                }
                catch (...) {
                }
            }
        }

        USMAllocation (USMAllocation const&) = delete;
        USMAllocation& operator= (USMAllocation const&) = delete;
        USMAllocation (USMAllocation&&) = delete;
        USMAllocation& operator= (USMAllocation&&) = delete;
    };

    SYCLBackend () = default;

    BackendType type () const override { return BackendType::SYCL; }
    bool is_available () const override { return available_; }
    std::string device_info () const override { return info_; }

    std::vector<std::string> available_devices () const override {
        std::vector<std::string> out;
        out.reserve (devices_.size ());
        for (auto const& d : devices_) out.push_back (d.name);
        return out;
    }

    std::string capabilities () const override {
        std::ostringstream oss;
        oss << "SYCL backend; queue=" << (queue_ ? "ready" : "not-ready")
            << "; usm=" << (supports_usm () ? "yes" : "no");
        if (!devices_.empty ()) {
            oss << "; devices=" << devices_.size ();
        }
        // Per-op dispatch: every op below has a real SYCL kernel (see
        // gemm/layer_norm/softmax_inplace/gelu_inplace/add_inplace further
        // down this file) — unlike OpenCLBackend, there's no partial CPU
        // fallback by op here, only a whole-backend fallback to CpuBackend
        // when queue_ isn't ready (see is_available()). ops with no
        // IBackend method at all (bias-add, RMSNorm, SiLU/ReLU, transpose,
        // ...) are outside any backend's control and always run on CPU
        // regardless — see include/model/compute.hpp's header comment for
        // the full list.
        //
        // The reported device kind reflects whatever SYCL actually selected
        // (see select_preferred_device()) — that may be a CPU or
        // accelerator device, not necessarily a GPU, so this must not be
        // hardcoded to "GPU".
        const std::string dev = queue_ ? selected_device_type (queue_->get_device ()) : std::string ("cpu");
        const std::string dev_upper = dev.empty () ? dev : (std::string (1, static_cast<char> (std::toupper (dev[0]))) + dev.substr (1));
        oss << "\n  gemm            : " << (queue_ ? (dev_upper + " (SYCL kernels: triple-buffered tiled GEMM; M==1 decode uses a dedicated GEMV)") : "CPU (fallback — no active queue)")
            << "\n  layer_norm      : " << (queue_ ? (dev_upper + " (SYCL kernel)") : "CPU (fallback — no active queue)")
            << "\n  softmax_inplace : " << (queue_ ? (dev_upper + " (SYCL kernel)") : "CPU (fallback — no active queue)")
            << "\n  gelu_inplace    : " << (queue_ ? (dev_upper + " (SYCL kernel)") : "CPU (fallback — no active queue)")
            << "\n  add_inplace     : " << (queue_ ? (dev_upper + " (SYCL kernel)") : "CPU (fallback — no active queue)")
            << "\n  packed quant gemm: " << (packed_weights_complete () ? "FULL (no f32 weight copy; NF_GPU_WEIGHTS=packed)" : (std::getenv ("NF_GPU_PACKED") && std::string (std::getenv ("NF_GPU_PACKED")) == "0" ? "off (NF_GPU_PACKED=0)" : "ENABLED"))
            << " (" << packed_calls_.load () << " packed launches, " << packed_fail_.load () << " fallbacks)"
            << "\n  attention (fused): " << (queue_ ? (dev_upper + " (fused flash_attention kernel: QK^T + online softmax + weighted-V in one launch)") : "CPU (fallback — no active queue)");
        return oss.str ();
    }

    bool supports_usm () const override { return true; }

    void synchronize () const override {
        if (!queue_) return;
        // sycl::event::wait() is NOT const in the SYCL 2020 spec (unlike,
        // say, std::future::wait()), so it can't be called through a
        // `const sycl::event&` — hence the non-const `auto&` here rather
        // than `auto const&`. pending_events_ is itself `mutable`, so this
        // is fine to do from synchronize()'s const method body.
        for (auto& e : pending_events_) {
            e.wait ();
        }
        pending_events_.clear ();
    }

    bool try_init () {
        try {
            // NF_SYCL=off: never use the SYCL backend (tests / machines with a broken SYCL runtime).
            if (const char* e = std::getenv ("NF_SYCL")) {
                if (std::string (e) == "off") {
                    available_ = false;
                    info_ = "SYCL: disabled by NF_SYCL=off";
                    return false;
                }
            }
            // SYCL device images are attached at LINK time. A build that compiled with -fsycl but linked without the SYCL driver step
            // (e.g. through link.exe) contains no kernels at all; launching one crashes inside the SYCL runtime (0xC0000005 in sycl9.dll),
            // which cannot be caught. Refuse to initialise such a build so the engine falls back to OpenCL / CPU.
            if (sycl::get_kernel_ids ().empty ()) {
                available_ = false;
                info_ = "SYCL: this executable contains no SYCL device code (link step did not embed device images; see docs/SYCL_BUILD.md)";
                return false;
            }
            std::vector<sycl::device> all_devices;
            try {
                all_devices = sycl::device::get_devices (sycl::info::device_type::all);
            }
            catch (std::exception const&) {
                all_devices.clear ();
            }

            // Devices on a legacy OpenCL 1.x runtime (old Intel iGPUs / CPU runtimes) cannot consume the SPIR-V that DPC++ emits.
            // With a newer ICD loader on the DLL path, queue creation on them can SUCCEED and the first kernel launch then crashes
            // inside the SYCL runtime with an access violation, which cannot be caught. Skip them up front.
            // NF_SYCL_ALLOW_LEGACY=1 keeps them (at your own risk).
            {
                const char* allow = std::getenv ("NF_SYCL_ALLOW_LEGACY");
                if (!(allow && std::string (allow) == "1")) {
                    std::vector<sycl::device> usable;
                    std::string skipped;
                    for (auto const& d : all_devices) {
                        bool legacy = false;
                        try {
                            legacy = d.get_info<sycl::info::device::version> ().find ("OpenCL 1.") != std::string::npos;
                        }
                        catch (...) {
                        }
                        if (legacy)
                            skipped += (skipped.empty () ? "" : ", ") + sanitize (d.get_info<sycl::info::device::name> ());
                        else
                            usable.push_back (d);
                    }
                    if (usable.empty () && !all_devices.empty ()) {
                        available_ = false;
                        info_ = "SYCL: only legacy OpenCL 1.x devices found (skipped: " + skipped + ")";
                        return false;
                    }
                    all_devices = std::move (usable);
                }
            }

            // Probe every remaining device with a trivial kernel. A device whose runtime cannot consume the device image in this executable
            // (pocl on Linux: UR_RESULT_ERROR_INVALID_BINARY; a CUDA device when the binary was built without the nvptx target) throws on its
            // FIRST kernel launch, which would otherwise terminate the process in the middle of a run. Such devices are skipped here so the
            // engine falls back to OpenCL / CPU. NF_SYCL_PROBE=0 disables the probe.
            {
                const char* pe = std::getenv ("NF_SYCL_PROBE");
                if (!all_devices.empty () && !(pe && std::string (pe) == "0")) {
                    std::vector<sycl::device> good_devices;
                    std::string failed;
                    for (auto const& d : all_devices) {
                        bool good = false;
                        try {
                            sycl::queue pq (d);
                            sycl::buffer<int, 1> pb (sycl::range<1> (1));
                            pq.submit ([&] (sycl::handler& h) {
                                  sycl::accessor a (pb, h, sycl::write_only, sycl::no_init);
                                  h.single_task ([=] () { a[0] = 42; });
                              }).wait_and_throw ();
                            sycl::host_accessor ha (pb, sycl::read_only);
                            good = (ha[0] == 42);
                        }
                        catch (...) {
                        }
                        if (good)
                            good_devices.push_back (d);
                        else
                            failed += (failed.empty () ? "" : ", ") + sanitize (d.get_info<sycl::info::device::name> ());
                    }
                    if (good_devices.empty ()) {
                        available_ = false;
                        info_ = "SYCL: no device could run a kernel (probe failed on: " + failed + ")";
                        return false;
                    }
                    all_devices = std::move (good_devices);
                }
            }

            if (all_devices.empty ()) {
                available_ = false;
                info_ = "SYCL: no devices detected";
                return false;
            }

            devices_.clear ();
            for (auto const& d : all_devices) {
                DeviceDescriptor dd;
                dd.name = sanitize (d.get_info<sycl::info::device::name> ());
                dd.vendor = sanitize (d.get_info<sycl::info::device::vendor> ());
                dd.driver_version = sanitize (d.get_info<sycl::info::device::driver_version> ());
                dd.is_cpu = d.is_cpu ();
                dd.is_gpu = d.is_gpu ();
                dd.is_accelerator = d.is_accelerator ();
                dd.type_string = dd.is_cpu ? "cpu" : (dd.is_gpu ? "gpu" : (dd.is_accelerator ? "accelerator" : "other"));
                devices_.push_back (dd);
            }

            auto best = select_preferred_device (all_devices);
            queue_.emplace (best, sycl::property_list{sycl::property::queue::in_order{}});
            available_ = true;
            info_ = std::string ("SYCL: ") + selected_device_name (best) + " [" + selected_device_type (best) + "]";
            return true;
        }
        catch (std::exception const& ex) {
            available_ = false;
            info_ = std::string ("SYCL initialization failed: ") + ex.what ();
            return false;
        }
        catch (...) {
            available_ = false;
            info_ = "SYCL initialization failed: unknown error";
            return false;
        }
    }

    // NOTE on caching: allocations are cached by the *host* tensor's storage
    // identity (host_t.storage), not by any newly-constructed device-side
    // Tensor. Tensor(Shape) always allocates a fresh TensorStorage, so keying
    // off a freshly-built tensor would never hit the cache and would leak a
    // new USM buffer on every call. Keying off the host tensor means repeat
    // calls for the same logical tensor (e.g. persistent weights) reuse one
    // USM buffer instead of leaking.
    Tensor to_device (Tensor const& host_t) const override {
        if (host_t.empty () || !queue_) return host_t;
        auto* alloc = ensure_allocation_for (host_t);
        if (!alloc || !alloc->ptr) return host_t;

        Tensor dev (host_t.shape);
        if (dev.storage->data) {
            delete[] dev.storage->data;
        }
        dev.storage->data = static_cast<float*> (alloc->ptr);
        dev.storage->owned = false;
        copy_to_device (host_t, alloc);
        return dev;
    }

    Tensor to_host (Tensor const& dev_t) const override {
        if (dev_t.empty () || !queue_) return dev_t;
        // dev_t is device-resident: its storage->data already points at a
        // USM allocation. Copy straight out of it rather than going through
        // the allocation cache (which is keyed by host storage identity).
        Tensor host (dev_t.shape);
        std::size_t bytes = static_cast<std::size_t> (dev_t.numel ()) * sizeof (float);
        if (bytes > 0) {
            auto e = queue_->memcpy (host.data_ptr (), dev_t.data_ptr (), bytes);
            pending_events_.push_back (e);
            e.wait ();
        }
        return host;
    }

    void gemm (Tensor const& A, Tensor const& B, Tensor& C,
               float alpha, float beta, bool transA, bool transB) const override {
        gemm_impl (A, B, C, alpha, beta, transA, transB, /*b_is_weight=*/false);
    }

    // C = x * W^T with W an immutable model weight: W is copied to the device ONCE and then stays resident. Before this the weight (64 MB f32 for a
    // 4096x4096 matrix) was copied into shared USM on EVERY call: ~16 ms per GEMM on a Tesla T4 regardless of M (OpenCL, which caches weights, took
    // 0.45-2.5 ms), and the main reason SYCL ran 3-4x slower than OpenCL end to end. NF_SYCL_WEIGHT_CACHE=0 restores the old copy-every-call behaviour.
    void gemm_weight (Tensor const& x, Tensor const& W, Tensor& C) const override {
        static const bool cache = [] { const char* e = std::getenv ("NF_SYCL_WEIGHT_CACHE"); return !(e && e[0] == '0'); }();
        gemm_impl (x, W, C, 1.f, 0.f, false, true, /*b_is_weight=*/cache);
    }

    void gemm_impl (Tensor const& A, Tensor const& B, Tensor& C,
                    float alpha, float beta, bool transA, bool transB, bool b_is_weight) const {
        GpuOpProfile::Scope prof_scope (b_is_weight ? "gemm_weight" : "gemm", C.numel ());
        if (!queue_ || !available_) {
            fallback_.gemm (A, B, C, alpha, beta, transA, transB);
            return;
        }
        if (A.ndim () != 2 || B.ndim () != 2 || C.ndim () != 2) {
            fallback_.gemm (A, B, C, alpha, beta, transA, transB);
            return;
        }

        // A and B are read-only inputs, staged in via the storage-keyed
        // cache. C is read (for the `beta * C` term) *and* written, so it
        // also needs its current contents copied in, not just a bare
        // allocation.
        auto* a_alloc = ensure_allocation_for (A);
        auto* b_alloc = ensure_allocation_for (B);
        auto* c_alloc = ensure_allocation_for (C);
        if (!a_alloc || !b_alloc || !c_alloc || !a_alloc->ptr || !b_alloc->ptr || !c_alloc->ptr) {
            fallback_.gemm (A, B, C, alpha, beta, transA, transB);
            return;
        }
        copy_to_device (A, a_alloc);
        if (b_is_weight) {
            if (!b_alloc->uploaded) {
                copy_to_device (B, b_alloc);
                b_alloc->uploaded = true;
            }
        }
        else
            copy_to_device (B, b_alloc);
        if (beta != 0.f) copy_to_device (C, c_alloc); // C's old contents only matter for the beta * C term

        int M = transA ? A.dim (1) : A.dim (0);
        int K = transA ? A.dim (0) : A.dim (1);
        int N = transB ? B.dim (0) : B.dim (1);
        auto* pA = static_cast<float*> (a_alloc->ptr);
        auto* pB = static_cast<float*> (b_alloc->ptr);
        auto* pC = static_cast<float*> (c_alloc->ptr);
        int lda = A.dim (1);
        int ldb = B.dim (1);
        int ldc = C.dim (1);

        // Decode shape (1 row of activations x model-layout weights): the
        // tiled kernel would waste 31/32 of every tile and decode is purely
        // memory-bound, so use the dedicated GEMV kernel (see
        // submit_gemv_t). Needs tightly packed rows: x = A[1,K], W = B[N,K].
        sycl::event e;
        if (M == 1 && !transA && transB && lda == K && ldb == K && ldc == N) {
            e = submit_gemv_t (pA, pB, pC, N, K, alpha, beta);
        }
        else {
            e = submit_gemm_tiled (pA, pB, pC, M, N, K, alpha, beta, transA, transB);
        }
        pending_events_.push_back (e);
        synchronize ();
        copy_to_host (C, c_alloc);
    }

    void layer_norm (Tensor const& x, Tensor const& w, Tensor const& b,
                     Tensor& out, float eps) const override {
        GpuOpProfile::Scope prof_scope ("layer_norm", x.numel ());
        if (!queue_ || !available_) {
            fallback_.layer_norm (x, w, b, out, eps);
            return;
        }
        if (x.ndim () < 2 || w.ndim () != 1 || b.ndim () != 1) {
            fallback_.layer_norm (x, w, b, out, eps);
            return;
        }

        // x, w, b are read-only inputs: stage their contents in.
        // out is write-only from the kernel's perspective — it needs a
        // correctly-sized device buffer (cached against its own storage
        // identity) but nothing needs to be copied in first.
        auto* x_alloc = ensure_allocation_for (x);
        auto* w_alloc = ensure_allocation_for (w);
        auto* b_alloc = ensure_allocation_for (b);
        auto* o_alloc = ensure_output_allocation (out);
        if (!x_alloc || !w_alloc || !b_alloc || !o_alloc || !x_alloc->ptr || !w_alloc->ptr || !b_alloc->ptr || !o_alloc->ptr) {
            fallback_.layer_norm (x, w, b, out, eps);
            return;
        }
        copy_to_device (x, x_alloc);
        copy_to_device (w, w_alloc);
        copy_to_device (b, b_alloc);

        int64_t D = x.dim (x.ndim () - 1);
        int64_t rows = x.numel () / D;
        auto* px = static_cast<float*> (x_alloc->ptr);
        auto* pw = static_cast<float*> (w_alloc->ptr);
        auto* pb = static_cast<float*> (b_alloc->ptr);
        auto* po = static_cast<float*> (o_alloc->ptr);

        auto e = queue_->submit ([&] (sycl::handler& h) {
            h.parallel_for (sycl::range<2> (static_cast<std::size_t> (rows), static_cast<std::size_t> (D)), [=] (sycl::id<2> it) {
                int64_t r = it[0];
                int64_t j = it[1];
                float mean = 0.f;
                for (int64_t k = 0; k < D; ++k) mean += px[r * D + k];
                mean /= static_cast<float> (D);
                float var = 0.f;
                for (int64_t k = 0; k < D; ++k) {
                    float diff = px[r * D + k] - mean;
                    var += diff * diff;
                }
                var = var / static_cast<float> (D) + eps;
                float inv_std = 1.f / sycl::sqrt (var);
                po[r * D + j] = (px[r * D + j] - mean) * inv_std * pw[j] + pb[j];
            });
        });
        pending_events_.push_back (e);
        synchronize ();
        copy_to_host (out, o_alloc);
    }

    void softmax_inplace (Tensor& t) const override {
        GpuOpProfile::Scope prof_scope ("softmax", t.numel ());
        if (!queue_ || !available_) {
            fallback_.softmax_inplace (t);
            return;
        }
        // In-place op: read current contents in, run the kernel on the same
        // USM buffer, copy the result back into the same host tensor `t`.
        auto* alloc = ensure_allocation_for (t);
        if (!alloc || !alloc->ptr) {
            fallback_.softmax_inplace (t);
            return;
        }
        copy_to_device (t, alloc);
        int64_t D = t.dim (t.ndim () - 1);
        int64_t rows = t.numel () / D;
        auto* p = static_cast<float*> (alloc->ptr);
        // One work-item per ROW, not per (row, column). The previous 2D
        // launch assigned one work-item per element, but every work-item
        // in a row independently recomputed the *entire* row's max/sum and
        // then all D of them wrote to the same D output locations with no
        // synchronization — that's O(D) redundant work-items all racing to
        // write the same addresses (undefined behavior under the SYCL/OpenCL
        // memory model, not just wasted work, even though in practice they'd
        // typically compute matching values).
        auto e = queue_->submit ([&] (sycl::handler& h) {
            h.parallel_for (sycl::range<1> (static_cast<std::size_t> (rows)), [=] (sycl::id<1> it) {
                int64_t r = it[0];
                float mx = -1e30f;
                for (int64_t k = 0; k < D; ++k) {
                    float v = p[r * D + k];
                    if (v > mx) mx = v;
                }
                float sum = 0.f;
                for (int64_t k = 0; k < D; ++k) {
                    float v = sycl::exp (p[r * D + k] - mx);
                    p[r * D + k] = v;
                    sum += v;
                }
                float inv = 1.f / (sum + 1e-9f);
                for (int64_t k = 0; k < D; ++k) p[r * D + k] *= inv;
            });
        });
        pending_events_.push_back (e);
        synchronize ();
        copy_to_host (t, alloc);
    }

    void gelu_inplace (Tensor& t) const override {
        GpuOpProfile::Scope prof_scope ("gelu", t.numel ());
        if (!queue_ || !available_) {
            fallback_.gelu_inplace (t);
            return;
        }
        auto* alloc = ensure_allocation_for (t);
        if (!alloc || !alloc->ptr) {
            fallback_.gelu_inplace (t);
            return;
        }
        copy_to_device (t, alloc);
        auto* p = static_cast<float*> (alloc->ptr);
        int64_t n = t.numel ();
        auto e = queue_->submit ([&] (sycl::handler& h) {
            h.parallel_for (sycl::range<1> (static_cast<std::size_t> (n)), [=] (sycl::id<1> it) {
                int64_t i = it[0];
                float x = p[i];
                constexpr float c1 = 0.7978845608028654f;
                constexpr float c2 = 0.044715f;
                float inner = c1 * (x + c2 * x * x * x);
                p[i] = 0.5f * x * (1.f + sycl::tanh (inner));
            });
        });
        pending_events_.push_back (e);
        synchronize ();
        copy_to_host (t, alloc);
    }

    void add_inplace (Tensor& dst, Tensor const& src) const override {
        GpuOpProfile::Scope prof_scope ("add", dst.numel ());
        if (!queue_ || !available_) {
            fallback_.add_inplace (dst, src);
            return;
        }
        auto* d_alloc = ensure_allocation_for (dst);
        auto* s_alloc = ensure_allocation_for (src);
        if (!d_alloc || !s_alloc || !d_alloc->ptr || !s_alloc->ptr) {
            fallback_.add_inplace (dst, src);
            return;
        }
        copy_to_device (dst, d_alloc);
        copy_to_device (src, s_alloc);
        int64_t n = dst.numel ();
        auto* d = static_cast<float*> (d_alloc->ptr);
        auto* s = static_cast<float*> (s_alloc->ptr);
        auto e = queue_->submit ([&] (sycl::handler& h) {
            h.parallel_for (sycl::range<1> (static_cast<std::size_t> (n)), [=] (sycl::id<1> it) {
                int64_t i = it[0];
                d[i] += s[i];
            });
        });
        pending_events_.push_back (e);
        synchronize ();
        copy_to_host (dst, d_alloc);
    }

    // Fused scaled-dot-product attention. Not part of IBackend (like
    // OpenCLBackend::sdp_attention, ops.hpp's sdp_attention is a free
    // function, not a virtual method), but exposed here so callers that
    // already hold a SYCLBackend can opt into the fused GPU path directly;
    // falls back to ops::sdp_attention on CPU / on any dispatch failure.
    // Q, K, V: [n_h, T_or_ctx_len, d_h] batched (3D) layout — matches the
    // per-head view layout ops::sdp_attention's batched path builds via
    // Tensor::from_ptr, and matches what AttentionBlock::sdp_heads passes
    // to OpenCLBackend's equivalent method.
    Tensor sdp_attention (Tensor const& Q, Tensor const& K, Tensor const& V, bool causal) const override {
        GpuOpProfile::Scope prof_scope ("attention", K.numel ());
        if (queue_ && available_) {
            try {
                Tensor out;
                if (dispatch_attention (Q, K, V, causal, out)) return out;
            }
            catch (std::exception const&) {
                // Fall through to CPU. A dispatch-time exception (e.g. the
                // SYCL runtime rejecting the launch on this particular
                // device) must not propagate out of an op entry point that
                // every caller assumes is noexcept-equivalent -- same
                // contract as gemm/layer_norm/etc above.
            }
            catch (...) {
            }
        }
        return ops::sdp_attention (Q, K, V, causal);
    }

    // Packed weights on the device (no persistent f32 copy). Two modes: the first is on by default, the second is opt-in:
    //   default (NF_GPU_PACKED=0 disables): packed kernel for M <= NF_GPU_PACKED_MAX_M (default 16); larger M takes the unchanged f32 path.
    //   NF_GPU_WEIGHTS=packed  FULL mode (USM devices): small M as above, larger M dequantises the weight into one reusable device scratch
    //                          buffer (bit-identical to the host dequantiser) and runs the existing tiled GEMM on it. compute::linear then never
    //                          builds `gpu_f32_weight`; device memory for weights = packed size + one f32 scratch (NF_GPU_SCRATCH_MB, default 2048).
    // Anything not handled returns false (flag off, unsupported shape/device, any device error).
    // Packed activations are staged through DEVICE memory with explicit copies. Shared USM (the previous staging) migrates pages between host
    // and GPU on every call, which costs far more than a 1024-wide GEMV. NF_SYCL_DEVICE_USM=0 restores it.
    static bool device_staging () {
        static const bool on = [] { const char* e = std::getenv ("NF_SYCL_DEVICE_USM"); return !(e && e[0] == '0'); }();
        return on;
    }
    struct DeviceBuf {
        float* p = nullptr;
        size_t cap = 0;
        std::optional<sycl::queue> q;
        float* get (sycl::queue const& queue, size_t need) {
            if (need > cap) {
                if (p) {
                    q->wait ();
                    sycl::free (p, *q);
                }
                q.emplace (queue);
                p = sycl::malloc_device<float> (need, *q);
                cap = p ? need : 0;
                if (!p) throw std::runtime_error ("SYCL: device allocation failed");
            }
            return p;
        }
        ~DeviceBuf () {
            if (p) {
                try {
                    q->wait ();
                    sycl::free (p, *q);
                }
                catch (...) {
                }
            }
        }
    };
    mutable DeviceBuf dev_x_, dev_y_[4];

    // n weights, one input, one wait (the queue is in-order). packed_mtx_ must be held.
    void run_packed_device (PackedWeightSycl const* const* w, int n, Tensor const& x, Tensor* const* C) const {
        const int M = x.dim (0), K = x.dim (1);
        sycl::queue q = *queue_;
        float* dx = dev_x_.get (q, (size_t) M * K);
        q.memcpy (dx, x.data_ptr (), (size_t) M * K * sizeof (float));
        for (int i = 0; i < n; ++i) {
            const int N = C[i]->dim (1);
            float* dy = dev_y_[i].get (q, (size_t) M * N);
            for (int r0 = 0; r0 < M; r0 += 64) packed_->launch_ptr_async (*w[i], dx + (size_t) r0 * K, M - r0 < 64 ? M - r0 : 64, dy + (size_t) r0 * N);
            q.memcpy (C[i]->data_ptr (), dy, (size_t) M * N * sizeof (float));
        }
        q.wait_and_throw ();
    }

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
                e.scales = W.qscales;
                e.w = packed_->upload (W.qdtype, W.qsfmt, W.qgroup, N, K, W.qcodes, W.qscales);
                it = packed_cache_.emplace (W.qcodes, std::move (e)).first;
            }
        return it;
    }

    bool gemm_quant_multi (Tensor const& x, Tensor const* const* W, Tensor* const* C, int count) const override {
        static const bool enabled = [] { const char* e = std::getenv ("NF_GPU_PACKED"); return !(e && std::string (e) == "0"); }();
        static const int max_m = [] { const char* e = std::getenv ("NF_GPU_PACKED_MAX_M"); int v = e ? std::atoi (e) : 4096; return v < 1 ? 4096 : v; }();
        static const bool full_mode = [] { const char* e = std::getenv ("NF_GPU_WEIGHTS"); return e && std::string (e) == "packed"; }();
        if (!(enabled || full_mode) || !device_staging () || !queue_ || !available_ || count < 2 || count > 4 || x.ndim () != 2 || !x.data_ptr ()) return false;
        const int M = x.dim (0), K = x.dim (1);
        if (M > (full_mode ? 16 : max_m)) return false;
        for (int i = 0; i < count; ++i)
            if (!W[i]->is_quant () || W[i]->ndim () != 2 || W[i]->dim (1) != K || C[i]->dim (0) != M || C[i]->dim (1) != W[i]->dim (0) || !C[i]->data_ptr ()) return false;
        GpuOpProfile::Scope prof_scope ("gemm_quant_multi", (int64_t) M * C[0]->dim (1));
        try {
            std::lock_guard<std::mutex> lk (packed_mtx_);
            if (!packed_ || !packed_->usm ()) return false; // the first single call creates it
            PackedWeightSycl ws[4];
            PackedWeightSycl const* wp[4];
            for (int i = 0; i < count; ++i) {
                ws[i] = packed_entry (*W[i], W[i]->dim (0), K)->second.w;
                wp[i] = &ws[i];
            }
            run_packed_device (wp, count, x, C);
            packed_calls_ += count;
            return true;
        }
        catch (std::exception const&) {
            ++packed_fail_;
            return false;
        }
    }

    bool gemm_quant_weight (Tensor const& x, Tensor const& W, Tensor& C) const override {
        GpuOpProfile::Scope prof_scope ("gemm_quant_weight", C.numel ());
        static const bool full_mode = [] { const char* e = std::getenv("NF_GPU_WEIGHTS"); return e && std::string(e) == "packed"; }();
        static const bool small_mode = [] { const char* e = std::getenv("NF_GPU_PACKED"); return !(e && std::string(e) == "0"); }();
        // default 4096 (launched 64 rows at a time); in FULL mode 16, so that larger M keeps using the dequantise-to-scratch tiled GEMM (faster there)
        static const int max_m = [] { const char* e = std::getenv("NF_GPU_PACKED_MAX_M"); const int d = full_mode ? 16 : 4096; int v = e ? std::atoi(e) : d; return v < 1 ? d : v; }();
        static const int min_m = [] { const char* e = std::getenv("NF_GPU_PACKED_MIN_M"); int v = e ? std::atoi(e) : 1; return v < 1 ? 1 : v; }();
        static const size_t scratch_cap = [] { const char* e = std::getenv("NF_GPU_SCRATCH_MB"); long v = e ? std::atol(e) : 2048; return (size_t)(v < 1 ? 2048 : v) * 1048576ull; }();
        if (!(full_mode || small_mode) || !queue_ || !available_ || !W.is_quant () || x.ndim () != 2 || W.ndim () != 2 || C.ndim () != 2) return false;
        const int M = x.dim (0), K = x.dim (1), N = W.dim (0);
        if (M < min_m || W.dim (1) != K || C.dim (0) != M || C.dim (1) != N || !x.data_ptr () || !C.data_ptr ()) return false;
        try {
            std::lock_guard<std::mutex> lk (packed_mtx_);
            if (!packed_) {
                packed_.reset (new SyclPackedGemm (*queue_, /*want_usm=*/true));
                packed_ok_ = packed_->kernels_compatible ();
            }
            if (!packed_ok_) return false; // no device images / unsupported device: use the f32 path
            const bool small = M <= max_m;
            if (!small && !(full_mode && packed_->usm ())) return false;
            auto it = packed_entry (W, N, K);
            const PackedWeightSycl& pw = it->second.w;
            if (packed_->usm () && small && device_staging ()) {
                PackedWeightSycl const* one[1] = {&pw};
                Tensor* out[1] = {&C};
                run_packed_device (one, 1, x, out);
                ++packed_calls_;
                return true;
            }
            if (packed_->usm ()) {
                // activations / output live in the backend's shared-USM allocations (same staging as gemm())
                auto* a_alloc = ensure_allocation_for (x);
                auto* c_alloc = ensure_allocation_for (C);
                if (!a_alloc || !c_alloc || !a_alloc->ptr || !c_alloc->ptr) return false;
                copy_to_device (x, a_alloc);
                auto* pA = static_cast<float*> (a_alloc->ptr);
                auto* pC = static_cast<float*> (c_alloc->ptr);
                if (small) {
                    for (int r0 = 0; r0 < M; r0 += 64) packed_->launch_ptr (pw, pA + (size_t) r0 * K, M - r0 < 64 ? M - r0 : 64, pC + (size_t) r0 * N);
                }
                else {
                    const size_t elems = (size_t) N * (size_t) K;
                    if (elems * sizeof (float) > scratch_cap) return false; // weight too large for the scratch budget
                    float* scr = packed_->scratch (elems);
                    if (!scr) return false;
                    packed_->dequant_to (pw, scr);
                    auto e = submit_gemm_tiled (pA, scr, pC, M, N, K, 1.f, 0.f, false, true);
                    pending_events_.push_back (e);
                }
                synchronize ();
                copy_to_host (C, c_alloc);
            }
            else {
                for (int r0 = 0; r0 < M; r0 += 64) // buffer mode (no USM): M <= max_m checked above
                    packed_->run (pw, x.data_ptr () + (size_t) r0 * K, M - r0 < 64 ? M - r0 : 64, C.data_ptr () + (size_t) r0 * N);
            }
            ++packed_calls_;
            return true;
        }
        catch (std::exception const&) {
            ++packed_fail_;
            return false;
        } // any device error -> caller's fallback
    }
    bool packed_weights_complete () const override {
        static const bool full_mode = [] { const char* e = std::getenv("NF_GPU_WEIGHTS"); return e && std::string(e) == "packed"; }();
        return full_mode && queue_ && available_ && queue_->get_device ().has (sycl::aspect::usm_device_allocations);
    }

private:
    struct PackedEntry {
        std::weak_ptr<void> owner;
        bool has_owner{false};
        const uint16_t* scales{nullptr};
        PackedWeightSycl w;
    };
    mutable std::unique_ptr<SyclPackedGemm> packed_; // declared before the cache: destroyed after it
    mutable bool packed_ok_{false};
    mutable std::unordered_map<const uint8_t*, PackedEntry> packed_cache_;
    mutable std::mutex packed_mtx_;
    mutable std::atomic<uint64_t> packed_calls_{0}, packed_fail_{0};
    mutable std::optional<sycl::queue> queue_;
    mutable std::vector<sycl::event> pending_events_;
    std::vector<DeviceDescriptor> devices_;
    bool available_{false};
    std::string info_{"SYCL: not initialised"};
    mutable CpuBackend fallback_;

    // ---------------------------------------------------------------------
    // Triple-buffered tiled GEMM (mirrors the OpenCL `gemm` kernel in
    // opencl_kernels.hpp). 32x32 output tile per work-group, 8x8 work-items,
    // 4x4 register block per item. The K loop runs over a ring of
    // `nbuf` local-memory tile slots (3 = triple buffered, 2 = double when
    // local memory is tight): while tile t is multiplied, tile t+nbuf-1 is
    // already in flight (global loads issued into registers before the FMAs,
    // written to its ring slot after them), and a single barrier per K-tile
    // is enough because the slot being refilled was last read in iteration
    // t-1. Row-major, tightly packed A/B/C, C = alpha*op(A)*op(B) + beta*C;
    // beta == 0 never reads C.
    // ---------------------------------------------------------------------
    template <bool TA, bool TB>
    sycl::event submit_gemm_tiled_t (float const* pA, float const* pB, float* pC,
                                     int M, int N, int K, float alpha, float beta,
                                     int nbuf) const {
        constexpr int TS = 32, WPT = 4, RTS = TS / WPT, NTHR = RTS * RTS;
        constexpr int LPT = (TS * TS) / NTHR, LDS = TS + 1;
        const int PD = nbuf - 1;
        return queue_->submit ([&] (sycl::handler& h) {
            sycl::local_accessor<float, 1> tile_a (sycl::range<1> (static_cast<std::size_t> (nbuf) * TS * LDS), h);
            sycl::local_accessor<float, 1> tile_b (sycl::range<1> (static_cast<std::size_t> (nbuf) * TS * LDS), h);
            sycl::range<2> local{RTS, RTS};
            sycl::range<2> global{
                static_cast<std::size_t> ((M + TS - 1) / TS) * RTS,
                static_cast<std::size_t> ((N + TS - 1) / TS) * RTS};
            h.parallel_for (sycl::nd_range<2> (global, local), [=] (sycl::nd_item<2> it) {
                // dim 1 is the fastest-varying work-item index in SYCL.
                const int lcol = static_cast<int> (it.get_local_id (1));
                const int lrow = static_cast<int> (it.get_local_id (0));
                const int tid = lrow * RTS + lcol;
                const int group_row = static_cast<int> (it.get_group (0)) * TS;
                const int group_col = static_cast<int> (it.get_group (1)) * TS;
                float acc[WPT][WPT];
                for (int i = 0; i < WPT; ++i)
                    for (int j = 0; j < WPT; ++j) acc[i][j] = 0.0f;
                float ra[LPT];
                float rb[LPT];

                // Flat thread->element mapping chosen per transpose variant
                // so consecutive work-items touch consecutive global
                // addresses.
                auto a_r = [] (int i) { return TA ? (i & (TS - 1)) : (i >> 5); };
                auto a_c = [] (int i) { return TA ? (i >> 5) : (i & (TS - 1)); };
                auto b_k = [] (int i) { return TB ? (i & (TS - 1)) : (i >> 5); };
                auto b_n = [] (int i) { return TB ? (i >> 5) : (i & (TS - 1)); };

                auto load_regs = [&] (int tile_off) {
                    for (int e = 0; e < LPT; ++e) {
                        const int idx = tid + e * NTHR;
                        const int gr = group_row + a_r (idx);
                        const int ak = tile_off + a_c (idx);
                        ra[e] = (gr < M && ak < K) ? (TA ? pA[ak * M + gr] : pA[gr * K + ak]) : 0.0f;
                        const int bk = tile_off + b_k (idx);
                        const int gc = group_col + b_n (idx);
                        rb[e] = (gc < N && bk < K) ? (TB ? pB[gc * K + bk] : pB[bk * N + gc]) : 0.0f;
                    }
                };
                auto store_regs = [&] (int slot) {
                    for (int e = 0; e < LPT; ++e) {
                        const int idx = tid + e * NTHR;
                        tile_a[slot * TS * LDS + a_r (idx) * LDS + a_c (idx)] = ra[e];
                        tile_b[slot * TS * LDS + b_k (idx) * LDS + b_n (idx)] = rb[e];
                    }
                };

                const int tiles = (K + TS - 1) / TS;
                for (int p = 0; p < PD; ++p) {
                    if (p < tiles) {
                        load_regs (p * TS);
                        store_regs (p);
                    }
                }
                it.barrier (sycl::access::fence_space::local_space);

                int cur = 0;
                int nxt = PD;
                for (int t = 0; t < tiles; ++t) {
                    const int tile_off = t * TS;
                    const bool have_next = (t + PD) < tiles;
                    if (have_next) load_regs ((t + PD) * TS);
                    const int rem = K - tile_off;
                    const int limit = rem < TS ? rem : TS;
                    for (int kk = 0; kk < limit; ++kk) {
                        float a_reg[WPT];
                        float b_reg[WPT];
                        for (int i = 0; i < WPT; ++i) a_reg[i] = tile_a[cur * TS * LDS + (lrow + i * RTS) * LDS + kk];
                        for (int j = 0; j < WPT; ++j) b_reg[j] = tile_b[cur * TS * LDS + kk * LDS + (lcol + j * RTS)];
                        for (int i = 0; i < WPT; ++i)
                            for (int j = 0; j < WPT; ++j) acc[i][j] += a_reg[i] * b_reg[j];
                    }
                    if (have_next) store_regs (nxt);
                    it.barrier (sycl::access::fence_space::local_space);
                    cur = (cur + 1 == nbuf) ? 0 : cur + 1;
                    nxt = (nxt + 1 == nbuf) ? 0 : nxt + 1;
                }

                for (int i = 0; i < WPT; ++i) {
                    const int row = group_row + lrow + i * RTS;
                    if (row >= M) continue;
                    for (int j = 0; j < WPT; ++j) {
                        const int col = group_col + lcol + j * RTS;
                        if (col >= N) continue;
                        const int idx = row * N + col;
                        pC[idx] = (beta == 0.0f) ? alpha * acc[i][j] : alpha * acc[i][j] + beta * pC[idx];
                    }
                }
            });
        });
    }

    sycl::event submit_gemm_tiled (float const* pA, float const* pB, float* pC,
                                   int M, int N, int K, float alpha, float beta,
                                   bool transA, bool transB) const {
        // Ring depth: 3 slots of (A tile + B tile) = 3 * 2 * 32 * 33 * 4 B
        // = 25344 B of local memory; drop to double buffering if the device
        // can't spare that (plus a little headroom).
        constexpr std::size_t kSlotBytes = 2ull * 32 * 33 * sizeof (float);
        std::size_t local_mem = 0;
        try {
            local_mem = queue_->get_device ().get_info<sycl::info::device::local_mem_size> ();
        }
        catch (std::exception const&) {
            local_mem = 0;
        }
        const int nbuf = (local_mem >= 3 * kSlotBytes + 2048) ? 3 : 2;
        if (transA) return transB ? submit_gemm_tiled_t<true, true> (pA, pB, pC, M, N, K, alpha, beta, nbuf)
                                  : submit_gemm_tiled_t<true, false> (pA, pB, pC, M, N, K, alpha, beta, nbuf);
        return transB ? submit_gemm_tiled_t<false, true> (pA, pB, pC, M, N, K, alpha, beta, nbuf)
                      : submit_gemm_tiled_t<false, false> (pA, pB, pC, M, N, K, alpha, beta, nbuf);
    }

    // ---------------------------------------------------------------------
    // Decode GEMV (mirrors the OpenCL `gemv_t` kernel): y[n] = alpha *
    // dot(x, W[n,:]) + beta * y[n], W stored [N, K]. One 64-item work-group
    // owns 4 output rows; x is read once per 4-float chunk and reused for all
    // 4 rows, and each item issues kDepth (3) chunk groups back-to-back into
    // registers BEFORE consuming any of them, so three memory transactions
    // per row stay in flight (register-level triple buffering).
    // ---------------------------------------------------------------------
    sycl::event submit_gemv_t (float const* x, float const* W, float* y,
                               int N, int K, float alpha, float beta) const {
        constexpr int kWg = 64, kRows = 4, kDepth = 3;
        return queue_->submit ([&] (sycl::handler& h) {
            sycl::local_accessor<float, 1> red (sycl::range<1> (kRows * kWg), h);
            sycl::range<1> local{kWg};
            sycl::range<1> global{static_cast<std::size_t> ((N + kRows - 1) / kRows) * kWg};
            h.parallel_for (sycl::nd_range<1> (global, local), [=] (sycl::nd_item<1> it) {
                const int lid = static_cast<int> (it.get_local_id (0));
                const int n0 = static_cast<int> (it.get_group (0)) * kRows;
                std::size_t rbase[kRows];
                float acc[kRows];
                for (int r = 0; r < kRows; ++r) {
                    const int rr = (n0 + r < N) ? (n0 + r) : (N - 1);
                    rbase[r] = static_cast<std::size_t> (rr) * static_cast<std::size_t> (K);
                    acc[r] = 0.0f;
                }
                const int n4 = K >> 2;
                for (int bi = lid; bi < n4; bi += kDepth * kWg) {
                    float xv[kDepth][4];
                    float wv[kDepth][kRows][4];
                    for (int s = 0; s < kDepth; ++s) {
                        const int i = bi + s * kWg;
                        if (i < n4) {
                            for (int c = 0; c < 4; ++c) xv[s][c] = x[4 * i + c];
                            for (int r = 0; r < kRows; ++r)
                                for (int c = 0; c < 4; ++c) wv[s][r][c] = W[rbase[r] + 4 * i + c];
                        }
                        else {
                            for (int c = 0; c < 4; ++c) xv[s][c] = 0.0f;
                            for (int r = 0; r < kRows; ++r)
                                for (int c = 0; c < 4; ++c) wv[s][r][c] = 0.0f;
                        }
                    }
                    for (int s = 0; s < kDepth; ++s)
                        for (int r = 0; r < kRows; ++r)
                            acc[r] += wv[s][r][0] * xv[s][0] + wv[s][r][1] * xv[s][1] + wv[s][r][2] * xv[s][2] + wv[s][r][3] * xv[s][3];
                }
                for (int k = (n4 << 2) + lid; k < K; k += kWg) {
                    const float xk = x[k];
                    for (int r = 0; r < kRows; ++r) acc[r] += xk * W[rbase[r] + k];
                }
                for (int r = 0; r < kRows; ++r) red[r * kWg + lid] = acc[r];
                it.barrier (sycl::access::fence_space::local_space);
                for (int stride = kWg / 2; stride > 0; stride >>= 1) {
                    if (lid < stride)
                        for (int r = 0; r < kRows; ++r) red[r * kWg + lid] += red[r * kWg + lid + stride];
                    it.barrier (sycl::access::fence_space::local_space);
                }
                if (lid < kRows) {
                    const int n = n0 + lid;
                    if (n < N) y[n] = (beta == 0.0f) ? alpha * red[lid * kWg]
                                                     : alpha * red[lid * kWg] + beta * y[n];
                }
            });
        });
    }

    // Real dispatch through a fused SYCL flash-attention kernel. Returns
    // false (falls back to CPU via the public sdp_attention() wrapper) on
    // any shape the kernel doesn't support, matching the pattern used by
    // gemm/layer_norm/softmax_inplace/gelu_inplace/add_inplace above and by
    // OpenCLBackend::dispatch_attention.
    //
    // Algorithm mirrors OpenCLBackend::dispatch_attention's flash_attention
    // OpenCL kernel exactly (same scale, same causal-mask condition
    // `ki > qi + ctx_len - T`, same online-softmax rescaling), so results
    // agree with both ops::sdp_attention and AttentionBlock::flash_attn_head
    // up to float rounding. One work-group of kKvTile work-items per (head,
    // query-row); the group cooperatively streams over K/V in kKvTile-row
    // tiles, keeping only a running (max, sum, d_h-wide accumulator) in
    // SYCL local memory — the full [T, ctx_len] score matrix is never
    // materialized. d_h must fit in local memory (kMaxDh); larger head
    // dims fall back to CPU.
    bool dispatch_attention (Tensor const& Q, Tensor const& K, Tensor const& V,
                             bool causal, Tensor& out) const {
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

        out = Tensor ({n_h, T, d_h});

        auto* q_alloc = ensure_allocation_for (Q);
        auto* k_alloc = ensure_allocation_for (K);
        auto* v_alloc = ensure_allocation_for (V);
        auto* o_alloc = ensure_output_allocation (out);
        if (!q_alloc || !k_alloc || !v_alloc || !o_alloc ||
            !q_alloc->ptr || !k_alloc->ptr || !v_alloc->ptr || !o_alloc->ptr) {
            return false;
        }
        copy_to_device (Q, q_alloc);
        copy_to_device (K, k_alloc);
        copy_to_device (V, v_alloc);

        auto* pQ = static_cast<float const*> (q_alloc->ptr);
        auto* pK = static_cast<float const*> (k_alloc->ptr);
        auto* pV = static_cast<float const*> (v_alloc->ptr);
        auto* pO = static_cast<float*> (o_alloc->ptr);

        constexpr int kKvTile = 64;
        float scale = 1.0f / std::sqrt (static_cast<float> (d_h));
        int causal_i = causal ? 1 : 0;

        try {
            auto e = queue_->submit ([&] (sycl::handler& h) {
                // Local (work-group-shared) scratch: the query row (cached
                // once, read by every score dot-product) and one tile of
                // scores / probabilities. The running softmax max/sum and the
                // d_h-wide output accumulator live in registers (they are
                // uniform across the group / strided per item), which removes
                // the old red_buf/acc_out/run_* local arrays and ~10 of the
                // ~13 barriers per KV tile. Mirrors the OpenCL flash_attention
                // kernel.
                sycl::local_accessor<float, 1> q_s (sycl::range<1> (kMaxDh), h);
                sycl::local_accessor<float, 1> scores_tile (sycl::range<1> (kKvTile), h);

                sycl::range<2> local{static_cast<std::size_t> (kKvTile), 1};
                sycl::range<2> global{static_cast<std::size_t> (n_h) * kKvTile,
                                      static_cast<std::size_t> (T)};

                h.parallel_for (sycl::nd_range<2> (global, local), [=] (sycl::nd_item<2> it) {
                    constexpr int kDhPerThr = kMaxDh / kKvTile;
                    const float kNegInf = -std::numeric_limits<float>::infinity ();
                    int hgroup = static_cast<int> (it.get_group (0));
                    int qi = static_cast<int> (it.get_group (1));
                    int lid = static_cast<int> (it.get_local_id (0));
                    if (hgroup >= n_h || qi >= T) return;

                    int qbase = hgroup * T * d_h + qi * d_h;
                    int kvbase = hgroup * ctx_len * d_h;

                    for (int d = lid; d < d_h; d += kKvTile) q_s[d] = pQ[qbase + d];

                    // Last visible key for this query row; KV tiles that lie
                    // entirely beyond it are fully masked and skipped (about
                    // half of all tiles during causal prefill).
                    int last_k = ctx_len - 1;
                    if (causal_i) {
                        int lim = qi + ctx_len - T;
                        if (lim < last_k) last_k = lim;
                    }
                    const int n_tiles = (last_k < 0) ? 0 : (last_k / kKvTile + 1);
                    it.barrier (sycl::access::fence_space::local_space);

                    float acc[kDhPerThr];
                    for (int e = 0; e < kDhPerThr; ++e) acc[e] = 0.0f;
                    float run_max = kNegInf;
                    float run_sum = 0.0f;

                    for (int t = 0; t < n_tiles; ++t) {
                        const int kv_off = t * kKvTile;
                        const int ki = kv_off + lid;

                        float score = kNegInf;
                        if (ki <= last_k) {
                            float sacc = 0.0f;
                            const int kval = kvbase + ki * d_h;
                            for (int d = 0; d < d_h; ++d) sacc += q_s[d] * pK[kval + d];
                            score = sacc * scale;
                        }
                        scores_tile[lid] = score;
                        it.barrier (sycl::access::fence_space::local_space);

                        float tile_max = kNegInf;
                        for (int j = 0; j < kKvTile; ++j) tile_max = sycl::fmax (tile_max, scores_tile[j]);
                        const float new_max = sycl::fmax (run_max, tile_max);
                        const float correction = (run_max == kNegInf) ? 0.0f : sycl::exp (run_max - new_max);
                        const float p = (score == kNegInf) ? 0.0f : sycl::exp (score - new_max);
                        it.barrier (sycl::access::fence_space::local_space);
                        scores_tile[lid] = p; // probabilities, computed ONCE per key
                        it.barrier (sycl::access::fence_space::local_space);

                        float tile_sum = 0.0f;
                        for (int j = 0; j < kKvTile; ++j) tile_sum += scores_tile[j];

                        const int rem = ctx_len - kv_off;
                        const int jn = rem < kKvTile ? rem : kKvTile;
                        float pv[kDhPerThr];
                        for (int e = 0; e < kDhPerThr; ++e) pv[e] = 0.0f;
                        for (int j = 0; j < jn; ++j) {
                            const float pj = scores_tile[j];
                            const int vrow = kvbase + (kv_off + j) * d_h;
                            for (int e = 0; e < kDhPerThr; ++e) {
                                const int d = lid + e * kKvTile;
                                if (d < d_h) pv[e] += pj * pV[vrow + d];
                            }
                        }
                        for (int e = 0; e < kDhPerThr; ++e) acc[e] = acc[e] * correction + pv[e];
                        run_sum = run_sum * correction + tile_sum;
                        run_max = new_max;
                        it.barrier (sycl::access::fence_space::local_space);
                    }

                    const float inv_sum = 1.0f / (run_sum + 1e-9f);
                    for (int e = 0; e < kDhPerThr; ++e) {
                        const int d = lid + e * kKvTile;
                        if (d < d_h) pO[qbase + d] = acc[e] * inv_sum;
                    }
                });
            });
            pending_events_.push_back (e);
            synchronize ();
        }
        catch (std::exception const&) {
            return false;
        }

        copy_to_host (out, o_alloc);
        return true;
    }

    static sycl::device select_preferred_device (std::vector<sycl::device> const& devices) {
        if (devices.empty ()) throw std::runtime_error ("no SYCL devices");
        for (auto const& d : devices) {
            if (d.is_gpu ()) return d;
        }
        for (auto const& d : devices) {
            if (d.is_accelerator ()) return d;
        }
        return devices.front ();
    }

    static std::string selected_device_name (sycl::device const& d) {
        return sanitize (d.get_info<sycl::info::device::name> ());
    }

    static std::string selected_device_type (sycl::device const& d) {
        if (d.is_gpu ()) return "gpu";
        if (d.is_accelerator ()) return "accelerator";
        if (d.is_cpu ()) return "cpu";
        return "other";
    }

    // Returns the cached USM allocation for tensor `t`, creating one if none
    // exists yet. Returns nullptr (never throws) so call sites can fall back
    // to the CPU path on allocation failure instead of propagating an
    // exception through op entry points that don't expect one.
    //
    // Keyed by (TensorStorage*, offset) rather than just TensorStorage*:
    // Tensor supports views (row_slice/view/reshape) that share the same
    // underlying storage but a different offset and a different (usually
    // smaller) element count — e.g. a positional-embedding row-slice into a
    // larger weight tensor. Keying by storage alone would let two differently
    // sized/positioned views collide on one cache entry sized for whichever
    // view happened to populate it first, silently corrupting whichever view
    // reads or writes second.
    //
    // The weak_ptr means the cache does NOT keep short-lived activation
    // tensors alive — once the last shared_ptr<TensorStorage> elsewhere goes
    // away, the storage is freed normally and this entry becomes prunable.
    // Persistent tensors (model weights, held for the process lifetime) keep
    // their entry reused across every call, which is the common case we
    // actually want to accelerate.
    USMAllocation* ensure_allocation_for (Tensor const& t) const {
        if (!queue_ || !t.storage || t.numel () <= 0) return nullptr;
        prune_dead_entries ();

        detail::AllocKey key{t.storage.get (), t.offset};
        auto it = allocations_.find (key);
        if (it != allocations_.end () && !it->second.first.expired () && it->second.second->elements >= t.numel ()) {
            return it->second.second.get ();
        }

        auto alloc = std::make_unique<USMAllocation> (const_cast<sycl::queue*> (&(*queue_)),
                                                      static_cast<std::size_t> (t.numel ()) * sizeof (float));
        alloc->ptr = sycl::malloc_shared<float> (static_cast<std::size_t> (t.numel ()), *const_cast<sycl::queue*> (&(*queue_)));
        if (!alloc->ptr) {
            return nullptr;
        }
        alloc->elements = t.numel ();

        auto* raw = alloc.get ();
        allocations_[key] = {std::weak_ptr<TensorStorage> (t.storage), std::move (alloc)};
        return raw;
    }

    // Sweeps entries whose TensorStorage has already been destroyed
    // elsewhere. Cheap linear scan; called before each lookup/insert so the
    // map doesn't grow without bound across a long generation run. For very
    // large models this could be made amortized (e.g. only sweep every N
    // calls), but correctness comes first here.
    void prune_dead_entries () const {
        for (auto it = allocations_.begin (); it != allocations_.end ();) {
            if (it->second.first.expired ())
                it = allocations_.erase (it);
            else
                ++it;
        }
    }

    // Scratch/output tensors (e.g. `out` in layer_norm, `C` in gemm) are not
    // being copied *from* — there's no meaningful host payload to stage in
    // yet — but they still need a device buffer of the right size, cached
    // against their own (storage, offset) identity so repeated calls with
    // the same output tensor reuse it.
    USMAllocation* ensure_output_allocation (Tensor& out) const {
        if (out.empty ()) return nullptr;
        return ensure_allocation_for (out);
    }

    void copy_to_device (Tensor const& host_t, USMAllocation* alloc) const {
        if (!alloc || !alloc->ptr || !queue_) return;
        auto const* src = host_t.data_ptr ();
        auto* dst = static_cast<float*> (alloc->ptr);
        std::size_t bytes = static_cast<std::size_t> (host_t.numel ()) * sizeof (float);
        if (bytes == 0) return;
        auto e = queue_->memcpy (dst, src, bytes);
        pending_events_.push_back (e);
        e.wait ();
    }

    // Writes device data (from `alloc`) back into `host_t`'s own buffer.
    // Takes host_t by non-const reference deliberately — this copies INTO
    // host_t, so it needs the non-const data_ptr() overload. (A const Tensor&
    // here would silently resolve to the const data_ptr() overload
    // returning `float const*`, which cannot be used as a memcpy
    // destination — that was the bug this signature fixes.)
    void copy_to_host (Tensor& host_t, USMAllocation* alloc) const {
        if (!alloc || !alloc->ptr || !queue_) return;
        auto* dst = host_t.data_ptr ();
        auto const* src = static_cast<float*> (alloc->ptr);
        std::size_t bytes = static_cast<std::size_t> (host_t.numel ()) * sizeof (float);
        if (bytes == 0) return;
        auto e = queue_->memcpy (dst, src, bytes);
        pending_events_.push_back (e);
        e.wait ();
    }

    // Keyed by (TensorStorage*, offset) — see AllocKey above. Each entry
    // pairs a weak_ptr (to detect when the storage has died) with the owned
    // USM allocation. See ensure_allocation_for()/prune_dead_entries().
    mutable std::unordered_map<detail::AllocKey, std::pair<std::weak_ptr<TensorStorage>, std::unique_ptr<USMAllocation>>, detail::AllocKeyHash> allocations_;
};

#else

class SYCLBackend : public IBackend {
public:
    BackendType type () const override { return BackendType::SYCL; }
    bool is_available () const override { return false; }
    std::string device_info () const override { return "SYCL support not compiled in (define NF_USE_SYCL)"; }
    std::vector<std::string> available_devices () const override { return {}; }
    std::string capabilities () const override { return "SYCL backend disabled"; }
    bool supports_usm () const override { return false; }
    void synchronize () const override {}

    bool try_init () { return false; }
    Tensor to_device (Tensor const& t) const override { return t; }
    Tensor to_host (Tensor const& t) const override { return t; }
    void gemm (Tensor const& A, Tensor const& B, Tensor& C, float alpha, float beta, bool tA, bool tB) const override {
        fallback_.gemm (A, B, C, alpha, beta, tA, tB);
    }
    void layer_norm (Tensor const& x, Tensor const& w, Tensor const& b, Tensor& out, float eps) const override {
        fallback_.layer_norm (x, w, b, out, eps);
    }
    void softmax_inplace (Tensor& t) const override { fallback_.softmax_inplace (t); }
    void gelu_inplace (Tensor& t) const override { fallback_.gelu_inplace (t); }
    void add_inplace (Tensor& dst, Tensor const& src) const override { fallback_.add_inplace (dst, src); }

    // No SYCL toolchain compiled in — always the CPU flash-attention path.
    Tensor sdp_attention (Tensor const& Q, Tensor const& K, Tensor const& V, bool causal) const override {
        return ops::sdp_attention (Q, K, V, causal);
    }

private:
    mutable CpuBackend fallback_;
};

#endif

} // namespace backend
} // namespace nf

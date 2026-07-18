#pragma once
// =============================================================================
// NanoForge — Backend Abstraction
// Separates compute backend from model logic.
// CPU backend uses the ops.hpp kernels.
// GPU backend stub provides the same interface over OpenCL/SYCL.
// =============================================================================
#include "../model/tensor.hpp"
#include <string>
#include <memory>

namespace nf {
namespace backend {

// ---------------------------------------------------------------------------
// Backend type enum
// ---------------------------------------------------------------------------
enum class BackendType { CPU, OPENCL, SYCL };

inline const char* backend_name(BackendType t) {
    switch (t) {
        case BackendType::CPU:    return "cpu";
        case BackendType::OPENCL: return "opencl";
        case BackendType::SYCL:   return "sycl";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// IBackend  — interface every backend must implement
// ---------------------------------------------------------------------------
struct IBackend {
    virtual ~IBackend() = default;

    virtual BackendType type() const = 0;
    virtual std::string device_info() const = 0;
    virtual bool        is_available() const = 0;

    // Transfer
    virtual Tensor to_device(Tensor const& host_t) const = 0;
    virtual Tensor to_host(Tensor const& dev_t)   const = 0;

    // Core ops (backends can override with accelerated versions)
    virtual void gemm(Tensor const& A, Tensor const& B, Tensor& C,
                      float alpha, float beta,
                      bool transA, bool transB) const = 0;

    virtual void layer_norm(Tensor const& x, Tensor const& w, Tensor const& b,
                            Tensor& out, float eps) const = 0;

    virtual void softmax_inplace(Tensor& t) const = 0;
    virtual void gelu_inplace(Tensor& t)   const = 0;
    virtual void add_inplace(Tensor& dst, Tensor const& src) const = 0;
};

// ---------------------------------------------------------------------------
// CpuBackend  — wraps ops.hpp inline kernels
// ---------------------------------------------------------------------------
class CpuBackend : public IBackend {
public:
    BackendType type()   const override { return BackendType::CPU; }
    bool is_available()  const override { return true; }

    std::string device_info() const override {
        char buf[128];
        snprintf(buf, sizeof(buf), "CPU (%d hardware threads)", ops::hw_threads());
        return buf;
    }

    // CPU tensors are already on "device" — these are identity ops
    Tensor to_device(Tensor const& t) const override { return t; }
    Tensor to_host(Tensor const& t)   const override { return t; }

    void gemm(Tensor const& A, Tensor const& B, Tensor& C,
              float alpha, float beta, bool tA, bool tB) const override {
        ops::gemm(A, B, C, alpha, beta, tA, tB);
    }

    void layer_norm(Tensor const& x, Tensor const& w, Tensor const& b,
                    Tensor& out, float eps) const override {
        ops::layer_norm(x, w, b, out, eps);
    }

    void softmax_inplace(Tensor& t) const override { ops::softmax_inplace(t); }
    void gelu_inplace(Tensor& t)    const override { ops::gelu_inplace(t); }
    void add_inplace(Tensor& dst, Tensor const& src) const override {
        ops::add_inplace(dst, src);
    }
};

// ---------------------------------------------------------------------------
// OpenCLBackend  — stub (extend with actual kernel enqueuing)
// ---------------------------------------------------------------------------
class OpenCLBackend : public IBackend {
    bool available_{false};
    std::string info_{"OpenCL: not initialised"};
    CpuBackend  fallback_;

public:
    BackendType type()  const override { return BackendType::OPENCL; }
    bool is_available() const override { return available_; }
    std::string device_info() const override { return info_; }

    bool try_init() {
#if defined(NF_USE_OPENCL)
        // TODO: clGetPlatformIDs / clCreateContext / clCreateCommandQueue
        // On success: available_ = true; info_ = device name string;
        available_ = false;  // replace with actual init
#else
        available_ = false;
        info_ = "OpenCL support not compiled in (define NF_USE_OPENCL)";
#endif
        return available_;
    }

    // Fall back to CPU for all ops until GPU kernels are implemented
    Tensor to_device(Tensor const& t) const override { return t; }
    Tensor to_host(Tensor const& t)   const override { return t; }

    void gemm(Tensor const& A, Tensor const& B, Tensor& C,
              float alpha, float beta, bool tA, bool tB) const override {
        fallback_.gemm(A, B, C, alpha, beta, tA, tB);
    }
    void layer_norm(Tensor const& x, Tensor const& w, Tensor const& b,
                    Tensor& out, float eps) const override {
        fallback_.layer_norm(x, w, b, out, eps);
    }
    void softmax_inplace(Tensor& t) const override { fallback_.softmax_inplace(t); }
    void gelu_inplace(Tensor& t)    const override { fallback_.gelu_inplace(t); }
    void add_inplace(Tensor& dst, Tensor const& src) const override {
        fallback_.add_inplace(dst, src);
    }
};

// ---------------------------------------------------------------------------
// SYCLBackend  — stub for Intel oneAPI / DPC++ path
// ---------------------------------------------------------------------------
class SYCLBackend : public IBackend {
    bool available_{false};
    std::string info_{"SYCL: not initialised"};
    CpuBackend  fallback_;

public:
    BackendType type()  const override { return BackendType::SYCL; }
    bool is_available() const override { return available_; }
    std::string device_info() const override { return info_; }

    bool try_init() {
#if defined(NF_USE_SYCL)
        try {
            // sycl::queue q(sycl::gpu_selector_v);
            // info_ = q.get_device().get_info<sycl::info::device::name>();
            // available_ = true;
            available_ = false;
        } catch (...) { available_ = false; }
#else
        info_ = "SYCL support not compiled in (define NF_USE_SYCL)";
        available_ = false;
#endif
        return available_;
    }

    Tensor to_device(Tensor const& t) const override { return t; }
    Tensor to_host(Tensor const& t)   const override { return t; }

    void gemm(Tensor const& A, Tensor const& B, Tensor& C,
              float alpha, float beta, bool tA, bool tB) const override {
        fallback_.gemm(A, B, C, alpha, beta, tA, tB);
    }
    void layer_norm(Tensor const& x, Tensor const& w, Tensor const& b,
                    Tensor& out, float eps) const override {
        fallback_.layer_norm(x, w, b, out, eps);
    }
    void softmax_inplace(Tensor& t) const override { fallback_.softmax_inplace(t); }
    void gelu_inplace(Tensor& t)    const override { fallback_.gelu_inplace(t); }
    void add_inplace(Tensor& dst, Tensor const& src) const override {
        fallback_.add_inplace(dst, src);
    }
};

// ---------------------------------------------------------------------------
// BackendRegistry  — singleton selector
// ---------------------------------------------------------------------------
class BackendRegistry {
    std::shared_ptr<IBackend> active_;
public:
    static BackendRegistry& instance() {
        static BackendRegistry reg;
        return reg;
    }

    BackendRegistry() : active_(std::make_shared<CpuBackend>()) {}

    IBackend& get() { return *active_; }

    void set_cpu() {
        active_ = std::make_shared<CpuBackend>();
    }

    bool try_opencl() {
        auto b = std::make_shared<OpenCLBackend>();
        if (b->try_init()) { active_ = b; return true; }
        return false;
    }

    bool try_sycl() {
        auto b = std::make_shared<SYCLBackend>();
        if (b->try_init()) { active_ = b; return true; }
        return false;
    }

    // Auto-select best available backend
    void auto_select() {
        if (try_sycl())   return;
        if (try_opencl()) return;
        set_cpu();
    }
};

inline IBackend& active_backend() {
    return BackendRegistry::instance().get();
}

} // namespace backend
} // namespace nf

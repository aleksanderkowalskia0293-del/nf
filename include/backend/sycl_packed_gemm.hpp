// SYCL packed-weight GEMM (same algorithm as opencl_packed_gemm.hpp; decode + per-lane core come from
// gpu_packed_decode.hpp, which the host emulator test exercises on any CPU).  Weights stay packed in USM device memory.
// NOT compiled in the authoring sandbox (no SYCL compiler): validate with `gpu_packed_test sycl` on a SYCL device.
#pragma once
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "quant.hpp"
#include "gpu_packed_decode.hpp"

namespace nf { namespace backend {

struct PackedWeightSycl { uint8_t* codes{nullptr}; uint16_t* scales{nullptr}; float* nf4{nullptr}; int kind{0}, sfmt{0}, N{0}, K{0}, G{0}; int64_t rb{0}, nb{0}, bytes{0}; };

// Some SYCL backends/devices reject queues created with enable_profiling (UR_RESULT_ERROR_INVALID_QUEUE_PROPERTIES on the
// OpenCL adapter, for example). Try with profiling first, then fall back to a plain queue timed on the host.
inline sycl::queue make_queue(const sycl::device& d, bool& profiling) {
    try { sycl::queue q(d, sycl::property::queue::enable_profiling{}); profiling = true; return q; }
    catch (const std::exception&) { profiling = false; return sycl::queue(d); }
}

class SyclPackedGemm {
public:
    bool profiling{true};          // declared before q: initialised by make_queue
    sycl::queue q;
    explicit SyclPackedGemm(const sycl::device& d) : q(make_queue(d, profiling)) {}
    SyclPackedGemm() : SyclPackedGemm(sycl::device(sycl::gpu_selector_v)) {}
    // "<platform> / <device>" -- the platform name shows which backend (Level Zero, OpenCL, CUDA ...) is in use
    static std::string describe(const sycl::device& d) {
        return d.get_platform().get_info<sycl::info::platform::name>() + " / " + d.get_info<sycl::info::device::name>();
    }
    double elapsed_ms(sycl::event& ev, std::chrono::steady_clock::time_point t0) const {
        if (profiling)
            return (double)(ev.get_profiling_info<sycl::info::event_profiling::command_end>() - ev.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();   // host time: includes launch overhead
    }
    std::string device_name() const { return q.get_device().get_info<sycl::info::device::name>(); }

    static int kind_of(uint8_t dt) {
        switch (dt) { case NFW_DTYPE_INT8: return pk::K_INT8; case NFW_DTYPE_INT4: return pk::K_INT4; case NFW_DTYPE_FP8_E4M3: return pk::K_E4M3;
                      case NFW_DTYPE_FP8_E5M2: return pk::K_E5M2; case NFW_DTYPE_FP4_E2M1: return pk::K_FP4; default: return pk::K_NF4; }
    }
    PackedWeightSycl upload(uint8_t dt, uint8_t sfmt, int G, int N, int K, const uint8_t* codes, const uint16_t* scales) {
        PackedWeightSycl w; w.kind = kind_of(dt); w.sfmt = sfmt; w.N = N; w.K = K; w.G = G;
        w.rb = quant::row_bytes(dt, K); w.nb = quant::blocks_per_row(K, G);
        const size_t cb = (size_t)(w.rb * N), sb = (size_t)(w.nb * N);
        w.codes = sycl::malloc_device<uint8_t>(cb, q); w.scales = sycl::malloc_device<uint16_t>(sb, q); w.nf4 = sycl::malloc_device<float>(16, q);
        q.memcpy(w.codes, codes, cb); q.memcpy(w.scales, scales, sb * 2); q.memcpy(w.nf4, quant::nf4_table(), 16 * sizeof(float)); q.wait();
        w.bytes = (int64_t)(cb + sb * 2); return w;
    }
    void release(PackedWeightSycl& w) { sycl::free(w.codes, q); sycl::free(w.scales, q); sycl::free(w.nf4, q); w = {}; }

    double run(const PackedWeightSycl& w, const float* X, int M, float* Y) {
        float* dx = sycl::malloc_device<float>((size_t)M * w.K, q); float* dy = sycl::malloc_device<float>((size_t)M * w.N, q);
        q.memcpy(dx, X, sizeof(float) * (size_t)M * w.K).wait();
        const double ms = launch(w, dx, M, dy);
        q.memcpy(Y, dy, sizeof(float) * (size_t)M * w.N).wait(); sycl::free(dx, q); sycl::free(dy, q); return ms;
    }
    double launch(const PackedWeightSycl& w, const float* dx, int M, float* dy) {
        const int kind = w.kind, sfmt = w.sfmt, N = w.N, K = w.K, G = w.G; const int64_t rb = w.rb, nb = w.nb;
        const uint8_t* codes = w.codes; const uint16_t* scales = w.scales; const float* nf4 = w.nf4;
        const size_t mtiles = (size_t)((M + pk::MT - 1) / pk::MT);
        const auto t0 = std::chrono::steady_clock::now();
        sycl::event ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)N * pk::LS, mtiles), sycl::range<2>(pk::LS, 1)), [=](sycl::nd_item<2> it) {
                const int n = (int)it.get_group(0), m0 = (int)it.get_group(1) * pk::MT, lane = (int)it.get_local_id(0);
                float acc[pk::MT];
                pk::lane_partial(kind, sfmt, codes + (int64_t)n * rb, scales + (int64_t)n * nb, nf4, dx, M, m0, K, G, lane, acc);
                auto g = it.get_group();
                for (int i = 0; i < pk::MT; ++i) {
                    const float r = sycl::reduce_over_group(g, acc[i], sycl::plus<float>());
                    if (lane == 0 && m0 + i < M) dy[(int64_t)(m0 + i) * N + n] = r;
                }
            });
        });
        ev.wait();
        return elapsed_ms(ev, t0);
    }
    // f32-resident baseline with the identical work decomposition (what the cached-f32 design does): for A/B timing.
    double launch_f32(const float* W, const float* dx, int M, int N, int K, float* dy) {
        const size_t mtiles = (size_t)((M + pk::MT - 1) / pk::MT);
        const auto t0 = std::chrono::steady_clock::now();
        sycl::event ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t)N * pk::LS, mtiles), sycl::range<2>(pk::LS, 1)), [=](sycl::nd_item<2> it) {
                const int n = (int)it.get_group(0), m0 = (int)it.get_group(1) * pk::MT, lane = (int)it.get_local_id(0);
                float acc[pk::MT]; for (int i = 0; i < pk::MT; ++i) acc[i] = 0.f;
                for (int k = lane * pk::VK; k < K; k += pk::LS * pk::VK)
                    for (int i = 0; i < pk::MT && m0 + i < M; ++i)
                        for (int j = 0; j < pk::VK && k + j < K; ++j) acc[i] += dx[(int64_t)(m0 + i) * K + k + j] * W[(int64_t)n * K + k + j];
                auto g = it.get_group();
                for (int i = 0; i < pk::MT; ++i) { const float r = sycl::reduce_over_group(g, acc[i], sycl::plus<float>()); if (lane == 0 && m0 + i < M) dy[(int64_t)(m0 + i) * N + n] = r; }
            });
        });
        ev.wait();
        return elapsed_ms(ev, t0);
    }
    std::string caps() const {
        auto d = q.get_device();
        return "max_wg=" + std::to_string(d.get_info<sycl::info::device::max_work_group_size>()) + " local_mem=" +
               std::to_string(d.get_info<sycl::info::device::local_mem_size>() / 1024) + " KB CUs=" + std::to_string(d.get_info<sycl::info::device::max_compute_units>()) +
               " fp16=" + (d.has(sycl::aspect::fp16) ? "yes" : "no") + " subgroup_sizes=" + [&] { std::string s; for (auto v : d.get_info<sycl::info::device::sub_group_sizes>()) s += std::to_string(v) + " "; return s; }();
    }
};
}} // namespace nf::backend

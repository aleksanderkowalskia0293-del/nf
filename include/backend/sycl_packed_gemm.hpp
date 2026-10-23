// SYCL packed-weight GEMM (same algorithm as opencl_packed_gemm.hpp; decode + per-lane core come from
// gpu_packed_decode.hpp, which the host emulator test exercises on any CPU).  Weights stay packed in device memory.
// Uses sycl::buffer (not USM) so it also runs on devices without USM support (e.g. the Intel OpenCL CPU runtime).
// NOT compiled in the authoring sandbox (no SYCL compiler): validate with `gpu_packed_test sycl` on a SYCL device.
#pragma once
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "quant.hpp"
#include "gpu_packed_decode.hpp"

namespace nf { namespace backend {

template <int KIND, int SFMT> class nf_packed_gemm_kernel;      // explicit kernel names: host/device name mismatch is impossible and sycl::is_compatible can be queried
class nf_f32_gemm_kernel;
class nf_probe_kernel;            // trivial kernel used to tell "nothing runs on this device" from "only our kernel is rejected"

struct PackedWeightSycl {
    std::shared_ptr<sycl::buffer<uint8_t, 1>>  codes;
    std::shared_ptr<sycl::buffer<uint16_t, 1>> scales;
    std::shared_ptr<sycl::buffer<float, 1>>    nf4;
    int kind{0}, sfmt{0}, N{0}, K{0}, G{0}; int64_t rb{0}, nb{0}, bytes{0};
};

// Profiling queues are unreliable on some runtimes: the Intel OpenCL CPU runtime accepts enable_profiling but then throws
// UR_RESULT_ERROR_UNSUPPORTED_FEATURE ("Unable to get command group submission time") from inside the runtime on submit, and other
// adapters reject the property at creation (UR_RESULT_ERROR_INVALID_QUEUE_PROPERTIES). So: no profiling on CPU devices (their timings are
// host timings anyway); on other devices create a profiling queue, PROBE it with a trivial kernel plus timestamp query, and fall back to a
// plain queue (host timing) if anything throws.
inline sycl::queue make_queue(const sycl::device& d, bool& profiling) {
    profiling = false;
    if (!d.is_cpu()) {
        try {
            sycl::queue q(d, sycl::property::queue::enable_profiling{});
            sycl::event ev = q.submit([](sycl::handler& h) { h.single_task([] {}); });
            ev.wait();
            (void)ev.get_profiling_info<sycl::info::event_profiling::command_start>();
            (void)ev.get_profiling_info<sycl::info::event_profiling::command_end>();
            profiling = true; return q;
        } catch (const std::exception&) { profiling = false; }
    }
    return sycl::queue(d);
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
    std::string device_name() const { return describe(q.get_device()); }
    // Device timestamps when the runtime provides them. Some runtimes accept a profiling queue but then refuse to return the
    // timestamps (UR_RESULT_ERROR_UNSUPPORTED_FEATURE on the Intel OpenCL CPU runtime): fall back to host timing for the rest of the run.
    double elapsed_ms(sycl::event& ev, std::chrono::steady_clock::time_point t0) {
        const double host = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (profiling) {
            try {
                return (double)(ev.get_profiling_info<sycl::info::event_profiling::command_end>() - ev.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
            } catch (const std::exception&) { profiling = false; }
        }
        return host;     // includes launch overhead
    }

    static int kind_of(uint8_t dt) {
        switch (dt) { case NFW_DTYPE_INT8: return pk::K_INT8; case NFW_DTYPE_INT4: return pk::K_INT4; case NFW_DTYPE_FP8_E4M3: return pk::K_E4M3;
                      case NFW_DTYPE_FP8_E5M2: return pk::K_E5M2; case NFW_DTYPE_FP4_E2M1: return pk::K_FP4; default: return pk::K_NF4; }
    }
    PackedWeightSycl upload(uint8_t dt, uint8_t sfmt, int G, int N, int K, const uint8_t* codes, const uint16_t* scales) {
        PackedWeightSycl w; w.kind = kind_of(dt); w.sfmt = sfmt; w.N = N; w.K = K; w.G = G;
        w.rb = quant::row_bytes(dt, K); w.nb = quant::blocks_per_row(K, G);
        const size_t cb = (size_t)(w.rb * N), sb = (size_t)(w.nb * N);
        // buffers copy the host data on construction and own the device storage from then on (host pointers are not retained)
        w.codes  = std::make_shared<sycl::buffer<uint8_t, 1>>(sycl::range<1>(cb));
        w.scales = std::make_shared<sycl::buffer<uint16_t, 1>>(sycl::range<1>(sb));
        w.nf4    = std::make_shared<sycl::buffer<float, 1>>(sycl::range<1>(16));
        q.submit([&](sycl::handler& h) { sycl::accessor a(*w.codes,  h, sycl::write_only, sycl::no_init); h.copy(codes, a); });
        q.submit([&](sycl::handler& h) { sycl::accessor a(*w.scales, h, sycl::write_only, sycl::no_init); h.copy(scales, a); });
        q.submit([&](sycl::handler& h) { sycl::accessor a(*w.nf4,    h, sycl::write_only, sycl::no_init); h.copy(quant::nf4_table(), a); });
        q.wait();
        w.bytes = (int64_t)(cb + sb * 2); return w;
    }
    void release(PackedWeightSycl& w) { q.wait(); w = PackedWeightSycl{}; }     // dropping the shared_ptrs frees the device buffers

    // Y[M,N] (host) = X[M,K] (host) * W^T; returns kernel time in ms
    double run(const PackedWeightSycl& w, const float* X, int M, float* Y) {
        double ms = 0;
        {
            sycl::buffer<float, 1> bx(X, sycl::range<1>((size_t)M * w.K));          // read-only host data (copied)
            sycl::buffer<float, 1> by(Y, sycl::range<1>((size_t)M * w.N));          // written back to Y when destroyed
            ms = launch(w, bx, M, by);
        }
        return ms;
    }
    // Format is a compile-time parameter of the kernel (no per-element switch): 12 instantiations, picked here.
    double launch(const PackedWeightSycl& w, sycl::buffer<float, 1>& bx, int M, sycl::buffer<float, 1>& by) {
#define NF_SYCL_CASE(KD) return w.sfmt == 1 ? launch_t<KD, 1>(w, bx, M, by) : launch_t<KD, 0>(w, bx, M, by)
        switch (w.kind) {
        case pk::K_INT8: NF_SYCL_CASE(pk::K_INT8);  case pk::K_INT4: NF_SYCL_CASE(pk::K_INT4);  case pk::K_E4M3: NF_SYCL_CASE(pk::K_E4M3);
        case pk::K_E5M2: NF_SYCL_CASE(pk::K_E5M2);  case pk::K_FP4:  NF_SYCL_CASE(pk::K_FP4);   default:         NF_SYCL_CASE(pk::K_NF4);
        }
#undef NF_SYCL_CASE
    }
    template <int KIND, int SFMT>
    double launch_t(const PackedWeightSycl& w, sycl::buffer<float, 1>& bx, int M, sycl::buffer<float, 1>& by) {
        const int N = w.N, K = w.K, G = w.G; const int64_t rb = w.rb, nb = w.nb;
        const size_t mtiles = (size_t)((M + pk::MT - 1) / pk::MT);
        const auto t0 = std::chrono::steady_clock::now();
        sycl::event ev = q.submit([&](sycl::handler& h) {
            sycl::accessor ca(*w.codes, h, sycl::read_only);    // one accessor per declaration: CTAD deduces a different type for each buffer
            sycl::accessor sa(*w.scales, h, sycl::read_only);
            sycl::accessor na(*w.nf4, h, sycl::read_only);
            sycl::accessor xa(bx, h, sycl::read_only);
            sycl::accessor ya(by, h, sycl::write_only, sycl::no_init);
            sycl::local_accessor<float, 1> red(sycl::range<1>(pk::MT * pk::LS), h);
            h.parallel_for<nf_packed_gemm_kernel<KIND, SFMT>>(sycl::nd_range<2>(sycl::range<2>((size_t)N * pk::LS, mtiles), sycl::range<2>(pk::LS, 1)), [=](sycl::nd_item<2> it) {
                const int n = (int)it.get_group(0), m0 = (int)it.get_group(1) * pk::MT, lane = (int)it.get_local_id(0);
                float acc[pk::MT];
                pk::lane_partial_t<KIND, SFMT>(&ca[0] + (int64_t)n * rb, &sa[0] + (int64_t)n * nb, &na[0], &xa[0], M, m0, K, G, lane, acc);
                // one tree reduction for all live rows at once (identical per-row summation order; ~8x fewer barriers than row-by-row)
                const int mc = (M - m0 < pk::MT) ? (M - m0) : pk::MT;
                for (int i = 0; i < mc; ++i) red[i * pk::LS + lane] = acc[i];
                sycl::group_barrier(it.get_group());
                for (int st = pk::LS / 2; st > 0; st >>= 1) {
                    if (lane < st) for (int i = 0; i < mc; ++i) red[i * pk::LS + lane] += red[i * pk::LS + lane + st];
                    sycl::group_barrier(it.get_group());
                }
                if (lane == 0) for (int i = 0; i < mc; ++i) ya[(size_t)((int64_t)(m0 + i) * N + n)] = red[i * pk::LS];
            });
        });
        ev.wait();
        return elapsed_ms(ev, t0);
    }
    // f32-resident baseline with the identical work decomposition (what the cached-f32 design does): for A/B timing.
    double launch_f32(sycl::buffer<float, 1>& bw, sycl::buffer<float, 1>& bx, int M, int N, int K, sycl::buffer<float, 1>& by) {
        const size_t mtiles = (size_t)((M + pk::MT - 1) / pk::MT);
        const auto t0 = std::chrono::steady_clock::now();
        sycl::event ev = q.submit([&](sycl::handler& h) {
            sycl::accessor wa(bw, h, sycl::read_only);
            sycl::accessor xa(bx, h, sycl::read_only);
            sycl::accessor ya(by, h, sycl::write_only, sycl::no_init);
            sycl::local_accessor<float, 1> red(sycl::range<1>(pk::MT * pk::LS), h);
            h.parallel_for<nf_f32_gemm_kernel>(sycl::nd_range<2>(sycl::range<2>((size_t)N * pk::LS, mtiles), sycl::range<2>(pk::LS, 1)), [=](sycl::nd_item<2> it) {
                const int n = (int)it.get_group(0), m0 = (int)it.get_group(1) * pk::MT, lane = (int)it.get_local_id(0);
                float acc[pk::MT]; for (int i = 0; i < pk::MT; ++i) acc[i] = 0.f;
                for (int k = lane * pk::VK; k < K; k += pk::LS * pk::VK)
                    for (int i = 0; i < pk::MT && m0 + i < M; ++i)
                        for (int j = 0; j < pk::VK && k + j < K; ++j) acc[i] += xa[(size_t)((int64_t)(m0 + i) * K + k + j)] * wa[(size_t)((int64_t)n * K + k + j)];
                // one tree reduction for all live rows at once (identical per-row summation order; ~8x fewer barriers than row-by-row)
                const int mc = (M - m0 < pk::MT) ? (M - m0) : pk::MT;
                for (int i = 0; i < mc; ++i) red[i * pk::LS + lane] = acc[i];
                sycl::group_barrier(it.get_group());
                for (int st = pk::LS / 2; st > 0; st >>= 1) {
                    if (lane < st) for (int i = 0; i < mc; ++i) red[i * pk::LS + lane] += red[i * pk::LS + lane + st];
                    sycl::group_barrier(it.get_group());
                }
                if (lane == 0) for (int i = 0; i < mc; ++i) ya[(size_t)((int64_t)(m0 + i) * N + n)] = red[i * pk::LS];
            });
        });
        ev.wait();
        return elapsed_ms(ev, t0);
    }
    // Bisecting report for 'kernel image compatible: NO': is ANY kernel of this binary usable on the device, which aspects/versions does the
    // device report, and which kernel ids does the executable actually contain?
    // Every line is printed and flushed immediately (a crash inside the runtime must not swallow the report); the one step that can
    // crash -- actually launching a trivial kernel -- is last and announced first.
    void diagnose() {
        auto d = q.get_device();
        auto say = [](const std::string& l) { std::printf("%s\n", l.c_str()); std::fflush(stdout); };
        auto yn = [&](sycl::aspect a) { return d.has(a) ? "yes" : "no"; };
        try { say("  device version: " + d.get_info<sycl::info::device::version>() + ", driver: " + d.get_info<sycl::info::device::driver_version>()); } catch (...) { say("  (version query threw)"); }
        say(std::string("  aspects: cpu=") + yn(sycl::aspect::cpu) + " gpu=" + yn(sycl::aspect::gpu) + " fp16=" + yn(sycl::aspect::fp16) + " fp64=" + yn(sycl::aspect::fp64) +
            " atomic64=" + yn(sycl::aspect::atomic64) + " online_compiler=" + yn(sycl::aspect::online_compiler) + " online_linker=" + yn(sycl::aspect::online_linker) +
            " usm_device=" + yn(sycl::aspect::usm_device_allocations) + " usm_shared=" + yn(sycl::aspect::usm_shared_allocations));
        try { say(std::string("  probe kernel compatible: ") + (sycl::is_compatible<nf_probe_kernel>(d) ? "yes" : "NO")); } catch (const std::exception& e) { say(std::string("  probe is_compatible threw: ") + e.what()); }
        try {
            auto ids = sycl::get_kernel_ids(); say("  kernels in this executable: " + std::to_string(ids.size()));
            for (auto& id : ids) { bool c = false; try { c = sycl::is_compatible({id}, d); } catch (...) {} say(std::string("    ") + (c ? "[ok]  " : "[NO]  ") + id.get_name()); }
        } catch (const std::exception& e) { say(std::string("  get_kernel_ids threw: ") + e.what()); }
        say("  launching trivial probe kernel (if the program dies here, the runtime cannot run ANY kernel on this device)...");
        try { q.submit([](sycl::handler& h) { h.single_task<nf_probe_kernel>([] {}); }).wait(); say("  probe kernel RUNS on the device: yes"); }
        catch (const std::exception& e) { say(std::string("  probe kernel RUNS on the device: NO (") + e.what() + ")"); }
    }
    // Does this binary contain a device image the selected device can run? (false -> e.g. an AOT-only build, or SPIR-V the runtime rejects)
    bool kernels_compatible() const {
        try { return sycl::is_compatible<nf_packed_gemm_kernel<pk::K_INT8, 0>>(q.get_device()) && sycl::is_compatible<nf_f32_gemm_kernel>(q.get_device()); }
        catch (const std::exception&) { return false; }
    }
    std::string caps() const {
        auto d = q.get_device();
        return "max_wg=" + std::to_string(d.get_info<sycl::info::device::max_work_group_size>()) + " local_mem=" +
               std::to_string(d.get_info<sycl::info::device::local_mem_size>() / 1024) + " KB CUs=" + std::to_string(d.get_info<sycl::info::device::max_compute_units>()) +
               " fp16=" + (d.has(sycl::aspect::fp16) ? "yes" : "no") + " usm_device=" + (d.has(sycl::aspect::usm_device_allocations) ? "yes" : "no (buffers used)") +
               " subgroup_sizes=" + [&] { std::string s; for (auto v : d.get_info<sycl::info::device::sub_group_sizes>()) s += std::to_string(v) + " "; return s; }();
    }
};
}} // namespace nf::backend

#pragma once
// Shared by the OpenCL and SYCL backends.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

// Per-op wall-time accounting for the GPU backend. NF_PROFILE=1 prints a table when the process exits: calls and total milliseconds per op, with
// small tensors (< 65536 elements) separated from large ones. Times are host wall-clock around the whole dispatch (upload + launch + readback).
struct GpuOpProfile {
    static bool on () {
        static const bool v = [] { const char* e = std::getenv ("NF_PROFILE"); return e && e[0] == '1'; }();
        return v;
    }
    struct Registry {
        std::mutex m;
        std::map<std::string, std::pair<long long, double>> rows;
        ~Registry () {
            if (rows.empty ()) return;
            double total = 0;
            for (auto const& r : rows) total += r.second.second;
            std::fprintf (stderr, "[profile] %-22s %8s %11s %9s\n", "op", "calls", "total ms", "ms/call");
            for (auto const& r : rows)
                std::fprintf (stderr, "[profile] %-22s %8lld %11.1f %9.4f\n", r.first.c_str (), r.second.first, r.second.second, r.second.second / (double) r.second.first);
            std::fprintf (stderr, "[profile] %-22s %8s %11.1f\n", "sum of GPU-backend ops", "", total);
        }
    };
    struct Scope {
        const char* name;
        bool small;
        std::chrono::steady_clock::time_point t0;
        Scope (const char* n, int64_t numel) : name (n), small (numel < 65536) {
            if (on ()) t0 = std::chrono::steady_clock::now ();
        }
        ~Scope () {
            if (!on ()) return;
            const double ms = std::chrono::duration<double, std::milli> (std::chrono::steady_clock::now () - t0).count ();
            static Registry reg;
            std::lock_guard<std::mutex> lk (reg.m);
            auto& r = reg.rows[std::string (name) + (small ? " (small)" : " (large)")];
            ++r.first;
            r.second += ms;
        }
    };
};

// NF_GPU_MIN_ELEMS=<n>: run layer_norm / softmax / gelu / add on the CPU when the tensor has fewer than n elements (a GPU round trip costs far
// more than the arithmetic for a single 1024-wide token vector). Default 0 = unchanged behaviour until measured on the target device.
inline bool gpu_too_small (int64_t numel) {
    static const long long n = [] { const char* e = std::getenv ("NF_GPU_MIN_ELEMS"); return e ? std::atoll (e) : 0LL; }();
    return n > 0 && numel < n;
}

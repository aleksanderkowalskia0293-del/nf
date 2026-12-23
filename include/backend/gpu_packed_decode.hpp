// Shared packed-weight decode + the lane-level GEMM core used by the SYCL kernel and by the host emulator
// (tests run the emulator on any CPU; the OpenCL kernel in opencl_packed_gemm.hpp mirrors the same algorithm).
// Pure C++ with no std:: calls in the device-callable functions (SYCL device code safe).
//
// Semantics are the normative ones from quant.hpp: E4M3 0x7F/0xFF -> NaN, FP4 code 8 -> -0, scales are
// f16 (sfmt 0) or power-of-two stored as the upper half of an f32 (sfmt 1).
#pragma once
#include <cstdint>

#include <cstring>
#if defined(__has_builtin)
#  if __has_builtin(__builtin_bit_cast)
#    define NF_PK_BITCAST(T, v) __builtin_bit_cast (T, v)
#  endif
#endif
#ifndef NF_PK_BITCAST
#  define NF_PK_BITCAST(T, v) nf::pk::bitcast_slow<T> (v)
#endif
#define NF_PK_FN inline
#if defined(__clang__) || defined(__GNUC__)
#  define NF_PK_MEMCPY(d, s, n) __builtin_memcpy ((d), (s), (n)) // fixed-size copies compile to one (vector) load / store
#else
#  define NF_PK_MEMCPY(d, s, n) std::memcpy ((d), (s), (n))
#endif

namespace nf {
namespace pk {

template <class T, class S>
inline T bitcast_slow (S s) {
    T t;
    std::memcpy (&t, &s, sizeof (T));
    return t;
}

enum Kind : int { K_INT8 = 0,
                  K_INT4 = 1,
                  K_E4M3 = 2,
                  K_E5M2 = 3,
                  K_FP4 = 4,
                  K_NF4 = 5 };
constexpr int MT = 8;  // output rows (M) accumulated per work-group
constexpr int LS = 64; // lanes per work-group (split K)
constexpr int VK = 8;  // consecutive k per lane per step

NF_PK_FN float f32_from_bits (uint32_t b) { return NF_PK_BITCAST (float, b); }

NF_PK_FN float half_to_f32 (uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, r;
    if (e == 0) {
        if (m == 0)
            r = sign;
        else {
            e = 1;
            while (!(m & 0x400u)) {
                m <<= 1;
                e--;
            }
            m &= 0x3FFu;
            r = sign | ((e + 112u) << 23) | (m << 13);
        }
    }
    else if (e == 31u)
        r = sign | 0x7F800000u | (m ? ((m << 13) | 0x00400000u) : 0u);
    else
        r = sign | ((e + 112u) << 23) | (m << 13);
    return f32_from_bits (r);
}
NF_PK_FN float scale_f32 (int sfmt, uint16_t raw) { return sfmt == 1 ? f32_from_bits ((uint32_t) raw << 16) : half_to_f32 (raw); }
template <int SFMT>
NF_PK_FN float scale_t (uint16_t raw) {
    if constexpr (SFMT == 1)
        return f32_from_bits ((uint32_t) raw << 16);
    else
        return half_to_f32 (raw);
}

NF_PK_FN float pow2i (int e) { return f32_from_bits ((uint32_t) (e + 127) << 23); } // exact 2^e for e in [-126,127]

// Compile-time decode: the format is a template parameter, so no per-element switch.
template <int KIND>
NF_PK_FN float decode_t (int code, const float* nf4) {
    if constexpr (KIND == K_INT8)
        return (float) (int8_t) (uint8_t) code;
    else if constexpr (KIND == K_INT4)
        return (float) (code - 8);
    else if constexpr (KIND == K_NF4)
        return nf4[code];
    else if constexpr (KIND == K_FP4) {
        const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const float v = mag[code & 7];
        return (code & 8) ? f32_from_bits (NF_PK_BITCAST (uint32_t, v) | 0x80000000u) : v; // sign bit OR: code 8 -> -0.0
    }
    else if constexpr (KIND == K_E4M3) {
        const int e = (code >> 3) & 15, m = code & 7;
        const bool neg = (code & 0x80) != 0;
        if (e == 15 && m == 7) return f32_from_bits (neg ? 0xFFC00000u : 0x7FC00000u); // NaN
        const float v = e == 0 ? (float) m * pow2i (-9) : (float) (8 + m) * pow2i (e - 10);
        return neg ? -v : v;
    }
    else { // K_E5M2
        const int e = (code >> 2) & 31, m = code & 3;
        const bool neg = (code & 0x80) != 0;
        if (e == 31) return m ? f32_from_bits (neg ? 0xFFC00000u : 0x7FC00000u) : f32_from_bits (neg ? 0xFF800000u : 0x7F800000u);
        const float v = e == 0 ? (float) m * pow2i (-16) : (float) (4 + m) * pow2i (e - 17);
        return neg ? -v : v;
    }
}
template <int KIND>
NF_PK_FN int code_at_t (const uint8_t* row, int k) {
    if constexpr (KIND == K_INT4 || KIND == K_FP4 || KIND == K_NF4)
        return (k & 1) ? (row[k >> 1] >> 4) : (row[k >> 1] & 15);
    else
        return row[k];
}

// The 8 codes of one step (k % 8 == 0, k + 8 <= K) with ONE wide load: 8 bytes for 8-bit formats, 4 bytes for 4-bit formats.
// Little-endian byte order (x86 hosts and every GPU target); 4-bit: element 2i in the low nibble, 2i+1 in the high nibble.
template <int KIND>
NF_PK_FN void load_codes8 (const uint8_t* row, int k, uint8_t* c) {
    if constexpr (KIND == K_INT4 || KIND == K_FP4 || KIND == K_NF4) {
        uint32_t u;
        NF_PK_MEMCPY (&u, row + (k >> 1), 4);
        for (int j = 0; j < 4; ++j) {
            c[2 * j] = (uint8_t) ((u >> (8 * j)) & 15u);
            c[2 * j + 1] = (uint8_t) ((u >> (8 * j + 4)) & 15u);
        }
    }
    else {
        uint64_t u;
        NF_PK_MEMCPY (&u, row + k, 8);
        for (int j = 0; j < 8; ++j) c[j] = (uint8_t) (u >> (8 * j));
    }
}

// One lane's partial sums for output column n over its strided slice of K (acc[MT] += ...).  X is [M,K] row-major.
// k is always a multiple of VK=8, so when G % 8 == 0 all 8 elements share one scale: it is computed once per step.
template <int KIND, int SFMT>
NF_PK_FN void lane_partial_t (const uint8_t* crow, const uint16_t* srow, const float* nf4,
                              const float* X, int M, int m0, int K, int G, int lane, float* acc) {
    for (int i = 0; i < MT; ++i) acc[i] = 0.f;
    const bool g8 = (G & 7) == 0;
    for (int k = lane * VK; k < K; k += LS * VK) {
        float w[VK];
        const bool full = g8 && (k + VK <= K); // full step with one scale: wide loads
        const float s0 = g8 ? scale_t<SFMT> (srow[k / G]) : 0.f;
        if (full) {
            uint8_t cb[VK];
            load_codes8<KIND> (crow, k, cb);
            for (int j = 0; j < VK; ++j) w[j] = decode_t<KIND> (cb[j], nf4) * s0;
        }
        else {
            for (int j = 0; j < VK; ++j) {
                const int kj = k + j;
                w[j] = kj < K ? decode_t<KIND> (code_at_t<KIND> (crow, kj), nf4) * (g8 ? s0 : scale_t<SFMT> (srow[kj / G])) : 0.f;
            }
        }
        for (int i = 0; i < MT; ++i) {
            const int m = m0 + i;
            if (m >= M) break;
            if (full) {
                float xv[VK];
                NF_PK_MEMCPY (xv, X + (int64_t) m * K + k, sizeof (xv));
                for (int j = 0; j < VK; ++j) acc[i] += xv[j] * w[j];
            }
            else
                for (int j = 0; j < VK; ++j)
                    if (k + j < K) acc[i] += X[(int64_t) m * K + k + j] * w[j];
        }
    }
}
// M == 1, NC output columns at once (decode): the activation vector of each step is loaded ONCE and shared by all NC columns, as in the OpenCL NC
// kernel. Activations are 4x the bytes of int8 weights at M = 1, so reloading them per column (calling lane_partial_t NC times) gained nothing:
// the 20261222 T4 run measured the first SYCL NC kernels no faster than NC = 1. acc[c] = this lane's partial sum for column n0 + c (0 past N).
template <int KIND, int SFMT, int NC>
NF_PK_FN void lane_partial_m1_nc_t (const uint8_t* codes, int64_t rb, const uint16_t* scales, int64_t nb, const float* nf4,
                                    const float* X, int n0, int N, int K, int G, int lane, float* acc) {
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    const bool g8 = (G & 7) == 0;
    const int nc = (N - n0 < NC) ? N - n0 : NC;
    for (int k = lane * VK; k < K; k += LS * VK) {
        const bool full = g8 && (k + VK <= K);
        float xv[VK];
        if (full)
            NF_PK_MEMCPY (xv, X + k, sizeof (xv));
        else
            for (int j = 0; j < VK; ++j) xv[j] = (k + j < K) ? X[k + j] : 0.f;
        for (int c = 0; c < nc; ++c) {
            const uint8_t* crow = codes + (int64_t) (n0 + c) * rb;
            const uint16_t* srow = scales + (int64_t) (n0 + c) * nb;
            float w[VK];
            if (full) {
                const float s0 = scale_t<SFMT> (srow[k / G]);
                uint8_t cb[VK];
                load_codes8<KIND> (crow, k, cb);
                for (int j = 0; j < VK; ++j) w[j] = decode_t<KIND> (cb[j], nf4) * s0;
            }
            else {
                for (int j = 0; j < VK; ++j) {
                    const int kj = k + j;
                    w[j] = kj < K ? decode_t<KIND> (code_at_t<KIND> (crow, kj), nf4) * scale_t<SFMT> (srow[kj / G]) : 0.f;
                }
            }
            for (int j = 0; j < VK; ++j) acc[c] += xv[j] * w[j];
        }
    }
}
// Runtime-format wrapper (host emulator / tests).
NF_PK_FN void lane_partial (int kind, int sfmt, const uint8_t* crow, const uint16_t* srow, const float* nf4,
                            const float* X, int M, int m0, int K, int G, int lane, float* acc) {
#define NF_PK_CASE(KD)                                                      \
    if (sfmt == 1)                                                          \
        lane_partial_t<KD, 1> (crow, srow, nf4, X, M, m0, K, G, lane, acc); \
    else                                                                    \
        lane_partial_t<KD, 0> (crow, srow, nf4, X, M, m0, K, G, lane, acc); \
    return
    switch (kind) {
        case K_INT8: NF_PK_CASE (K_INT8);
        case K_INT4: NF_PK_CASE (K_INT4);
        case K_E4M3: NF_PK_CASE (K_E4M3);
        case K_E5M2: NF_PK_CASE (K_E5M2);
        case K_FP4: NF_PK_CASE (K_FP4);
        default: NF_PK_CASE (K_NF4);
    }
#undef NF_PK_CASE
}
}
} // namespace nf::pk

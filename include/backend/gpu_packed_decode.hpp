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
#    define NF_PK_BITCAST(T, v) __builtin_bit_cast(T, v)
#  endif
#endif
#ifndef NF_PK_BITCAST
#  define NF_PK_BITCAST(T, v) nf::pk::bitcast_slow<T>(v)
#endif
#define NF_PK_FN inline

namespace nf { namespace pk {

template <class T, class S> inline T bitcast_slow(S s) { T t; std::memcpy(&t, &s, sizeof(T)); return t; }

enum Kind : int { K_INT8 = 0, K_INT4 = 1, K_E4M3 = 2, K_E5M2 = 3, K_FP4 = 4, K_NF4 = 5 };
constexpr int MT = 8;     // output rows (M) accumulated per work-group
constexpr int LS = 64;    // lanes per work-group (split K)
constexpr int VK = 8;     // consecutive k per lane per step

NF_PK_FN float f32_from_bits(uint32_t b) { return NF_PK_BITCAST(float, b); }

NF_PK_FN float half_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, r;
    if (e == 0) {
        if (m == 0) r = sign;
        else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; r = sign | ((e + 112u) << 23) | (m << 13); }
    } else if (e == 31u) r = sign | 0x7F800000u | (m ? ((m << 13) | 0x00400000u) : 0u);
    else r = sign | ((e + 112u) << 23) | (m << 13);
    return f32_from_bits(r);
}
NF_PK_FN float scale_f32(int sfmt, uint16_t raw) { return sfmt == 1 ? f32_from_bits((uint32_t)raw << 16) : half_to_f32(raw); }

NF_PK_FN float pow2i(int e) { return f32_from_bits((uint32_t)(e + 127) << 23); }   // exact 2^e for e in [-126,127]

NF_PK_FN float decode_code(int kind, int code, const float* nf4) {
    switch (kind) {
    case K_INT8: return (float)(int8_t)(uint8_t)code;
    case K_INT4: return (float)(code - 8);
    case K_NF4:  return nf4[code];
    case K_FP4: {
        const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const float v = mag[code & 7];
        return (code & 8) ? f32_from_bits(NF_PK_BITCAST(uint32_t, v) | 0x80000000u) : v;   // sign bit OR: code 8 -> -0.0
    }
    case K_E4M3: {
        const int e = (code >> 3) & 15, m = code & 7; const bool neg = (code & 0x80) != 0;
        if (e == 15 && m == 7) return f32_from_bits(neg ? 0xFFC00000u : 0x7FC00000u);       // NaN
        const float v = e == 0 ? (float)m * pow2i(-9) : (float)(8 + m) * pow2i(e - 10);
        return neg ? -v : v;
    }
    default: {   // K_E5M2
        const int e = (code >> 2) & 31, m = code & 3; const bool neg = (code & 0x80) != 0;
        if (e == 31) return m ? f32_from_bits(neg ? 0xFFC00000u : 0x7FC00000u) : f32_from_bits(neg ? 0xFF800000u : 0x7F800000u);
        const float v = e == 0 ? (float)m * pow2i(-16) : (float)(4 + m) * pow2i(e - 17);
        return neg ? -v : v;
    }
    }
}
NF_PK_FN int code_at(int kind, const uint8_t* row, int k) {
    return (kind == K_INT4 || kind == K_FP4 || kind == K_NF4) ? ((k & 1) ? (row[k >> 1] >> 4) : (row[k >> 1] & 15)) : row[k];
}

// One lane's partial sums for output column n over its strided slice of K (acc[MT] += ...).  X is [M,K] row-major.
NF_PK_FN void lane_partial(int kind, int sfmt, const uint8_t* crow, const uint16_t* srow, const float* nf4,
                           const float* X, int M, int m0, int K, int G, int lane, float* acc) {
    for (int i = 0; i < MT; ++i) acc[i] = 0.f;
    for (int k = lane * VK; k < K; k += LS * VK) {
        float w[VK];
        for (int j = 0; j < VK; ++j) {
            const int kj = k + j;
            w[j] = kj < K ? decode_code(kind, code_at(kind, crow, kj), nf4) * scale_f32(sfmt, srow[kj / G]) : 0.f;
        }
        for (int i = 0; i < MT; ++i) {
            const int m = m0 + i; if (m >= M) break;
            for (int j = 0; j < VK; ++j) if (k + j < K) acc[i] += X[(int64_t)m * K + k + j] * w[j];
        }
    }
}
}} // namespace nf::pk

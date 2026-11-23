#pragma once
// =============================================================================
// NanoForge — weight quantization formats (NFW v4)
//
// All formats are BLOCK-WISE along the K (last) dimension of a 2-D weight
// matrix W[N, K]:  every row is split into groups of `group` consecutive
// elements, and each group has ONE f16 scale:   w ~= scale * decode(code).
//
//   dtype        bits  decode(code)
//   -----------  ----  ---------------------------------------------------
//   INT8          8    signed int8 in [-127,127]            scale = amax/127
//   INT4          4    unsigned nibble n, value n-8 in [-8,7] scale = amax/7
//   FP8_E4M3      8    1s/4e/3m, bias 7, max 448, no inf    scale = amax/448
//   FP8_E5M2      8    1s/5e/2m, bias 15, max 57344, inf    scale = amax/57344
//   FP4_E2M1      4    1s/2e/1m, values {0,.5,1,1.5,2,3,4,6} scale = amax/6
//   NF4           4    16-entry NormalFloat codebook         scale = amax
//
// On-disk / in-memory layout of one quantized tensor (rows = N, cols = K):
//     codes  : N * row_bytes           (row_bytes = K for 8-bit, ceil(K/2) for 4-bit),
//              zero-padded to an even byte count so the scales are 2-byte aligned
//     scales : N * ceil(K/group) * 2   (f16, row-major)
// 4-bit codes: element 2i in the LOW nibble, element 2i+1 in the HIGH nibble.
//
// SCALE FORMATS (per tensor, NFW v5 header byte `sfmt`; v<=4 files are always SFMT_F16):
//   SFMT_F16  (0)  scale = IEEE f16, value amax/div.  Underflows (flushes to 0) when amax/div < ~6e-8.
//   SFMT_POW2 (1)  scale = 2^e, stored in the same 2-byte slot as the upper half of an f32:
//                  u16 = (e+127)<<7, e in [-126,127];  decode = f32 bits (u16<<16).  e = ceil(log2(amax/div)),
//                  so amax/scale <= div.  Range 2^-126..2^127: no underflow for any finite non-zero block.
//                  All-zero block -> e = 0.  Inputs to the quantiser must be finite.
//
// SPECIAL-CODE SEMANTICS (normative, every CPU/GPU path must agree):
//   FP8_E4M3 0x7F / 0xFF  -> NaN (sign kept)          the quantiser never emits them
//   FP8_E5M2 e==31        -> +-inf (m==0) / NaN       the quantiser never emits them
//   FP8      0x80         -> -0.0                     FP4 code 8 -> -0.0   (int8/int4/nf4 have no -0)
//   A NaN weight makes every output that touches it NaN (0*NaN = NaN propagates).
//
// ROUNDING POLICY (encoder only; decoders are unaffected, so old files read unchanged):
//   nearest representable FINITE code by value; exact ties -> the code with EVEN index
//   (int8/int4: round-half-even on the value, which has the same parity as the code).
//   Zero: any input that rounds to zero -> +0 code; exact -0.0 input -> -0 code where one exists.
//   Out-of-range values clamp to the largest finite code.  `legacy=true` / NFW v4 writer = pre-D1 behaviour.
// =============================================================================
#include "f16c.hpp"
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <utility>

namespace nf {

static constexpr uint8_t NFW_DTYPE_F32 = 0;
static constexpr uint8_t NFW_DTYPE_F16 = 1;
static constexpr uint8_t NFW_DTYPE_BF16 = 2;     // v4: expanded to f32 at load
static constexpr uint8_t NFW_DTYPE_INT8 = 3;     // v4
static constexpr uint8_t NFW_DTYPE_INT4 = 4;     // v4
static constexpr uint8_t NFW_DTYPE_FP8_E4M3 = 5; // v4
static constexpr uint8_t NFW_DTYPE_FP8_E5M2 = 6; // v4
static constexpr uint8_t NFW_DTYPE_FP4_E2M1 = 7; // v4
static constexpr uint8_t NFW_DTYPE_NF4 = 8;      // v4
static constexpr int NFW_DEFAULT_GROUP = 32;
static constexpr uint8_t SFMT_F16 = 0;  // scale slot = IEEE f16 (NFW <= v4, and v5 default for int formats)
static constexpr uint8_t SFMT_POW2 = 1; // scale slot = upper 16 bits of an f32 power of two (NFW v5)

inline bool dtype_is_quant (uint8_t d) noexcept { return d >= NFW_DTYPE_INT8 && d <= NFW_DTYPE_NF4; }
inline bool dtype_is_4bit (uint8_t d) noexcept {
    return d == NFW_DTYPE_INT4 || d == NFW_DTYPE_FP4_E2M1 || d == NFW_DTYPE_NF4;
}
inline bool dtype_valid (uint8_t d) noexcept { return d <= NFW_DTYPE_NF4; }

inline const char* dtype_name (uint8_t d) noexcept {
    switch (d) {
        case NFW_DTYPE_F32: return "f32";
        case NFW_DTYPE_F16: return "f16";
        case NFW_DTYPE_BF16: return "bf16";
        case NFW_DTYPE_INT8: return "int8";
        case NFW_DTYPE_INT4: return "int4";
        case NFW_DTYPE_FP8_E4M3: return "fp8_e4m3";
        case NFW_DTYPE_FP8_E5M2: return "fp8_e5m2";
        case NFW_DTYPE_FP4_E2M1: return "fp4";
        case NFW_DTYPE_NF4: return "nf4";
        default: return "?";
    }
}

namespace quant {

// ---- scale decode / encode -------------------------------------------------
inline float scale_to_f32 (uint16_t s, uint8_t sfmt) noexcept {
    if (sfmt == SFMT_POW2) {
        uint32_t b = (uint32_t) s << 16;
        float f;
        std::memcpy (&f, &b, 4);
        return f;
    }
    return simd::half_to_float_sw (s);
}
// smallest 2^e with amax / 2^e <= div  (all-zero block -> 2^0); same arithmetic as nfw_writer.py
inline uint16_t pow2_scale_encode (float amax, float div) noexcept {
    if (!(amax > 0.f)) return 0x3F80;
    const float r = amax / div;
    int e;
    if (!std::isfinite (r))
        e = 127;
    else {
        int ex;
        const float m = std::frexp (r, &ex);
        e = (m == 0.5f) ? ex - 1 : ex;
    }
    e = std::max (-126, std::min (127, e));
    return (uint16_t) ((e + 127) << 7);
}

inline int64_t row_bytes (uint8_t dt, int64_t K) noexcept {
    return dtype_is_4bit (dt) ? (K + 1) / 2 : K;
}
inline int64_t blocks_per_row (int64_t K, int group) noexcept {
    return (K + group - 1) / group;
}
inline int64_t code_bytes (uint8_t dt, int64_t rows, int64_t K) noexcept {
    return (rows * row_bytes (dt, K) + 1) & ~(int64_t) 1; // padded to even -> scales are 2B aligned
}
inline int64_t scale_count (int64_t rows, int64_t K, int group) noexcept {
    return rows * blocks_per_row (K, group);
}
// Total payload bytes of a tensor with `numel` elements and last-dim `K`.
inline int64_t payload_bytes (uint8_t dt, int64_t numel, int64_t K, int group) noexcept {
    if (dt == NFW_DTYPE_F32) return numel * 4;
    if (dt == NFW_DTYPE_F16 || dt == NFW_DTYPE_BF16) return numel * 2;
    if (K <= 0 || group <= 0) return -1;
    int64_t rows = numel / K;
    return code_bytes (dt, rows, K) + scale_count (rows, K, group) * 2;
}

// ---- code tables -----------------------------------------------------------
inline const float* fp4_table () { // 16 entries, sign = bit 3
    static const float t[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return t;
}
inline const float* nf4_table () { // QLoRA NormalFloat4
    static const float t[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                                -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                                0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                                0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
    return t;
}
inline float fp8_decode_slow (uint8_t v, int ebits, int mbits, int bias, bool ieee_inf) noexcept {
    int s = v >> 7, e = (v >> mbits) & ((1 << ebits) - 1), m = v & ((1 << mbits) - 1);
    float r;
    if (e == 0)
        r = std::ldexp ((float) m, 1 - bias - mbits); // subnormal
    else if (ieee_inf && e == (1 << ebits) - 1)
        r = m ? NAN : INFINITY; // E5M2 inf/nan
    else if (!ieee_inf && e == (1 << ebits) - 1 && m == (1 << mbits) - 1)
        r = NAN; // E4M3 nan
    else
        r = std::ldexp (1.f + (float) m / (1 << mbits), e - bias);
    return s ? -r : r;
}
inline const float* fp8_e4m3_table () {
    static float t[256];
    static bool init = [] { for (int i = 0; i < 256; ++i) t[i] = fp8_decode_slow((uint8_t)i,4,3,7,false); return true; }();
    (void) init;
    return t;
}
inline const float* fp8_e5m2_table () {
    static float t[256];
    static bool init = [] { for (int i = 0; i < 256; ++i) t[i] = fp8_decode_slow((uint8_t)i,5,2,15,true); return true; }();
    (void) init;
    return t;
}

// ---- dequantise ONE row of K elements --------------------------------------
// codes : row_bytes(dt,K) bytes     scales : blocks_per_row(K,group) f16 values
inline void dequant_row (uint8_t dt, const uint8_t* codes, const uint16_t* scales,
                         int K, int group, float* out, uint8_t sfmt = 0) noexcept {
    const int nb = (int) blocks_per_row (K, group);
    switch (dt) {
        case NFW_DTYPE_INT8: {
            const int8_t* c = (const int8_t*) codes;
            for (int b = 0; b < nb; ++b) {
                const float s = scale_to_f32 (scales[b], sfmt);
                const int k0 = b * group, k1 = std::min (K, k0 + group);
                for (int k = k0; k < k1; ++k) out[k] = s * (float) c[k];
            }
            break;
        }
        case NFW_DTYPE_FP8_E4M3:
        case NFW_DTYPE_FP8_E5M2: {
            const float* lut = dt == NFW_DTYPE_FP8_E4M3 ? fp8_e4m3_table () : fp8_e5m2_table ();
            for (int b = 0; b < nb; ++b) {
                const float s = scale_to_f32 (scales[b], sfmt);
                const int k0 = b * group, k1 = std::min (K, k0 + group);
                for (int k = k0; k < k1; ++k) out[k] = s * lut[codes[k]];
            }
            break;
        }
        case NFW_DTYPE_INT4: {
            for (int b = 0; b < nb; ++b) {
                const float s = scale_to_f32 (scales[b], sfmt);
                const int k0 = b * group, k1 = std::min (K, k0 + group);
                for (int k = k0; k < k1; ++k) {
                    int n = (k & 1) ? (codes[k >> 1] >> 4) : (codes[k >> 1] & 0xF);
                    out[k] = s * (float) (n - 8);
                }
            }
            break;
        }
        case NFW_DTYPE_FP4_E2M1:
        case NFW_DTYPE_NF4: {
            const float* lut = dt == NFW_DTYPE_NF4 ? nf4_table () : fp4_table ();
            for (int b = 0; b < nb; ++b) {
                const float s = scale_to_f32 (scales[b], sfmt);
                const int k0 = b * group, k1 = std::min (K, k0 + group);
                for (int k = k0; k < k1; ++k) {
                    int n = (k & 1) ? (codes[k >> 1] >> 4) : (codes[k >> 1] & 0xF);
                    out[k] = s * lut[n];
                }
            }
            break;
        }
        default: break;
    }
}

// Dequantise `rows` consecutive rows starting at row r0 of a (codes, scales) pair.
inline void dequant_rows (uint8_t dt, const uint8_t* codes, const uint16_t* scales,
                          int K, int group, int64_t r0, int64_t rows, float* out, uint8_t sfmt = 0) noexcept {
    const int64_t rb = row_bytes (dt, K), nb = blocks_per_row (K, group);
    for (int64_t i = 0; i < rows; ++i)
        dequant_row (dt, codes + (r0 + i) * rb, scales + (r0 + i) * nb, K, group, out + i * K, sfmt);
}

// ---- C++ reference quantiser (used by tests and tools; mirrors nfw_writer.py bit-for-bit) --
// Sorted finite-code grids for the table formats (negative-zero code excluded: handled separately).
struct QGrid {
    float v[256];
    uint8_t c[256];
    int n{0};
};
inline int qgrid_index (uint8_t dt) noexcept {
    return dt == NFW_DTYPE_FP8_E4M3 ? 0 : dt == NFW_DTYPE_FP8_E5M2 ? 1
                                      : dt == NFW_DTYPE_FP4_E2M1   ? 2
                                                                   : 3;
}
inline const QGrid& qgrid (uint8_t dt) {
    static QGrid G[4];
    static const bool init = [] {
        const uint8_t ds[4] = {NFW_DTYPE_FP8_E4M3, NFW_DTYPE_FP8_E5M2, NFW_DTYPE_FP4_E2M1, NFW_DTYPE_NF4};
        for (int k = 0; k < 4; ++k) {
            const uint8_t d = ds[k];
            const float* lut = d == NFW_DTYPE_FP8_E4M3 ? fp8_e4m3_table() : d == NFW_DTYPE_FP8_E5M2 ? fp8_e5m2_table()
                             : d == NFW_DTYPE_FP4_E2M1 ? fp4_table() : nf4_table();
            const int nc = (k < 2) ? 256 : 16, nz = (k < 2) ? 0x80 : 8;
            std::pair<float, int> e[256]; int n = 0;
            for (int i = 0; i < nc; ++i) {
                if (!std::isfinite(lut[i])) continue;
                if (d != NFW_DTYPE_NF4 && i == nz) continue;
                e[n++] = {lut[i], i};
            }
            std::sort(e, e + n);
            for (int i = 0; i < n; ++i) { G[k].v[i] = e[i].first; G[k].c[i] = (uint8_t)e[i].second; }
            G[k].n = n;
        }
        return true; }();
    (void) init;
    return G[qgrid_index (dt)];
}
inline uint8_t neg_zero_code (uint8_t dt) noexcept {
    return dt == NFW_DTYPE_FP4_E2M1 ? 8 : (dt == NFW_DTYPE_FP8_E4M3 || dt == NFW_DTYPE_FP8_E5M2) ? 0x80
                                                                                                 : 0;
}
// nearest finite code, exact ties -> even code index; midpoint evaluated in double (exact for all tables)
inline uint8_t grid_encode (uint8_t dt, float v) noexcept {
    const QGrid& g = qgrid (dt);
    if (std::isnan (v)) return 0;
    if (v <= g.v[0]) return g.c[0];
    if (v >= g.v[g.n - 1]) return g.c[g.n - 1];
    int lo = 0, hi = g.n - 1;
    while (hi - lo > 1) {
        const int m = (lo + hi) >> 1;
        if (g.v[m] <= v)
            lo = m;
        else
            hi = m;
    }
    if (g.v[lo] == v) return g.c[lo];
    const double mid = ((double) g.v[lo] + (double) g.v[hi]) * 0.5, d = (double) v;
    if (d < mid) return g.c[lo];
    if (d > mid) return g.c[hi];
    return (g.c[lo] & 1) == 0 ? g.c[lo] : ((g.c[hi] & 1) == 0 ? g.c[hi] : g.c[lo]);
}
inline uint8_t fp8_encode (float x, int ebits, int mbits, int bias, bool ieee_inf) noexcept {
    (void) ebits;
    (void) mbits;
    (void) bias;
    return grid_encode (ieee_inf ? NFW_DTYPE_FP8_E5M2 : NFW_DTYPE_FP8_E4M3, x);
}
// pre-D1 behaviour (kept for NFW v4 compatibility / regression comparison)
inline uint8_t fp8_encode_legacy (float x, bool ieee_inf) noexcept {
    const float* lut = ieee_inf ? fp8_e5m2_table () : fp8_e4m3_table ();
    int best = 0;
    float bd = INFINITY;
    for (int i = 0; i < 256; ++i) {
        float v = lut[i];
        if (!std::isfinite (v)) continue;
        float d = std::fabs (v - x);
        if (d < bd || (d == bd && !(i & 1))) {
            bd = d;
            best = i;
        }
    }
    return (uint8_t) best;
}

inline float dtype_div (uint8_t dt) noexcept {
    switch (dt) {
        case NFW_DTYPE_INT8: return 127.f;
        case NFW_DTYPE_INT4: return 7.f;
        case NFW_DTYPE_FP8_E4M3: return 448.f;
        case NFW_DTYPE_FP8_E5M2: return 57344.f;
        case NFW_DTYPE_FP4_E2M1: return 6.f;
        default: return 1.f;
    }
}

inline void quantize_row (uint8_t dt, const float* x, int K, int group,
                          uint8_t* codes, uint16_t* scales,
                          uint8_t sfmt = SFMT_F16, bool legacy = false) noexcept {
    const int nb = (int) blocks_per_row (K, group);
    if (dtype_is_4bit (dt)) std::memset (codes, 0, (size_t) row_bytes (dt, K));
    for (int b = 0; b < nb; ++b) {
        const int k0 = b * group, k1 = std::min (K, k0 + group);
        float amax = 0.f;
        for (int k = k0; k < k1; ++k) amax = std::max (amax, std::fabs (x[k]));
        const float div = dtype_div (dt);
        const uint16_t sh = sfmt == SFMT_POW2 ? pow2_scale_encode (amax, div)
                                              : simd::float_to_half_sw (amax > 0.f ? amax / div : 1.f);
        scales[b] = sh;
        const float s = scale_to_f32 (sh, sfmt), inv = s > 0.f ? 1.f / s : 0.f;
        for (int k = k0; k < k1; ++k) {
            const float v = x[k] * inv;
            uint8_t c = 0;
            switch (dt) {
                case NFW_DTYPE_INT8: c = (uint8_t) (int8_t) std::max (-127.f, std::min (127.f, std::nearbyint (v))); break;
                case NFW_DTYPE_INT4: c = (uint8_t) ((int) std::max (-8.f, std::min (7.f, std::nearbyint (v))) + 8); break;
                case NFW_DTYPE_FP8_E4M3:
                case NFW_DTYPE_FP8_E5M2:
                case NFW_DTYPE_FP4_E2M1:
                case NFW_DTYPE_NF4:
                    if (legacy) {
                        if (dt == NFW_DTYPE_FP8_E4M3 || dt == NFW_DTYPE_FP8_E5M2) {
                            c = fp8_encode_legacy (v, dt == NFW_DTYPE_FP8_E5M2);
                            break;
                        }
                        const float* lut = dt == NFW_DTYPE_NF4 ? nf4_table () : fp4_table ();
                        int best = 0;
                        float bd = INFINITY;
                        for (int i = 0; i < 16; ++i) {
                            float d = std::fabs (lut[i] - v);
                            if (d < bd) {
                                bd = d;
                                best = i;
                            }
                        }
                        c = (uint8_t) best;
                    }
                    else if (dt != NFW_DTYPE_NF4 && x[k] == 0.f && std::signbit (x[k]))
                        c = neg_zero_code (dt); // nf4 has no -0 code
                    else
                        c = grid_encode (dt, v);
                    break;
                default: break;
            }
            if (dtype_is_4bit (dt))
                codes[k >> 1] |= (uint8_t) ((k & 1) ? (c << 4) : c);
            else
                codes[k] = c;
        }
    }
}

} // namespace quant
} // namespace nf

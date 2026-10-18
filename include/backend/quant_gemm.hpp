#pragma once
// =============================================================================
// NanoForge — dedicated GEMV / GEMM kernels for block-quantised weights (NFW v4)
//
//   y[n]    += alpha * dot(W[n,:], x)               gemv_t_quant      (decode, M == 1)
//   C[m,n]  += alpha * dot(W[n,:], A[m,:])          gemm_smallm_quant (small batch, 2 <= M <= ~8)
//   out      = dequant(W rows)                      dequant_rows_fast (large-M path: feeds the f32 GEMM)
//
// W is stored exactly as described in quant.hpp (codes + one f16 scale per group).
// The GEMV / small-M kernels are FUSED: codes are expanded to f32 in registers
// and consumed straight away -- no f32 copy of W ever touches memory, so decode
// streams only the quantised bytes (int4: 1/8 of the f32 bytes).
//
// Per 32-element chunk of a row:
//     blocksum = sum_j x[j] * decode(code[j])      (4 FMAs, scale NOT applied)
//     acc     += blocksum * scale                  (one FMA per 32 weights)
// so the f16 scale costs 1 FMA per 32 weights instead of 32 multiplies.
//
// Scale slot: f16 (SFMT_F16) or power-of-two (SFMT_POW2, NFW v5) -- both instantiated (template SF).
// Special codes follow quant.hpp's normative table: E4M3 0x7F/0xFF -> NaN, FP4 code 8 -> -0.
// Decoders (all exact w.r.t. quant.hpp's reference dequantiser):
//   int8      vpmovsxbd + cvtdq2ps
//   int4      nibble split + unpack + vpsubb 8 + vpmovsxbd
//   fp4       nibble split + unpack + vpshufb on an int8 table {0,1,2,3,4,6,8,12}
//             (values are 2x the real ones -> the 0.5 is folded into the row result)
//   nf4       nibble split + vpermps x2 (two 8-entry float tables) + blend
//   fp8 E5M2  the byte is the top half of an IEEE f16  -> vcvtph2ps (exact, incl. inf/nan)
//   fp8 E4M3  (b&0x7f)<<7 | sign<<15 is an f16 holding value*2^-8 -> vcvtph2ps,
//             the 256 is folded into the row result; 0x7f/0xff are forced to f16 NaN
//
// Two instantiations of the same kernels (quant_gemm_kernels.inc), picked at runtime:
//   qk2  AVX2 + FMA + F16C   Haswell / Zen1 and newer
//   qk1  AVX1 + F16C         Ivy Bridge era: 128-bit SSE integer decode, pshufb byte-plane
//                            nf4 lookup, mul+add instead of FMA
// Requirements for the fused path (see qk_supported): one of the two above, group % 8 == 0, K >= 1.
// group % 32 == 0 uses the fast kernels; other multiples of 8 (16, 48, ...) use a per-8-lane-scale
// kernel (slower, still no f32 weight copy). Anything else returns false and the caller falls back
// to the portable dequant path. Tail elements (K % 32) are handled in scalar code.
// NF_QK_ISA=avx1 forces the AVX1 kernels on an AVX2 machine (testing / benchmarking).
// =============================================================================
#include "simd_gemm.hpp"
#include "stream_gemv.hpp"      // cpu_has_f16c()
#include "quant.hpp"
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <algorithm>

namespace nf {
namespace simd {

#if NF_X86
// ---- ISA-independent helpers (plain C++, no intrinsics) ----------------------
namespace qkc {
template <int SF> inline float sf32(uint16_t s) {
    if constexpr (SF == 1) { uint32_t b = (uint32_t)s << 16; float f; std::memcpy(&f, &b, 4); return f; }
    else return half_to_float_sw(s);
}
template <uint8_t DT> constexpr bool is4() {
    return DT == NFW_DTYPE_INT4 || DT == NFW_DTYPE_FP4_E2M1 || DT == NFW_DTYPE_NF4;
}
// factor folded into the row result instead of the per-chunk scale
template <uint8_t DT> constexpr float prescale() {
    return DT == NFW_DTYPE_FP4_E2M1 ? 0.5f : (DT == NFW_DTYPE_FP8_E4M3 ? 256.f : 1.f);
}
// Scalar reference for one element, UNscaled (used for the K % 32 tail).
template <uint8_t DT>
inline float elem_unscaled(const uint8_t* c, int k) {
    if constexpr (DT == NFW_DTYPE_INT8) return (float)(int8_t)c[k];
    else if constexpr (DT == NFW_DTYPE_FP8_E4M3) return quant::fp8_e4m3_table()[c[k]];
    else if constexpr (DT == NFW_DTYPE_FP8_E5M2) return quant::fp8_e5m2_table()[c[k]];
    else {
        const int n = (k & 1) ? (c[k >> 1] >> 4) : (c[k >> 1] & 0xF);
        if constexpr (DT == NFW_DTYPE_INT4) return (float)(n - 8);
        else if constexpr (DT == NFW_DTYPE_NF4) return quant::nf4_table()[n];
        else return quant::fp4_table()[n];
    }
}
// NormalFloat4 table split into 4 byte planes: planes[b][i] = byte b (little endian) of float nf4[i].
// Lets pshufb do an exact float lookup on CPUs without vpermps (AVX1).
inline const uint8_t (*nf4_planes())[16] {
    static uint8_t P[4][16]; static const bool init = [] {
        for (int i = 0; i < 16; ++i) { uint32_t b; std::memcpy(&b, &quant::nf4_table()[i], 4);
                                       for (int j = 0; j < 4; ++j) P[j][i] = (uint8_t)(b >> (8 * j)); }
        return true; }();
    (void)init; return P;
}
} // namespace qkc

#if defined(__GNUC__) || defined(__clang__)
#  define NF_QK_INLINE __attribute__((always_inline)) inline
#  define NF_QK_NOINLINE __attribute__((noinline))
#  define NF_QK_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define NF_QK_ATTR_AVX2 __attribute__((target("avx2,fma,f16c")))
#  define NF_QK_ATTR_AVX1 __attribute__((target("avx,sse4.1,f16c")))
#else
#  define NF_QK_INLINE inline
#  define NF_QK_NOINLINE __declspec(noinline)
#  define NF_QK_UNLIKELY(x) (x)
#  define NF_QK_ATTR_AVX2
#  define NF_QK_ATTR_AVX1
#endif

#define NF_QK_NS qk2
#define NF_QK_ATTR NF_QK_ATTR_AVX2
#define NF_QK_AVX2 1
#include "quant_gemm_kernels.inc"
#undef NF_QK_NS
#undef NF_QK_ATTR
#undef NF_QK_AVX2

#define NF_QK_NS qk1
#define NF_QK_ATTR NF_QK_ATTR_AVX1
#define NF_QK_AVX2 0
#include "quant_gemm_kernels.inc"
#undef NF_QK_NS
#undef NF_QK_ATTR
#undef NF_QK_AVX2
#endif // NF_X86

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
// Which kernel set this CPU can run: 2 = AVX2+FMA+F16C, 1 = AVX1+F16C, 0 = none.
inline int qk_isa_detected() {
#if NF_X86
    static const int v = [] {
        auto const& f = cpu_features();
        int isa = (f.avx2 && f.fma && cpu_has_f16c()) ? 2 : (f.avx1 && cpu_has_f16c()) ? 1 : 0;
        if (const char* e = std::getenv("NF_QK_ISA")) {                // force a lower ISA
            if (!std::strcmp(e, "avx1") && isa > 1) isa = 1;
            else if (!std::strcmp(e, "off")) isa = 0;
        }
        return isa;
    }();
    return v;
#else
    return 0;
#endif
}
// Test / benchmark hook: cap the ISA at runtime (0 = no cap). Not thread-safe.
inline int& qk_isa_cap() { static int cap = 0; return cap; }
inline int qk_isa() {
    int d = qk_isa_detected(), c = qk_isa_cap();
    return (c > 0 && c < d) ? c : d;
}

// True when the fused kernels can run for (dtype, group, K) on this CPU.
inline bool qk_supported(uint8_t dt, int group, int K) {
#if NF_X86
    if (!dtype_is_quant(dt) || group <= 0 || (group & 7) != 0 || K < 1) return false;
    return qk_isa() > 0;
#else
    (void)dt; (void)group; (void)K; return false;
#endif
}

#define NF_QK_DISPATCH(DT_EXPR, ...)                                                    \
    switch (DT_EXPR) {                                                                      \
        case NFW_DTYPE_INT8:     { constexpr uint8_t DTc = NFW_DTYPE_INT8;     __VA_ARGS__; } break; \
        case NFW_DTYPE_INT4:     { constexpr uint8_t DTc = NFW_DTYPE_INT4;     __VA_ARGS__; } break; \
        case NFW_DTYPE_FP8_E4M3: { constexpr uint8_t DTc = NFW_DTYPE_FP8_E4M3; __VA_ARGS__; } break; \
        case NFW_DTYPE_FP8_E5M2: { constexpr uint8_t DTc = NFW_DTYPE_FP8_E5M2; __VA_ARGS__; } break; \
        case NFW_DTYPE_FP4_E2M1: { constexpr uint8_t DTc = NFW_DTYPE_FP4_E2M1; __VA_ARGS__; } break; \
        case NFW_DTYPE_NF4:      { constexpr uint8_t DTc = NFW_DTYPE_NF4;      __VA_ARGS__; } break; \
        default: break;                                                                     \
    }
// Same call on whichever kernel set / scale format is active.
#define NF_QK_RUN(DT_EXPR, SF_EXPR, FN, ...)                                                               \
    do { const bool p2_ = ((SF_EXPR) == SFMT_POW2);                                                        \
         if (qk_isa() == 2) { if (p2_) { NF_QK_DISPATCH(DT_EXPR, qk2::FN<DTc, 1>(__VA_ARGS__)); }          \
                              else     { NF_QK_DISPATCH(DT_EXPR, qk2::FN<DTc, 0>(__VA_ARGS__)); } }        \
         else               { if (p2_) { NF_QK_DISPATCH(DT_EXPR, qk1::FN<DTc, 1>(__VA_ARGS__)); }          \
                              else     { NF_QK_DISPATCH(DT_EXPR, qk1::FN<DTc, 0>(__VA_ARGS__)); } } } while (0)

// y[0..N) += alpha * W[0..N, :] . x      (codes/scales point at the first of the N rows)
// Returns false (and does nothing) when qk_supported() is false.
inline bool gemv_t_quant(const float* x, uint8_t dt, const uint8_t* codes, const uint16_t* scales,
                         float* y, int K, int N, int group, float alpha, uint8_t sfmt = 0)
{
#if NF_X86
    if (!qk_supported(dt, group, K)) return false;
    if (group & 31) { NF_QK_RUN(dt, sfmt, gemv_t_gen, x, codes, scales, y, K, N, group, alpha); }
    else            { NF_QK_RUN(dt, sfmt, gemv_t, x, codes, scales, y, K, N, group, alpha); }
    return true;
#else
    (void)x; (void)dt; (void)codes; (void)scales; (void)y; (void)K; (void)N; (void)group; (void)alpha; (void)sfmt; return false;
#endif
}

// C[m, 0..N) += alpha * A[m,:] . W[0..N,:]   for m < M  (A row stride lda, C row stride ldc)
inline bool gemm_smallm_quant(const float* A, int lda, uint8_t dt, const uint8_t* codes, const uint16_t* scales,
                              float* C, int ldc, int M, int K, int N, int group, float alpha, uint8_t sfmt = 0)
{
#if NF_X86
    if (!qk_supported(dt, group, K)) return false;
    if (group & 31) { NF_QK_RUN(dt, sfmt, gemm_smallm_gen, A, lda, codes, scales, C, ldc, M, K, N, group, alpha); }
    else            { NF_QK_RUN(dt, sfmt, gemm_smallm, A, lda, codes, scales, C, ldc, M, K, N, group, alpha); }
    return true;
#else
    (void)A; (void)lda; (void)dt; (void)codes; (void)scales; (void)C; (void)ldc; (void)M; (void)K; (void)N; (void)group; (void)alpha; (void)sfmt; return false;
#endif
}

// Dequantise rows [r0, r0+rows) to f32 (row stride K in `out`). SIMD when supported,
// otherwise the portable quant::dequant_rows.
inline void dequant_rows_fast(uint8_t dt, const uint8_t* codes, const uint16_t* scales, int K, int group,
                              int64_t r0, int64_t rows, float* out, uint8_t sfmt = 0)
{
#if NF_X86
    if (qk_supported(dt, group, K)) {
        const int64_t rb = quant::row_bytes(dt, K), nb = quant::blocks_per_row(K, group);
        for (int64_t i = 0; i < rows; ++i) {
            const uint8_t* c = codes + (r0 + i) * rb; const uint16_t* s = scales + (r0 + i) * nb; float* o = out + i * K;
            if (group & 31) { NF_QK_RUN(dt, sfmt, dequant_row_gen, c, s, K, group, o); }
            else            { NF_QK_RUN(dt, sfmt, dequant_row_t, c, s, K, group, o); }
        }
        return;
    }
#endif
    quant::dequant_rows(dt, codes, scales, K, group, r0, rows, out, sfmt);
}

} // namespace simd
} // namespace nf

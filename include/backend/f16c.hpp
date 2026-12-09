#pragma once
// =============================================================================
// NanoForge — float16 <-> float32 conversion helpers.
//
// Self-contained (no tensor / model dependencies) so it can be included from
// tensor.hpp, weights.hpp, kv_cache.hpp and the SIMD kernels alike.
//
//   * software round-to-nearest-even converters (always available, also handle
//     denormals / inf / nan correctly)
//   * bulk converters that use F16C (vcvtph2ps / vcvtps2ph) when the CPU has it,
//     chosen at runtime — a binary built without /arch:AVX2 still benefits.
// =============================================================================
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  define NF_F16C_X86 1
#  include <immintrin.h>
#  if defined(_WIN32) || defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
// GCC/Clang (non-Windows): <cpuid.h> defines __cpuid / __cpuidex as 5-argument
// MACROS, which cannot coexist with MSVC-style functions of the same name.
// Drop the __cpuid macro and provide the MSVC signature (cpuInfo[4], leaf).
// (__cpuidex / _xgetbv already exist as real functions in GCC's headers.)
#    undef __cpuid
inline void __cpuid (int cpuInfo[4], int function_id) {
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count (static_cast<unsigned int> (function_id), 0u, a, b, c, d);
    cpuInfo[0] = static_cast<int> (a);
    cpuInfo[1] = static_cast<int> (b);
    cpuInfo[2] = static_cast<int> (c);
    cpuInfo[3] = static_cast<int> (d);
}
#  endif
#else
#  define NF_F16C_X86 0
#endif
#if defined(__GNUC__) || defined(__clang__)
#  define NF_F16C_TARGET __attribute__ ((target ("avx,f16c")))
#else
#  define NF_F16C_TARGET
#endif


namespace nf {
namespace simd {

// ---- software converters ----------------------------------------------------
inline float half_to_float_sw (uint16_t h) noexcept {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1Fu;
    uint32_t mantissa = h & 0x03FFu;
    uint32_t r;
    if (exponent == 0) {
        if (mantissa == 0) {
            r = sign;
        }
        else {
            exponent = 1;
            while (!(mantissa & 0x0400u)) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x03FFu;
            r = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
        }
    }
    else if (exponent == 31u) {
        r = sign | 0x7F800000u | (mantissa ? ((mantissa << 13) | 0x00400000u) : 0u); // sNaN -> qNaN like vcvtph2ps
    }
    else {
        r = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy (&f, &r, 4);
    return f;
}

// Round-to-nearest-even, handles denormals, overflow -> inf, NaN preserved.
inline uint16_t float_to_half_sw (float f) noexcept {
    uint32_t x;
    std::memcpy (&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t e8 = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (e8 == 0xFFu)                                                                 // inf / nan
        return (uint16_t) (sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u)); // keep payload, quiet bit like vcvtps2ph
    int32_t exp = (int32_t) e8 - 127 + 15;
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u); // overflow
    if (exp <= 0) {                                      // subnormal / zero
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        int shift = 14 - exp; // 14..24
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) ++half_m;
        return (uint16_t) (sign | half_m);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    uint32_t out = ((uint32_t) exp << 10) | half_m;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) ++out; // carries into exp naturally
    return (uint16_t) (sign | out);
}

// ---- runtime feature check ----------------------------------------------------
// True when the OS has enabled the given XSAVE state components (XCR0 mask: 0x6 = SSE+YMM, 0xE6 = +ZMM/opmask).
// cpuid alone only says the CPU *has* AVX; without OSXSAVE + XGETBV a YMM instruction can fault. GCC/Clang's
// __builtin_cpu_supports already performs this check, so only the MSVC path needs it.
inline bool os_state_enabled (unsigned long long mask) {
#if NF_F16C_X86 && defined(_MSC_VER)
    int info[4];
    __cpuid (info, 1);
    if (!(info[2] & (1 << 27))) return false; // OSXSAVE
    return (_xgetbv (0) & mask) == mask;
#else
    (void) mask;
    return true;
#endif
}

inline bool has_f16c () {
#if NF_F16C_X86
    static const bool v = [] {
        if (const char* e = std::getenv ("NF_F16C"))
            if (!std::strcmp (e, "off")) return false; // force the software path (tests)
#  if defined(_MSC_VER)
        int info[4];
        __cpuid (info, 1);
        return (info[2] & (1 << 29)) != 0 && (info[2] & (1 << 28)) != 0 && os_state_enabled (0x6); // F16C + AVX + OS YMM
#  else
        return __builtin_cpu_supports ("f16c") && __builtin_cpu_supports ("avx");
#  endif
    }();
    return v;
#else
    return false;
#endif
}

#if NF_F16C_X86
NF_F16C_TARGET
inline void convert_f16_to_f32_f16c (const uint16_t* src, float* dst, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps (dst + i,
                          _mm256_cvtph_ps (_mm_loadu_si128 (reinterpret_cast<const __m128i*> (src + i))));
    for (; i < n; ++i) dst[i] = half_to_float_sw (src[i]);
}
NF_F16C_TARGET
inline void convert_f32_to_f16_f16c (const float* src, uint16_t* dst, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128 (reinterpret_cast<__m128i*> (dst + i),
                          _mm256_cvtps_ph (_mm256_loadu_ps (src + i), _MM_FROUND_TO_NEAREST_INT) /* imm8 must be 0..7 (MSVC C4556) */);
    for (; i < n; ++i) dst[i] = float_to_half_sw (src[i]);
}
#endif

inline void convert_f16_to_f32 (const uint16_t* src, float* dst, int64_t n) {
#if NF_F16C_X86
    if (has_f16c ()) {
        convert_f16_to_f32_f16c (src, dst, n);
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = half_to_float_sw (src[i]);
}

inline void convert_f32_to_f16 (const float* src, uint16_t* dst, int64_t n) {
#if NF_F16C_X86
    if (has_f16c ()) {
        convert_f32_to_f16_f16c (src, dst, n);
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = float_to_half_sw (src[i]);
}

} // namespace simd
} // namespace nf

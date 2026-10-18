// =============================================================================
// quant_gemm_kernels.inc — fused dequant GEMV / GEMM kernels, one ISA per inclusion.
// Included twice by quant_gemm.hpp. Parameterised by:
//     NF_QK_NS      namespace to emit into            (qk2 = AVX2+FMA+F16C, qk1 = AVX1+F16C)
//     NF_QK_ATTR    function target attribute
//     NF_QK_AVX2    1 -> 256-bit integer ops, vpermps, FMA   0 -> Ivy Bridge style (see below)
//
// AVX1 / Ivy Bridge differences (no AVX2, no FMA):
//   * integer work is 128-bit SSE (pmovsxbd / pshufb / punpck are SSE4.1 / SSSE3);
//     two 128-bit halves are joined into a ymm for the f32 math
//   * nf4 table lookup uses four pshufb byte-plane shuffles (the float table split into its
//     4 byte planes) + unpacks instead of vpermps (AVX2)
//   * a*b+c is mul + add (no vfmadd)
// =============================================================================
namespace NF_QK_NS {

#if NF_QK_AVX2
#  define NF_QK_FMA(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#  define NF_QK_FMA(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#endif

NF_QK_ATTR NF_QK_INLINE float hsum256(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(h);
}

// 8 signed bytes (low 8 bytes of v) -> 8 floats
NF_QK_ATTR NF_QK_INLINE __m256 i8x8_to_ps(__m128i v) {
#if NF_QK_AVX2
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
#else
    const __m128 lo = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v));
    const __m128 hi = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v, 4)));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
#endif
}

// 8 signed bytes -> 8 x 32-bit lanes, returned as float bit patterns (for sign-mask work only)
NF_QK_ATTR NF_QK_INLINE __m256 i8x8_to_bits(__m128i v) {
#if NF_QK_AVX2
    return _mm256_castsi256_ps(_mm256_cvtepi8_epi32(v));
#else
    const __m128 lo = _mm_castsi128_ps(_mm_cvtepi8_epi32(v));
    const __m128 hi = _mm_castsi128_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v, 4)));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
#endif
}

#if NF_QK_AVX2
// 8 nibble indices (0..15, low 8 bytes of idx8) -> 8 NormalFloat4 values (two vpermps + blend)
NF_QK_ATTR NF_QK_INLINE __m256 nf4_lut(__m128i idx8) {
    const __m256 tlo = _mm256_loadu_ps(quant::nf4_table());
    const __m256 thi = _mm256_loadu_ps(quant::nf4_table() + 8);
    const __m256i idx = _mm256_cvtepu8_epi32(idx8);
    const __m256 a = _mm256_permutevar8x32_ps(tlo, idx);
    const __m256 b = _mm256_permutevar8x32_ps(thi, idx);
    return _mm256_blendv_ps(a, b, _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx, _mm256_set1_epi32(7))));
}
#else
// AVX1: 16 nibble indices -> 16 exact NormalFloat4 floats (wa = elements 0..7, wb = 8..15).
// The 16-entry float table is split into four 16-entry BYTE planes (byte 0..3 of each
// float); four pshufb fetch one byte of every element, and unpack steps re-interleave the
// bytes into 32-bit lanes. ~12 SSE ops per 16 elements, vs ~40 for vpermilps + blends.
NF_QK_ATTR NF_QK_INLINE void nf4_planes16(__m128i idx, __m256& wa, __m256& wb) {
    const uint8_t (*P)[16] = qkc::nf4_planes();
    const __m128i b0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(P[0])), idx);
    const __m128i b1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(P[1])), idx);
    const __m128i b2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(P[2])), idx);
    const __m128i b3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(P[3])), idx);
    const __m128i l01 = _mm_unpacklo_epi8(b0, b1), h01 = _mm_unpackhi_epi8(b0, b1);   // 16-bit: (b1<<8)|b0
    const __m128i l23 = _mm_unpacklo_epi8(b2, b3), h23 = _mm_unpackhi_epi8(b2, b3);   // 16-bit: (b3<<8)|b2
    const __m128 f0 = _mm_castsi128_ps(_mm_unpacklo_epi16(l01, l23));                 // elements 0..3
    const __m128 f1 = _mm_castsi128_ps(_mm_unpackhi_epi16(l01, l23));                 // 4..7
    const __m128 f2 = _mm_castsi128_ps(_mm_unpacklo_epi16(h01, h23));                 // 8..11
    const __m128 f3 = _mm_castsi128_ps(_mm_unpackhi_epi16(h01, h23));                 // 12..15
    wa = _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1);
    wb = _mm256_insertf128_ps(_mm256_castps128_ps256(f2), f3, 1);
}
#endif

// Decode 32 consecutive elements (one chunk) to 4 x 8 floats, in element order.
// `p` points at the chunk's first code byte (16 bytes for 4-bit, 32 for 8-bit).
// SZ: materialise the sign of zero (FP4 code 8 -> -0.0). Only the dequantiser needs it: in a dot product a
// -0 weight contributes +-0, which cannot change a non-zero sum, so the fused GEMV/GEMM kernels skip it.
template <uint8_t DT, bool SZ = false>
NF_QK_ATTR NF_QK_INLINE void decode32(const uint8_t* p, __m256 (&w)[4]) {
    if constexpr (DT == NFW_DTYPE_INT8) {
        for (int j = 0; j < 4; ++j)
            w[j] = i8x8_to_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8 * j)));
    } else if constexpr (DT == NFW_DTYPE_FP8_E5M2) {
        const __m128i z = _mm_setzero_si128();
        for (int j = 0; j < 4; ++j) {
            __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8 * j));
            w[j] = _mm256_cvtph_ps(_mm_unpacklo_epi8(z, b));            // 16-bit lane = byte << 8
        }
    } else if constexpr (DT == NFW_DTYPE_FP8_E4M3) {
        const __m128i m7 = _mm_set1_epi16(0x7F), s8 = _mm_set1_epi16(0x80);
        const __m128i b7 = _mm_set1_epi8(0x7F);                          // chunk-level check: any 0x7F / 0xFF code?
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
        const bool has_nan = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(r0, b7), b7),
                                                            _mm_cmpeq_epi8(_mm_and_si128(r1, b7), b7))) != 0;
        for (int j = 0; j < 4; ++j) {
            __m128i e = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8 * j)));
            __m128i h = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(e, m7), 7),
                                     _mm_slli_epi16(_mm_and_si128(e, s8), 8));
            if (NF_QK_UNLIKELY(has_nan))
                h = _mm_or_si128(h, _mm_and_si128(_mm_cmpeq_epi16(_mm_and_si128(e, m7), m7),
                                                  _mm_set1_epi16(0x7E00)));   // 0x7F/0xFF -> f16 NaN (spec: NaN)
            w[j] = _mm256_cvtph_ps(h);                                  // value * 2^-8
        }
    } else {                                                            // 4-bit formats
        const __m128i v  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i mk = _mm_set1_epi8(0x0F);
        const __m128i lo = _mm_and_si128(v, mk);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mk);
        __m128i e0 = _mm_unpacklo_epi8(lo, hi);                         // elements 0..15
        __m128i e1 = _mm_unpackhi_epi8(lo, hi);                         // elements 16..31
        __m128i sg0 = _mm_setzero_si128(), sg1 = _mm_setzero_si128();   // FP4: 0x80 per negative element
        if constexpr (DT == NFW_DTYPE_INT4) {
            const __m128i eight = _mm_set1_epi8(8);
            e0 = _mm_sub_epi8(e0, eight); e1 = _mm_sub_epi8(e1, eight);
        } else if constexpr (DT == NFW_DTYPE_FP4_E2M1) {
            if constexpr (SZ) {
                const __m128i tbl = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12);   // magnitude x2
                const __m128i b3 = _mm_set1_epi8(8);
                sg0 = _mm_slli_epi16(_mm_and_si128(e0, b3), 4); sg1 = _mm_slli_epi16(_mm_and_si128(e1, b3), 4);
                e0 = _mm_shuffle_epi8(tbl, e0); e1 = _mm_shuffle_epi8(tbl, e1);
            } else {
                const __m128i tbl = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
                e0 = _mm_shuffle_epi8(tbl, e0); e1 = _mm_shuffle_epi8(tbl, e1);
            }
        }
        if constexpr (DT == NFW_DTYPE_NF4) {
#if NF_QK_AVX2
            w[0] = nf4_lut(e0); w[1] = nf4_lut(_mm_srli_si128(e0, 8));
            w[2] = nf4_lut(e1); w[3] = nf4_lut(_mm_srli_si128(e1, 8));
#else
            nf4_planes16(e0, w[0], w[1]);
            nf4_planes16(e1, w[2], w[3]);
#endif
        } else {
            w[0] = i8x8_to_ps(e0); w[1] = i8x8_to_ps(_mm_srli_si128(e0, 8));
            w[2] = i8x8_to_ps(e1); w[3] = i8x8_to_ps(_mm_srli_si128(e1, 8));
            if constexpr (DT == NFW_DTYPE_FP4_E2M1 && SZ) {            // sign applied as a bit-OR: code 8 -> -0.0
                const __m256 sb = _mm256_set1_ps(-0.0f);
                w[0] = _mm256_or_ps(w[0], _mm256_and_ps(i8x8_to_bits(sg0), sb));
                w[1] = _mm256_or_ps(w[1], _mm256_and_ps(i8x8_to_bits(_mm_srli_si128(sg0, 8)), sb));
                w[2] = _mm256_or_ps(w[2], _mm256_and_ps(i8x8_to_bits(sg1), sb));
                w[3] = _mm256_or_ps(w[3], _mm256_and_ps(i8x8_to_bits(_mm_srli_si128(sg1, 8)), sb));
            }
        }
    }
}

template <int SF>
NF_QK_ATTR NF_QK_INLINE __m256 load_scale(const uint16_t* s) {          // scale slot -> 8 identical f32 lanes
    if constexpr (SF == 1) return _mm256_castsi256_ps(_mm256_set1_epi32((int)((uint32_t)*s << 16)));   // pow2
    else                   return _mm256_cvtph_ps(_mm_set1_epi16((short)*s));                           // f16
}

// ---------------------------------------------------------------------------
// GEMV: R rows of W against one x.   y[r] += alpha * dot(W[r], x)
// ---------------------------------------------------------------------------
template <uint8_t DT, int SF, int R>
NF_QK_ATTR inline void gemv_rows(const float* __restrict x, const uint8_t* codes, const uint16_t* scales,
                                 float* __restrict y, int K, int G, int64_t rb, int64_t nb, float alpha)
{
    constexpr int CB = qkc::is4<DT>() ? 16 : 32;            // code bytes per 32-element chunk
    const int Kf = K & ~31, gch = G / 32;
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    const uint8_t* cr[R]; const uint16_t* sr[R];
    for (int r = 0; r < R; ++r) { cr[r] = codes + r * rb; sr[r] = scales + r * nb; }

    int bi = 0, cc = 0;
    for (int k = 0, off = 0; k < Kf; k += 32, off += CB) {
        const __m256 x0 = _mm256_loadu_ps(x + k),      x1 = _mm256_loadu_ps(x + k + 8);
        const __m256 x2 = _mm256_loadu_ps(x + k + 16), x3 = _mm256_loadu_ps(x + k + 24);
        if ((k & 127) == 0)                                  // light software prefetch, one stream per row
            for (int r = 0; r < R; ++r) _mm_prefetch(reinterpret_cast<const char*>(cr[r] + off + 1024), _MM_HINT_T0);
        for (int r = 0; r < R; ++r) {
            __m256 w[4];
            decode32<DT>(cr[r] + off, w);
            __m256 b = _mm256_mul_ps(x0, w[0]);
            b = NF_QK_FMA(x1, w[1], b);
            b = NF_QK_FMA(x2, w[2], b);
            b = NF_QK_FMA(x3, w[3], b);
            acc[r] = NF_QK_FMA(b, load_scale<SF>(sr[r] + bi), acc[r]);
        }
        if (++cc == gch) { cc = 0; ++bi; }
    }
    for (int r = 0; r < R; ++r) {
        float s = hsum256(acc[r]) * qkc::prescale<DT>();
        for (int k = Kf; k < K; ++k)                         // scalar tail (K % 32 elements)
            s += x[k] * qkc::elem_unscaled<DT>(cr[r], k) * qkc::sf32<SF>(sr[r][k / G]);
        y[r] += alpha * s;
    }
}

// ---------------------------------------------------------------------------
// General group sizes (G % 8 == 0 but G % 32 != 0, e.g. 16 / 48): the scale can change every 8
// elements, so it is applied per 8-lane vector.  One row x one x-vector; used by gemv_t and,
// per input row, by gemm_smallm.  Slower than the G % 32 == 0 kernels (extra scale load + mul per 8).
// ---------------------------------------------------------------------------
template <uint8_t DT, int SF>
NF_QK_NOINLINE NF_QK_ATTR void gemv_row_gen(const float* __restrict x, const uint8_t* c, const uint16_t* s,
                                    float* __restrict y, int K, int G, float alpha)
{
    constexpr int CB = qkc::is4<DT>() ? 16 : 32;
    const int Kf = K & ~31;
    __m256 acc = _mm256_setzero_ps();
    for (int k = 0, off = 0; k < Kf; k += 32, off += CB) {
        __m256 w[4]; decode32<DT>(c + off, w);
        for (int j = 0; j < 4; ++j)
            acc = NF_QK_FMA(_mm256_mul_ps(_mm256_loadu_ps(x + k + 8 * j), w[j]), load_scale<SF>(s + (k + 8 * j) / G), acc);
    }
    float r = hsum256(acc) * qkc::prescale<DT>();
    for (int k = Kf; k < K; ++k) r += x[k] * qkc::elem_unscaled<DT>(c, k) * qkc::sf32<SF>(s[k / G]);
    *y += alpha * r;
}

template <uint8_t DT, int SF>
NF_QK_ATTR inline void gemv_t(const float* x, const uint8_t* codes, const uint16_t* scales,
                              float* y, int K, int N, int G, float alpha)
{
    const int64_t rb = quant::row_bytes(DT, K), nb = quant::blocks_per_row(K, G);
    int n = 0;
    for (; n + 4 <= N; n += 4)
        gemv_rows<DT, SF, 4>(x, codes + n * rb, scales + n * nb, y + n, K, G, rb, nb, alpha);
    for (; n < N; ++n)
        gemv_rows<DT, SF, 1>(x, codes + n * rb, scales + n * nb, y + n, K, G, rb, nb, alpha);
}

// ---------------------------------------------------------------------------
// Small-M GEMM tile: RN rows of W x MB rows of A.  Each decoded 32-chunk of W is
// reused by all MB inputs, so decode cost is amortised over the batch.
// ---------------------------------------------------------------------------
template <uint8_t DT, int SF, int RN, int MB>
NF_QK_ATTR inline void gemm_tile(const float* __restrict A, int lda, const uint8_t* codes, const uint16_t* scales,
                                 float* __restrict C, int ldc, int K, int G, int64_t rb, int64_t nb, float alpha)
{
    constexpr int CB = qkc::is4<DT>() ? 16 : 32;
    const int Kf = K & ~31, gch = G / 32;
    __m256 acc[RN][MB];
    for (int r = 0; r < RN; ++r) for (int m = 0; m < MB; ++m) acc[r][m] = _mm256_setzero_ps();

    int bi = 0, cc = 0;
    for (int k = 0, off = 0; k < Kf; k += 32, off += CB) {
        __m256 w[RN][4], sc[RN];
        for (int r = 0; r < RN; ++r) {
            decode32<DT>(codes + r * rb + off, w[r]);
            sc[r] = load_scale<SF>(scales + r * nb + bi);
        }
        for (int m = 0; m < MB; ++m) {
            const float* a = A + (int64_t)m * lda + k;
            const __m256 x0 = _mm256_loadu_ps(a),      x1 = _mm256_loadu_ps(a + 8);
            const __m256 x2 = _mm256_loadu_ps(a + 16), x3 = _mm256_loadu_ps(a + 24);
            for (int r = 0; r < RN; ++r) {
                __m256 b = _mm256_mul_ps(x0, w[r][0]);
                b = NF_QK_FMA(x1, w[r][1], b);
                b = NF_QK_FMA(x2, w[r][2], b);
                b = NF_QK_FMA(x3, w[r][3], b);
                acc[r][m] = NF_QK_FMA(b, sc[r], acc[r][m]);
            }
        }
        if (++cc == gch) { cc = 0; ++bi; }
    }
    for (int r = 0; r < RN; ++r)
        for (int m = 0; m < MB; ++m) {
            float s = hsum256(acc[r][m]) * qkc::prescale<DT>();
            const float* a = A + (int64_t)m * lda;
            for (int k = Kf; k < K; ++k)
                s += a[k] * qkc::elem_unscaled<DT>(codes + r * rb, k) * qkc::sf32<SF>(scales[r * nb + k / G]);
            C[(int64_t)m * ldc + r] += alpha * s;
        }
}

template <uint8_t DT, int SF, int RN>
NF_QK_ATTR inline void gemm_rows(const float* A, int lda, const uint8_t* codes, const uint16_t* scales,
                                 float* C, int ldc, int M, int K, int G, int64_t rb, int64_t nb, float alpha)
{
    int m = 0;
    for (; m + 4 <= M; m += 4) gemm_tile<DT, SF, RN, 4>(A + (int64_t)m * lda, lda, codes, scales, C + (int64_t)m * ldc, ldc, K, G, rb, nb, alpha);
    switch (M - m) {
        case 3: gemm_tile<DT, SF, RN, 3>(A + (int64_t)m * lda, lda, codes, scales, C + (int64_t)m * ldc, ldc, K, G, rb, nb, alpha); break;
        case 2: gemm_tile<DT, SF, RN, 2>(A + (int64_t)m * lda, lda, codes, scales, C + (int64_t)m * ldc, ldc, K, G, rb, nb, alpha); break;
        case 1: gemm_tile<DT, SF, RN, 1>(A + (int64_t)m * lda, lda, codes, scales, C + (int64_t)m * ldc, ldc, K, G, rb, nb, alpha); break;
        default: break;
    }
}

template <uint8_t DT, int SF>
NF_QK_ATTR inline void gemm_smallm(const float* A, int lda, const uint8_t* codes, const uint16_t* scales,
                                   float* C, int ldc, int M, int K, int N, int G, float alpha)
{
    const int64_t rb = quant::row_bytes(DT, K), nb = quant::blocks_per_row(K, G);
    int n = 0;
    for (; n + 2 <= N; n += 2) gemm_rows<DT, SF, 2>(A, lda, codes + n * rb, scales + n * nb, C + n, ldc, M, K, G, rb, nb, alpha);
    for (; n < N; ++n)         gemm_rows<DT, SF, 1>(A, lda, codes + n * rb, scales + n * nb, C + n, ldc, M, K, G, rb, nb, alpha);
}

// ---------------------------------------------------------------------------
// Vectorised row dequantiser (feeds the f32 blocked GEMM for large M).
// ---------------------------------------------------------------------------
template <uint8_t DT, int SF>
NF_QK_ATTR inline void dequant_row_t(const uint8_t* c, const uint16_t* s, int K, int G, float* out)
{
    constexpr int CB = qkc::is4<DT>() ? 16 : 32;
    const int Kf = K & ~31, gch = G / 32;
    int bi = 0, cc = 0;
    for (int k = 0, off = 0; k < Kf; k += 32, off += CB) {
        __m256 w[4]; decode32<DT, true>(c + off, w);
        const __m256 sc = _mm256_mul_ps(load_scale<SF>(s + bi), _mm256_set1_ps(qkc::prescale<DT>()));
        for (int j = 0; j < 4; ++j) _mm256_storeu_ps(out + k + 8 * j, _mm256_mul_ps(w[j], sc));
        if (++cc == gch) { cc = 0; ++bi; }
    }
    for (int k = Kf; k < K; ++k) out[k] = qkc::elem_unscaled<DT>(c, k) * qkc::sf32<SF>(s[k / G]);
}

// Entry points for G % 32 != 0 (kept separate so the G % 32 == 0 kernels' code generation is untouched).
template <uint8_t DT, int SF>
NF_QK_NOINLINE NF_QK_ATTR void gemv_t_gen(const float* x, const uint8_t* codes, const uint16_t* scales,
                                                     float* y, int K, int N, int G, float alpha)
{
    const int64_t rb = quant::row_bytes(DT, K), nb = quant::blocks_per_row(K, G);
    for (int n = 0; n < N; ++n) gemv_row_gen<DT, SF>(x, codes + n * rb, scales + n * nb, y + n, K, G, alpha);
}
template <uint8_t DT, int SF>
NF_QK_NOINLINE NF_QK_ATTR void gemm_smallm_gen(const float* A, int lda, const uint8_t* codes, const uint16_t* scales,
                                                          float* C, int ldc, int M, int K, int N, int G, float alpha)
{
    const int64_t rb = quant::row_bytes(DT, K), nb = quant::blocks_per_row(K, G);
    for (int n = 0; n < N; ++n) for (int m = 0; m < M; ++m)
        gemv_row_gen<DT, SF>(A + (int64_t)m * lda, codes + n * rb, scales + n * nb, C + (int64_t)m * ldc + n, K, G, alpha);
}
template <uint8_t DT, int SF>
NF_QK_NOINLINE NF_QK_ATTR void dequant_row_gen(const uint8_t* c, const uint16_t* s, int K, int G, float* out)
{
    constexpr int CB = qkc::is4<DT>() ? 16 : 32;
    const int Kf = K & ~31;
    for (int k = 0, off = 0; k < Kf; k += 32, off += CB) {
        __m256 w[4]; decode32<DT, true>(c + off, w);
        for (int j = 0; j < 4; ++j) {
            const __m256 sc = _mm256_mul_ps(load_scale<SF>(s + (k + 8 * j) / G), _mm256_set1_ps(qkc::prescale<DT>()));
            _mm256_storeu_ps(out + k + 8 * j, _mm256_mul_ps(w[j], sc));
        }
    }
    for (int k = Kf; k < K; ++k) out[k] = qkc::elem_unscaled<DT>(c, k) * qkc::sf32<SF>(s[k / G]);
}

#undef NF_QK_FMA
} // namespace NF_QK_NS

#pragma once
// =============================================================================
// NanoForge — OpenCL kernel sources
//
// NOTE: kernel sources below are stored as XOR-"obfuscated" byte arrays and
// decoded at runtime. This is NOT encryption and provides no real
// protection — it's a single-byte XOR with a hardcoded key, and the
// plaintext (*_SOURCE_PLAIN below) is compiled into the same binary right
// next to the "encrypted" arrays, so anyone with the binary already has the
// plaintext with zero effort. Treat this purely as light obfuscation against
// a casual `strings` scan, not as a security boundary for the kernel source.
//
// Kernel inventory (mirrors ops.hpp's CPU surface — see backend.hpp's
// dispatch_* methods for what actually wires each of these up):
//   gemv_t                 — M == 1 decode GEMV for transB weights; 4 rows per
//                            work-group, float4 loads, 3-deep register
//                            load pipeline (see GEMV_SOURCE_PLAIN).
//   gemm                   — tiled + register-blocked (4x4/thread) GEMM,
//                            triple-buffered local-memory K-loop,
//                            C = alpha*op(A)*op(B) + beta*C, with optional
//                            transposed A/B selected via compile-time
//                            defines (-DTRANSPOSE_A=1 / -DTRANSPOSE_B=1) so
//                            the hot inner loop has no per-element branch on
//                            tA/tB. KernelManager builds (and caches) up to
//                            four program variants (NN/NT/TN/TT) lazily,
//                            only the ones actually requested.
//   softmax_inplace        — unchanged algorithm (block-parallel max/sum
//                            reduction), still correct and reasonably fast.
//   scaled_dot_attention   — legacy: QK^T-only kernel (scores out), kept for
//                            ABI/back-compat since KernelManager exposed it
//                            before. Superseded by flash_attention below for
//                            the actual dispatch path.
//   flash_attention        — fused QK^T + online-softmax + weighted-V
//                            kernel, one work-group per (head, query row);
//                            Q cached in local memory, softmax state and
//                            output accumulator in registers, fully masked
//                            causal KV tiles skipped, next K/V tiles
//                            prefetched 1-2 tiles ahead;
//                            avoids materialising the full [T, ctx_len]
//                            score matrix in global memory the way
//                            sdp_attention's gemm->softmax->gemm CPU path
//                            does.
//   layer_norm             — one work-group per row, block reduction for
//                            mean/var (matches ops::layer_norm semantics).
//   gelu_inplace           — tanh-approximation GELU, matches
//                            ops::gelu_inplace's constants exactly.
//   add_inplace            — simple elementwise a[i] += b[i].
// =============================================================================

#include <array>
#include <cstddef>
#include <string>

namespace nf {
namespace backend {
namespace opencl {

static constexpr unsigned char XOR_KEY = 0xA5u;

constexpr unsigned char xor_char(unsigned char value) {
    return static_cast<unsigned char>(value ^ XOR_KEY);
}

template <size_t N>
inline std::array<unsigned char, N> xor_encrypt(const char (&text)[N]) {
    std::array<unsigned char, N> result{};
    for (size_t i = 0; i < N; ++i) {
        result[i] = xor_char(static_cast<unsigned char>(text[i]));
    }
    return result;
}

template <size_t N>
inline std::string decrypt_kernel(const std::array<unsigned char, N>& data) {
    std::string out;
    out.reserve(N - 1);
    for (size_t i = 0; i < N - 1; ++i) {
        out.push_back(static_cast<char>(xor_char(data[i])));
    }
    return out;
}

// -----------------------------------------------------------------------
// GEMM — 32x32 output tile per work-group, 8x8 threads, each thread
// computes a 4x4 register-blocked sub-tile. TRANSPOSE_A / TRANSPOSE_B are
// set via build options rather than kernel args, so the inner product loop
// has no per-iteration branch.
//
// TRIPLE-BUFFERED K-loop (GEMM_NBUF, default 3; KernelManager drops to 2
// when the device has too little local memory):
//   * `GEMM_NBUF` ring slots of tile_a / tile_b live in local memory.
//   * While tile t is being multiplied (slot t % NBUF), tile t+NBUF-1 is
//     already in flight: its global loads are issued into registers BEFORE
//     the FMAs of tile t and only written into the ring slot AFTER them,
//     so global latency is hidden behind compute for NBUF-1 tiles.
//   * One barrier per K-tile instead of two. The slot being refilled is the
//     one consumed in iteration t-1, which every thread finished before the
//     previous barrier, so no second barrier is needed.
//   * Tile loads use a flat thread->element mapping chosen per transpose
//     variant so consecutive threads read consecutive global addresses
//     (coalesced), and local stores are bank-conflict free (row stride 33).
// Semantics match ops::gemm: C = alpha * op(A) * op(B) + beta * C, where
// op(A) is A^T when TRANSPOSE_A is defined (A stored [K, M], row-major),
// and likewise op(B) is B^T when TRANSPOSE_B is defined (B stored [N, K]).
// beta == 0 never reads C (so uninitialised/NaN C is safe).
// -----------------------------------------------------------------------
static constexpr char GEMM_SOURCE_PLAIN[] =
    "#ifndef TRANSPOSE_A\n"
    "#define TRANSPOSE_A 0\n"
    "#endif\n"
    "#ifndef TRANSPOSE_B\n"
    "#define TRANSPOSE_B 0\n"
    "#endif\n"
    "#ifndef GEMM_NBUF\n"
    "#define GEMM_NBUF 3\n"
    "#endif\n"
    "#define TS 32\n"
    "#define WPT 4\n"
    "#define RTS (TS / WPT)\n"
    "#define NTHR (RTS * RTS)\n"
    "#define LPT ((TS * TS) / NTHR)\n"
    "#define LDS (TS + 1)\n"
    "#define PD (GEMM_NBUF - 1)\n"
    "#if TRANSPOSE_A\n"
    "#define A_R(i) ((i) & (TS - 1))\n"
    "#define A_C(i) ((i) >> 5)\n"
    "#else\n"
    "#define A_R(i) ((i) >> 5)\n"
    "#define A_C(i) ((i) & (TS - 1))\n"
    "#endif\n"
    "#if TRANSPOSE_B\n"
    "#define B_K(i) ((i) & (TS - 1))\n"
    "#define B_N(i) ((i) >> 5)\n"
    "#else\n"
    "#define B_K(i) ((i) >> 5)\n"
    "#define B_N(i) ((i) & (TS - 1))\n"
    "#endif\n"
    "inline void gemm_load_regs(const int tile_off, const int M, const int N, const int K,\n"
    "                           const int group_row, const int group_col, const int tid,\n"
    "                           __global const float* A, __global const float* B,\n"
    "                           float* ra, float* rb) {\n"
    "    for (int e = 0; e < LPT; ++e) {\n"
    "        const int idx = tid + e * NTHR;\n"
    "        const int gr = group_row + A_R(idx);\n"
    "        const int ak = tile_off + A_C(idx);\n"
    "#if TRANSPOSE_A\n"
    "        ra[e] = (gr < M && ak < K) ? A[ak * M + gr] : 0.0f;\n"
    "#else\n"
    "        ra[e] = (gr < M && ak < K) ? A[gr * K + ak] : 0.0f;\n"
    "#endif\n"
    "        const int bk = tile_off + B_K(idx);\n"
    "        const int gc = group_col + B_N(idx);\n"
    "#if TRANSPOSE_B\n"
    "        rb[e] = (gc < N && bk < K) ? B[gc * K + bk] : 0.0f;\n"
    "#else\n"
    "        rb[e] = (gc < N && bk < K) ? B[bk * N + gc] : 0.0f;\n"
    "#endif\n"
    "    }\n"
    "}\n"
    "__kernel __attribute__((reqd_work_group_size(RTS, RTS, 1))) void gemm(\n"
    "    const int M, const int N, const int K,\n"
    "    const float alpha, const float beta,\n"
    "    __global const float* A, __global const float* B, __global float* C) {\n"
    "    __local float tile_a[GEMM_NBUF][TS][LDS];\n"
    "    __local float tile_b[GEMM_NBUF][TS][LDS];\n"
    "    const int lcol = get_local_id(0);\n"
    "    const int lrow = get_local_id(1);\n"
    "    const int tid = lrow * RTS + lcol;\n"
    "    const int group_row = get_group_id(0) * TS;\n"
    "    const int group_col = get_group_id(1) * TS;\n"
    "    float acc[WPT][WPT];\n"
    "    for (int i = 0; i < WPT; ++i)\n"
    "        for (int j = 0; j < WPT; ++j)\n"
    "            acc[i][j] = 0.0f;\n"
    "    float ra[LPT];\n"
    "    float rb[LPT];\n"
    "    const int tiles = (K + TS - 1) / TS;\n"
    "    for (int p = 0; p < PD; ++p) {\n"
    "        if (p < tiles) {\n"
    "            gemm_load_regs(p * TS, M, N, K, group_row, group_col, tid, A, B, ra, rb);\n"
    "            for (int e = 0; e < LPT; ++e) {\n"
    "                const int idx = tid + e * NTHR;\n"
    "                tile_a[p][A_R(idx)][A_C(idx)] = ra[e];\n"
    "                tile_b[p][B_K(idx)][B_N(idx)] = rb[e];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    int cur = 0;\n"
    "    int nxt = PD;\n"
    "    for (int t = 0; t < tiles; ++t) {\n"
    "        const int tile_off = t * TS;\n"
    "        const bool have_next = (t + PD) < tiles;\n"
    "        if (have_next)\n"
    "            gemm_load_regs((t + PD) * TS, M, N, K, group_row, group_col, tid, A, B, ra, rb);\n"
    "        const int limit = min(TS, K - tile_off);\n"
    "        for (int kk = 0; kk < limit; ++kk) {\n"
    "            float a_reg[WPT];\n"
    "            float b_reg[WPT];\n"
    "            for (int i = 0; i < WPT; ++i) a_reg[i] = tile_a[cur][lrow + i * RTS][kk];\n"
    "            for (int j = 0; j < WPT; ++j) b_reg[j] = tile_b[cur][kk][lcol + j * RTS];\n"
    "            for (int i = 0; i < WPT; ++i)\n"
    "                for (int j = 0; j < WPT; ++j)\n"
    "                    acc[i][j] += a_reg[i] * b_reg[j];\n"
    "        }\n"
    "        if (have_next) {\n"
    "            for (int e = 0; e < LPT; ++e) {\n"
    "                const int idx = tid + e * NTHR;\n"
    "                tile_a[nxt][A_R(idx)][A_C(idx)] = ra[e];\n"
    "                tile_b[nxt][B_K(idx)][B_N(idx)] = rb[e];\n"
    "            }\n"
    "        }\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        cur = (cur + 1 == GEMM_NBUF) ? 0 : cur + 1;\n"
    "        nxt = (nxt + 1 == GEMM_NBUF) ? 0 : nxt + 1;\n"
    "    }\n"
    "    for (int i = 0; i < WPT; ++i) {\n"
    "        const int row = group_row + lrow + i * RTS;\n"
    "        if (row >= M) continue;\n"
    "        for (int j = 0; j < WPT; ++j) {\n"
    "            const int col = group_col + lcol + j * RTS;\n"
    "            if (col >= N) continue;\n"
    "            const int idx = row * N + col;\n"
    "            C[idx] = (beta == 0.0f) ? alpha * acc[i][j] : alpha * acc[i][j] + beta * C[idx];\n"
    "        }\n"
    "    }\n"
    "}\n";

// -----------------------------------------------------------------------
// softmax_inplace — block-level max/sum reduction over a row, one
// 256-thread work-group per row (rid = get_group_id(0), NOT
// get_global_id(0) — the caller launches rows*256 total work-items so
// each work-group's 256 threads cooperatively reduce exactly one row;
// using get_global_id(0) here would make every thread think it owns a
// distinct row while still sharing one __local reduction buffer across
// the whole group, corrupting results / reading uninitialised __local
// memory whenever rows != 256).
// -----------------------------------------------------------------------
static constexpr char SOFTMAX_SOURCE_PLAIN[] =
    "__kernel __attribute__((reqd_work_group_size(256, 1, 1))) void softmax_inplace(\n"
    "    __global float* x,\n"
    "    const int rows,\n"
    "    const int cols) {\n"
    "    const int rid = get_group_id(0);\n"
    "    const int lid = get_local_id(0);\n"
    "    if (rid >= rows) return;\n"
    "    const int base = rid * cols;\n"
    "    __local float shared_max[256];\n"
    "    __local float shared_sum[256];\n"
    "    float max_val = -INFINITY;\n"
    "    for (int c = lid; c < cols; c += 256) {\n"
    "        const float v = x[base + c];\n"
    "        if (v > max_val) max_val = v;\n"
    "    }\n"
    "    shared_max[lid] = max_val;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (lid == 0) {\n"
    "        for (int i = 1; i < 256; ++i) {\n"
    "            if (shared_max[i] > max_val) max_val = shared_max[i];\n"
    "        }\n"
    "        shared_max[0] = max_val;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    max_val = shared_max[0];\n"
    "    float sum = 0.0f;\n"
    "    for (int c = lid; c < cols; c += 256) {\n"
    "        const float v = exp(x[base + c] - max_val);\n"
    "        x[base + c] = v;\n"
    "        sum += v;\n"
    "    }\n"
    "    shared_sum[lid] = sum;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (lid == 0) {\n"
    "        for (int i = 1; i < 256; ++i) sum += shared_sum[i];\n"
    "        shared_sum[0] = sum;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    sum = shared_sum[0];\n"
    "    for (int c = lid; c < cols; c += 256) {\n"
    "        x[base + c] = x[base + c] / sum;\n"
    "    }\n"
    "}\n";

// -----------------------------------------------------------------------
// scaled_dot_attention — legacy QK^T-only kernel, kept for source/ABI
// compatibility with anything referencing KernelManager::attention_kernel()
// pre-upgrade. Not used by the new dispatch_attention path (see
// flash_attention below), which fuses the softmax and the V matmul too.
// -----------------------------------------------------------------------
static constexpr char ATTENTION_SOURCE_PLAIN[] =
    "__kernel void scaled_dot_attention(\n"
    "    const int n_h,\n"
    "    const int T,\n"
    "    const int ctx_len,\n"
    "    const int d_h,\n"
    "    const float scale,\n"
    "    const int causal,\n"
    "    __global const float* Q,\n"
    "    __global const float* K,\n"
    "    __global const float* V,\n"
    "    __global float* scores) {\n"
    "    const int h = get_global_id(0);\n"
    "    const int qi = get_global_id(1);\n"
    "    if (h >= n_h || qi >= T) return;\n"
    "    const int qbase = h * T * d_h + qi * d_h;\n"
    "    const int kbase = h * ctx_len * d_h;\n"
    "    for (int ki = 0; ki < ctx_len; ++ki) {\n"
    "        float acc = 0.0f;\n"
    "        const int kval = kbase + ki * d_h;\n"
    "        int d = 0;\n"
    "        for (; d + 3 < d_h; d += 4) {\n"
    "            const float4 qv = vload4(0, &Q[qbase + d]);\n"
    "            const float4 kv = vload4(0, &K[kval + d]);\n"
    "            acc += dot(qv, kv);\n"
    "        }\n"
    "        for (; d < d_h; ++d) {\n"
    "            acc += Q[qbase + d] * K[kval + d];\n"
    "        }\n"
    "        if (causal && ki > qi + ctx_len - T) {\n"
    "            acc = -INFINITY;\n"
    "        }\n"
    "        scores[h * T * ctx_len + qi * ctx_len + ki] = acc * scale;\n"
    "    }\n"
    "}\n";

// -----------------------------------------------------------------------
// flash_attention — fused scaled-dot-product attention: one work-group
// per (head, query-row). Streams over K/V in tiles, maintaining an
// online (running) softmax max/sum so the full [T, ctx_len] score row is
// never materialised in global memory — only a d_h-sized accumulator per
// work-group lives in local memory. This mirrors ops::sdp_attention's
// math exactly (same scale, same causal-mask condition
// `ki > qi + ctx_len - T`) but fuses all three CPU-side steps
// (Q*K^T, softmax, scores*V) into a single kernel launch.
//
// Layout: Q is [n_h, T, d_h], K/V are [n_h, ctx_len, d_h], out is
// [n_h, T, d_h] — all row-major, matching how dispatch_attention lays out
// the per-head views it gets from ops::sdp_attention's batched path.
//
// Work-group size is (KV_TILE, 1, 1); each work-group cooperatively loads
// KV_TILE key/value rows at a time and every thread in the group
// accumulates the full output row redundantly (d_h is typically small —
// 64/128 — so this trades a little redundant compute for avoiding any
// cross-thread output reduction). d_h must be <= MAX_DH.
// -----------------------------------------------------------------------
static constexpr char FLASH_ATTENTION_SOURCE_PLAIN[] =
    "#define KV_TILE 64\n"
    "#define MAX_DH 256\n"
    "#define DH_PER_THR (MAX_DH / KV_TILE)\n"
    "__kernel __attribute__((reqd_work_group_size(KV_TILE, 1, 1))) void flash_attention(\n"
    "    const int n_h, const int T, const int ctx_len, const int d_h,\n"
    "    const float scale, const int causal,\n"
    "    __global const float* Q, __global const float* K, __global const float* V,\n"
    "    __global float* out) {\n"
    "    const int h  = get_group_id(0);\n"
    "    const int qi = get_group_id(1);\n"
    "    const int lid = get_local_id(0);\n"
    "    if (h >= n_h || qi >= T) return;\n"
    "    __local float q_s[MAX_DH];\n"
    "    __local float scores_tile[KV_TILE];\n"
    "    const int qbase = h * T * d_h + qi * d_h;\n"
    "    const int kvbase = h * ctx_len * d_h;\n"
    "    for (int d = lid; d < d_h; d += KV_TILE) q_s[d] = Q[qbase + d];\n"
    "    int last_k = ctx_len - 1;\n"
    "    if (causal) last_k = min(last_k, qi + ctx_len - T);\n"
    "    const int n_tiles = (last_k < 0) ? 0 : (last_k / KV_TILE + 1);\n"
    "    if (n_tiles > 1 && kvbase + (KV_TILE + lid) * d_h + d_h <= (h + 1) * ctx_len * d_h)\n"
    "        prefetch(&K[kvbase + (KV_TILE + lid) * d_h], d_h);\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    float acc[DH_PER_THR];\n"
    "    for (int e = 0; e < DH_PER_THR; ++e) acc[e] = 0.0f;\n"
    "    float run_max = -INFINITY;\n"
    "    float run_sum = 0.0f;\n"
    "    for (int t = 0; t < n_tiles; ++t) {\n"
    "        const int kv_off = t * KV_TILE;\n"
    "        const int ki = kv_off + lid;\n"
    "        if (t + 2 < n_tiles) {\n"
    "            const int pk = kv_off + 2 * KV_TILE + lid;\n"
    "            if (pk < ctx_len) prefetch(&K[kvbase + pk * d_h], d_h);\n"
    "        }\n"
    "        if (t + 1 < n_tiles) {\n"
    "            const int pv = kv_off + KV_TILE + lid;\n"
    "            if (pv < ctx_len) prefetch(&V[kvbase + pv * d_h], d_h);\n"
    "        }\n"
    "        float score = -INFINITY;\n"
    "        if (ki <= last_k) {\n"
    "            float s = 0.0f;\n"
    "            const int kval = kvbase + ki * d_h;\n"
    "            int d = 0;\n"
    "            for (; d + 3 < d_h; d += 4)\n"
    "                s += dot(vload4(0, &q_s[d]), vload4(0, &K[kval + d]));\n"
    "            for (; d < d_h; ++d) s += q_s[d] * K[kval + d];\n"
    "            score = s * scale;\n"
    "        }\n"
    "        scores_tile[lid] = score;\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        float tile_max = -INFINITY;\n"
    "        for (int j = 0; j < KV_TILE; ++j) tile_max = fmax(tile_max, scores_tile[j]);\n"
    "        const float new_max = fmax(run_max, tile_max);\n"
    "        const float corr = (run_max == -INFINITY) ? 0.0f : exp(run_max - new_max);\n"
    "        const float p = (score == -INFINITY) ? 0.0f : exp(score - new_max);\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        scores_tile[lid] = p;\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        float tile_sum = 0.0f;\n"
    "        for (int j = 0; j < KV_TILE; ++j) tile_sum += scores_tile[j];\n"
    "        const int jn = min(KV_TILE, ctx_len - kv_off);\n"
    "        float pv[DH_PER_THR];\n"
    "        for (int e = 0; e < DH_PER_THR; ++e) pv[e] = 0.0f;\n"
    "        for (int j = 0; j < jn; ++j) {\n"
    "            const float pj = scores_tile[j];\n"
    "            __global const float* vrow = &V[kvbase + (kv_off + j) * d_h];\n"
    "            #pragma unroll\n"
    "            for (int e = 0; e < DH_PER_THR; ++e) {\n"
    "                const int d = lid + e * KV_TILE;\n"
    "                if (d < d_h) pv[e] += pj * vrow[d];\n"
    "            }\n"
    "        }\n"
    "        for (int e = 0; e < DH_PER_THR; ++e) acc[e] = acc[e] * corr + pv[e];\n"
    "        run_sum = run_sum * corr + tile_sum;\n"
    "        run_max = new_max;\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    const float inv_sum = 1.0f / (run_sum + 1e-9f);\n"
    "    for (int e = 0; e < DH_PER_THR; ++e) {\n"
    "        const int d = lid + e * KV_TILE;\n"
    "        if (d < d_h) out[qbase + d] = acc[e] * inv_sum;\n"
    "    }\n"
    "}\n";

// -----------------------------------------------------------------------
// layer_norm — one work-group (256 threads) per row; block reduction for
// mean and variance. Matches ops::layer_norm exactly: mean over D, biased
// variance (/D, not /(D-1)), eps added before the sqrt.
// -----------------------------------------------------------------------
static constexpr char LAYER_NORM_SOURCE_PLAIN[] =
    "__kernel __attribute__((reqd_work_group_size(256, 1, 1))) void layer_norm(\n"
    "    __global const float* x,\n"
    "    __global const float* w,\n"
    "    __global const float* b,\n"
    "    __global float* out,\n"
    "    const int rows,\n"
    "    const int cols,\n"
    "    const float eps) {\n"
    "    const int rid = get_group_id(0);\n"
    "    const int lid = get_local_id(0);\n"
    "    if (rid >= rows) return;\n"
    "    const int base = rid * cols;\n"
    "    __local float red_buf[256];\n"
    "    float local_sum = 0.0f;\n"
    "    for (int c = lid; c < cols; c += 256) local_sum += x[base + c];\n"
    "    red_buf[lid] = local_sum;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int stride = 128; stride > 0; stride >>= 1) {\n"
    "        if (lid < stride) red_buf[lid] += red_buf[lid + stride];\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    const float mean = red_buf[0] / cols;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    float local_var = 0.0f;\n"
    "    for (int c = lid; c < cols; c += 256) {\n"
    "        const float diff = x[base + c] - mean;\n"
    "        local_var += diff * diff;\n"
    "    }\n"
    "    red_buf[lid] = local_var;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int stride = 128; stride > 0; stride >>= 1) {\n"
    "        if (lid < stride) red_buf[lid] += red_buf[lid + stride];\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    const float var = red_buf[0] / cols + eps;\n"
    "    const float inv_std = rsqrt(var);\n"
    "    for (int c = lid; c < cols; c += 256) {\n"
    "        out[base + c] = (x[base + c] - mean) * inv_std * w[c] + b[c];\n"
    "    }\n"
    "}\n";

// -----------------------------------------------------------------------
// gelu_inplace — tanh-approximation GELU, constants match ops::gelu_inplace
// bit-for-bit (sqrt(2/pi) and 0.044715f).
// -----------------------------------------------------------------------
static constexpr char GELU_SOURCE_PLAIN[] =
    "__kernel void gelu_inplace(__global float* x, const int n) {\n"
    "    const int i = get_global_id(0);\n"
    "    if (i >= n) return;\n"
    "    const float c1 = 0.7978845608028654f;\n"
    "    const float c2 = 0.044715f;\n"
    "    const float v = x[i];\n"
    "    const float inner = c1 * (v + c2 * v * v * v);\n"
    "    x[i] = 0.5f * v * (1.0f + tanh(inner));\n"
    "}\n";

// -----------------------------------------------------------------------
// add_inplace — dst[i] += src[i], matches ops::add_inplace.
// -----------------------------------------------------------------------
static constexpr char ADD_INPLACE_SOURCE_PLAIN[] =
    "__kernel void add_inplace(__global float* dst, __global const float* src, const int n) {\n"
    "    const int i = get_global_id(0);\n"
    "    if (i >= n) return;\n"
    "    dst[i] += src[i];\n"
    "}\n";

// -----------------------------------------------------------------------
// gemv_t — decode-shape (M == 1) matrix-vector product with the weight
// matrix in model layout (B stored [N, K], i.e. transB):
//     y[n] = alpha * dot(x, W[n, :]) + beta * y[n]
// The tiled gemm kernel wastes 31/32 of every output tile when M == 1, and
// decode is memory-bound anyway, so this kernel is built around keeping
// loads in flight: one 64-thread work-group owns GV_ROWS (4) output rows,
// x is loaded once per float4 and reused for all 4 rows, and each thread
// issues GV_DEPTH (3) float4 load groups back-to-back into registers
// BEFORE consuming any of them (triple-buffered in registers), so three
// memory transactions per row are always outstanding.
// -----------------------------------------------------------------------
static constexpr char GEMV_SOURCE_PLAIN[] =
    "#define GV_WG 64\n"
    "#define GV_ROWS 4\n"
    "#define GV_DEPTH 3\n"
    "__kernel __attribute__((reqd_work_group_size(GV_WG, 1, 1))) void gemv_t(\n"
    "    const int N, const int K, const float alpha, const float beta,\n"
    "    __global const float* x, __global const float* W, __global float* y) {\n"
    "    __local float red[GV_ROWS][GV_WG];\n"
    "    const int lid = get_local_id(0);\n"
    "    const int n0 = get_group_id(0) * GV_ROWS;\n"
    "    size_t rbase[GV_ROWS];\n"
    "    float acc[GV_ROWS];\n"
    "    for (int r = 0; r < GV_ROWS; ++r) {\n"
    "        rbase[r] = (size_t)min(n0 + r, N - 1) * (size_t)K;\n"
    "        acc[r] = 0.0f;\n"
    "    }\n"
    "    const int n4 = K >> 2;\n"
    "    for (int bi = lid; bi < n4; bi += GV_DEPTH * GV_WG) {\n"
    "        float4 xv[GV_DEPTH];\n"
    "        float4 wv[GV_DEPTH][GV_ROWS];\n"
    "        #pragma unroll\n"
    "        for (int s = 0; s < GV_DEPTH; ++s) {\n"
    "            const int i = bi + s * GV_WG;\n"
    "            if (i < n4) {\n"
    "                xv[s] = vload4(0, x + 4 * i);\n"
    "                #pragma unroll\n"
    "                for (int r = 0; r < GV_ROWS; ++r) wv[s][r] = vload4(0, W + rbase[r] + 4 * i);\n"
    "            } else {\n"
    "                xv[s] = (float4)(0.0f);\n"
    "                #pragma unroll\n"
    "                for (int r = 0; r < GV_ROWS; ++r) wv[s][r] = (float4)(0.0f);\n"
    "            }\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (int s = 0; s < GV_DEPTH; ++s)\n"
    "            #pragma unroll\n"
    "            for (int r = 0; r < GV_ROWS; ++r) acc[r] += dot(wv[s][r], xv[s]);\n"
    "    }\n"
    "    for (int k = (n4 << 2) + lid; k < K; k += GV_WG) {\n"
    "        const float xk = x[k];\n"
    "        for (int r = 0; r < GV_ROWS; ++r) acc[r] += xk * W[rbase[r] + k];\n"
    "    }\n"
    "    for (int r = 0; r < GV_ROWS; ++r) red[r][lid] = acc[r];\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int stride = GV_WG / 2; stride > 0; stride >>= 1) {\n"
    "        if (lid < stride)\n"
    "            for (int r = 0; r < GV_ROWS; ++r) red[r][lid] += red[r][lid + stride];\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    if (lid < GV_ROWS) {\n"
    "        const int n = n0 + lid;\n"
    "        if (n < N) y[n] = (beta == 0.0f) ? alpha * red[lid][0] : alpha * red[lid][0] + beta * y[n];\n"
    "    }\n"
    "}\n";

static const auto GEMM_SOURCE_ENC             = xor_encrypt(GEMM_SOURCE_PLAIN);
static const auto GEMV_SOURCE_ENC             = xor_encrypt(GEMV_SOURCE_PLAIN);
static const auto SOFTMAX_SOURCE_ENC          = xor_encrypt(SOFTMAX_SOURCE_PLAIN);
static const auto ATTENTION_SOURCE_ENC        = xor_encrypt(ATTENTION_SOURCE_PLAIN);
static const auto FLASH_ATTENTION_SOURCE_ENC  = xor_encrypt(FLASH_ATTENTION_SOURCE_PLAIN);
static const auto LAYER_NORM_SOURCE_ENC       = xor_encrypt(LAYER_NORM_SOURCE_PLAIN);
static const auto GELU_SOURCE_ENC             = xor_encrypt(GELU_SOURCE_PLAIN);
static const auto ADD_INPLACE_SOURCE_ENC      = xor_encrypt(ADD_INPLACE_SOURCE_PLAIN);

inline std::string gemm_kernel_source() {
    return decrypt_kernel(GEMM_SOURCE_ENC);
}

inline std::string gemv_kernel_source() {
    return decrypt_kernel(GEMV_SOURCE_ENC);
}

inline std::string softmax_kernel_source() {
    return decrypt_kernel(SOFTMAX_SOURCE_ENC);
}

inline std::string attention_kernel_source() {
    return decrypt_kernel(ATTENTION_SOURCE_ENC);
}

inline std::string flash_attention_kernel_source() {
    return decrypt_kernel(FLASH_ATTENTION_SOURCE_ENC);
}

inline std::string layer_norm_kernel_source() {
    return decrypt_kernel(LAYER_NORM_SOURCE_ENC);
}

inline std::string gelu_kernel_source() {
    return decrypt_kernel(GELU_SOURCE_ENC);
}

inline std::string add_inplace_kernel_source() {
    return decrypt_kernel(ADD_INPLACE_SOURCE_ENC);
}

inline std::string combined_kernel_source() {
    return gemm_kernel_source()
        + "\n"
        + gemv_kernel_source()
        + "\n"
        + softmax_kernel_source()
        + "\n"
        + attention_kernel_source()
        + "\n"
        + flash_attention_kernel_source()
        + "\n"
        + layer_norm_kernel_source()
        + "\n"
        + gelu_kernel_source()
        + "\n"
        + add_inplace_kernel_source();
}

} // namespace opencl
} // namespace backend
} // namespace nf

// Opt-in OpenCL GEMM for the engine's weight layout: C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C   (A, B row-major).
// Why it exists: the generic tiled kernel (opencl_kernels.hpp) measured ~9 GFLOP/s on a UHD 620 for M = 2..64 (about 450 ms for M<=32 and
// 930 ms for M=64 at N=K=4096), independent of M within a 32-row tile. The cause was NOT profiled; this kernel is a plain register-blocked
// design with no helper function taking private-array pointers. It has been checked for correctness on a CPU OpenCL device only. Its speed on
// a GPU it measured 37x faster than the tiled kernel (UHD 620, M=2..64); it is the default, NF_GPU_GEMM=old disables it.
#pragma once
#include <string>
namespace nf {
namespace backend {
namespace opencl {
// Build options: -DBM=32|64 -DBN=64. 16x16 work-items, each computes (BM/16) x (BN/16) outputs. BK = 16.
static constexpr char GEMM_NT_SOURCE[] =
    "#define BK 16\n"
    "#define TM (BM / 16)\n"
    "#define TN (BN / 16)\n"
    "__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void gemm_nt(\n"
    "    const int M, const int N, const int K, const float alpha, const float beta,\n"
    "    __global const float* A, __global const float* B, __global float* C) {\n"
    "    __local float As[BK][BM + 1];\n"
    "    __local float Bs[BK][BN + 1];\n"
    "    const int tx = get_local_id(0), ty = get_local_id(1), tid = ty * 16 + tx;\n"
    "    const int col0 = get_group_id(0) * BN, row0 = get_group_id(1) * BM;\n"
    "    float acc[TM][TN];\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < TM; ++i) {\n"
    "        #pragma unroll\n"
    "        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;\n"
    "    }\n"
    "    for (int k0 = 0; k0 < K; k0 += BK) {\n"
    "        #pragma unroll\n"
    "        for (int e = tid; e < BM * BK; e += 256) {\n"
    "            const int r = e >> 4, c = e & 15;\n"
    "            As[c][r] = (row0 + r < M && k0 + c < K) ? A[(size_t)(row0 + r) * K + k0 + c] : 0.0f;\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (int e = tid; e < BN * BK; e += 256) {\n"
    "            const int r = e >> 4, c = e & 15;\n"
    "            Bs[c][r] = (col0 + r < N && k0 + c < K) ? B[(size_t)(col0 + r) * K + k0 + c] : 0.0f;\n"
    "        }\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        #pragma unroll\n"
    "        for (int kk = 0; kk < BK; ++kk) {\n"
    "            float a[TM], b[TN];\n"
    "            #pragma unroll\n"
    "            for (int i = 0; i < TM; ++i) a[i] = As[kk][ty * TM + i];\n"
    "            #pragma unroll\n"
    "            for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tx + j * 16];\n"
    "            #pragma unroll\n"
    "            for (int i = 0; i < TM; ++i) {\n"
    "                #pragma unroll\n"
    "                for (int j = 0; j < TN; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);\n"
    "            }\n"
    "        }\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < TM; ++i) {\n"
    "        const int row = row0 + ty * TM + i;\n"
    "        if (row >= M) continue;\n"
    "        #pragma unroll\n"
    "        for (int j = 0; j < TN; ++j) {\n"
    "            const int col = col0 + tx + j * 16;\n"
    "            if (col >= N) continue;\n"
    "            const size_t idx = (size_t)row * N + col;\n"
    "            C[idx] = (beta == 0.0f) ? alpha * acc[i][j] : alpha * acc[i][j] + beta * C[idx];\n"
    "        }\n"
    "    }\n"
    "}\n";
}
}
}

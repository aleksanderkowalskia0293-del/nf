#!/usr/bin/env bash
# All tests for a Linux box (Colab / Kaggle T4 + CPU). Run after colab_setup.sh and colab_build.sh.
#   bash scripts/colab_tests.sh                       full run
#   QUICK=1 bash scripts/colab_tests.sh               skip the long sweeps
#   MODEL=/content/model.nfw TOK=/content/tok.nft bash scripts/colab_tests.sh     also quantise to int8 and run nf_cli (CPU + OpenCL, peak RSS)
#   SYCL=1 ...                                        also runs the SYCL stage on build-sycl/ (built with SYCL=1 colab_build.sh); DPCPP_HOME, SYCL_DEVICE (default cuda:gpu)
#   AVX1=1 ...                                        also run ctest on build-avx1/ (needs AVX1=1 at build time)
#   STAGES="ctest validate kernel gemmnt bench dot model"   (default: all) run only some stages, e.g. STAGES="dot" for just the int8-dot benchmarks
#   OCL_ARGS="gpu" (default)                          passed to gpu_packed_test after "opencl": "gpu", "cpu", or "<platform> <device>"
# Logs: out/logs/colab_<timestamp>/NN_name.log, SUMMARY.txt and a zip next to it. Exit codes in the summary: 0 PASS, 77 SKIP, 3 = no result line
# printed (counted as FAIL: silent output is never a pass), anything else FAIL.
set -u
ROOT="${NF_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"; cd "$ROOT"
B="${BUILD:-build-colab}"; QUICK="${QUICK:-0}"; MODEL="${MODEL:-}"; TOK="${TOK:-}"; OCL_ARGS="${OCL_ARGS:-gpu}"
STAGES="${STAGES:-ctest validate kernel gemmnt bench dot sycl model}"; stage() { [[ " $STAGES " == *" $1 "* ]]; }
TS="$(date +%Y%m%d_%H%M%S)"; LOG="$ROOT/out/logs/colab_$TS"; mkdir -p "$LOG"
SUM="$LOG/SUMMARY.txt"; : > "$SUM"
printf "%-46s %-6s %8s\n" STEP RESULT SECONDS | tee -a "$SUM"
TIMEBIN=""; [ -x /usr/bin/time ] && TIMEBIN=/usr/bin/time

# step NAME [--need-result] [--env K=V ...] -- cmd args...
step() {
  local name="$1"; shift; local need=0; local envs=()
  while [ $# -gt 0 ]; do
    case "$1" in --need-result) need=1; shift;; --env) envs+=("$2"); shift 2;; --) shift; break;; *) break;; esac
  done
  local f="$LOG/$name.log" t0=$SECONDS rc
  { echo "# cmd: ${envs[*]:-} $*"; echo "# $(date -Is)"; } > "$f"
  env "${envs[@]+"${envs[@]}"}" "$@" >> "$f" 2>&1; rc=$?
  if [ "$need" = 1 ] && [ "$rc" = 0 ] && ! grep -q -E "PASS|FAIL|UNVALIDATED|outputs checked|SKIPPED" "$f"; then
    echo "NO RESULT LINE PRINTED: treating as FAIL (stale binary, or output lost)" >> "$f"; rc=3
  fi
  echo "[exit code $rc]" >> "$f"
  local res=FAIL; [ "$rc" = 0 ] && res=PASS; [ "$rc" = 77 ] && res=SKIP; [ "$rc" = 2 ] && res=UNVAL   # 2 = test could not run its target (e.g. no GPU device)
  printf "%-46s %-6s %8d\n" "$name" "$res" "$((SECONDS - t0))" | tee -a "$SUM"
}
ex() { echo "$B/$1"; }
have() { [ -x "$B/$1" ]; }
need_exe() { have "$1" || { printf "%-46s %-6s\n" "$2" "SKIP(no $1)" | tee -a "$SUM"; return 1; }; }

# SYCL runtime environment (only if build-sycl exists): DPC++ libs on the path; select the NVIDIA device so the SYCL backend does not start on a
# CPU OpenCL device that cannot consume the device image (it would be skipped by the kernel probe anyway).
SYC="build-sycl"; DPCPP_HOME="${DPCPP_HOME:-$HOME/dpcpp}"
if [ -d "$SYC" ]; then
  export PATH="$DPCPP_HOME/bin:$PATH" LD_LIBRARY_PATH="$DPCPP_HOME/lib:${LD_LIBRARY_PATH:-}"
  nvidia-smi -L >/dev/null 2>&1 && : "${ONEAPI_DEVICE_SELECTOR:=${SYCL_DEVICE:-cuda:gpu}}" && export ONEAPI_DEVICE_SELECTOR
fi
# Packed quantised weights are now the engine DEFAULT. The steps below were written when f32 was the default and compare the two, so keep them
# meaning the same thing: f32 unless a step sets NF_GPU_PACKED itself. Steps named *_new_default run with the engine default (empty value).
export NF_GPU_PACKED=0
# ---------------------------------------------------------------- 00 system
step 00_system_info -- bash -c 'lscpu; echo; grep -o -w -E "avx|avx2|fma|f16c|avx512f|avx512vl|avx512_vnni|avx_vnni" /proc/cpuinfo | sort -u | tr "\n" " "; echo; free -h; echo; nvidia-smi 2>&1 | head -15; echo; clinfo -l 2>&1; echo; g++ --version | head -1; cmake --version | head -1'
GPU_OCL=0; clinfo -l 2>/dev/null | grep -q -i -E "nvidia|intel\(r\) .*graphics|amd" && GPU_OCL=1
[ "$GPU_OCL" = 1 ] && echo "# OpenCL GPU device visible" | tee -a "$SUM" || echo "# NO OpenCL GPU device visible: GPU steps run on the CPU device (pocl) or SKIP; fix the NVIDIA ICD (see colab_setup.sh output) for real T4 numbers" | tee -a "$SUM"

# ---------------------------------------------------------------- 01-08 ctest + env matrix (CPU kernels, formats, engine)
if stage ctest; then
step 01_ctest_all --env NF_GPU_PACKED= -- ctest --test-dir "$B" --output-on-failure --timeout 900
if [ "$QUICK" != 1 ]; then
  step 02_ctest_NF_QGEMM=off      --env NF_QGEMM=off      -- ctest --test-dir "$B" --output-on-failure --timeout 900
  step 03_ctest_NF_QK_ISA=avx1    --env NF_QK_ISA=avx1    -- ctest --test-dir "$B" --output-on-failure --timeout 900
  step 04_ctest_NF_QK_ISA=off     --env NF_QK_ISA=off     -- ctest --test-dir "$B" --output-on-failure --timeout 900
  step 05_ctest_NF_F16C=off       --env NF_F16C=off       -- ctest --test-dir "$B" --output-on-failure --timeout 900
  step 06_ctest_NF_QGEMM_MAX_M=1  --env NF_QGEMM_MAX_M=1  -- ctest --test-dir "$B" --output-on-failure --timeout 900
  step 07_ctest_NF_QGEMM_MAX_M=64 --env NF_QGEMM_MAX_M=64 -- ctest --test-dir "$B" --output-on-failure --timeout 900
fi
[ -d build-avx1 ] && step 08_ctest_native_AVX1_build -- ctest --test-dir build-avx1 --output-on-failure --timeout 900
fi

# ---------------------------------------------------------------- 10-19 OpenCL correctness (engine vs double reference)
if stage validate && need_exe gpu_validate 10_gpu_validate; then
  step 10_validate_opencl_default      --need-result -- "$(ex gpu_validate)" opencl
  step 11_validate_opencl_gemm_old     --need-result --env NF_GPU_GEMM=old -- "$(ex gpu_validate)" opencl
  step 11b_validate_opencl_gemm_v2     --need-result --env NF_GPU_GEMM=v2  -- "$(ex gpu_validate)" opencl
  step 11c_validate_opencl_gemm_auto_verbose --need-result --env NF_GPU_GEMM_VERBOSE=1 -- "$(ex gpu_validate)" opencl
  step 11d_validate_opencl_new_default --need-result --env NF_GPU_PACKED= -- "$(ex gpu_validate)" opencl
  step 11e_validate_opencl_grouped --need-result --env NF_GPU_PACKED= --env NF_GEMV_GROUP=1 -- "$(ex gpu_validate)" opencl
  step 11f_validate_opencl_unpack_all_M --need-result --env NF_GPU_PACKED= --env NF_GPU_UNPACK=1 --env NF_GPU_UNPACK_MIN_M=1 -- "$(ex gpu_validate)" opencl
  step 12_validate_opencl_packed       --need-result --env NF_GPU_PACKED=1 -- "$(ex gpu_validate)" opencl
  step 13_validate_opencl_packed_M64   --need-result --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 -- "$(ex gpu_validate)" opencl
  if [ "$QUICK" != 1 ]; then
    for ls in 16 32 64 128; do step 14_validate_opencl_packed_LS$ls --need-result --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_LS=$ls -- "$(ex gpu_validate)" opencl; done
    for nc in 1 2 4 8;      do step 15_validate_opencl_packed_NC$nc --need-result --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_NC=$nc -- "$(ex gpu_validate)" opencl; done
  fi
fi
stage validate && need_exe gpu_validate 16_cpu_validate && step 16_validate_cpu --need-result -- "$(ex gpu_validate)" cpu
if stage kernel && need_exe gpu_packed_test 20_gpu_packed_test; then
  # shellcheck disable=SC2086
  step 20_gpu_packed_correctness_opencl --need-result -- "$(ex gpu_packed_test)" opencl $OCL_ARGS
  step 21_gpu_packed_correctness_emu    --need-result -- "$(ex gpu_packed_test)" emu
  # shellcheck disable=SC2086
  step 22_kernel_bench_opencl           --need-result -- "$(ex gpu_packed_test)" opencl $OCL_ARGS --bench
fi
if stage gemmnt && need_exe test_gemm_nt 30_test_gemm_nt; then
  step 30_gemm_nt_correctness --need-result -- "$(ex test_gemm_nt)"
  step 31_gemm_nt_bench       --need-result -- "$(ex test_gemm_nt)" --bench
fi

# ---------------------------------------------------------------- 40-49 engine-level benchmarks
if stage bench && need_exe bench_qgemm 40_bench_qgemm; then
  step 40_bench_cpu_full -- "$(ex bench_qgemm)" --full
  step 41_bench_opencl_gemm_auto    --env NF_GPU_GEMM_VERBOSE=1 -- "$(ex bench_qgemm)" --full --gpu opencl   # default: measures tiled vs v2 per shape, logs the choice
  step 42_bench_opencl_gemm_old     --env NF_GPU_GEMM=old -- "$(ex bench_qgemm)" --full --gpu opencl
  step 42b_bench_opencl_gemm_v2     --env NF_GPU_GEMM=v2  -- "$(ex bench_qgemm)" --full --gpu opencl
  step 43_bench_opencl_packed_M16   --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=16 -- "$(ex bench_qgemm)" --full --gpu opencl
  step 44_bench_opencl_packed_M64   --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 -- "$(ex bench_qgemm)" --full --gpu opencl
  step 44b_bench_opencl_packed_NC_auto --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 --env NF_GPU_GEMM_VERBOSE=1 -- "$(ex bench_qgemm)" --full --gpu opencl   # logs [packed-nc-tune] choices
  step 44c_bench_opencl_packed_NC_tune_off --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 --env NF_GPU_PACKED_NC_TUNE=0 -- "$(ex bench_qgemm)" --full --gpu opencl
  if [ "$QUICK" != 1 ]; then
    for ls in 16 32 64 128; do step 45_bench_opencl_packed_LS$ls --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 --env NF_GPU_PACKED_LS=$ls -- "$(ex bench_qgemm)" --full --gpu opencl; done
    for nc in 1 2 4 8;      do step 46_bench_opencl_packed_NC$nc --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 --env NF_GPU_PACKED_NC=$nc -- "$(ex bench_qgemm)" --full --gpu opencl; done
  fi
fi
if stage dot && need_exe bench_int8_dot 50_bench_int8_dot; then
  step 50_int8_dot_smoke -- "$(ex bench_int8_dot)"
  step 51_int8_dot_full_1thread -- "$(ex bench_int8_dot)" --full
  step 52_int8_dot_full_threads -- "$(ex bench_int8_dot)" --full --threads "$(nproc)"
fi

# ---------------------------------------------------------------- 70-79 SYCL (build-sycl/)
if stage sycl && [ -x "$SYC/gpu_validate" ]; then
  step 70_sycl_devices -- bash -c "echo ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-unset}; $DPCPP_HOME/bin/dpsycl-ls 2>&1"
  step 71_validate_sycl_default        --need-result -- "$SYC/gpu_validate" sycl
  step 71b_validate_sycl_new_default   --need-result --env NF_GPU_PACKED= -- "$SYC/gpu_validate" sycl
  step 71c_validate_sycl_grouped      --need-result --env NF_GPU_PACKED= --env NF_GEMV_GROUP=1 -- "$SYC/gpu_validate" sycl
  step 72_validate_sycl_packed         --need-result --env NF_GPU_PACKED=1 -- "$SYC/gpu_validate" sycl
  step 73_validate_sycl_packed_M64     --need-result --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 -- "$SYC/gpu_validate" sycl
  step 74_validate_sycl_FULL_packed    --need-result --env NF_GPU_WEIGHTS=packed -- "$SYC/gpu_validate" sycl
  step 75_validate_sycl_FULL_packed_M1 --need-result --env NF_GPU_WEIGHTS=packed --env NF_GPU_PACKED_MAX_M=1 -- "$SYC/gpu_validate" sycl
  for nc in 1 2 4 8; do step 75_validate_sycl_packed_NC$nc --need-result --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_NC=$nc -- "$SYC/gpu_validate" sycl; done
  step 75_validate_sycl_packed_NC_auto_verbose --need-result --env NF_GPU_PACKED=1 --env NF_GPU_GEMM_VERBOSE=1 -- "$SYC/gpu_validate" sycl
  step 76_validate_opencl_in_sycl_build --need-result -- "$SYC/gpu_validate" opencl
  step 77_gpu_packed_correctness_sycl  --need-result -- "$SYC/gpu_packed_test" sycl
  step 78_kernel_bench_sycl            --need-result -- "$SYC/gpu_packed_test" sycl --bench
  step 79_bench_sycl_f32               -- "$SYC/bench_qgemm" --full --gpu sycl
  step 79b_bench_sycl_packed           --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 -- "$SYC/bench_qgemm" --full --gpu sycl
  step 79c_bench_sycl_FULL_packed      --env NF_GPU_WEIGHTS=packed -- "$SYC/bench_qgemm" --full --gpu sycl
  step 79e_bench_sycl_packed_NC_auto  --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 --env NF_GPU_GEMM_VERBOSE=1 -- "$SYC/bench_qgemm" --full --gpu sycl   # logs [sycl-packed-nc-tune]
  step 79f_bench_sycl_packed_NC_tune_off --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 --env NF_GPU_PACKED_NC_TUNE=0 -- "$SYC/bench_qgemm" --full --gpu sycl
  step 79d_bench_opencl_same_build     --env NF_GPU_PACKED=1 --env NF_GPU_PACKED_MAX_M=64 -- "$SYC/bench_qgemm" --full --gpu opencl
elif stage sycl && [ "${SYCL:-0}" = "1" ]; then
  printf "%-46s %-6s\n" "70_sycl_stage" "SKIP(no build-sycl)" | tee -a "$SUM"
fi

# ---------------------------------------------------------------- 60-69 model runs (optional)
# Check the input files once, so that a wrong path gives ONE clear failure instead of one per model step.
if stage model && [ -n "$MODEL$TOK" ] && { [ ! -r "$MODEL" ] || [ ! -r "$TOK" ]; }; then
  [ -r "$MODEL" ] || echo "# cannot read MODEL='$MODEL'" | tee -a "$SUM"
  [ -r "$TOK" ] || echo "# cannot read TOK='$TOK'" | tee -a "$SUM"
  d="$(dirname "${TOK:-$MODEL}")"; echo "# files in $d:" | tee -a "$SUM"; ls -l "$d" 2>&1 | sed 's/^/#   /' | tee -a "$SUM"
  printf "%-46s %-6s %8d\n" 60_model_inputs FAIL 0 | tee -a "$SUM"
  MODEL=""; TOK=""
fi
if stage model && [ -n "$MODEL" ] && [ -n "$TOK" ] && need_exe nf_cli 60_nf_cli; then
  MP="$MODEL"
  if [[ "$(basename "$MODEL")" == *int8* || "$(basename "$MODEL")" == *int4* ]]; then
    echo "# MODEL name says it is already quantised: using it as-is" | tee -a "$SUM"
  elif python3 -c "import numpy" 2>/dev/null && [ -f tools/converter/quantize_nfw.py ]; then
    DST="${MODEL%.nfw}.int8.nfw"
    step 60_quantize_int8 -- python3 tools/converter/quantize_nfw.py "$MODEL" "$DST" --quant int8 && [ -f "$DST" ] && MP="$DST"
  else echo "# no numpy or quantize_nfw.py: using the original model file ($MODEL); packed modes do nothing on an f16 model" | tee -a "$SUM"; fi
  P=(run --model "$MP" --tok "$TOK" --prompt "Hello, my name is" --greedy)
  # run with peak RSS (GNU time) so the memory numbers are comparable with the Windows runs
  step 61_cli_cpu             --env NF_MEM_REPORT=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${P[@]}" --tokens 48 --backend cpu
  step 62_cli_opencl_default  --env NF_MEM_REPORT=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${P[@]}" --tokens 48 --backend opencl
  step 62b_cli_opencl_new_default --env NF_MEM_REPORT=1 --env NF_GPU_PACKED= -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${P[@]}" --tokens 48 --backend opencl
  step 63_cli_opencl_packed   --env NF_MEM_REPORT=1 --env NF_GPU_PACKED=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${P[@]}" --tokens 48 --backend opencl
  step 64_cli_opencl_gemm_old --env NF_MEM_REPORT=1 --env NF_GPU_GEMM=old -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${P[@]}" --tokens 48 --backend opencl
  step 65_mem_opencl_kv_f16   --env NF_MEM_REPORT=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${P[@]}" --tokens 16 --backend opencl --kv-cache f16
  step 66_mem_opencl_ctx2048  --env NF_MEM_REPORT=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${P[@]}" --tokens 16 --backend opencl --ctx 2048
  if [ -x "$SYC/nf_cli" ]; then
    step 68_cli_sycl_default      --env NF_MEM_REPORT=1 -- ${TIMEBIN:+$TIMEBIN -v} "$SYC/nf_cli" "${P[@]}" --tokens 48 --backend sycl
    step 68b_cli_sycl_packed      --env NF_MEM_REPORT=1 --env NF_GPU_PACKED=1 -- ${TIMEBIN:+$TIMEBIN -v} "$SYC/nf_cli" "${P[@]}" --tokens 48 --backend sycl
    step 68c_cli_sycl_FULL_packed --env NF_MEM_REPORT=1 --env NF_GPU_WEIGHTS=packed -- ${TIMEBIN:+$TIMEBIN -v} "$SYC/nf_cli" "${P[@]}" --tokens 48 --backend sycl
  fi
  # Longer generation, so that one-off costs (kernel builds, autotuning, weight uploads) do not dominate, plus where the GPU time goes (NF_PROFILE=1)
  # and the opt-in small-tensor CPU cutoff (NF_GPU_MIN_ELEMS). Compare 69a (CPU) with 69b / 69c.
  G=(run --model "$MP" --tok "$TOK" --prompt "Write a long story about a lighthouse keeper." --greedy --tokens 200)
  step 69a_long_cpu               -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${G[@]}" --backend cpu
  step 69b_long_opencl_profile    --env NF_PROFILE=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${G[@]}" --backend opencl
  step 69c_long_opencl_min_elems  --env NF_PROFILE=1 --env NF_GPU_MIN_ELEMS=65536 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${G[@]}" --backend opencl
  step 69d_long_opencl_packed_min --env NF_PROFILE=1 --env NF_GPU_MIN_ELEMS=65536 --env NF_GPU_PACKED=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${G[@]}" --backend opencl
  # old behaviour (every attention head as three GPU round trips), for comparison with 69b
  step 69g_long_opencl_new_default  --env NF_PROFILE=1 --env NF_GPU_PACKED= -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${G[@]}" --backend opencl
  [ -x "$SYC/nf_cli" ] && step 69h_long_sycl_new_default --env NF_GPU_PACKED= --env NF_PROFILE=1 -- ${TIMEBIN:+$TIMEBIN -v} "$SYC/nf_cli" "${G[@]}" --backend sycl
  # long prompt (~330 tokens): peak RAM and time with the engine default against f32
  LP="$(python3 -c "print('The lighthouse keeper wrote in his journal about the sea and the weather. '*20)")"
  LPA=(run --model "$MP" --tok "$TOK" --prompt "$LP" --greedy --tokens 32)
  step 69i_long_prompt_new_default --env NF_MEM_REPORT=1 --env NF_GPU_PACKED= -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${LPA[@]}" --backend opencl
  step 69j_long_prompt_f32         --env NF_MEM_REPORT=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${LPA[@]}" --backend opencl
  # SYCL: the old shared-USM staging for comparison, and the opt-in grouped GEMVs (NF_GEMV_GROUP=1; off by default)
  if [ -x "$SYC/nf_cli" ]; then
    step 69m_long_sycl_old_staging  --env NF_GPU_PACKED= --env NF_SYCL_DEVICE_USM=0 --env NF_PROFILE=1 -- ${TIMEBIN:+$TIMEBIN -v} "$SYC/nf_cli" "${G[@]}" --backend sycl
    step 69o_long_sycl_grouped       --env NF_GPU_PACKED= --env NF_GEMV_GROUP=1 --env NF_PROFILE=1 -- ${TIMEBIN:+$TIMEBIN -v} "$SYC/nf_cli" "${G[@]}" --backend sycl
  fi
  step 69n_long_opencl_grouped    --env NF_GPU_PACKED= --env NF_GEMV_GROUP=1 --env NF_PROFILE=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${G[@]}" --backend opencl
  # Long context (~2000 tokens). Each backend runs 8 and 72 new tokens: (t72 - t8) / 64 = decode time per token at this context length, with the
  # prompt processing cancelled out. Skipped with QUICK=1 (the CPU prompt pass is slow on 2 cores).
  if [ "$QUICK" != 1 ]; then
    CP="$(python3 -c "print('The lighthouse keeper wrote in his journal about the sea and the weather. '*125)")"
    for n in 8 72; do
      step 69p_ctx2k_cpu_tok$n     -- "$(ex nf_cli)" run --model "$MP" --tok "$TOK" --prompt "$CP" --greedy --tokens $n --backend cpu
      step 69q_ctx2k_opencl_tok$n  --env NF_GPU_PACKED= --env NF_PROFILE=1 -- "$(ex nf_cli)" run --model "$MP" --tok "$TOK" --prompt "$CP" --greedy --tokens $n --backend opencl
      # long prompt with the packed kernel only (69q unpacks to f32 scratch on a discrete GPU)
      step 69u_ctx2k_opencl_no_unpack_tok$n --env NF_GPU_PACKED= --env NF_GPU_UNPACK=0 --env NF_PROFILE=1 -- "$(ex nf_cli)" run --model "$MP" --tok "$TOK" --prompt "$CP" --greedy --tokens $n --backend opencl
      # GPU attention paths (device KV cache, scaled fused kernel) are on by default on a discrete GPU: 69q above uses them; this one has them off
      step 69t_ctx2k_opencl_no_gpu_attn_tok$n --env NF_GPU_PACKED= --env NF_GPU_KV_ATTN=0 --env NF_GPU_FUSED_ATTN=0 --env NF_PROFILE=1 -- "$(ex nf_cli)" run --model "$MP" --tok "$TOK" --prompt "$CP" --greedy --tokens $n --backend opencl
      # the same with the KV cache resident on the GPU and decode attention run there (opt-in NF_GPU_KV_ATTN=1)
      step 69r_ctx2k_opencl_devkv_tok$n --env NF_GPU_PACKED= --env NF_GPU_KV_ATTN=1 --env NF_PROFILE=1 -- "$(ex nf_cli)" run --model "$MP" --tok "$TOK" --prompt "$CP" --greedy --tokens $n --backend opencl
    done
  fi
  # the device-KV unit and model tests on the real GPU (they also run in the ctest stage)
  step 69s_test_model_on_gpu -- "$(ex test_model)"
  step 69f_long_opencl_attn_on_gpu --env NF_PROFILE=1 --env NF_GPU_ATTN_MIN_WORK=0 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${G[@]}" --backend opencl
  [ -x "$SYC/nf_cli" ] && step 69e_long_sycl_FULL_packed --env NF_GPU_WEIGHTS=packed -- ${TIMEBIN:+$TIMEBIN -v} "$SYC/nf_cli" "${G[@]}" --backend sycl
  step 67_mem_cpu_ctx2048     --env NF_MEM_REPORT=1 -- ${TIMEBIN:+$TIMEBIN -v} "$(ex nf_cli)" "${P[@]}" --tokens 16 --backend cpu --ctx 2048
elif stage model && ! grep -q "^60_model_inputs" "$SUM"; then
  echo "# model runs skipped (set MODEL=<file.nfw> TOK=<file.nft>)" | tee -a "$SUM"
fi

# ---------------------------------------------------------------- 90 wrap up
command -v nvidia-smi >/dev/null && step 90_nvidia_smi -- nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
echo; echo "FAIL: $(grep -c ' FAIL ' "$SUM")   UNVALIDATED (could not run, e.g. no GPU): $(grep -c ' UNVAL ' "$SUM")   SKIP: $(grep -c -E '^[0-9A-Za-z_=.-]+ +SKIP' "$SUM")" | tee -a "$SUM"
( cd "$ROOT/out/logs" && zip -qr "colab_$TS.zip" "colab_$TS" ) && echo "zip: $ROOT/out/logs/colab_$TS.zip" | tee -a "$SUM"

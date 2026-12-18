#!/usr/bin/env bash
# Configure + build (Release, AVX2+FMA, OpenCL, tests, tools). Optionally also a native AVX1/no-FMA build (what an Ivy Bridge CPU runs):
#   bash scripts/colab_build.sh              -> build-colab/
#   AVX1=1 bash scripts/colab_build.sh       -> also build-avx1/ (-mavx -mno-fma)
set -eu
ROOT="${NF_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"; cd "$ROOT"
GEN=""; command -v ninja >/dev/null && GEN="-G Ninja"
FLAGS="-DCL_TARGET_OPENCL_VERSION=120 -Wno-deprecated-declarations"
build() {  # dir arch
  cmake -S . -B "$1" $GEN -DCMAKE_BUILD_TYPE=Release -DNF_BUILD_TESTS=ON -DNF_BUILD_TOOLS=ON -DNF_USE_OPENCL=ON -DNF_TARGET_ARCH="$2" -DCMAKE_CXX_FLAGS="$FLAGS" > "$1.configure.log" 2>&1 \
    || { echo "configure failed ($1), see $ROOT/$1.configure.log"; tail -20 "$1.configure.log"; exit 1; }
  cmake --build "$1" -j "$(nproc)" > "$1.build.log" 2>&1 \
    || { echo "build failed ($1), see $ROOT/$1.build.log"; grep -E "error|Error" "$1.build.log" | head -20; exit 1; }
  echo "built $1 ($2)"
}
build build-colab AVX2
[ "${AVX1:-0}" = "1" ] && build build-avx1 AVX1
ls build-colab | grep -E "^(gpu_validate|gpu_packed_test|bench_qgemm|bench_int8_dot|test_gemm_nt|test_qformat|nf_cli)$" | tr '\n' ' '; echo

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

# Optional SYCL build (SYCL=1): open-source DPC++ with the NVIDIA (nvptx64) target for the T4 plus spir64 (kept so other devices still get an image).
#   SYCL=1 bash scripts/colab_build.sh                  -> build-sycl/   (also builds the OpenCL backend, for side-by-side runs)
#   SYCL_TARGETS=spir64 CUDA_ARCH=sm_75 ...             override the target list / GPU architecture (sm_75 = T4, sm_80 = A100, sm_89 = L4)
if [ "${SYCL:-0}" = "1" ]; then
  DPCPP_HOME="${DPCPP_HOME:-$HOME/dpcpp}"
  [ -x "$DPCPP_HOME/bin/clang++" ] || { echo "no DPC++ at $DPCPP_HOME: run 'SYCL=1 bash scripts/colab_setup.sh' first"; exit 1; }
  export PATH="$DPCPP_HOME/bin:$PATH" LD_LIBRARY_PATH="$DPCPP_HOME/lib:${LD_LIBRARY_PATH:-}"
  TARGETS="${SYCL_TARGETS:-spir64,nvptx64-nvidia-cuda}"; EXTRA="-fsycl-targets=$TARGETS"
  case "$TARGETS" in *nvptx*) EXTRA="$EXTRA -Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=${CUDA_ARCH:-sm_75}";; esac
  cmake -S . -B build-sycl $GEN -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$DPCPP_HOME/bin/clang" -DCMAKE_CXX_COMPILER="$DPCPP_HOME/bin/clang++" \
    -DNF_BUILD_TESTS=ON -DNF_BUILD_TOOLS=ON -DNF_USE_OPENCL=ON -DNF_USE_SYCL=ON -DNF_SYCL_FORCE=ON -DNF_SYCL_EXTRA_FLAGS="$EXTRA" -DNF_TARGET_ARCH=AVX2 \
    -DCMAKE_CXX_FLAGS="$FLAGS" > build-sycl.configure.log 2>&1 || { echo "configure failed (build-sycl), see $ROOT/build-sycl.configure.log"; tail -20 build-sycl.configure.log; exit 1; }
  cmake --build build-sycl -j "$(nproc)" > build-sycl.build.log 2>&1 || { echo "build failed (build-sycl), see $ROOT/build-sycl.build.log"; grep -E "error|Error" build-sycl.build.log | head -20; exit 1; }
  echo "built build-sycl (targets: $TARGETS)"
fi

#!/usr/bin/env bash
# Colab / Kaggle / any Ubuntu VM: install build tools + OpenCL (loader, headers, clinfo, pocl CPU fallback), register the NVIDIA OpenCL ICD if the
# driver ships one, and print what hardware this session has. Safe to run more than once.
#   bash scripts/colab_setup.sh
set -u
SUDO=""; [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null && SUDO="sudo"
export DEBIAN_FRONTEND=noninteractive
echo "### apt packages"
$SUDO apt-get update -qq >/dev/null 2>&1
$SUDO apt-get install -y -qq build-essential cmake ninja-build zip time ocl-icd-libopencl1 ocl-icd-opencl-dev opencl-headers clinfo pocl-opencl-icd >/tmp/nf_apt.log 2>&1 \
  || { echo "apt install failed, tail of /tmp/nf_apt.log:"; tail -5 /tmp/nf_apt.log; }

echo; echo "### NVIDIA OpenCL ICD"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  nvidia-smi -L
  lib=""
  for p in $(ldconfig -p 2>/dev/null | awk '/libnvidia-opencl\.so/{print $NF}') /usr/lib64-nvidia/libnvidia-opencl.so.1 /usr/lib/x86_64-linux-gnu/libnvidia-opencl.so.1; do
    [ -e "$p" ] && { lib="$p"; break; }
  done
  if [ -n "$lib" ]; then
    $SUDO mkdir -p /etc/OpenCL/vendors
    echo "$lib" | $SUDO tee /etc/OpenCL/vendors/nvidia.icd >/dev/null
    echo "registered /etc/OpenCL/vendors/nvidia.icd -> $lib"
  else
    echo "WARNING: libnvidia-opencl.so not found: the GPU will not be visible to OpenCL (the CPU OpenCL fallback, pocl, still works)."
    echo "         The GPU steps will then run on the CPU device or be reported as not-a-GPU; check the clinfo output below."
  fi
else
  echo "no NVIDIA GPU visible (nvidia-smi missing or failed): GPU steps will use the CPU OpenCL device (pocl) if at all"
fi

echo; echo "### hardware"
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Flags" | sed -E 's/(Flags:).*/\1 (see below)/'
echo -n "CPU features: "; grep -o -w -E "avx|avx2|fma|f16c|avx512f|avx512vl|avx512_vnni|avx_vnni|avx512bw" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
free -h | head -2
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo; echo "### OpenCL devices"; clinfo -l 2>&1 | head -20
echo; echo "### toolchain"; g++ --version | head -1; cmake --version | head -1; python3 --version 2>&1
python3 -c "import numpy; print('numpy', numpy.__version__)" 2>&1 | head -1

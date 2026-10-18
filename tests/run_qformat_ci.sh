#!/usr/bin/env bash
# CI entry for the quantised-format defect suite (D1..D7).  Usage: tests/run_qformat_ci.sh [build_dir]
# Needs g++ (or $CXX), python3 + numpy.  On x86 with AVX2; AVX1-only coverage uses NF_QK_ISA=avx1.
set -euo pipefail
cd "$(dirname "$0")/.."; B=${1:-/tmp/nf_ci}; mkdir -p "$B"; CXX=${CXX:-g++}
F="-std=c++17 -O2 -mavx2 -mfma -mf16c -pthread -Iinclude -Iinclude/model -Iinclude/backend"
$CXX $F tests/test_qformat.cpp -o $B/test_qformat
$CXX $F tests/test_quant.cpp   -o $B/test_quant
$CXX -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -mavx2 -mfma -mf16c -pthread \
     -Iinclude -Iinclude/model -Iinclude/backend tests/test_qformat.cpp -o $B/test_qformat_asan
echo "== D1-D6 suite";            $B/test_qformat
echo "== D1-D6 suite, ASan+UBSan"; $B/test_qformat_asan
echo "== D6 exhaustive (opt-in: NF_EXHAUSTIVE=1)"; [ "${NF_EXHAUSTIVE:-0}" = 1 ] && $B/test_qformat --exhaustive || echo "   skipped"
for env in "X=default" "NF_QGEMM=off" "NF_QK_ISA=avx1" "NF_QK_ISA=off" "NF_F16C=off" "NF_QGEMM_MAX_M=1" "NF_QGEMM_MAX_M=64"; do
  echo "== D7 matrix [$env]"; env "$env" $B/test_qformat gemm; env "$env" $B/test_quant | tail -1
done
echo "== python/C++ parity"; (cd tools/converter && python3 test_quant_parity.py $B/test_qformat $B/test_quant)
echo "ALL OK"

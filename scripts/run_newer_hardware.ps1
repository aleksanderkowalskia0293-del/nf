# Validation and measurements for a machine with a newer GPU (Intel Arc/Xe/UHD 620+, NVIDIA, AMD) under SYCL and/or OpenCL.
#   powershell -ExecutionPolicy Bypass -File scripts\run_newer_hardware.ps1 [-Model ...] [-Tok ...] [-SyclArgs gpu] [-OpenclArgs gpu] [-Quick]
# -SyclArgs / -OpenclArgs are passed to gpu_packed_test after the backend name: "gpu" (first GPU), "cpu", a SYCL device index ("1"),
# or for OpenCL "<platform> <device>" ("0 1"). Look at the device lists printed by steps 03 and 04 if the default picks the wrong device.
param(
    [string]$Build = "out\build\x64-Release-ALL",
    [string]$Model = "",
    [string]$Tok = "",
    [string]$SyclArgs = "gpu",
    [string]$OpenclArgs = "gpu",
    [switch]$Quick
)
. (Join-Path $PSScriptRoot "nf_common.ps1")
Initialize-Logs "newer_hw"
$ex = { param($n) Join-Path $Build ($n + ".exe") }
$sa = @("sycl") + ($SyclArgs -split "\s+" | Where-Object { $_ })
$oa = @("opencl") + ($OpenclArgs -split "\s+" | Where-Object { $_ })

Step "00_system_info" { Get-SystemInfo }
# Step "01_build" { Run-Exe "cmake" @("--build", $Build) }
# Step "02_ctest_all" { Run-Exe "ctest" @("--test-dir", $Build, "--output-on-failure", "--timeout", "900") }
Step "03_gpu_packed_correctness_sycl" { Run-ExeChecked (& $ex "gpu_packed_test") $sa }
Step "04_gpu_packed_correctness_opencl" { Run-ExeChecked (& $ex "gpu_packed_test") $oa }

# ---- correctness: engine path vs double reference, per mode / work-group size / columns-per-group ----
foreach ($be in "sycl", "opencl") {
    $b = $be
    Step ("10_validate_{0}_default" -f $b) { Run-ExeChecked (& $ex "gpu_validate") @($b) }
    Step ("11_validate_{0}_packed_small_M" -f $b) { Run-ExeChecked (& $ex "gpu_validate") @($b) @{NF_GPU_PACKED = "1"} }
}
Step "12_validate_sycl_FULL_packed_no_f32_copy" { Run-ExeChecked (& $ex "gpu_validate") @("sycl") @{NF_GPU_WEIGHTS = "packed"} }
Step "13_validate_sycl_FULL_packed_max_m_1" { Run-ExeChecked (& $ex "gpu_validate") @("sycl") @{NF_GPU_WEIGHTS = "packed"; NF_GPU_PACKED_MAX_M = "1"} }
if (-not $Quick) {
    foreach ($ls in 16, 32, 64, 128) { $l = $ls; Step ("14_validate_opencl_packed_LS{0}" -f $l) { Run-ExeChecked (& $ex "gpu_validate") @("opencl") @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_LS = "$l"} } }
    foreach ($nc in 1, 2, 4, 8) { $n = $nc; Step ("15_validate_opencl_packed_NC{0}" -f $n) { Run-ExeChecked (& $ex "gpu_validate") @("opencl") @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_NC = "$n"} } }
}

# ---- isolated kernel benchmarks (packed vs f32 of identical work decomposition; device timestamps where available) ----
Step "20_kernel_bench_sycl" { Run-ExeChecked (& $ex "gpu_packed_test") ($sa + @("--bench")) }
Step "21_kernel_bench_opencl" { Run-ExeChecked (& $ex "gpu_packed_test") ($oa + @("--bench")) }

# ---- engine-level benchmark: f32 weights vs packed vs (SYCL) full packed; peak HOST memory is recorded for each ----
if (-not $Quick) {
    foreach ($be in "sycl", "opencl") {
        $b = $be
        Step ("30_bench_{0}_f32_weights" -f $b) { Measure-Run (& $ex "bench_qgemm") "--full --gpu $b" }
        Step ("31_bench_{0}_packed_small_M" -f $b) { Measure-Run (& $ex "bench_qgemm") "--full --gpu $b" @{NF_GPU_PACKED = "1"} }
    }
    Step "32_bench_sycl_FULL_packed" { Measure-Run (& $ex "bench_qgemm") "--full --gpu sycl" @{NF_GPU_WEIGHTS = "packed"} }
    # M up to 64 through the packed kernels (default limit is 16): is packed faster than the slow tiled f32 GEMM for prompt-sized batches?
    foreach ($be in "sycl", "opencl") { $b = $be; Step ("33_bench_{0}_packed_M_up_to_64" -f $b) { Measure-Run (& $ex "bench_qgemm") "--full --gpu $b" @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_MAX_M = "64"} } }
    # Opt-in register-blocked OpenCL GEMM (NF_GPU_GEMM=v2) vs the default tiled kernel: compare with 30_bench_opencl_f32_weights (M >= 2 rows).
    Step "34_bench_opencl_gemm_v2" { Measure-Run (& $ex "bench_qgemm") "--full --gpu opencl" @{NF_GPU_GEMM = "v2"} }
}
Step "05_gemm_nt_correctness_opencl" { Run-ExeChecked (& $ex "test_gemm_nt") @() }
if (-not $Quick) { Step "22_gemm_nt_bench_opencl" { Run-ExeChecked (& $ex "test_gemm_nt") @("--bench") } }
Step "34b_bench_opencl_gemm_auto_verbose" { Measure-Run (& $ex "bench_qgemm") "--full --gpu opencl" @{NF_GPU_GEMM_VERBOSE = "1"} }
Step "35b_validate_opencl_gemm_auto_verbose" { Run-ExeChecked (& $ex "gpu_validate") @("opencl") @{NF_GPU_GEMM_VERBOSE = "1"} }
Step "35_validate_opencl_gemm_v2" { Run-ExeChecked (& $ex "gpu_validate") @("opencl") @{NF_GPU_GEMM = "v2"} }
# Correctness of the packed kernels for prompt-sized batches (M up to 64): needed before the default limit of 16 can be raised.
Step "36_validate_opencl_packed_M64" { Run-ExeChecked (& $ex "gpu_validate") @("opencl") @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_MAX_M = "64"} }
Step "36_validate_sycl_packed_M64" { Run-ExeChecked (& $ex "gpu_validate") @("sycl") @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_MAX_M = "64"} }
# Tuning sweeps (timing, not just correctness): lanes per work-group and columns per group for the OpenCL packed kernel, M up to 64.
foreach ($ls in 16, 32, 64, 128) { $l = $ls; Step ("37_bench_opencl_packed_LS{0}" -f $l) { Measure-Run (& $ex "bench_qgemm") "--full --gpu opencl" @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_MAX_M = "64"; NF_GPU_PACKED_LS = "$l"} } }
foreach ($nc in 1, 2, 4, 8) { $n = $nc; Step ("38_bench_opencl_packed_NC{0}" -f $n) { Measure-Run (& $ex "bench_qgemm") "--full --gpu opencl" @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_MAX_M = "64"; NF_GPU_PACKED_NC = "$n"} } }

# ---- real model end to end ----
if ($Model -and (Test-Path $Model)) {
    $tok = Find-Tokenizer $Model $Tok
    if (-not $tok) { Step "40_model_skipped" { "No tokenizer found: pass -Tok <file.nft>"; "[exit code 2]" } }
    else {
        $mdir = Join-Path $script:LogDir "models"; New-Item -ItemType Directory -Force -Path $mdir | Out-Null
        $mp = $Model
        if (-not (Have-PythonNumpy)) { Step "40_WARNING_no_numpy" { "python + numpy not found: the model runs below use the ORIGINAL model file. For an f16 model the packed-weight modes (NF_GPU_PACKED / NF_GPU_WEIGHTS=packed) do nothing; install numpy (pip install numpy) and rerun."; "[exit code 2]" } }
        if (Have-PythonNumpy) {
            $dst = Join-Path $mdir "int8.nfw"
            Step "40_quantize_int8" { Run-Exe "python" @("tools\converter\quantize_nfw.py", $Model, $dst, "--quant", "int8") }
            if (Test-Path $dst) { $mp = $dst }
        }
        foreach ($be in "sycl", "opencl") {
            $b = $be
            $cli = "run --model `"$mp`" --tok `"$tok`" --prompt `"Hello, my name is`" --tokens 48 --greedy --backend $b"
            Step ("41_cli_{0}_default" -f $b) { Measure-Run (& $ex "nf_cli") $cli }
            Step ("42_cli_{0}_packed" -f $b) { Measure-Run (& $ex "nf_cli") $cli @{NF_GPU_PACKED = "1"} }
        }
        $cli = "run --model `"$mp`" --tok `"$tok`" --prompt `"Hello, my name is`" --tokens 48 --greedy --backend sycl"
        # Peak-RAM breakdown: where do 3.4 GB go for a 0.7 GB model? NF_MEM_REPORT=1 prints the host f32 weight copies at exit.
        $clo = "run --model `"$mp`" --tok `"$tok`" --prompt `"Hello, my name is`" --tokens 16 --greedy --backend opencl"
        Step "44_mem_opencl_baseline" { Measure-Run (& $ex "nf_cli") $clo @{NF_MEM_REPORT = "1"} }
        Step "45_mem_opencl_kv_f16" { Measure-Run (& $ex "nf_cli") ($clo + " --kv-cache f16") @{NF_MEM_REPORT = "1"} }
        Step "46_mem_opencl_ctx2048" { Measure-Run (& $ex "nf_cli") ($clo + " --ctx 2048") @{NF_MEM_REPORT = "1"} }
        Step "47_mem_cpu_ctx2048" { Measure-Run (& $ex "nf_cli") ("run --model `"$mp`" --tok `"$tok`" --prompt `"Hello, my name is`" --tokens 16 --greedy --ctx 2048 --backend cpu") @{NF_MEM_REPORT = "1"} }
        Step "43_cli_sycl_FULL_packed" { Measure-Run (& $ex "nf_cli") $cli @{NF_GPU_WEIGHTS = "packed"} }
    }
}
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { Step "90_nvidia_smi_snapshot" { Run-Exe "nvidia-smi" @("--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv") } }
Write-Summary

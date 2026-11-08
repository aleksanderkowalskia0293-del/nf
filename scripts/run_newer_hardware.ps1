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
Step "01_build" { Run-Exe "cmake" @("--build", $Build) }
Step "02_ctest_all" { Run-Exe "ctest" @("--test-dir", $Build, "--output-on-failure", "--timeout", "900") }
Step "03_gpu_packed_correctness_sycl" { Run-Exe (& $ex "gpu_packed_test") $sa }
Step "04_gpu_packed_correctness_opencl" { Run-Exe (& $ex "gpu_packed_test") $oa }

# ---- correctness: engine path vs double reference, per mode / work-group size / columns-per-group ----
foreach ($be in "sycl", "opencl") {
    $b = $be
    Step ("10_validate_{0}_default" -f $b) { Run-Exe (& $ex "gpu_validate") @($b) }
    Step ("11_validate_{0}_packed_small_M" -f $b) { Run-Exe (& $ex "gpu_validate") @($b) @{NF_GPU_PACKED = "1"} }
}
Step "12_validate_sycl_FULL_packed_no_f32_copy" { Run-Exe (& $ex "gpu_validate") @("sycl") @{NF_GPU_WEIGHTS = "packed"} }
Step "13_validate_sycl_FULL_packed_max_m_1" { Run-Exe (& $ex "gpu_validate") @("sycl") @{NF_GPU_WEIGHTS = "packed"; NF_GPU_PACKED_MAX_M = "1"} }
if (-not $Quick) {
    foreach ($ls in 16, 32, 64, 128) { $l = $ls; Step ("14_validate_opencl_packed_LS{0}" -f $l) { Run-Exe (& $ex "gpu_validate") @("opencl") @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_LS = "$l"} } }
    foreach ($nc in 1, 2, 4, 8) { $n = $nc; Step ("15_validate_opencl_packed_NC{0}" -f $n) { Run-Exe (& $ex "gpu_validate") @("opencl") @{NF_GPU_PACKED = "1"; NF_GPU_PACKED_NC = "$n"} } }
}

# ---- isolated kernel benchmarks (packed vs f32 of identical work decomposition; device timestamps where available) ----
Step "20_kernel_bench_sycl" { Run-Exe (& $ex "gpu_packed_test") ($sa + @("--bench")) }
Step "21_kernel_bench_opencl" { Run-Exe (& $ex "gpu_packed_test") ($oa + @("--bench")) }

# ---- engine-level benchmark: f32 weights vs packed vs (SYCL) full packed; peak HOST memory is recorded for each ----
if (-not $Quick) {
    foreach ($be in "sycl", "opencl") {
        $b = $be
        Step ("30_bench_{0}_f32_weights" -f $b) { Measure-Run (& $ex "bench_qgemm") "--full --gpu $b" }
        Step ("31_bench_{0}_packed_small_M" -f $b) { Measure-Run (& $ex "bench_qgemm") "--full --gpu $b" @{NF_GPU_PACKED = "1"} }
    }
    Step "32_bench_sycl_FULL_packed" { Measure-Run (& $ex "bench_qgemm") "--full --gpu sycl" @{NF_GPU_WEIGHTS = "packed"} }
}

# ---- real model end to end ----
if ($Model -and (Test-Path $Model)) {
    $tok = Find-Tokenizer $Model $Tok
    if (-not $tok) { Step "40_model_skipped" { "No tokenizer found: pass -Tok <file.nft>"; "[exit code 2]" } }
    else {
        $mdir = Join-Path $script:LogDir "models"; New-Item -ItemType Directory -Force -Path $mdir | Out-Null
        $mp = $Model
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
        Step "43_cli_sycl_FULL_packed" { Measure-Run (& $ex "nf_cli") $cli @{NF_GPU_WEIGHTS = "packed"} }
    }
}
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { Step "90_nvidia_smi_snapshot" { Run-Exe "nvidia-smi" @("--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv") } }
Write-Summary

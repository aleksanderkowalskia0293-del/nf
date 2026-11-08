# Everything that can be validated on the i3 laptop (AVX1, HD 4000 OpenCL 1.2, Intel OpenCL 3.0 CPU runtime).
#   powershell -ExecutionPolicy Bypass -File scripts\run_i3_validation.ps1 [-Model C:\...\model.nfw] [-Tok C:\...\x.nft]
#                                  [-BaselineDir C:\path\to\ORIGINAL\nanoforge] [-Sde C:\path\to\sde\sde.exe] [-Quick] [-Asan]
# Run it from C:\Engines\nanoforge in a shell where the oneAPI environment is loaded (setvars.bat) if you want the compile steps
# (before/after benchmark, ASan). Everything else works without it. Typical run time: ~25-35 minutes (-Quick: ~8 minutes).
param(
    [string]$Build = "out\build\x64-Release-ALL",
    [string]$Model = "",
    [string]$Tok = "",
    [string]$BaselineDir = "",
    [string]$Sde = "",
    [switch]$Quick,
    [switch]$Asan
)
. (Join-Path $PSScriptRoot "nf_common.ps1")
Initialize-Logs "i3"
$ex = { param($n) Join-Path $Build ($n + ".exe") }

Step "00_system_info" { Get-SystemInfo }
Step "01_build" { Run-Exe "cmake" @("--build", $Build) }
Step "02_ctest_all" { Run-Exe "ctest" @("--test-dir", $Build, "--output-on-failure", "--timeout", "900") }

if (-not $Quick) {
    # D7: the WHOLE suite under every environment override (the first one is the literal D7 requirement)
    $settings = @(@{NF_QGEMM = "off"}, @{NF_QK_ISA = "avx1"}, @{NF_QK_ISA = "off"}, @{NF_F16C = "off"}, @{NF_QGEMM_MAX_M = "1"}, @{NF_QGEMM_MAX_M = "64"})
    foreach ($s in $settings) {
        $label = ($s.Keys | ForEach-Object { "{0}={1}" -f $_, $s[$_] }) -join "_"
        $envv = $s
        Step ("03_ctest_all_env_" + $label) { Run-Exe "ctest" @("--test-dir", $Build, "--output-on-failure", "--timeout", "900") $envv }
    }
    Step "04_f16_exhaustive_2pow32" { Run-Exe (& $ex "test_qformat") @("--exhaustive") }
}

Step "05_test_qformat_direct" { Run-Exe (& $ex "test_qformat") }
Step "06_test_quant_direct" { Run-Exe (& $ex "test_quant") }
if (Have-PythonNumpy) {
    Step "07_python_cpp_parity" { Run-Exe "python" @("tools\converter\test_quant_parity.py", (& $ex "test_qformat"), (& $ex "test_quant")) }
} else { Step "07_python_cpp_parity" { "python + numpy not found: install them (pip install numpy) to run the Python <-> C++ parity test"; "[exit code 2]" } }

# ---- Intel SDE: run the AVX2+FMA / AVX-VNNI code paths of the Windows build in emulation (correctness only; timings are meaningless) ----
# Standalone CPU-only binaries are compiled with icx-cl (no SYCL/OpenCL DLLs under the emulator); falls back to the CMake binaries.
if ($Sde -and (Test-Path $Sde)) {
    $cflags = @("/std:c++17", "/O2", "/EHsc", "/arch:AVX", "/DNOMINMAX", "/DWIN32_LEAN_AND_MEAN", "/D_CRT_SECURE_NO_WARNINGS", "/D_USE_MATH_DEFINES", "/nologo", "/Iinclude", "/Iinclude\model", "/Iinclude\backend")
    $sq = (Resolve-Path (& $ex "test_qformat")).Path; $sk = (Resolve-Path (& $ex "test_quant")).Path
    if (Get-Command icx-cl -ErrorAction SilentlyContinue) {
        $oq = Join-Path $script:LogDir "sde_test_qformat.exe"; $ok = Join-Path $script:LogDir "sde_test_quant.exe"
        Step "08_sde_prepare_standalone_binaries" {
            Run-Exe "icx-cl" ($cflags + @("tests\test_qformat.cpp", "/Fe:$oq", "/Fo:$($script:LogDir)\sde_q1.obj"))
            Run-Exe "icx-cl" ($cflags + @("tests\test_quant.cpp", "/Fe:$ok", "/Fo:$($script:LogDir)\sde_q2.obj"))
        }
        if (Test-Path $oq) { $sq = $oq }
        if (Test-Path $ok) { $sk = $ok }
    }
    $sdeRuns = @(@("-hsw", $sq), @("-hsw", $sk), @("-adl", $sq), @("-adl", $sk), @("-ivb", $sq))
    foreach ($r in $sdeRuns) {
        $chip = $r[0]; $exe = $r[1]; $nm = [IO.Path]::GetFileNameWithoutExtension($exe)
        Step ("08_sde{0}_{1}" -f $chip, $nm) { Run-Exe $Sde @($chip, "--", $exe) }
    }
} else { Step "08_sde_skipped" { "Skipped: pass -Sde <full path to sde.exe> to run the AVX2+FMA / AVX-VNNI paths in emulation."; "[exit code 2]" } }

# ---- benchmarks (tables for the report) ----
Step "10_bench_qgemm_default" { Measure-Run (& $ex "bench_qgemm") "--full" }
Step "11_bench_qgemm_NF_QGEMM_off" { Measure-Run (& $ex "bench_qgemm") "--full" @{NF_QGEMM = "off"} }
Step "12_bench_int8_dot_4threads" { Run-Exe (& $ex "bench_int8_dot") @("--full", "--threads", "4") }

# ---- before/after: original source tree vs current tree, same compiler flags ----
if ($BaselineDir -and (Get-Command icx-cl -ErrorAction SilentlyContinue)) {
    $flags = @("/std:c++17", "/O2", "/EHsc", "/arch:AVX", "/DNOMINMAX", "/DWIN32_LEAN_AND_MEAN", "/D_CRT_SECURE_NO_WARNINGS", "/D_USE_MATH_DEFINES", "/nologo")
    $src = (Resolve-Path "tests\bench_fused_compare.cpp").Path
    $cur = (Get-Location).Path
    Step "20_compile_before_after" {
        Push-Location $script:LogDir
        Run-Exe "icx-cl" ($flags + @("/I$BaselineDir\include\model", "/I$BaselineDir\include\backend", $src, "/Fe:bfc_before.exe", "/Fo:bfc_before.obj"))
        Run-Exe "icx-cl" ($flags + @("/I$cur\include\model", "/I$cur\include\backend", $src, "/Fe:bfc_after.exe", "/Fo:bfc_after.obj"))
        Pop-Location
    }
    foreach ($t in 1, 4) {
        $tt = $t
        Step ("21_fused_before_threads{0}" -f $tt) { Run-Exe (Join-Path $script:LogDir "bfc_before.exe") @("--threads", "$tt") }
        Step ("22_fused_after_threads{0}" -f $tt) { Run-Exe (Join-Path $script:LogDir "bfc_after.exe") @("--threads", "$tt") }
    }
} else { Step "20_before_after_skipped" { "Skipped: pass -BaselineDir <unmodified original source tree> and load the oneAPI environment (icx-cl on PATH) to compare the original code with the new code."; "[exit code 2]" } }

# ---- optional sanitizer build (clang-cl ASan) ----
if ($Asan -and (Get-Command icx-cl -ErrorAction SilentlyContinue)) {
    Step "30_asan_build_and_run" {
        $out = Join-Path $script:LogDir "test_qformat_asan.exe"
        Run-Exe "icx-cl" @("/std:c++17", "/O1", "/Zi", "/EHsc", "/arch:AVX", "/fsanitize=address", "/DNOMINMAX", "/D_CRT_SECURE_NO_WARNINGS", "/D_USE_MATH_DEFINES", "/nologo", "/Iinclude", "/Iinclude\model", "/Iinclude\backend", "tests\test_qformat.cpp", "/Fe:$out", "/Fo:$($script:LogDir)\asan.obj")
        Run-Exe $out
    }
}

# ---- real model: quantise with the new writer, run nf_cli, record peak host memory ----
if ($Model -and (Test-Path $Model)) {
    $tok = Find-Tokenizer $Model $Tok
    if (-not $tok) {
        Step "40_model_runs_skipped" { "No tokenizer found. Pass -Tok <file.nft> (list the model folder: Get-ChildItem (Split-Path '$Model'))."; "[exit code 2]" }
    } else {
        $mdir = Join-Path $script:LogDir "models"; New-Item -ItemType Directory -Force -Path $mdir | Out-Null
        $models = @{ "f16_original" = $Model }
        if (Have-PythonNumpy) {
            foreach ($v in @(@("int8", "int8", @()), @("e5m2_v5", "fp8_e5m2", @()), @("e5m2_legacy_v4", "fp8_e5m2", @("--legacy")), @("int4", "int4", @()))) {
                $name = $v[0]; $dst = Join-Path $mdir ($name + ".nfw"); $quant = $v[1]; $extra = $v[2]
                Step ("40_quantize_" + $name) { Run-Exe "python" (@("tools\converter\quantize_nfw.py", $Model, $dst, "--quant", $quant) + $extra) }
                if (Test-Path $dst) { $models[$name] = $dst }
            }
        }
        foreach ($name in ($models.Keys | Sort-Object)) {
            $mp = $models[$name]; $nm = $name
            $cli = "run --model `"$mp`" --tok `"$tok`" --prompt `"Hello, my name is`" --tokens 48 --greedy --backend cpu"
            Step ("41_cli_cpu_" + $nm) { Measure-Run (& $ex "nf_cli") $cli }
            if ($nm -eq "int8" -or $nm -eq "e5m2_v5") {
                Step ("42_cli_cpu_QGEMM_off_" + $nm) { Measure-Run (& $ex "nf_cli") $cli @{NF_QGEMM = "off"} }
            }
        }
        if ($models.ContainsKey("int8")) {
            $mp = $models["int8"]
            foreach ($be in "opencl", "sycl") {
                $b = $be
                $cli = "run --model `"$mp`" --tok `"$tok`" --prompt `"Hello, my name is`" --tokens 48 --greedy --backend $b"
                Step ("43_cli_" + $b + "_int8_default") { Measure-Run (& $ex "nf_cli") $cli }
                Step ("43_cli_" + $b + "_int8_packed") { Measure-Run (& $ex "nf_cli") $cli @{NF_GPU_PACKED = "1"} }
            }
        }
    }
} else { Step "40_model_runs_skipped" { "No -Model given: pass -Model C:\Engines\nanoforge\weights\granite350m\model.nfw to run nf_cli on your model."; "[exit code 2]" } }

Write-Summary

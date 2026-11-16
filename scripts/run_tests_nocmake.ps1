# ctest replacement: runs the NanoForge test executables directly (no CMake / compiler needed).
#   powershell -ExecutionPolicy Bypass -File run_tests_nocmake.ps1 [-Build .\build] [-NoEnvMatrix] [-Only test_ops,test_quant] [-TimeoutSec 900]
#
# test_gemm_nt (OpenCL-only; new) is optional like test_opencl_backend.
# Mirrors the add_test() list in CMakeLists.txt (NF_TEST_TARGETS, + test_opencl_backend if present):
#   - pass = exit code 0
#   - test_opencl_backend: exit code 77 = SKIPPED (SKIP_RETURN_CODE 77)
#   - per-test timeout (default 900 s, same as "ctest --timeout 900")
#   - working directory = the build folder (ctest default)
# Then repeats the whole suite once per environment variant (the old "03_ctest_all_env_*" steps).
param(
    [string]$Build = "out\build\x64-Release-ALL",
    [string[]]$Only = @(),
    [int]$TimeoutSec = 900,
    [switch]$NoEnvMatrix
)

$ErrorActionPreference = "Continue"
$Build = (Resolve-Path $Build).Path

$Tests = @(
    "test_tensor", "test_ops", "test_model", "test_api", "test_tokenizer", "test_gpt2_pretokenizer",
    "test_kv_cache_quant", "test_flash_attention", "test_batch", "test_speculative", "test_chat",
    "test_fast_paths", "test_quant", "test_qformat", "gpu_validate", "gpu_packed_test",
    "bench_qgemm", "bench_int8_dot", "test_opencl_backend", "test_gemm_nt"
)
if ($Only.Count -gt 0) { $Tests = $Tests | Where-Object { $Only -contains $_ } }
$SkipCode = @{ "test_opencl_backend" = 77; "test_gemm_nt" = 77 }

# Environment variants: name -> hashtable of variables. The first entry is the plain run.
$Variants = [ordered]@{ "02_ctest_all" = @{} }
if (-not $NoEnvMatrix) {
    $Variants["03_ctest_all_env_NF_QGEMM=off"]      = @{ NF_QGEMM = "off" }
    $Variants["03_ctest_all_env_NF_QK_ISA=avx1"]    = @{ NF_QK_ISA = "avx1" }
    $Variants["03_ctest_all_env_NF_QK_ISA=off"]     = @{ NF_QK_ISA = "off" }
    $Variants["03_ctest_all_env_NF_F16C=off"]       = @{ NF_F16C = "off" }
    $Variants["03_ctest_all_env_NF_QGEMM_MAX_M=1"]  = @{ NF_QGEMM_MAX_M = "1" }
    $Variants["03_ctest_all_env_NF_QGEMM_MAX_M=64"] = @{ NF_QGEMM_MAX_M = "64" }
}

$stamp  = Get-Date -Format "yyyyMMdd_HHmmss"
$LogDir = Join-Path (Join-Path (Get-Location).Path "out\logs") ("ctest_{0}" -f $stamp)
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Find-Exe([string]$name) {
    foreach ($d in @($Build, (Join-Path $Build "Release"), (Join-Path $Build "bin"))) {
        $p = Join-Path $d ($name + ".exe")
        if (Test-Path $p) { return $p }
    }
    return $null
}

# Runs one exe with a timeout; returns @{Code=<int>; Timeout=<bool>}
function Invoke-Test([string]$exe, [string]$logFile, [int]$timeoutSec) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exe
    $psi.WorkingDirectory = $Build
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo = $psi
    [void]$p.Start()
    $so = $p.StandardOutput.ReadToEndAsync()
    $se = $p.StandardError.ReadToEndAsync()
    $timedOut = $false
    if (-not $p.WaitForExit($timeoutSec * 1000)) {
        $timedOut = $true
        try { & taskkill /PID $p.Id /T /F 2>&1 | Out-Null } catch { try { $p.Kill() } catch {} }
        [void]$p.WaitForExit(5000)
    }
    $p.WaitForExit()
    $text = $so.Result + $se.Result
    if ($timedOut) { $text += "`r`n[TIMEOUT after $timeoutSec s]" }
    $code = if ($timedOut) { -1 } else { $p.ExitCode }
    $text += "`r`n[exit code $code]"
    $text | Out-File -FilePath $logFile -Encoding utf8
    return @{ Code = $code; Timeout = $timedOut }
}

$All = New-Object System.Collections.Generic.List[object]
$failedTotal = 0

foreach ($vname in $Variants.Keys) {
    $vars = $Variants[$vname]
    $vdir = Join-Path $LogDir ($vname -replace '[^\w\.\-=]', '_')
    New-Item -ItemType Directory -Force -Path $vdir | Out-Null

    # set variant env vars (remember old values so they are restored afterwards)
    $saved = @{}
    foreach ($k in $vars.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k, "Process")
        [Environment]::SetEnvironmentVariable($k, $vars[$k], "Process")
    }

    Write-Host ""
    Write-Host ("=== {0} ===" -f $vname) -ForegroundColor Cyan
    $pass = 0; $fail = 0; $skip = 0; $miss = 0
    $sw0 = [Diagnostics.Stopwatch]::StartNew()

    foreach ($t in $Tests) {
        $exe = Find-Exe $t
        if (-not $exe) {
            # test_opencl_backend only exists in OpenCL builds - not an error if absent
            if ($t -eq "test_opencl_backend" -or $t -eq "test_gemm_nt") { continue }
            $status = "MISSING"; $secs = 0; $miss++
        } else {
            $sw = [Diagnostics.Stopwatch]::StartNew()
            $r = Invoke-Test $exe (Join-Path $vdir ($t + ".log")) $TimeoutSec
            $sw.Stop(); $secs = [math]::Round($sw.Elapsed.TotalSeconds, 1)
            if ($r.Timeout) { $status = "TIMEOUT"; $fail++ }
            elseif ($r.Code -eq 0) { $status = "PASS"; $pass++ }
            elseif ($SkipCode.ContainsKey($t) -and $r.Code -eq $SkipCode[$t]) { $status = "SKIPPED"; $skip++ }
            else { $status = ("FAIL ({0})" -f $r.Code); $fail++ }
        }
        $color = switch -Wildcard ($status) { "PASS" {"Green"} "SKIPPED" {"Yellow"} default {"Red"} }
        Write-Host ("  {0,-26} {1,-14} {2,8}" -f $t, $status, $secs) -ForegroundColor $color
        $All.Add([pscustomobject]@{ Variant = $vname; Test = $t; Status = $status; Seconds = $secs })
    }
    $sw0.Stop()
    $verdict = if ($fail -eq 0 -and $miss -eq 0) { "PASS" } else { "FAIL" }
    Write-Host ("  -> {0}: {1} passed, {2} failed, {3} skipped, {4} missing  ({5:N1} s)" -f $verdict, $pass, $fail, $skip, $miss, $sw0.Elapsed.TotalSeconds) -ForegroundColor $(if ($verdict -eq "PASS") {"Green"} else {"Red"})
    $failedTotal += $fail + $miss
    $All.Add([pscustomobject]@{ Variant = $vname; Test = "** SUITE **"; Status = $verdict; Seconds = [math]::Round($sw0.Elapsed.TotalSeconds, 1) })

    # restore env
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], "Process") }
}

# ---- summary ----
Write-Host ""
Write-Host "=== SUMMARY ===" -ForegroundColor Cyan
$suites = $All | Where-Object { $_.Test -eq "** SUITE **" }
$suites | Format-Table @{n="Step";e={$_.Variant}}, @{n="Status";e={$_.Status}}, @{n="Seconds";e={$_.Seconds}} -AutoSize | Out-String | Write-Host
($All | Format-Table Variant, Test, Status, Seconds -AutoSize | Out-String) | Out-File (Join-Path $LogDir "summary.txt") -Encoding utf8
$All | Export-Csv (Join-Path $LogDir "summary.csv") -NoTypeInformation

try {
    $zip = "$LogDir.zip"
    Compress-Archive -Path $LogDir -DestinationPath $zip -Force
    Write-Host ("Logs: {0}" -f $zip)
} catch { Write-Host ("Could not zip logs; send the folder {0}" -f $LogDir) -ForegroundColor Yellow }

exit $(if ($failedTotal -eq 0) { 0 } else { 1 })

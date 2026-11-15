# Shared helpers for run_i3_validation.ps1 / run_newer_hardware.ps1 (Windows PowerShell 5.1 compatible).
$ErrorActionPreference = "Continue"
$script:Results = New-Object System.Collections.ArrayList
$script:LogDir = $null

function Initialize-Logs([string]$Prefix) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $script:LogDir = Join-Path (Join-Path (Get-Location).Path "out\logs") ("{0}_{1}" -f $Prefix, $stamp)
    New-Item -ItemType Directory -Force -Path $script:LogDir | Out-Null
    Write-Host ("Logs: {0}" -f $script:LogDir) -ForegroundColor Yellow
}

# Run a native program with optional process-level environment variables; returns its output lines followed by "[exit code N]".
function Run-Exe([string]$Exe, [string[]]$ArgList = @(), [hashtable]$EnvVars = @{}) {
    if (-not (Test-Path $Exe) -and -not (Get-Command $Exe -ErrorAction SilentlyContinue)) { "NOT FOUND: $Exe"; "[exit code 127]"; return }
    $old = @{}
    foreach ($k in $EnvVars.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k, "Process"); [Environment]::SetEnvironmentVariable($k, [string]$EnvVars[$k], "Process") }
    try {
        $out = & $Exe @ArgList 2>&1 | ForEach-Object { "$_" }
        $code = $LASTEXITCODE
    } finally {
        foreach ($k in $old.Keys) { [Environment]::SetEnvironmentVariable($k, $old[$k], "Process") }
    }
    $out
    "[exit code $code]"
}

# Like Run-Exe, but a run that prints no result line (PASS/FAIL/UNVALIDATED/checked) is reported as exit code 3 (silent output is never a pass).
function Run-ExeChecked([string]$Exe, [string[]]$ArgList = @(), [hashtable]$EnvVars = @{}) {
    $lines = @(Run-Exe $Exe $ArgList $EnvVars)
    $text = ($lines -join "`n")
    if ($text -notmatch '(PASS|FAIL|UNVALIDATED|unavailable|not available|outputs checked)') {
        $lines = @($lines | Where-Object { $_ -notmatch '^\[exit code' }) + @("NO RESULT LINE PRINTED: treating as FAIL (build without the backend, or output lost)", "[exit code 3]")
    }
    $lines
}

# Run a program and record its peak working set (host RAM) and wall time. Returns lines incl. "[peak working set MB: x]" and "[exit code N]".
function Measure-Run([string]$Exe, [string]$ArgLine = "", [hashtable]$EnvVars = @{}) {
    if (-not (Test-Path $Exe)) { "NOT FOUND: $Exe"; "[exit code 127]"; return }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = (Resolve-Path $Exe).Path; $psi.Arguments = $ArgLine; $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.CreateNoWindow = $true
    foreach ($k in $EnvVars.Keys) { $psi.EnvironmentVariables[$k] = [string]$EnvVars[$k] }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = [System.Diagnostics.Process]::Start($psi)
    $so = $p.StandardOutput.ReadToEndAsync(); $se = $p.StandardError.ReadToEndAsync()
    $peak = 0
    while (-not $p.HasExited) {
        try { $p.Refresh(); if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 } } catch { }
        Start-Sleep -Milliseconds 25
    }
    $p.WaitForExit(); $sw.Stop()
    ($so.Result -split "`r?`n")
    ($se.Result -split "`r?`n")
    ("[peak working set MB: {0}]" -f [math]::Round($peak / 1MB, 1))
    ("[wall seconds: {0}]" -f [math]::Round($sw.Elapsed.TotalSeconds, 1))
    ("[exit code {0}]" -f $p.ExitCode)
}

# Run a block, save everything it outputs to a log file, and record PASS / FAIL / UNVALIDATED from the "[exit code N]" lines.
function Step([string]$Name, [scriptblock]$Body) {
    Write-Host ("== {0}" -f $Name) -ForegroundColor Cyan
    $log = Join-Path $script:LogDir (($Name -replace '[^A-Za-z0-9_\-]+', '_') + ".txt")
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $lines = @()
    try { $lines = @(& $Body) } catch { $lines = @("SCRIPT ERROR: " + $_.Exception.Message) }
    $sw.Stop()
    $lines | Out-File -FilePath $log -Encoding utf8
    $codes = @()
    foreach ($l in $lines) { if ("$l" -match '^\[exit code (-?\d+)\]$') { $codes += [int]$Matches[1] } }
    $status = "PASS"
    if ($lines -match 'SCRIPT ERROR') { $status = "ERROR" }
    elseif (@($codes | Where-Object { $_ -ne 0 -and $_ -ne 2 }).Count -gt 0) { $status = "FAIL" }
    elseif (@($codes | Where-Object { $_ -eq 2 }).Count -gt 0) { $status = "UNVALIDATED" }
    [void]$script:Results.Add([pscustomobject]@{ Step = $Name; Status = $status; Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1); Log = $log })
    $color = "Red"; if ($status -eq "PASS") { $color = "Green" } elseif ($status -eq "UNVALIDATED") { $color = "Yellow" }
    Write-Host ("   {0}  ({1}s)" -f $status, [math]::Round($sw.Elapsed.TotalSeconds, 1)) -ForegroundColor $color
}

function Get-SystemInfo {
    "Date: " + (Get-Date -Format "o")
    "OS: " + (Get-CimInstance Win32_OperatingSystem).Caption
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    "CPU: {0} (cores {1}, logical {2})" -f $cpu.Name, $cpu.NumberOfCores, $cpu.NumberOfLogicalProcessors
    "RAM: {0} GB" -f [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
    foreach ($g in (Get-CimInstance Win32_VideoController)) { "GPU: {0}  driver {1}" -f $g.Name, $g.DriverVersion }
    if (Get-Command cmake -ErrorAction SilentlyContinue) { "cmake: " + ((& cmake --version 2>&1 | Select-Object -First 1) -join "") }
    if (Get-Command icx-cl -ErrorAction SilentlyContinue) { "icx-cl: found on PATH" } else { "icx-cl: NOT on PATH (oneAPI environment not loaded; manual compile steps will be skipped)" }
    if (Get-Command sycl-ls -ErrorAction SilentlyContinue) { "--- sycl-ls"; & sycl-ls 2>&1 | ForEach-Object { "$_" } }
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { "--- nvidia-smi -L"; & nvidia-smi -L 2>&1 | ForEach-Object { "$_" } }
}

function Write-Summary {
    $script:Results | Format-Table Step, Status, Seconds -AutoSize | Out-String | Write-Host
    $summary = Join-Path $script:LogDir "SUMMARY.txt"
    ($script:Results | Format-Table Step, Status, Seconds, Log -AutoSize -Wrap | Out-String) | Out-File -FilePath $summary -Encoding utf8
    $zip = $script:LogDir + ".zip"
    try { Compress-Archive -Path (Join-Path $script:LogDir "*") -DestinationPath $zip -Force; Write-Host ("Send me this file: {0}" -f $zip) -ForegroundColor Yellow }
    catch { Write-Host ("Could not zip logs; send the folder {0}" -f $script:LogDir) -ForegroundColor Yellow }
}

function Find-Tokenizer([string]$ModelPath, [string]$Tok) {
    if ($Tok -and (Test-Path $Tok)) { return $Tok }
    if ($ModelPath) { $f = Get-ChildItem (Split-Path $ModelPath) -Filter "*.nft" -ErrorAction SilentlyContinue | Select-Object -First 1; if ($f) { return $f.FullName } }
    return ""
}
function Have-PythonNumpy {
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) { return $false }
    & python -c "import numpy" 2>&1 | Out-Null
    return ($LASTEXITCODE -eq 0)
}

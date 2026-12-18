<#
.SYNOPSIS
    Run one of the lab's benchmark scripts while logging GPU telemetry with nvidia-smi.

.DESCRIPTION
    Starts nvidia-smi in the background (one sample per -SampleIntervalMs), runs the chosen benchmark,
    stops the logger and prints a short telemetry summary. Telemetry goes to
    results/gpu_telemetry_<timestamp>.csv. For the baseline benchmark, the run's results are also copied
    to results/profiled_fp16_<timestamp>.csv and results/profiled_fp16_summary_<timestamp>.csv, the same
    names as the committed profiled run.

    Requirements: Windows PowerShell 5.1 or PowerShell 7, an NVIDIA GPU with drivers that provide
    nvidia-smi, CUDA-enabled PyTorch (the project pins the cu128 wheels), and uv unless -Python is given.
    The benchmarks load Qwen2.5 models from Hugging Face (downloaded on first use). The committed results
    were measured on an RTX 3050 Laptop GPU with 4 GB of VRAM.

.PARAMETER Benchmark
    baseline        src/benchmark.py                 FP16 throughput, latency and VRAM (default)
    kv_cache        src/kv_cache_benchmark.py        KV cache on/off
    ttft            src/ttft_benchmark.py            time to first token
    context         src/context_scaling_benchmark.py prompt-length scaling
    quantization    src/quantization_benchmark.py    needs -BenchmarkArgs '--mode','nf4' (fp16, int8, nf4, nf4_double)
    comparison      src/model_comparison.py          needs -BenchmarkArgs '--model','1.5b','--mode','nf4'
    evaluation      evaluation/run_evaluation.py     needs the arguments shown in the README

.PARAMETER BenchmarkArgs
    Extra arguments passed to the benchmark script, as an array.

.PARAMETER SampleIntervalMs
    nvidia-smi sampling interval in milliseconds. Default 1000.

.PARAMETER Python
    Python interpreter to use instead of "uv run python", for example .venv\Scripts\python.exe.

.EXAMPLE
    .\run_profiled_benchmark.ps1

.EXAMPLE
    .\run_profiled_benchmark.ps1 -Benchmark quantization -BenchmarkArgs '--mode','nf4','--validation'
#>
[CmdletBinding()]
param(
    [ValidateSet('baseline', 'kv_cache', 'ttft', 'context', 'quantization', 'comparison', 'evaluation')]
    [string]$Benchmark = 'baseline',
    [string[]]$BenchmarkArgs = @(),
    [ValidateRange(100, 60000)]
    [int]$SampleIntervalMs = 1000,
    [string]$Python = ''
)

$ErrorActionPreference = 'Stop'

$scripts = @{
    baseline     = 'src/benchmark.py'
    kv_cache     = 'src/kv_cache_benchmark.py'
    ttft         = 'src/ttft_benchmark.py'
    context      = 'src/context_scaling_benchmark.py'
    quantization = 'src/quantization_benchmark.py'
    comparison   = 'src/model_comparison.py'
    evaluation   = 'evaluation/run_evaluation.py'
}

$repoRoot = $PSScriptRoot
$resultsDir = Join-Path $repoRoot 'results'
$script = Join-Path $repoRoot $scripts[$Benchmark]

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw 'nvidia-smi was not found. Install the NVIDIA driver; these benchmarks need an NVIDIA GPU.'
}
if ($Python) {
    if (-not (Test-Path $Python)) { throw "Python interpreter not found: $Python" }
    $runner = $Python
    $runnerArgs = @($script) + $BenchmarkArgs
}
else {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw 'uv was not found. Install uv (https://docs.astral.sh/uv/) or pass -Python <path to python.exe>.'
    }
    $runner = 'uv'
    $runnerArgs = @('run', 'python', $script) + $BenchmarkArgs
}

New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$telemetryFile = Join-Path $resultsDir "gpu_telemetry_$stamp.csv"

$query = 'timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw,clocks.gr,clocks.mem'
$smiArgs = @("--query-gpu=$query", '--format=csv', "-lms", "$SampleIntervalMs", "--filename=$telemetryFile")

Write-Host "Benchmark : $Benchmark ($($scripts[$Benchmark]) $($BenchmarkArgs -join ' '))"
Write-Host "Telemetry : $telemetryFile (every $SampleIntervalMs ms)"

$logger = Start-Process -FilePath 'nvidia-smi' -ArgumentList $smiArgs -NoNewWindow -PassThru
$exitCode = 1
$started = Get-Date
Push-Location $repoRoot
try {
    & $runner @runnerArgs
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
    if (-not $logger.HasExited) { Stop-Process -Id $logger.Id -Force }
    $logger.WaitForExit()
}
$elapsed = (Get-Date) - $started

# Stopping nvidia-smi can cut its last line short; keep the header and complete rows only.
$lines = @()
if (Test-Path $telemetryFile) { $lines = @(Get-Content $telemetryFile) }
$rows = @()
if ($lines.Count -gt 0) {
    $columns = ($lines[0] -split ',').Count
    $rows = @($lines | Select-Object -Skip 1 | Where-Object { ($_ -split ',').Count -eq $columns })
    Set-Content -Path $telemetryFile -Value (@($lines[0]) + $rows) -Encoding Ascii
}
else {
    Write-Warning "No telemetry was written to $telemetryFile"
}

# Telemetry summary. nvidia-smi values look like "1234 MiB", "35.10 W", "57 %".
function Get-Column([int]$index) {
    foreach ($row in $rows) {
        $value = ($row -split ',')[$index].Trim() -replace '[^0-9.]', ''
        if ($value) { [double]$value }
    }
}
Write-Host ''
Write-Host ("Finished in {0:N1} s, exit code {1}, {2} telemetry samples" -f $elapsed.TotalSeconds, $exitCode, $rows.Count)
if ($rows.Count -gt 0) {
    $memory = Get-Column 3 | Measure-Object -Maximum
    $power = Get-Column 4 | Measure-Object -Maximum -Average
    $temperature = Get-Column 1 | Measure-Object -Maximum
    $utilization = Get-Column 2 | Measure-Object -Average
    Write-Host ("Peak memory used {0} MiB | peak power {1} W (mean {2:N1} W) | peak temperature {3} C | mean utilisation {4:N0} %" -f `
            $memory.Maximum, $power.Maximum, $power.Average, $temperature.Maximum, $utilization.Average)
}

if ($exitCode -eq 0 -and $Benchmark -eq 'baseline') {
    foreach ($pair in @(@('randomized_fp16.csv', "profiled_fp16_$stamp.csv"),
                        @('randomized_fp16_summary.csv', "profiled_fp16_summary_$stamp.csv"))) {
        $source = Join-Path $resultsDir $pair[0]
        if (Test-Path $source) {
            Copy-Item $source (Join-Path $resultsDir $pair[1])
            Write-Host "Saved results/$($pair[1])"
        }
    }
}

exit $exitCode

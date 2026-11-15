param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Ownership,
    [Parameter(Mandatory=$true)][string]$HistoricalRepo,
    [Parameter(Mandatory=$true)][ValidateSet('bf16')][string]$Precision
)

$ErrorActionPreference = 'Stop'
Set-Location ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..')))
$work = 'work/equalized-300-20261115'
$report = 'reports/equalized_300_20261115'
$sample = "$report/explanation-sample.json"
$transfer = "$work/transfer"
$driverLock = "$work/windows-pipeline.lock"
$stream = [IO.File]::Open($driverLock, 'CreateNew', 'Write', 'None')
$telemetry = $null

function Run-Python {
    & $Python -u @args
    if ($LASTEXITCODE -ne 0) {
        throw "Python process exited $($LASTEXITCODE): $args"
    }
}
function Write-State([string]$Phase, [string]$Detail) {
    $record = [ordered]@{
        phase = $Phase
        detail = $Detail
        driver_pid = $PID
        utc = [DateTime]::UtcNow.ToString('o')
        ownership_sha256 = (Get-FileHash -LiteralPath $Ownership).Hash.ToLowerInvariant()
        source_head = (git rev-parse HEAD)
    }
    $path = [IO.Path]::GetFullPath("$work/windows-pipeline-state.json")
    [IO.File]::WriteAllText("$path.tmp", (($record | ConvertTo-Json -Depth 6).Replace([string][char]13,[string]::Empty) + [char]10))
    Move-Item -LiteralPath "$path.tmp" -Destination $path -Force
}

try {
    $bytes = [Text.Encoding]::UTF8.GetBytes("$PID")
    $stream.Write($bytes, 0, $bytes.Length)
    $stream.Flush()
    $preflight = "$work/windows-prelaunch.json"
    if (-not (Test-Path -LiteralPath $preflight)) {
        Run-Python -m experiments.equalized_300.windows_audit_fresh --prelaunch --cache $transfer --work $work --ownership $Ownership --output $preflight
    }
    $pre = Get-Content -LiteralPath $preflight -Raw | ConvertFrom-Json
    if ($pre.ownership_sha256 -ne (Get-FileHash -LiteralPath $Ownership).Hash.ToLowerInvariant()) {
        throw 'Ownership hash changed since first launch'
    }
    Write-State 'quality' "CUDA BF16 with a frozen $($pre.run_names.Count)-cell Windows queue"
    $gpuLog = "$work/windows-telemetry-$PID.csv"
    $telemetry = Start-Process -FilePath (Get-Command nvidia-smi.exe).Source -ArgumentList @(
        '--query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw',
        '--format=csv','--loop=15'
    ) -WindowStyle Hidden -RedirectStandardOutput $gpuLog -RedirectStandardError "$work/windows-telemetry-$PID.stderr.log" -PassThru
    if (-not (Test-Path -LiteralPath "$work/windows-queue-complete.json")) {
        Run-Python -m experiments.equalized_300.worker quality --cache $transfer --output $work --host windows --device cuda --precision $Precision --ownership $Ownership
    }
    Write-State 'coverage_audit' 'Reconstructing all epoch orders and validation measurements'
    if (-not (Test-Path -LiteralPath "$work/windows-fresh-run-audit.json")) {
        Run-Python -m experiments.equalized_300.windows_audit_fresh --cache $transfer --work $work --ownership $Ownership --output "$work/windows-fresh-run-audit.json"
    }
    Write-State 'fp32_replay_and_explanations' 'Both endpoints of every Windows run on the shared tuning photos'
    $runPaths = @($pre.run_names | ForEach-Object { "$work/runs/$_" })
    $historicalRuns = @(
        (Get-Content "$report/windows-reuse-audit.json" -Raw | ConvertFrom-Json).runs |
        ForEach-Object { "$HistoricalRepo/work/long-horizon-vit-20261029/runs/$($_.run)" }
    )
    Run-Python -m experiments.equalized_300.explain --host windows --cache $transfer --sample $sample --work $work --run @runPaths @historicalRuns
    Write-State 'gallery' 'Validating raw numeric maps, scores and prepared input hashes'
    Run-Python -m experiments.equalized_300.windows_build_gallery --explanations "$work/explanations" --sample $sample --output "$work/gallery-windows"
    $index = Get-Content "$work/gallery-windows/index.json" -Raw | ConvertFrom-Json
    if ($index.checkpoint_sets -ne 2 * ($pre.run_names.Count + 12)) {
        throw 'Windows gallery has incomplete checkpoint coverage'
    }
    Write-State 'ready_to_publish' "$($index.checkpoint_sets) checkpoint sets with full numerical replay, source parity and coverage audit"
} catch {
    Write-State 'failed' $_.Exception.Message
    throw
} finally {
    if ($null -ne $telemetry -and -not $telemetry.HasExited) {
        Stop-Process -Id $telemetry.Id
    }
    $stream.Dispose()
    Remove-Item -LiteralPath $driverLock
}

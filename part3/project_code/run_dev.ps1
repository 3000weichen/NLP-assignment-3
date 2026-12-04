$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
$taskPilot = Join-Path $PSScriptRoot 'pilot.py'
$taskResults = Join-Path $PSScriptRoot 'results'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
foreach ($taskStyle in @('label', 'choice')) {
    foreach ($taskShots in @(0, 1)) {
        $taskSeeds = if ($taskShots -eq 0) { @(0) } else { @(0, 3, 5) }
        foreach ($taskSeed in $taskSeeds) {
            $taskOutput = Join-Path $taskResults "dev-full-$taskStyle-shots$taskShots-seed$taskSeed-v2"
            if (Test-Path (Join-Path $taskOutput 'metrics.json')) {
                Write-Host "Skipping completed run: $taskOutput"
                continue
            }
            if (Test-Path $taskOutput) {
                throw "Incomplete run exists at $taskOutput. Preserve or rename it before retrying."
            }
            & $taskPython -u $taskPilot --repetition-penalty 1.1 --subset dev --limit-per-class 0 --style $taskStyle --shots-per-class $taskShots --seed $taskSeed --output $taskOutput
            if ($LASTEXITCODE -ne 0) { throw "Run failed: $taskOutput" }
        }
    }
}
$taskRows = foreach ($taskFolder in Get-ChildItem $taskResults -Directory -Filter 'dev-full-*-v2') {
    $taskMetricPath = Join-Path $taskFolder.FullName 'metrics.json'
    if (Test-Path $taskMetricPath) {
        $taskMetrics = Get-Content $taskMetricPath -Raw | ConvertFrom-Json
        [pscustomobject]@{
            Run = $taskFolder.Name
            N = $taskMetrics.n
            Accuracy = $taskMetrics.accuracy
            MacroF1 = $taskMetrics.macro_f1
            Invalid = $taskMetrics.invalid_outputs
        }
    }
}
$taskRows | Format-Table -AutoSize

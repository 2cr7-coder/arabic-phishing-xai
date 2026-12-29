# Runs the whole analysis on the data already on disk and opens the figures.
# It makes NO API calls: generation (09) and the LLM judge are skipped, their cached output is reused.
#   .\run_pipeline.ps1              -> audit (01-07) + filter + evaluation + figures
#   .\run_pipeline.ps1 -SkipAudit   -> only filter + evaluation + figures (10-12)
#   .\run_pipeline.ps1 -WithTables  -> also rebuild results\tables\*.csv (audit, controls, robustness, faithfulness)
param([switch]$SkipAudit, [switch]$WithTables)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"

function Invoke-Step([string]$title, [string[]]$cmd) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor DarkGray
    Write-Host "  $title" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor DarkGray
    & $py @cmd
    if ($LASTEXITCODE -ne 0) { throw "$title failed (exit $LASTEXITCODE)" }
}

if (-not $SkipAudit) {
    Invoke-Step "01 - Dataset audit"                 @("notebooks\01_audit.py")
    Invoke-Step "02 - Length bias"                   @("notebooks\02_length_bias.py")
    Invoke-Step "03 - Length-only proof"             @("notebooks\03_length_proof.py")
    Invoke-Step "04 - Truncation control"            @("notebooks\04_truncation_control.py")
    Invoke-Step "05 - Top features"                  @("notebooks\05_top_features.py")
    Invoke-Step "06 - Rethinking checks"             @("notebooks\06_rethinking_checks.py")
    Invoke-Step "07 - Kanaan replication"            @("notebooks\07_kanaan_replication.py")
}
Invoke-Step "10 - Quality filter (cached judge, no API calls)" @("notebooks\10_filter_quality.py", "--no-judge")
Invoke-Step "11 - Evaluation: experiments A-G"   @("notebooks\11_evaluate_augmented.py")
Invoke-Step "12 - Figures"                       @("notebooks\12_figures.py")

if ($WithTables) {
    Invoke-Step "Tables - dataset audit + controlled experiments" @("-m", "src.eval.controls")
    Invoke-Step "Tables - robustness"                             @("-m", "src.eval.robustness")
    Invoke-Step "Tables - XAI faithfulness"                       @("-m", "src.explain.faithfulness")
}

Write-Host ""
Write-Host "Done. Numbers: results\eval_results.json, results\filter_report.json, results\tables\ | Write-up: docs\synthetic_augmentation\REPORT.md" -ForegroundColor Green
Invoke-Item "results\figures"

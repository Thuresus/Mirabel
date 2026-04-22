param(
    [string]$BaseUrl = "http://localhost:1234/v1",
    [string]$ApiKey = "lm-studio",
    [string]$CurrentModel = $env:MIRABEL_LLM_MODEL,
    [string]$PhiModel = "phi-4-mini-reasoning@q4_k_m"
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($CurrentModel)) {
    throw "CurrentModel is empty. Pass -CurrentModel or set MIRABEL_LLM_MODEL before running."
}

$root = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $root "app\storage\data\benchmarks"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$env:MIRABEL_LLM_PROVIDER = "openai-compatible"
$env:MIRABEL_LLM_BASE_URL = $BaseUrl
$env:MIRABEL_LLM_API_KEY = $ApiKey
$env:MIRABEL_DEBUG = "1"

foreach ($model in @($CurrentModel, $PhiModel)) {
    $safeName = $model -replace '[^a-zA-Z0-9_.-]', '_'
    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $logPath = Join-Path $logDir "lmstudio_phi_compare_${safeName}_${timestamp}.log"

    Write-Host ""
    Write-Host "=== Mirabel LM Studio benchmark: $model ==="
    Write-Host "Log: $logPath"

    $env:MIRABEL_LLM_MODEL = $model
    python -m app.main --benchmark --debug 2>&1 | Tee-Object -FilePath $logPath
}

Write-Host ""
Write-Host "Done. Review timing_summary turn, timing stage=llm_http, empty content errors, reasoning_content logs, visible_thinking_stripped, and close_session quality."

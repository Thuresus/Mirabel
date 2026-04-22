param(
    [string]$BaseUrl = "http://localhost:1234/v1",
    [string]$ApiKey = "lm-studio",
    [string]$ModelA = "Metaara_Qwen3.5_9B_Q4_K_M",
    [string]$ModelB = "Metaara_Qwen3.5_9B_Q5_K_M"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $root "app\storage\data\benchmarks"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$env:MIRABEL_LLM_PROVIDER = "openai-compatible"
$env:MIRABEL_LLM_BASE_URL = $BaseUrl
$env:MIRABEL_LLM_API_KEY = $ApiKey
$env:MIRABEL_DEBUG = "1"

foreach ($model in @($ModelA, $ModelB)) {
    $safeName = $model -replace '[^a-zA-Z0-9_.-]', '_'
    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $logPath = Join-Path $logDir "lmstudio_${safeName}_${timestamp}.log"

    Write-Host ""
    Write-Host "=== Mirabel LM Studio benchmark: $model ==="
    Write-Host "Log: $logPath"

    $env:MIRABEL_LLM_MODEL = $model
    python -m app.main --benchmark --debug 2>&1 | Tee-Object -FilePath $logPath
}

Write-Host ""
Write-Host "Done. Compare timing_summary turn, timing stage=llm_http, visible answers, and visible_thinking_stripped."

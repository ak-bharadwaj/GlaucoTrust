# GlaucoTrust — One-Command Local Offline Start (Windows PowerShell)
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Virtual environment missing. Run .\setup.ps1 first."
}
if (Test-Path "bundle_local\manifest.json") {
    $env:GLAUCOTRUST_BUNDLE_DIR = (Resolve-Path "bundle_local").Path
    $env:GLAUCOTRUST_DEVICE = "cpu"
    Write-Host "Starting GlaucoTrust with OFFLINE real model bundle at http://127.0.0.1:5000" -ForegroundColor Green
} else {
    Remove-Item Env:GLAUCOTRUST_BUNDLE_DIR -ErrorAction SilentlyContinue
    Write-Host "Starting GlaucoTrust in STUB mode at http://127.0.0.1:5000" -ForegroundColor Yellow
}
$env:GLAUCOTRUST_WORK_DIR = Join-Path (Get-Location).Path "runtime"
$env:HF_HUB_OFFLINE = "1"
$env:TORCH_HOME = Join-Path (Get-Location).Path "models_local\torch_cache"
& $py app.py

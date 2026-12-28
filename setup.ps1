# GlaucoTrust — One-Command Local Offline Setup (Windows PowerShell)
param(
    [switch]$SkipML
)
$ErrorActionPreference = "Stop"

Write-Host "=== GlaucoTrust Local Setup ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv .venv --python 3.12
    } else {
        python -m venv .venv
    }
}

$py = ".\.venv\Scripts\python.exe"
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $py -r requirements-lock.txt
    if (-not $SkipML) {
        uv pip install --python $py --extra-index-url https://download.pytorch.org/whl/cpu `
            "torch==2.11.0+cpu" "torchvision==0.26.0+cpu" "timm>=1.0" `
            "segmentation-models-pytorch>=0.5" "safetensors>=0.5" `
            "opencv-python-headless>=5.0" "grad-cam>=1.5"
    }
    uv pip install --python $py --no-deps -e .
} else {
    & $py -m pip install -r requirements-lock.txt
    if (-not $SkipML) {
        & $py -m pip install --extra-index-url https://download.pytorch.org/whl/cpu `
            "torch==2.11.0+cpu" "torchvision==0.26.0+cpu" "timm>=1.0" `
            "segmentation-models-pytorch>=0.5" "safetensors>=0.5" `
            "opencv-python-headless>=5.0" "grad-cam>=1.5"
    }
    & $py -m pip install --no-deps -e .
}

# Assemble offline bundle from models_local/ if all weights exist (defaults to balanced WP4 B1 demo refit)
$reqWeights = @("models_local\localizer.safetensors", "models_local\segmenter.safetensors")
$expectedB1Sha = "A6281FAE962D7C1DB8A4F8E986A7B3A36E16032996B54A1AFA6D133F716D1080"
$clf = if (Test-Path "models_local\classifier_b1_demo.safetensors") { "models_local\classifier_b1_demo.safetensors" }
       elseif (Test-Path "models_local\classifier.safetensors") { "models_local\classifier.safetensors" }
       else { $null }
if ((Test-Path $reqWeights[0]) -and (Test-Path $reqWeights[1]) -and $clf) {
    $actualSha = (Get-FileHash $clf -Algorithm SHA256).Hash
    if ($actualSha -ne $expectedB1Sha) {
        Write-Warning "Classifier SHA-256 ($actualSha) differs from expected balanced B1 demo refit ($expectedB1Sha)."
    }
    $cal = "reports\wp7\calibration.json"
    $meta = "reports\wp9\demo_refit_meta.json"
    $sha = (git rev-parse HEAD).Trim()
    & $py scripts/build_bundle.py `
        --out-dir bundle_local `
        --localizer models_local\localizer.safetensors `
        --segmenter models_local\segmenter.safetensors `
        --classifier $clf `
        --calibration-json $cal `
        --demo-meta-json $meta `
        --git-commit $sha `
        --fold-hash 237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95 `
        --data-hash 15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D
    Write-Host "Offline bundle verified in .\bundle_local" -ForegroundColor Green
} else {
    Write-Host "Note: model weights not found in .\models_local\; app will run in stub mode until weights are placed." -ForegroundColor Yellow
}
Write-Host "Setup complete. Start with: .\start.ps1" -ForegroundColor Green

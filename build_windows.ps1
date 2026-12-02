$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$modelPath = Join-Path $projectRoot "artifacts\busi_resnet18_fold1.pth"
if (-not (Test-Path -LiteralPath $modelPath)) {
    throw "Model checkpoint not found. Run 'python -m app.download_model' first, then run this script again."
}

python -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --onedir `
    --name "AI BREAST CANCER PROJ" `
    --add-data "${modelPath};artifacts" `
    --add-data "samples\ultrasound;samples\ultrasound" `
    --hidden-import app.mmfm_busi `
    --hidden-import app.busi_preprocessing `
    --hidden-import app.model `
    app\main.py

Write-Host "Build complete: $projectRoot\dist\AI BREAST CANCER PROJ\AI BREAST CANCER PROJ.exe"

# Stage 2 (model lead): tests, then train + track with MLflow + register v1 (@champion).
#   powershell -ExecutionPolicy Bypass -File .\run_stage2.ps1
# Start over from zero (deletes mlflow.db and mlruns):   ... .\run_stage2.ps1 -Reset
# Look at your runs in the browser (http://127.0.0.1:5000):
#   .\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
param([switch]$Reset)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$ok = & python -c "import sys; print(sys.version_info[:2] >= (3, 11))"
if ($ok -ne "True") { throw "Python 3.11 or newer is needed (python --version)" }
if (-not (Test-Path ".venv\Scripts\python.exe")) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
Write-Host "=== Installing requirements (first time takes a few minutes) ===" -ForegroundColor Cyan
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed - send the red lines above to Claude" }
$env:PYTHONPATH = "src"

Write-Host "`n=== Tests ===" -ForegroundColor Cyan
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "tests failed" }

if (-not (Test-Path "data\train_clean.csv")) {
    Write-Host "`nSTOPPED before training: data\train_clean.csv does not exist yet." -ForegroundColor Yellow
    Write-Host "It is made by the data lead's cleaning code (Stage 1). Get it from her (git pull, then run her cleaning script, or ask her to send the file) and run this script again." -ForegroundColor Yellow
    exit 0
}

Write-Host "`n=== Training and registering v1 ===" -ForegroundColor Cyan
if ($Reset) { & $py -m mp080.train --reset } else { & $py -m mp080.train }
if ($LASTEXITCODE -ne 0) { throw "training did not finish - read the message above" }
Write-Host "`nDone. Commit: mlflow.db, models\model.joblib, the tracking lines of findings.yaml" -ForegroundColor Green

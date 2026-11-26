# Commit ONLY the Stage 2 files and push. Shows you what will be committed and asks first.
#   powershell -ExecutionPolicy Bypass -File .\commit_stage2.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path "mlflow.db")) { throw "mlflow.db is missing - run run_stage2.ps1 first" }
Write-Host "You will commit as: $(git config user.name) <$(git config user.email)>" -ForegroundColor Cyan
Write-Host "(if that is not YOUR GitHub account, stop and fix it with git config user.name / user.email)"

$files = "mlflow.db", "models/model.joblib", "src/mp080/__init__.py", "src/mp080/config.py",
         "src/mp080/train.py", "tests/test_train.py", "params.yaml", "requirements.txt", "pytest.ini",
         "run_stage2.ps1", "run_stage2.bat", "commit_stage2.ps1", "CONTINUE.md",
         "findings.yaml", "reports/findings.yaml"
$existing = @($files | Where-Object { Test-Path $_ })
git add -- $existing
Write-Host "`nThese changes will be committed:" -ForegroundColor Cyan
git status --short
$ans = Read-Host "`nType yes to commit and push"
if ($ans -ne "yes") { Write-Host "Nothing committed."; exit 0 }

git commit -m "Stage 2: MLflow tracking, v1 registered as champion, model.joblib, tests"
if ($LASTEXITCODE -ne 0) { throw "commit failed (nothing to commit?)" }
git pull --rebase origin main
if ($LASTEXITCODE -ne 0) { throw "git pull --rebase hit a conflict. Do not force anything; send the message above to Claude." }
git push origin HEAD:main
if ($LASTEXITCODE -ne 0) { throw "push failed - send the message above to Claude" }
Write-Host "`nPushed. Check https://github.com/YashasviParashar/SCSE3040-G170-MP080/commits/main" -ForegroundColor Green
exit 0

@echo off
REM Double-click launcher for run_stage2.ps1
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File "%~dp0run_stage2.ps1"
pause

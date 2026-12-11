# Aegis Movement Check - one-click launcher (Windows PowerShell)
# Usage: right-click -> "Run with PowerShell", or from a terminal:  .\start.ps1
# Creates .venv + installs deps on first run, then starts the app on the LAN.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
$streamlit = Join-Path $root ".venv\Scripts\streamlit.exe"

if (-not (Test-Path $python)) {
    Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Cyan
    py -3.12 -m venv .venv
    & $python -m pip install --upgrade pip
    & $python -m pip install -r requirements.txt
}

if (-not (Test-Path $streamlit)) {
    Write-Host "Installing dependencies..." -ForegroundColor Cyan
    & $python -m pip install -r requirements.txt
}

$lan = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
        Select-Object -First 1).IPAddress

Write-Host ""
Write-Host "  Aegis Movement Check" -ForegroundColor Green
Write-Host "  Laptop:  http://localhost:8501"
if ($lan) { Write-Host "  Phone:   http://${lan}:8501   (same Wi-Fi)" }
Write-Host "  Stop with Ctrl+C"
Write-Host ""

& $streamlit run app.py --server.headless true --server.port 8501 --server.address 0.0.0.0

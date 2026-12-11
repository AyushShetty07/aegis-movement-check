@echo off
REM Aegis Movement Check - double-click launcher for Windows.
REM Starts the app, then keeps the window open after you stop it (Ctrl+C).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
pause

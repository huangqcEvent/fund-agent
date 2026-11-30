@echo off
cd /d "%~dp0"
start "fund-agent-sales-api" ".venv\Scripts\fund-agent-sales-api.exe"
timeout /t 3 /nobreak >nul
start "" "http://127.0.0.1:8000/"

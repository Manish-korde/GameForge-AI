@echo off
setlocal
title GameForge AI - Local Server
echo ========================================================
echo   GameForge AI - Local Production Server
echo ========================================================
cd /d "%~dp0"

if not exist "backend\venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at backend\venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist "gui\dist\index.html" (
    echo [INFO] gui\dist\index.html not found. Building React frontend...
    pushd gui
    call npm run build
    popd
)

echo.
echo [0/2] Cleaning up any existing server on port 8000...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    echo       Stopping old PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)

echo [1/2] Starting FastAPI + AI Models on http://127.0.0.1:8000 ...
echo       (Please wait ~10-15 seconds for TensorFlow and PyTorch to load)
echo.

REM Launch browser only once http://127.0.0.1:8000/status is responding
start "" /b powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/status' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {} Start-Sleep -Seconds 2 }"

cd /d "%~dp0backend"
venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
pause

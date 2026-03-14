@echo off
REM ──────────────────────────────────────────────────────────
REM  Start all services for the Drone Dashboard (Windows)
REM    1. Stream Server        (Flask,   port 8890)
REM    2. MAVLink Radio Bridge (FastAPI, port 8765)
REM    3. UI Frontend          (Vite,    port 8080)
REM ──────────────────────────────────────────────────────────

set ROOT_DIR=%~dp0
set DASHBOARD_DIR=%ROOT_DIR%src\prototypes\drone_dashboard
set PYTHON_SERVER_DIR=%DASHBOARD_DIR%\python_server

REM ── 1. Stream Server (Flask on port 8890) ──────────────────
echo [stream_server] Starting on port 8890...
start "Stream Server :8890" cmd /k "cd /d %PYTHON_SERVER_DIR% && python stream_server.py"

REM ── 2. MAVLink Radio Bridge (FastAPI on port 8765) ─────────
echo [mavlink_bridge] Starting on port 8765...
start "MAVLink Bridge :8765" cmd /k "cd /d %PYTHON_SERVER_DIR% && python -m uvicorn mavlink_radio_bridge:app --host 0.0.0.0 --port 8765 --reload"

REM ── 3. UI Frontend (Vite dev server on port 8080) ──────────
echo [frontend] Starting on port 8080...
start "Frontend :8080" cmd /k "cd /d %DASHBOARD_DIR% && npm run dev"

echo.
echo ════════════════════════════════════════════════════
echo   All services started in separate windows:
echo     Stream Server   - http://localhost:8890
echo     MAVLink Bridge  - http://localhost:8765
echo     Frontend UI     - http://localhost:8080
echo.
echo   Close each window individually to stop a service.
echo ════════════════════════════════════════════════════
echo.

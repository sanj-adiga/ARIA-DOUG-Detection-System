@echo off
REM This batch file uses Anaconda's command line environment
cd /d C:\Users\will9\Documents\Github\The-Red-Hot-Compile-Peppers

REM Activate the pi-sim Anaconda environment
call C:\Users\will9\anaconda3\Scripts\activate.bat dronecam

REM Start the three services in separate windows
start "Stream Server" cmd /k "cd src\prototypes\drone_dashboard\python_server && python stream_server.py --source rtsp://10.42.0.1:8554/cam"
timeout /t 2 /nobreak
start "MAVLink Bridge" cmd /k "cd src\prototypes\drone_dashboard\python_server && python -m uvicorn mavlink_radio_bridge:app --host 0.0.0.0 --port 8765 --reload"
timeout /t 2 /nobreak
start "Frontend UI" cmd /k "cd src\prototypes\drone_dashboard && npm run dev"

echo.
echo ════════════════════════════════════════════════════
echo All services started!
echo   Stream Server   → http://localhost:8890
echo   MAVLink Bridge  → http://localhost:8765
echo   Frontend UI     → http://localhost:8080
echo ════════════════════════════════════════════════════



@echo off
setlocal EnableExtensions
rem Optional LAN-sharing launcher. Default start-app.cmd remains localhost-only.
rem Review notes/internal-sharing.md before sharing the URL.
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "TEMP=%~dp0build\temp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"

if not exist "%PYTHON%" (
    echo [ERROR] Project Python environment is missing: %PYTHON%
    echo Please restore .venv or reinstall project dependencies.
    pause
    exit /b 1
)

if not exist "%~dp0src\app.py" (
    echo [ERROR] Application file is missing.
    pause
    exit /b 1
)

rem Use only on a trusted internal network. No authentication is configured.
rem If 0.0.0.0 is blocked by policy, set SHARING_ADDRESS to a local internal IPv4.
set "SHARING_ADDRESS=0.0.0.0"
set "SHARING_PORT=8501"

echo ============================================================
echo Inference Roofline Lab - Internal sharing mode
echo ============================================================
echo WARNING: anyone who can reach this computer on port %SHARING_PORT%
echo can use the app. No login or access control is configured.
echo Keep this window open only while sharing is needed.
echo Close this window to stop the shared service.
echo.
echo Local URL: http://localhost:%SHARING_PORT%
echo For colleagues, use one of this computer's real internal IPv4 addresses:
echo   http://172.16.22.39:%SHARING_PORT%
echo   http://20.0.0.79:%SHARING_PORT%
echo (Virtual adapter addresses are not recommended for sharing.)
echo.

"%PYTHON%" -m streamlit run "%~dp0src\app.py" --server.address %SHARING_ADDRESS% --server.port %SHARING_PORT% --server.headless true --browser.gatherUsageStats false

if errorlevel 1 (
    echo.
    echo [ERROR] The shared app stopped unexpectedly. Review the messages above.
    pause
)
endlocal

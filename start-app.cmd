@echo off
setlocal
rem Windows launcher for the isolated project environment; no PowerShell policy change.
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "TEMP=%~dp0build\temp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"

if not exist "%PYTHON%" (
    echo [ERROR] Project Python environment is missing: %PYTHON%
    echo Please restore .venv or reinstall the project dependencies.
    pause
    exit /b 1
)

set "APP=%~dp0src\app.py"
if not exist "%APP%" set "APP=%~dp0src\environment_check.py"

set "STREAMLIT_SERVER_PORT=8501"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "STREAMLIT_SERVER_HEADLESS=true"
set "STREAMLIT_GLOBAL_DEVELOPMENT_MODE=false"

echo Starting Inference Roofline Lab...
echo URL: http://localhost:8501
echo Close this window to stop the app.
"%PYTHON%" -m streamlit run "%APP%" --server.address localhost --server.port 8501 --server.headless true --browser.gatherUsageStats false

if errorlevel 1 (
    echo.
    echo [ERROR] The app stopped unexpectedly. Review the messages above.
    pause
)
endlocal

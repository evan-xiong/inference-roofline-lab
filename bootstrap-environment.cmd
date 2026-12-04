@echo off
setlocal EnableExtensions
rem Portable Windows setup; run once after cloning, or after deleting .venv.
rem Optional: set ROOFLINE_BOOTSTRAP_PYTHON to a Python 3.12 executable.
cd /d "%~dp0"
set "TEMP=%~dp0build\temp"
set "TMP=%TEMP%"
set "PIP_CACHE_DIR=%~dp0build\pip-cache"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"

if defined ROOFLINE_BOOTSTRAP_PYTHON (
    set "PYTHON_CMD=%ROOFLINE_BOOTSTRAP_PYTHON%"
    goto :create
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_CMD=py -3.12"
        goto :create
    )
)
where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys; assert sys.version_info >= (3, 12)" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_CMD=python"
        goto :create
    )
)

echo [ERROR] Python 3.12 was not found.
echo Install Python 3.12 from https://www.python.org/downloads/
echo Or set ROOFLINE_BOOTSTRAP_PYTHON to the full path of python.exe, then retry.
echo No global installation or PowerShell policy change is performed by this script.
exit /b 1

:create
if not exist ".venv\Scripts\python.exe" (
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 goto :error
)
set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"
"%VENV_PYTHON%" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt"
if errorlevel 1 goto :error
"%VENV_PYTHON%" -m pip check
if errorlevel 1 goto :error
"%VENV_PYTHON%" -m unittest discover -s "%~dp0tests" -v
if errorlevel 1 goto :error

echo.
echo Environment is ready. Run start-app.cmd to start the application.
echo The existing requirements.lock was not overwritten.
exit /b 0

:error
echo.
echo [ERROR] Environment setup failed. Review the messages above.
exit /b 1

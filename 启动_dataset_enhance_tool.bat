@echo off
cd /d "%~dp0"

set "PYTHON=%USERPROFILE%\.workbuddy\binaries\python\envs\default\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo [ERROR] Python venv not found.
    echo Expected: %PYTHON%
    echo.
    echo Please run install_deps.bat first to set up the environment,
    echo or use conda to create a virtual environment:
    echo   conda create -n dataset_tool python=3.11 -y
    echo   conda activate dataset_tool
    echo   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    pause
    exit /b 1
)

if not exist "main.py" (
    echo [ERROR] main.py not found in current directory.
    pause
    exit /b 1
)

echo [INFO] Launching Dataset Enhance Tool GUI ...
"%PYTHON%" main.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] GUI exited with code %errorlevel%.
)
pause

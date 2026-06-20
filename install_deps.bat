@echo off
echo ===============================================
echo  Dataset Enhance Tool - Install Dependencies
echo ===============================================
echo.

set "PYTHON=%USERPROFILE%\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
set "MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"

if not exist "%PYTHON%" (
    echo [ERROR] Python venv not found: %PYTHON%
    echo Please ensure WorkBuddy managed Python is set up.
    pause
    exit /b 1
)

echo [INFO] Installing dependencies from requirements.txt ...
echo [INFO] Mirror: %MIRROR%
echo.

"%PYTHON%" -m pip install -r requirements.txt -i %MIRROR%

if %errorlevel% equ 0 (
    echo.
    echo [DONE] All dependencies installed successfully.
    echo Double-click "run.bat" to launch the tool.
) else (
    echo.
    echo [ERROR] Installation failed. Check the output above.
)

pause

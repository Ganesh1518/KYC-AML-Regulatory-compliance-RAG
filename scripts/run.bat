@echo off
REM Windows convenience launcher.
REM   scripts\run.bat setup     create the venv and install dependencies
REM   scripts\run.bat all       run the full pipeline
REM   scripts\run.bat test      run the test suite
REM   scripts\run.bat <cmd>     pass anything else straight to run.py
setlocal
cd /d "%~dp0.."
set VENV=.venv

if /I "%1"=="setup" goto setup
if not exist "%VENV%\Scripts\python.exe" (
    echo No .venv found. Run: scripts\run.bat setup
    exit /b 1
)
call "%VENV%\Scripts\activate.bat"
if /I "%1"=="test" (
    shift
    python -m pytest -v %*
    exit /b %ERRORLEVEL%
)
python run.py %*
exit /b %ERRORLEVEL%

:setup
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.12 not found.
    echo Install it from python.org and tick "Add python.exe to PATH".
    exit /b 1
)
if not exist "%VENV%" py -3.12 -m venv "%VENV%"
call "%VENV%\Scripts\activate.bat"
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo pip install failed. Retrying torch from the CPU wheel index...
    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
)
python -c "import torch, faiss; print('torch', torch.__version__); print('faiss ok')"
if not exist ".env" (
    copy .env.example .env >nul
    echo Created .env - add your GOOGLE_API_KEY to it.
)
echo Setup complete. Activate with: .venv\Scripts\activate
exit /b 0

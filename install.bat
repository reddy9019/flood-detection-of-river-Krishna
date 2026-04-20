@echo off
echo ==================================================
echo Flood Inundation Project - Automated Setup Script
echo ==================================================

echo.
echo [1/4] Creating Python Virtual Environment (venv)...
python -m venv venv

echo.
echo [2/4] Activating Virtual Environment...
call venv\Scripts\activate.bat

echo.
echo [3/4] Installing foundational build tools (setuptools, wheel)...
python -m pip install --upgrade pip setuptools wheel

echo.
echo [4/4] Installing project requirements from requirements.txt...
pip install -r requirements.txt

echo.
echo ==================================================
echo Setup successfully completed!
echo ==================================================
echo.
echo To run the project, make sure the virtual environment is activated by running:
echo     venv\Scripts\activate
echo.
pause

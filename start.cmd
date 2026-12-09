@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Follow the installation steps in README.md to create .venv first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" classroom_app.py
if errorlevel 1 pause

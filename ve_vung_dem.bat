@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe dem_to.py roi %*

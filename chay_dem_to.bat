@echo off
cd /d "%~dp0"
set TMP=%~dp0.cache\tmp
set TEMP=%~dp0.cache\tmp
.venv\Scripts\python.exe dem_to.py run %*
pause

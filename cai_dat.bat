@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === CAI DAT CHUONG TRINH DEM TO ===
where python >nul 2>nul
if errorlevel 1 (
  echo [LOI] Chua co Python. Tai Python 3.12 tro len tai https://www.python.org/downloads/
  echo       Khi cai nho tick "Add python.exe to PATH", sau do chay lai file nay.
  pause
  exit /b 1
)
if not exist .cache\tmp mkdir .cache\tmp
set TMP=%~dp0.cache\tmp
set TEMP=%~dp0.cache\tmp
set PIP_CACHE_DIR=%~dp0.cache\pip
if not exist .venv\Scripts\python.exe (
  echo Tao moi truong Python...
  python -m venv .venv
)
.venv\Scripts\python.exe -m pip install --upgrade pip
nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo Khong thay card NVIDIA - cai PyTorch ban CPU
  .venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
) else (
  echo Co card NVIDIA - cai PyTorch ban GPU
  .venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo [LOI] Cai dat that bai. Kiem tra mang roi chay lai.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import cv2, torch, ultralytics; print(\"OK - torch\", torch.__version__, \"| GPU:\", torch.cuda.is_available())"
echo.
echo === XONG. Nhap dup chay_dem_to.bat de bat dau dem. ===
pause

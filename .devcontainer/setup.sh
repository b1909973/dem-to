#!/usr/bin/env bash
# Chạy tự động 1 lần khi tạo Codespace: cài thư viện cho chương trình đếm tô.
set -euo pipefail
sudo apt-get update -y
sudo apt-get install -y libgl1 libglib2.0-0 fonts-dejavu-core tzdata netcat-openbsd
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt || pip install ultralytics opencv-python numpy pillow
python -c "import cv2, torch, ultralytics; print('OK - torch', torch.__version__)"
chmod +x linux/*.sh
echo "== Cài xong. Bắt đầu đếm:  bash linux/chay_nen.sh"

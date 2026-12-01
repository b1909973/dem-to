#!/usr/bin/env bash
# Cài đặt chương trình đếm tô trên Ubuntu (Oracle Cloud Always Free - máy ARM Ampere A1).
# Chạy từ thư mục chương trình:   bash linux/cai_dat.sh
set -euo pipefail
cd "$(dirname "$0")/.."
APP_DIR="$(pwd)"
APP_USER="$(whoami)"

echo "== 1/5 Cài gói hệ thống"
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip libgl1 libglib2.0-0 fonts-dejavu-core netcat-openbsd

echo "== 2/5 Đặt múi giờ Việt Nam (để giờ trong log và reset theo ngày đúng)"
sudo timedatectl set-timezone Asia/Ho_Chi_Minh

echo "== 3/5 Tạo môi trường Python và cài thư viện (5-15 phút)"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if ! .venv/bin/pip install -r requirements.txt; then
    echo "   Phiên bản cố định không cài được, thử bản mới nhất..."
    .venv/bin/pip install ultralytics opencv-python numpy pillow
fi
.venv/bin/python -c "import cv2, torch, ultralytics; print('   OK - torch', torch.__version__, '| ultralytics', ultralytics.__version__)"

echo "== 4/5 Kiểm tra kết nối camera"
HOST_PORT=$(.venv/bin/python -c "
import sys; sys.argv=['x']; import dem_to as D, urllib.parse as u
p = u.urlparse(D.load_config('config.json')['source']); print(p.hostname, p.port or 554)" | tail -n 1)
if nc -z -w 5 $HOST_PORT; then
    echo "   Camera $HOST_PORT: KẾT NỐI ĐƯỢC"
else
    echo "   CẢNH BÁO: không kết nối được camera $HOST_PORT"
    echo "   -> Kiểm tra IP/DDNS và mở cổng 554 trên router của quán. Chương trình vẫn được cài và sẽ tự thử lại."
fi

echo "== 5/5 Tạo dịch vụ chạy nền (tự khởi động khi bật máy, tự chạy lại khi lỗi)"
sudo tee /etc/systemd/system/dem-to.service >/dev/null <<EOF
[Unit]
Description=Dem to pho
After=network-online.target
Wants=network-online.target

[Service]
User=$APP_USER
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/python -u dem_to.py run --no-show
Restart=always
RestartSec=10
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now dem-to
chmod +x linux/*.sh

echo
echo "== XONG. Chương trình đang chạy nền."
echo "   Xem tình trạng:   bash linux/xem.sh"
echo "   Xem log trực tiếp: journalctl -u dem-to -f"

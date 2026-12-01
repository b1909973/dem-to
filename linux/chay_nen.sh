#!/usr/bin/env bash
# Chạy chương trình đếm tô ở chế độ nền khi KHÔNG có systemd (GitHub Codespaces, Docker...).
# Dừng:  bash linux/chay_nen.sh stop
cd "$(dirname "$0")/.."
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
mkdir -p output
PIDFILE=output/dem_to.pid

if [ "${1:-}" = "stop" ]; then
    [ -f $PIDFILE ] && kill "$(cat $PIDFILE)" 2>/dev/null && rm -f $PIDFILE && echo "Đã dừng." || echo "Không có chương trình nào đang chạy."
    exit 0
fi
if [ -f $PIDFILE ] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; then
    echo "Chương trình đang chạy rồi (PID $(cat $PIDFILE)). Xem: bash linux/xem.sh"
    exit 0
fi

HOST_PORT=$($PY -c "
import sys, re; sys.argv=['x']; import dem_to as D, urllib.parse as u
s = D.load_config('config.json')['source']; p = u.urlparse(s)
if not p.hostname:
    print('SAI', repr(re.sub(r':[^:@/]*@', ':***@', s)))  # che mật khẩu
else:
    print(p.hostname, p.port or 554)" 2>/dev/null | tail -n 1)
case "$HOST_PORT" in
  SAI*)
    echo "LỖI: địa chỉ camera sai định dạng: ${HOST_PORT#SAI }"
    echo "     Phải có dạng: rtsp://admin:MAT_KHAU@IP_HOAC_DDNS:554/cam/realmonitor?channel=1&subtype=1"
    echo "     Sửa Secret CAMERA_SOURCE rồi khởi động lại Codespace."
    exit 1 ;;
esac
if nc -z -w 5 $HOST_PORT 2>/dev/null; then echo "Camera $HOST_PORT: kết nối được"; else echo "CẢNH BÁO: chưa kết nối được camera ($HOST_PORT) - chương trình sẽ tự thử lại"; fi

nohup $PY -u dem_to.py run --no-show --web 8080 >> output/chay.log 2>&1 &
echo $! > $PIDFILE
echo "Đã chạy nền (PID $!). Xem tình trạng: bash linux/xem.sh"
echo "Xem hình trực tiếp: tab PORTS (cạnh TERMINAL) -> dòng cổng 8080 -> bấm biểu tượng quả địa cầu"

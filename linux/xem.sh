#!/usr/bin/env bash
# Xem nhanh tình trạng chương trình đếm tô và số tô hôm nay.
cd "$(dirname "$0")/.."
echo "== Chương trình:"
if systemctl is-active --quiet dem-to 2>/dev/null; then
    echo "   đang chạy (dịch vụ systemd) từ $(systemctl show dem-to -p ActiveEnterTimestamp --value)"
    LOG_CMD="journalctl -u dem-to -n 10 --no-pager -o cat"
elif [ -f output/dem_to.pid ] && kill -0 "$(cat output/dem_to.pid)" 2>/dev/null; then
    echo "   đang chạy nền (PID $(cat output/dem_to.pid))"
    LOG_CMD="tail -n 10 output/chay.log"
else
    echo "   KHÔNG chạy"
    LOG_CMD="tail -n 10 output/chay.log"
fi
TODAY=$(date +%F)
CSV="output/logs/dem_to_${TODAY}.csv"
echo
if [ -f "$CSV" ]; then
    N=$(($(wc -l < "$CSV") - 1))
    echo "== Hôm nay ($TODAY): $N tô"
    echo "   5 lượt gần nhất:"
    tail -n 5 "$CSV" | cut -d, -f1,2,6 | sed 's/^/   /'
else
    echo "== Hôm nay ($TODAY): chưa có tô nào"
fi
echo
echo "== 10 dòng log gần nhất:"
$LOG_CMD 2>/dev/null | sed 's/^/   /'

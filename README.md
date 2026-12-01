# Đếm tô phở từ camera quầy

Chương trình đọc camera RTSP, nhận diện tô phở ở quầy ra món và đếm mỗi tô **đúng 1 lần**.

## Cách hoạt động

Hình được chia 2 vùng:
- **Khu khay** (khung xanh dương): nửa phải quầy, nơi đặt khay ra món. Khu sơ chế bên trái (chén tương, cân, thau trộn) không thuộc vùng nào.
- **Khu ngoài** (khung cam): lối đi phía khách, bên phải quầy.

1. **YOLO11s** (lớp "bowl") tìm các vật thể hình tô trong 2 vùng.
2. **Bộ phân loại** `models/to_classifier.pt` — huấn luyện từ ảnh của quán — tách **tô phở** khỏi thau rau, đĩa giá, chén tương, khay inox, nồi, túi, tô rỗng.
3. **Theo dõi (ByteTrack)** và đếm khi tô được **bưng ra phía khách**:
   - Tô phở nằm ở khu khay ≥ 1 giây → được xác nhận (khung xanh lá "CHỜ BƯNG"), **chưa đếm**.
   - Tô đã xác nhận rời khu khay rồi **xuất hiện ở khu ngoài** trong vòng 2 giây → **+1** (khung tím "ĐÃ BƯNG RA").
   - Tô đã xác nhận biến mất khi có **người phía khách che hoặc đứng sát** (bưng quá nhanh, camera không kịp thấy ở khu ngoài), và sau đó chỗ đó trống 1,5 giây → **+1**.
   - **Không đếm**: tô bị che rồi vẫn còn đó (dù che lâu bao nhiêu), tô bưng vào phía bếp, tô bị nhân viên bếp lấy, tô biến mất mà không có ai ở gần, tô lạ vốn đã ở phía khách.
   - YOLO nhận diện thêm **người** (khung mảnh xanh nhạt trên màn hình): người có tâm bên phải giữa khu khay = phía khách, bên trái = phía bếp.

## Chạy

| Việc | Lệnh |
|---|---|
| Đếm từ camera (nguồn trong `config.json`) | nhấp đúp `chay_dem_to.bat` |
| Đếm từ file video | `chay_dem_to.bat --source D:\video.mp4` |
| Chạy nền, không hiện cửa sổ | `chay_dem_to.bat --no-show` |
| Vẽ lại khu khay | nhấp đúp `ve_vung_dem.bat` |
| Vẽ lại khu ngoài (phía khách) | `ve_vung_dem.bat --vung ngoai` |
| Kiểm tra trên thư mục ảnh | `.venv\Scripts\python.exe dem_to.py test <thư mục>` |

Phím tắt trong cửa sổ: **q** thoát, **r** đặt lại bộ đếm về 0.

Màu khung tô: **tím** = đã bưng ra (đã đếm), **xanh lá** = tô phở đã xác nhận, chờ bưng ra, **vàng** = tô phở mới đặt, chưa đủ 1 giây, **xám** = không phải tô phở.

Mã trên tô: `#12` = mã theo dõi hiện tại (khớp cột `track_id` trong CSV); `#15←12` = tô đã đổi mã, hồ sơ được chuyển từ mã gốc 12 sang 15 (vẫn là cùng 1 tô, không đếm lại); `#-` = tô đang di chuyển nhanh, chưa có mã.

## Kết quả

- `output/logs/dem_to_YYYY-MM-DD.csv` — mỗi dòng là 1 tô: thời gian, số thứ tự, ảnh.
- `output/snapshots/YYYY-MM-DD/` — ảnh của từng tô đã bưng ra, chụp lúc tô còn trên khay (để đối chiếu).
- Sang ngày mới bộ đếm tự về 0. Khởi động lại trong ngày thì đếm tiếp từ số trong file CSV.

## Tinh chỉnh (`config.json`)

| Tham số | Ý nghĩa |
|---|---|
| `roi` | Các điểm của khu khay (dùng `ve_vung_dem.bat` để vẽ) |
| `outside_zone` | Các điểm của khu ngoài phía khách (`ve_vung_dem.bat --vung ngoai`) |
| `out_dir` | Hướng "ra ngoài" trên hình, mặc định sang phải [1, 0.3] |
| `pho_prob` | Ngưỡng xác suất "là tô phở" (0.6) |
| `min_dwell_sec` | Tô phải nằm trên khay bao lâu mới được xác nhận là tô phở (1.0 s) |
| `out_link_window_sec` | Tô rời khay phải xuất hiện ở khu ngoài trong bao lâu thì mới đếm (2 s) |
| `out_link_dist_px` | Khoảng cách tối đa (px) giữa chỗ tô rời khay và chỗ thấy nó ở khu ngoài (160) |
| `near_margin_px` | Người cách tô trong khoảng này (px) được coi là "đứng sát" (40) |
| `clear_confirm_sec` | Sau khi người đi, chỗ tô phải trống bao lâu mới đếm (1.5 s) |
| `reappear_window_sec` | Tô bị che rồi hiện lại cùng chỗ trong khoảng này thì vẫn là tô cũ (4 s) |
| `detector_conf` | Ngưỡng phát hiện của YOLO (0.12) |

## Cải thiện độ chính xác bằng dữ liệu của quán

Bộ phân loại hiện mới học từ ~200 ảnh cắt. Để tốt hơn:

1. `.venv\Scripts\python.exe dem_to.py collect` — chạy trong giờ đông khách, lưu ảnh ứng viên vào `dataset/unlabeled/to_pho` và `.../khac` theo dự đoán hiện tại.
2. Mở hai thư mục, kéo các ảnh bị xếp sai sang đúng thư mục.
3. Chép ảnh vào `dataset/cls/train/to_pho` và `dataset/cls/train/khac`.
4. `.venv\Scripts\python.exe dem_to.py train` — huấn luyện lại (vài phút trên CPU).

## Chuyển sang máy khác (Windows)

1. Máy cũ: nhấp đúp `dong_goi.bat` → tạo `DEMTO_dong_goi.zip` (~30 MB).
2. Chép file zip sang máy mới, giải nén vào thư mục bất kỳ (nên ở ổ còn trống ≥ 3 GB).
3. Máy mới: cài **Python 3.12 trở lên** từ python.org (nhớ tick *Add python.exe to PATH*).
4. Nhấp đúp `cai_dat.bat` (cần internet, 5–15 phút). Có card NVIDIA thì tự cài bản GPU.
5. Nhấp đúp `chay_dem_to.bat`.

Máy mới phải kết nối được tới camera. Nếu máy đặt tại quán, nên đổi `source` trong `config.json` sang **IP nội bộ** của camera (dạng `192.168.x.x`), ổn định hơn đi qua IP công cộng.

## Chạy trên Oracle Cloud Always Free (Linux)

**Điều kiện trước:** camera phải truy cập được từ internet (IP công cộng hoặc DDNS + mở cổng 554 trên router quán).

1. Đăng ký Oracle Cloud (cần thẻ Visa/Master để xác minh). Chọn *Home Region* gần Việt Nam (Singapore).
2. Tạo máy ảo: **Compute → Instances → Create instance**
   - Image: **Ubuntu 24.04** · Shape: **VM.Standard.A1.Flex** (Ampere ARM) · **2 OCPU, 12 GB RAM** (mức Always Free hiện tại)
   - Tải về **khoá SSH riêng** (file `.key`), giữ cẩn thận.
3. Trên máy Windows: nhấp đúp `dong_goi.bat` → có `DEMTO_dong_goi.zip`. Gửi lên máy chủ (thay `<IP>` bằng IP máy ảo):
   ```
   scp -i duong_dan\khoa.key DEMTO_dong_goi.zip ubuntu@<IP>:~
   ssh -i duong_dan\khoa.key ubuntu@<IP>
   ```
   (Nếu báo lỗi quyền khoá *UNPROTECTED PRIVATE KEY*: chuột phải file `.key` → Properties → Security → chỉ để lại tài khoản của bạn.)
4. Trên máy chủ:
   ```
   sudo apt-get install -y unzip
   unzip DEMTO_dong_goi.zip -d demto && cd demto
   bash linux/cai_dat.sh
   ```
5. Xem tình trạng và số tô hôm nay: `bash linux/xem.sh` · log trực tiếp: `journalctl -u dem-to -f`
   Dừng / chạy lại: `sudo systemctl stop dem-to` / `sudo systemctl restart dem-to`

Đổi cấu hình (IP camera…): `nano config.json` rồi `sudo systemctl restart dem-to`.

## Chạy trên GitHub Codespaces

Giới hạn: tài khoản miễn phí ~**60 giờ/tháng** (máy 2 nhân) và Codespace **tự tắt khi không có người thao tác** (tối đa 4 giờ). Phù hợp để chạy theo ca / thử nghiệm, không phải 24/7.

1. Tạo kho **Private** trên github.com, đẩy code lên (địa chỉ camera KHÔNG nằm trong code).
2. Kho → **Settings → Secrets and variables → Codespaces → New repository secret**: tên `CAMERA_SOURCE`, giá trị là địa chỉ RTSP đầy đủ của camera.
3. github.com → ảnh đại diện → **Settings → Codespaces → Default idle timeout**: đặt **240** phút.
4. Kho → nút **Code → Codespaces → Create codespace on main**. Chờ cài đặt tự động xong (5–10 phút, xem ở cửa sổ Terminal).
5. Trong Terminal: `bash linux/chay_nen.sh` · xem hình trực tiếp: tab **PORTS** → cổng **8080** → biểu tượng 🌐 · xem kết quả: `bash linux/xem.sh` · dừng: `bash linux/chay_nen.sh stop`

Khi Codespace bị tắt, chương trình dừng theo; mở lại Codespace rồi chạy lại bước 5. Dữ liệu `output/` vẫn còn khi Codespace chỉ bị dừng (mất nếu xoá Codespace).

## Lưu ý

- Dùng luồng phụ `subtype=1` (640×352) cho nhẹ. Nếu đổi sang luồng chính (`subtype=0`) phải vẽ lại vùng đếm vì độ phân giải khác.
- Phở mang về (đựng trong túi) hiện **chưa** được đếm.
- Nếu tô đã bưng ra lại được đặt về khay rồi bưng ra lần nữa, nó sẽ bị đếm 2 lần.
- Nếu camera không nhận ra người đứng sát khay (ví dụ chỉ thấy cánh tay thò vào) và cũng không thấy tô ở khu ngoài, tô đó sẽ **bị bỏ sót**. Chương trình ưu tiên không đếm thừa.
- Ổ C gần đầy: các file `.bat` đã đặt thư mục tạm sang `D:\DEMTO\.cache\tmp`.

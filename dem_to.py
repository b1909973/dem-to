"""
Đếm tô phở ra món từ camera quầy.

Tầng 1: YOLO (COCO, lớp "bowl") tìm ứng viên trong vùng quầy (ROI).
Tầng 2: bộ phân loại huấn luyện từ ảnh của quán -> "to_pho" / "khac".
Tầng 3: theo dõi (ByteTrack) -> mỗi tô được đếm đúng 1 lần khi nằm trong
        vùng đếm đủ lâu và đa số khung hình được phân loại là tô phở.

Cách dùng (xem README.md):
    python dem_to.py run                 # chạy với nguồn trong config.json
    python dem_to.py run --source video.mp4
    python dem_to.py roi                 # vẽ lại vùng đếm
    python dem_to.py test <thư_mục_ảnh>  # kiểm tra trên ảnh tĩnh
    python dem_to.py collect             # lưu ứng viên để gán nhãn thêm
    python dem_to.py train               # huấn luyện lại bộ phân loại
"""
import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;8000000")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
BOWL_CLASS = 45  # COCO "bowl"
PERSON_CLASS = 0  # COCO "person"
LY_DO = {
    "sang_khu_ngoai": "tô đi sang khu ngoài",
    "thay_o_khu_ngoai": "thấy tô ở khu ngoài ngay sau khi rời khay",
    "mat_dau_o_mep": "đang bưng ra thì mất dấu ở mép quầy",
    "nguoi_phia_khach_lay": "người phía khách lấy, khu khay không còn tô",
}
WINDOW = "Dem to pho"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# --------------------------------------------------------------------------- config
def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    # Thông tin bí mật (địa chỉ camera kèm mật khẩu) không để trong config.json:
    #  - config.local.json (không đưa lên GitHub) ghi đè các khoá trong config.json
    #  - biến môi trường CAMERA_SOURCE (GitHub Codespaces Secret) ghi đè "source"
    local = Path(path).with_name("config.local.json")
    if local.exists():
        with open(local, encoding="utf-8") as f:
            cfg.update(json.load(f))
    if os.environ.get("CAMERA_SOURCE"):
        # bỏ khoảng trắng / dấu ngoặc thừa khi dán vào ô Secret
        cfg["source"] = os.environ["CAMERA_SOURCE"].strip().strip("\"'").strip()
    if not cfg.get("source"):
        print("[cấu hình] Chưa có địa chỉ camera: đặt CAMERA_SOURCE hoặc tạo config.local.json")
    cfg.setdefault("tracker", "models/bytetrack_to.yaml")
    cfg.setdefault("moved_ratio", 0.35)
    cfg.setdefault("outside_zone", [[405, 40], [640, 40], [640, 352], [405, 352]])
    cfg.setdefault("out_dir", [1.0, 0.3])
    cfg.setdefault("edge_margin_px", 60)
    cfg.setdefault("out_link_dist_px", 160)
    cfg.setdefault("out_link_window_sec", 2.0)
    cfg.setdefault("out_link_min_prob", 0.3)
    cfg.setdefault("person_conf", 0.35)
    cfg.setdefault("cover_ratio", 0.3)
    cfg.setdefault("clear_confirm_sec", 1.5)
    cfg.setdefault("cover_max_wait_sec", 180)
    cfg.setdefault("near_margin_px", 40)
    for k in ("detector_model", "classifier_model", "output_dir", "tracker"):
        p = Path(cfg[k])
        cfg[k] = str(p if p.is_absolute() else ROOT / p)
    return cfg


def save_roi(path, roi, key="roi"):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    cfg = json.loads(text)
    cfg[key] = [[int(x), int(y)] for x, y in roi]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def is_stream(src):
    s = str(src)
    return s.isdigit() or s.lower().startswith(("rtsp://", "http://", "https://", "rtmp://"))


def mask_url(src):
    s = str(src)
    if "@" in s and "://" in s:
        scheme, rest = s.split("://", 1)
        return f"{scheme}://***@{rest.split('@', 1)[1]}"
    return s


# --------------------------------------------------------------------------- video input
class StreamReader(threading.Thread):
    """Đọc RTSP trong luồng riêng, luôn giữ khung hình mới nhất, tự kết nối lại."""

    def __init__(self, src):
        super().__init__(daemon=True)
        self.src = int(src) if str(src).isdigit() else src
        self.frame = None
        self.frame_id = 0
        self.connected = False
        self.stopped = False
        self.lock = threading.Lock()

    def run(self):
        backoff = 2
        while not self.stopped:
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG) if isinstance(self.src, str) else cv2.VideoCapture(self.src)
            if not cap.isOpened():
                print(f"[camera] Không kết nối được {mask_url(self.src)} - thử lại sau {backoff}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue
            print(f"[camera] Đã kết nối {mask_url(self.src)}")
            self.connected, backoff = True, 2
            fails = 0
            while not self.stopped:
                ok, f = cap.read()
                if not ok:
                    fails += 1
                    if fails > 25:
                        break
                    time.sleep(0.04)
                    continue
                fails = 0
                with self.lock:
                    self.frame = f
                    self.frame_id += 1
            cap.release()
            self.connected = False
            if not self.stopped:
                print("[camera] Mất tín hiệu - đang kết nối lại...")

    def latest(self):
        with self.lock:
            return self.frame_id, (None if self.frame is None else self.frame.copy())

    def stop(self):
        self.stopped = True


def file_frames(path, fps_target):
    """Đọc file video tuần tự, lấy mẫu ~fps_target khung/giây, trả về (timestamp giây, frame)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    stride = max(1, round(fps / fps_target))
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % stride == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            yield i / fps, f
        i += 1
    cap.release()


# --------------------------------------------------------------------------- models
class BowlDetector:
    def __init__(self, cfg):
        from ultralytics import YOLO

        self.cfg = cfg
        self.det = YOLO(cfg["detector_model"])
        self.cls = YOLO(cfg["classifier_model"])
        names = self.cls.names
        self.pho_idx = next(i for i, n in names.items() if n == "to_pho")
        self.roi = np.array(cfg["roi"], dtype=np.int32)  # khu khay (quầy ra món)
        self.outside = np.array(cfg["outside_zone"], dtype=np.int32)  # khu ngoài (phía khách)
        x, y, w, h = cv2.boundingRect(np.vstack([self.roi, self.outside]))
        m = 25
        # lấy hết chiều ngang về bên trái để nhận ra cả nhân viên bếp đứng sau quầy
        self.crop = (0, max(0, y - m), x + w + m, y + h + m)
        # Gọi ByteTrack trực tiếp để giữ lại cả các tô CHƯA có mã (tô đang bị bưng đi nhanh
        # thường không đủ chồng lấn giữa 2 khung để ByteTrack kích hoạt mã).
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace

        self.tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(cfg["tracker"])))
        self.persons = []  # khung người ở khung hình gần nhất

    def zone(self, cx, cy):
        p = (float(cx), float(cy))
        if cv2.pointPolygonTest(self.roi, p, False) >= 0:
            return "khay"
        if cv2.pointPolygonTest(self.outside, p, False) >= 0:
            return "ngoai"
        return None

    def __call__(self, frame, track=True):
        """Trả về list dict: box, conf, id (hoặc None), p_pho."""
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = self.crop
        x2, y2 = min(W, x2), min(H, y2)
        sub = frame[y1:y2, x1:x2]
        kw = dict(classes=[PERSON_CLASS, BOWL_CLASS], conf=self.cfg["detector_conf"], imgsz=self.cfg["detector_imgsz"], verbose=False)
        r = self.det.predict(sub, **kw)[0]
        allb = r.boxes.cpu().numpy()
        ppl = allb[(allb.cls == PERSON_CLASS) & (allb.conf >= self.cfg["person_conf"])]
        self.persons = [(b + [x1, y1, x1, y1]).astype(int).tolist() for b in ppl.xyxy]
        raw = allb[allb.cls == BOWL_CLASS]
        ids = [None] * len(raw)
        if track:
            tracks = self.tracker.update(raw, sub)
            for t in tracks:
                ids[int(t[-1])] = int(t[4])
        out = []
        if len(raw) == 0:
            return out
        boxes = raw.xyxy.astype(int) + [x1, y1, x1, y1]
        confs = raw.conf
        crops, keep = [], []
        for b, c, i in zip(boxes, confs, ids):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            z = self.zone(cx, cy)
            if z is None:
                continue
            crop = frame[max(0, b[1]):b[3], max(0, b[0]):b[2]]
            if crop.size == 0 or min(crop.shape[:2]) < 8:
                continue
            crops.append(crop)
            keep.append(dict(box=b.tolist(), conf=float(c), id=None if i is None else int(i), center=(cx, cy), zone=z))
        if crops:
            res = self.cls(crops, imgsz=self.cfg["classifier_imgsz"], verbose=False)
            for d, rr in zip(keep, res):
                d["p_pho"] = float(rr.probs.data[self.pho_idx])
        return keep


# --------------------------------------------------------------------------- counting
def _iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class BowlCounter:
    """
    Đếm tô phở được BƯNG RA NGOÀI (từ khu khay sang khu phía khách).

    - Tô phở nằm ở khu khay đủ lâu -> "xác nhận" (CHỜ BƯNG), chưa đếm.
    - Đếm +1 khi tô đã xác nhận:
        a) đi sang khu ngoài (cùng track, hoặc mất dấu rồi hiện lại ở khu ngoài), hoặc
        b) đang di chuyển VỀ PHÍA NGOÀI và mất dấu ngay sát mép khu ngoài
           (bưng nhanh, camera không kịp bắt ở khu ngoài).
        c) bị NGƯỜI ĐỨNG PHÍA KHÁCH che rồi mất dấu, và khi người đó đi khỏi thì chỗ đó
           không còn tô (người đứng chắn camera lúc bưng tô đi).
    - Không đếm: tô bị che rồi vẫn còn đó, tô bưng vào phía bếp, tô bị người phía bếp che.
    """

    def __init__(self, cfg, outside_poly, roi=None):
        self.cfg = cfg
        self.outside = np.array(outside_poly, dtype=np.int32)
        r = np.array(roi if roi is not None else cfg["roi"])
        self.side_x = (r[:, 0].min() + r[:, 0].max()) / 2  # người có tâm bên phải đường này = phía khách
        d = np.array(cfg["out_dir"], dtype=float)
        self.out_dir = d / (np.linalg.norm(d) or 1)
        self.tracks = {}  # id -> state
        self.pending = []  # tô đã xác nhận nhưng mất dấu, chờ xem hiện lại ở đâu
        self.count = 0

    def _served(self, st, out, why=""):
        st["served"] = True
        st["why"] = why
        self.count += 1
        st["no"] = self.count
        out.append((st.get("tid"), st))

    def _covered_by(self, box, persons, margin=0):
        """'khach' / 'bep' = phía của người che (hoặc đứng sát, nếu margin > 0) tô nhiều nhất; None nếu không có ai."""
        bx1, by1, bx2, by2 = box
        area = max(1, (bx2 - bx1) * (by2 - by1))
        best, side = 0.0, None
        for px1, py1, px2, py2 in persons:
            iw = max(0, min(bx2, px2 + margin) - max(bx1, px1 - margin))
            ih = max(0, min(by2, py2 + margin) - max(by1, py1 - margin))
            r = iw * ih / area
            if r >= self.cfg["cover_ratio"] and r > best:
                best, side = r, ("khach" if (px1 + px2) / 2 > self.side_x else "bep")
        return side

    def _unexplained_near(self, d, p, all_dets):
        """Có một tô trong khu khay gần chỗ p biến mất mà không phải là tô khác vốn đã có từ trước."""
        if d["zone"] != "khay" or d.get("p_pho", 0) < self.cfg["out_link_min_prob"]:
            return False
        if math.dist(d["center"], p["center"]) > self.cfg["out_link_dist_px"]:
            return False
        st = d.get("state")
        if st is not None:
            return st["first"] >= p["last"]  # tô mới xuất hiện sau khi p biến mất
        # tô chưa có mã: bỏ qua nếu chỉ là khung trùng của một tô đang được theo dõi
        for o in all_dets:
            if o is not d and o.get("state") is not None and _iou(o["box"], d["box"]) > 0.3:
                return False
        return True

    def _dist_to_outside(self, c):
        # >0 bên trong, <0 bên ngoài; trả về khoảng cách (px) tới khu ngoài
        return max(0.0, -cv2.pointPolygonTest(self.outside, (float(c[0]), float(c[1])), True))

    def _link_pending(self, d, now):
        cfg = self.cfg
        size = max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1])
        best, best_dist = None, 1e9
        # ứng viên: tô đã mất dấu hẳn (pending) + tô đã xác nhận vừa vắng mặt ở khung này
        missing = [s for s in self.tracks.values() if s["confirmed"] and not s["served"] and s["last"] < now]
        for p in self.pending + missing:
            dist = math.dist(p["center"], d["center"])
            if d["zone"] == "ngoai":
                # vừa bị bưng ra: có thể đã đi xa hơn, nhưng phải mới mất dấu và trông giống tô phở
                ok = (
                    dist <= cfg["out_link_dist_px"]
                    and now - p["last"] <= cfg["out_link_window_sec"]
                    and d.get("p_pho", 0) >= cfg["out_link_min_prob"]
                )
            elif p.get("cover") == "khach":
                # khách kéo khay / nhấc tô lên cầm: tô có thể dịch xa hơn nhưng vẫn ở khu khay -> vẫn là tô cũ
                ok = dist <= cfg["out_link_dist_px"]
            else:
                ok = dist <= cfg["reappear_dist_ratio"] * max(size, p["size"])  # bị che rồi hiện lại tại chỗ
            if ok and dist < best_dist:
                best, best_dist = p, dist
        if best is not None:
            if best in self.pending:
                self.pending.remove(best)
            else:
                self.tracks.pop(best["tid"], None)  # chuyển sang mã mới
        return best

    def update(self, dets, now, frame=None, persons=()):
        cfg = self.cfg
        served = []
        seen = set()
        all_dets = list(dets)
        # thứ tự: tô đang theo dõi -> tô có mã mới -> tô chưa có mã (để không nối nhầm tô vẫn còn trên khay)
        dets = sorted(dets, key=lambda d: 0 if d["id"] in self.tracks else (1 if d["id"] is not None else 2))
        for d in dets:
            tid = d["id"]
            if tid is None:
                if d["zone"] == "ngoai":
                    p = self._link_pending(d, now)
                    if p is not None and not p["served"]:
                        self._served(p, served, "thay_o_khu_ngoai")
                        d["state"] = p
                continue
            seen.add(tid)
            st = self.tracks.get(tid)
            if st is None:
                st = dict(tid=tid, root=tid, first=now, n=0, pho=0, confirmed=False, served=False)
                p = self._link_pending(d, now)
                if p is not None:
                    st.update(confirmed=True, first=p["first"], n=p["n"], pho=p["pho"], served=p["served"],
                              root=p.get("root", p["tid"]))
                elif d["zone"] == "ngoai":
                    continue  # tô lạ ở phía khách (không phải từ khay ra) -> bỏ qua
                self.tracks[tid] = st
            st["last"] = now
            st["center"] = d["center"]
            st["size"] = max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1])
            st["box"] = d["box"]
            hist = st.setdefault("hist", [])
            hist.append((now, d["center"]))
            while len(hist) > 2 and now - hist[0][0] > 1.5:
                hist.pop(0)
            if d["zone"] == "khay":
                st["frame"] = frame
                st["n"] += 1
                st["pho"] += d.get("p_pho", 0) >= cfg["pho_prob"]
                if (
                    not st["confirmed"]
                    and st["n"] >= cfg["min_observations"]
                    and now - st["first"] >= cfg["min_dwell_sec"]
                    and st["pho"] / st["n"] >= cfg["pho_vote_ratio"]
                ):
                    st["confirmed"] = True
            elif st["confirmed"] and not st["served"]:
                self._served(st, served, "sang_khu_ngoai")  # (a)
            d["state"] = st

        for tid in list(self.tracks):
            st = self.tracks[tid]
            if tid in seen:
                st["cover"] = None
                # ai đang đứng sát tô (người bưng thường với tay tới ngay trước khi nhấc)
                st["near"] = self._covered_by(st["box"], persons, cfg["near_margin_px"]) if st["confirmed"] else None
                continue
            if st["confirmed"] and not st["served"]:
                c = self._covered_by(st["box"], persons, cfg["near_margin_px"])
                if c == "khach" or (c and not st.get("cover")):
                    st["cover"] = c  # ghi nhớ ai che / đứng sát lúc tô vắng mặt
                elif not st.get("cover"):
                    st["cover"] = st.get("near")  # bưng quá nhanh: dùng người đứng sát ở khung cuối còn thấy tô
            if now - st["last"] <= cfg["lost_timeout_sec"]:
                continue
            del self.tracks[tid]
            if not st["confirmed"] or st["served"]:
                continue
            v = np.subtract(st["center"], st["hist"][0][1])
            outward = float(v @ self.out_dir)
            if outward > cfg["moved_ratio"] * st["size"] and self._dist_to_outside(st["center"]) <= cfg["edge_margin_px"]:
                self._served(st, served, "mat_dau_o_mep")  # (b) đang bưng ra thì mất dấu ở mép
            else:
                self.pending.append(st)  # bị che / bưng vào trong -> chờ xem hiện lại ở đâu

        keep = []
        for p in self.pending:
            if p.get("cover") != "khach":
                if p.get("cover") == "bep" and self._covered_by(p["box"], persons):
                    p["last_cover"] = now  # bếp còn che -> chờ tiếp, nhưng không bao giờ đếm
                if now - max(p["last"], p.get("last_cover", 0)) <= cfg["reappear_window_sec"]:
                    keep.append(p)
                continue
            # (c) bị người phía khách che: chờ người đi khỏi rồi xem tô còn không
            if now - p["last"] > cfg["cover_max_wait_sec"]:
                continue
            # tô còn ở khu khay quanh chỗ cũ (bị kéo, đang cầm, hoặc bị nhận diện chập chờn) -> chưa đếm
            near = [d for d in all_dets if self._unexplained_near(d, p, all_dets)]
            still_there = bool(near)
            if near:  # bám theo tô đang được cầm / kéo
                d = min(near, key=lambda d: math.dist(d["center"], p["center"]))
                p["center"], p["last"] = d["center"], now
            if self._covered_by(p["box"], persons) or still_there:
                p["clear_since"] = None
            else:
                p["clear_since"] = p.get("clear_since") or now
                if now - p["clear_since"] >= cfg["clear_confirm_sec"]:
                    self._served(p, served, "nguoi_phia_khach_lay")
                    continue
            keep.append(p)
        self.pending = keep
        return served


# --------------------------------------------------------------------------- logging / drawing
class DailyLog:
    def __init__(self, out_dir, save_snapshots):
        self.out = Path(out_dir)
        self.save_snapshots = save_snapshots
        (self.out / "logs").mkdir(parents=True, exist_ok=True)
        self.day = None

    def csv_path(self, day):
        return self.out / "logs" / f"dem_to_{day}.csv"

    def restore_count(self, day):
        p = self.csv_path(day)
        if not p.exists():
            return 0
        with open(p, encoding="utf-8-sig") as f:
            return max(0, sum(1 for _ in f) - 1)

    def write(self, when, count, tid, st, frame, frame_now=None):
        day = when.strftime("%Y-%m-%d")
        p = self.csv_path(day)
        snap = snap_now = ""
        if self.save_snapshots and frame_now is not None:
            d = self.out / "snapshots" / day
            d.mkdir(parents=True, exist_ok=True)
            img = frame_now.copy()
            x1, y1, x2, y2 = st["box"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 80, 255), 2)  # vị trí tô lần cuối thấy trên khay
            snap_now = str(d / f"{when.strftime('%H%M%S')}_{count:04d}_luc_dem.jpg")
            cv2.imwrite(snap_now, img)
        if self.save_snapshots and frame is not None:
            d = self.out / "snapshots" / day
            d.mkdir(parents=True, exist_ok=True)
            x1, y1, x2, y2 = st["box"]
            m = 40
            H, W = frame.shape[:2]
            img = frame[max(0, y1 - m):min(H, y2 + m), max(0, x1 - m):min(W, x2 + m)].copy()
            cv2.rectangle(img, (x1 - max(0, x1 - m), y1 - max(0, y1 - m)), (x2 - max(0, x1 - m), y2 - max(0, y1 - m)), (0, 220, 0), 2)
            snap = str(d / f"{when.strftime('%H%M%S')}_{count:04d}.jpg")
            cv2.imwrite(snap, img)
        new = not p.exists()
        # utf-8-sig chỉ khi tạo file (BOM cho Excel đọc đúng tiếng Việt); ghi thêm thì không chèn BOM
        with open(p, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["thoi_gian", "so_thu_tu", "track_id", "ti_le_pho", "anh", "ly_do", "anh_luc_dem"])
            w.writerow([when.strftime("%Y-%m-%d %H:%M:%S"), count, tid, round(st["pho"] / st["n"], 2), snap,
                        LY_DO.get(st.get("why"), st.get("why", "")), snap_now])


_font_cache = {}


def put_text(img, text, org, size=22, color=(255, 255, 255), bg=(0, 0, 0)):
    """Vẽ chữ tiếng Việt có dấu bằng PIL."""
    from PIL import Image, ImageDraw, ImageFont

    if size not in _font_cache:
        for fp in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            if os.path.exists(fp):
                _font_cache[size] = ImageFont.truetype(fp, size)
                break
        else:
            _font_cache[size] = ImageFont.load_default()
    font = _font_cache[size]
    x, y = org
    l, t, r, b = font.getbbox(text)
    x1, y1, x2, y2 = x - 4, y - 2, x + r + 4, y + b + 4
    H, W = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    patch = img[y1:y2, x1:x2]
    if patch.size == 0:
        return
    pil = Image.fromarray(cv2.cvtColor(np.full_like(patch, bg), cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text((x - x1, y - y1), text, font=font, fill=color[::-1])
    img[y1:y2, x1:x2] = cv2.addWeighted(patch, 0.25, cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), 0.75, 0)


def draw(frame, roi, dets, count, status="", outside=None, persons=()):
    vis = frame.copy()
    cv2.polylines(vis, [np.array(roi, np.int32)], True, (255, 200, 0), 1)
    if outside is not None:
        cv2.polylines(vis, [np.array(outside, np.int32)], True, (0, 140, 255), 1)
    for x1, y1, x2, y2 in persons:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (200, 120, 60), 1)
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        st = d.get("state")
        p = d.get("p_pho", 0)
        if st and st.get("served"):
            col, label = (255, 80, 255), "ĐÃ BƯNG RA"
        elif st and st["confirmed"]:
            col, label = (0, 220, 0), "CHỜ BƯNG"
        elif d.get("zone") == "ngoai":
            continue
        elif p >= 0.6:
            col, label = (0, 220, 255), f"tô {p:.2f}"
        else:
            col, label = (140, 140, 140), None
        # mã: "#mã" = mã ByteTrack hiện tại; "#mã←gốc" = hồ sơ đã chuyển từ mã gốc sang; "#-" = tô chưa có mã
        tid = d.get("id")
        root = st.get("root") if st else None
        tag = f"#{tid}" if tid is not None else (f"#-({st['tid']})" if st else "#-")
        if root is not None and tid is not None and root != tid:
            tag += f"←{root}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2 if label else 1)
        if label:
            put_text(vis, f"{label} {tag}", (x1, max(0, y1 - 16)), 12, col)
        else:
            put_text(vis, tag, (x1, max(0, y1 - 13)), 10, col)
    put_text(vis, f"SỐ TÔ: {count}", (8, 8), 30, (0, 255, 255))
    if status:
        put_text(vis, status, (8, vis.shape[0] - 22), 13, (200, 200, 200))
    return vis


# --------------------------------------------------------------------------- xem qua trình duyệt
WEB_PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Đếm tô phở</title>
<style>body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif;text-align:center}
h1{font-size:20px;margin:10px 0}#n{color:#ffd400;font-size:28px}img{max-width:100%;height:auto}
p{color:#999;font-size:13px}</style></head><body>
<h1>Số tô đã bưng ra hôm nay: <span id="n">...</span></h1>
<img src="/stream" alt="camera">
<p>Xanh dương = khu khay · Cam = khu phía khách · Tím = đã đếm · Xanh lá = chờ bưng</p>
<script>setInterval(()=>fetch('/count').then(r=>r.text()).then(t=>n.textContent=t).catch(()=>{}),2000)</script>
</body></html>"""


class WebView:
    """Trang web nhỏ hiển thị hình đang đếm (MJPEG) — dùng trên máy chủ không màn hình như Codespaces."""

    def __init__(self, port):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.jpg, self.count, self.lock = None, 0, threading.Lock()
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/count":
                    return self._send(str(view.count).encode(), "text/plain; charset=utf-8")
                if self.path == "/anh.jpg" and view.jpg:
                    return self._send(view.jpg, "image/jpeg")
                if self.path != "/stream":
                    return self._send(WEB_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=khung")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = None
                try:
                    while True:
                        with view.lock:
                            jpg = view.jpg
                        if jpg is not None and jpg is not last:
                            self.wfile.write(b"--khung\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                            self.wfile.write(jpg + b"\r\n")
                            last = jpg
                        time.sleep(0.1)
                except OSError:  # người xem đóng trang / mất mạng
                    pass

        srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"[web] Xem trực tiếp: http://localhost:{port}  (Codespaces: tab PORTS -> cổng {port})")

    def update(self, vis, count):
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                self.jpg, self.count = buf.tobytes(), count


# --------------------------------------------------------------------------- commands
def cmd_run(args, cfg):
    src = args.source or cfg["source"]
    detector = BowlDetector(cfg)
    counter = BowlCounter(cfg, detector.outside, detector.roi)
    log = DailyLog(cfg["output_dir"], cfg["save_snapshots"])
    live = is_stream(src)
    show = not args.no_show
    writer = None
    web = WebView(args.web) if args.web else None

    today = dt.date.today().isoformat()
    if live:
        counter.count = log.restore_count(today)
        if counter.count:
            print(f"[dem] Tiếp tục đếm hôm nay từ {counter.count}")

    print(f"[dem] Nguồn: {mask_url(src)}  |  q = thoát, r = đặt lại bộ đếm")
    if show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def frames():
        if not live:
            start = dt.datetime.now()
            for ts, f in file_frames(src, cfg["video_fps_target"]):
                yield ts, start + dt.timedelta(seconds=ts), f
            return
        reader = StreamReader(src)
        reader.start()
        last_id = -1
        try:
            while True:
                fid, f = reader.latest()
                if f is None or fid == last_id:
                    if show and cv2.waitKey(30) & 0xFF == ord("q"):
                        return
                    time.sleep(0.01)
                    continue
                last_id = fid
                now = dt.datetime.now()
                yield now.timestamp(), now, f
        finally:
            reader.stop()

    t_fps, n_fps, fps = time.time(), 0, 0.0
    for ts, when, frame in frames():
        if live and when.date().isoformat() != today:  # qua ngày mới -> reset
            print(f"[dem] Tổng ngày {today}: {counter.count} tô")
            today, counter.count = when.date().isoformat(), 0

        dets = detector(frame, track=True)
        for tid, st in counter.update(dets, ts, frame, detector.persons):
            log.write(when, st["no"], tid, st, st.get("frame"), frame)
            print(f"[dem] {when.strftime('%H:%M:%S')}  +1 tô bưng ra  (tổng {st['no']})")

        n_fps += 1
        if time.time() - t_fps >= 2:
            fps, t_fps, n_fps = n_fps / (time.time() - t_fps), time.time(), 0

        if show or args.save_video or web:
            vis = draw(frame, detector.roi, dets, counter.count, f"{when.strftime('%d/%m %H:%M:%S')}  {fps:.1f} fps", detector.outside, detector.persons)
            if web:
                web.update(vis, counter.count)
            if args.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), cfg["video_fps_target"], (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if show:
                cv2.imshow(WINDOW, vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("r"):
                    counter.count = 0
                    print("[dem] Đã đặt lại bộ đếm về 0")
    if writer:
        writer.release()
    if show:  # máy chủ không màn hình (Linux, --no-show) không được gọi hàm cửa sổ
        cv2.destroyAllWindows()
    print(f"[dem] Kết thúc. Tổng: {counter.count} tô")


def grab_one_frame(src):
    if not is_stream(src) and Path(src).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        return cv2.imread(src)
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def cmd_roi(args, cfg):
    src = args.source or cfg["source"]
    frame = grab_one_frame(src)
    if frame is None:
        imgs = sorted(glob.glob(str(ROOT / "12bd*" / "*.jpg")))
        if not imgs:
            raise SystemExit("Không lấy được khung hình. Dùng: python dem_to.py roi --source anh.jpg")
        print("[roi] Không lấy được ảnh từ camera, dùng ảnh mẫu:", imgs[0])
        frame = cv2.imread(imgs[0])
    key, other = ("roi", "outside_zone") if args.vung == "khay" else ("outside_zone", "roi")
    pts = [tuple(p) for p in cfg[key]]
    print(f"[roi] Đang vẽ {'KHU KHAY' if key == 'roi' else 'KHU NGOÀI (phía khách)'}")
    print("[roi] Chuột trái: thêm điểm | Chuột phải: xoá điểm cuối | c: xoá hết | s: lưu | q: thoát")

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow("ROI", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("ROI", on_mouse)
    while True:
        vis = frame.copy()
        cv2.polylines(vis, [np.array(cfg[other], np.int32)], True, (120, 120, 120), 1)
        if pts:
            cv2.polylines(vis, [np.array(pts, np.int32)], len(pts) > 2, (255, 200, 0) if key == "roi" else (0, 140, 255), 2)
            for p in pts:
                cv2.circle(vis, p, 3, (0, 0, 255), -1)
        put_text(vis, "Trái: thêm | Phải: xoá | c: xoá hết | s: lưu | q: thoát", (6, 6), 13)
        cv2.imshow("ROI", vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("c"):
            pts.clear()
        elif k == ord("s") and len(pts) >= 3:
            save_roi(args.config, pts, key)
            print("[roi] Đã lưu vào", args.config, ":", pts)
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


def cmd_test(args, cfg):
    detector = BowlDetector(cfg)
    out = Path(cfg["output_dir"]) / "test"
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for e in ("*.jpg", "*.jpeg", "*.png") for p in glob.glob(os.path.join(args.folder, e)))
    total = 0
    for p in paths:
        frame = cv2.imread(p)
        dets = [d for d in detector(frame, track=False) if d["zone"] == "khay"]
        n = sum(d.get("p_pho", 0) >= cfg["pho_prob"] for d in dets)
        total += n
        cv2.imwrite(str(out / Path(p).name), draw(frame, detector.roi, dets, n, Path(p).name, detector.outside))
        print(f"{Path(p).name}: {n} tô")
    print(f"\n{len(paths)} ảnh, tổng {total} tô phát hiện. Ảnh kết quả: {out}")


def cmd_collect(args, cfg):
    """Lưu các ứng viên từ camera/video vào dataset/unlabeled/<to_pho|khac> theo dự đoán hiện tại để người dùng sửa nhãn."""
    src = args.source or cfg["source"]
    detector = BowlDetector(cfg)
    base = ROOT / "dataset" / "unlabeled"
    for c in ("to_pho", "khac"):
        (base / c).mkdir(parents=True, exist_ok=True)
    every = args.every
    gen = file_frames(src, 1.0 / every) if not is_stream(src) else None
    reader = None
    if gen is None:
        reader = StreamReader(src)
        reader.start()
    n = 0
    print(f"[collect] Lưu ứng viên mỗi {every}s vào {base}. Ctrl+C để dừng.")
    try:
        while True:
            if gen is not None:
                try:
                    _, frame = next(gen)
                except StopIteration:
                    break
            else:
                time.sleep(every)
                _, frame = reader.latest()
                if frame is None:
                    continue
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            for i, d in enumerate(d for d in detector(frame, track=False) if d["zone"] == "khay"):
                x1, y1, x2, y2 = d["box"]
                c = "to_pho" if d.get("p_pho", 0) >= cfg["pho_prob"] else "khac"
                cv2.imwrite(str(base / c / f"{stamp}_{i}.png"), frame[max(0, y1):y2, max(0, x1):x2])
                n += 1
    except KeyboardInterrupt:
        pass
    finally:
        if reader:
            reader.stop()
    print(f"[collect] Đã lưu {n} ảnh. Kiểm tra và chuyển ảnh sai sang đúng thư mục, rồi chép vào dataset/cls/train/... và chạy: python dem_to.py train")


def cmd_train(args, cfg):
    from ultralytics import YOLO

    data = ROOT / "dataset" / "cls"
    m = YOLO(str(ROOT / "models" / "yolo11n-cls.pt"))
    r = m.train(data=str(data), epochs=args.epochs, imgsz=cfg["classifier_imgsz"], batch=32, device="cpu", workers=0,
                project=str(ROOT / ".cache" / "runs"), name="cls", exist_ok=True, plots=False)
    best = Path(r.save_dir) / "weights" / "best.pt"
    import shutil

    shutil.copy(best, cfg["classifier_model"])
    print("[train] Đã cập nhật", cfg["classifier_model"])


def main():
    ap = argparse.ArgumentParser(description="Đếm tô phở từ camera")
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="chạy đếm")
    p.add_argument("--source", help="RTSP / file video / số webcam (mặc định lấy trong config)")
    p.add_argument("--no-show", action="store_true", help="không hiện cửa sổ")
    p.add_argument("--save-video", help="lưu video có chú thích ra file .mp4")
    p.add_argument("--web", type=int, default=0, metavar="CONG", help="xem trực tiếp qua trình duyệt ở cổng này (vd 8080)")

    p = sub.add_parser("roi", help="vẽ vùng đếm")
    p.add_argument("--source")
    p.add_argument("--vung", choices=["khay", "ngoai"], default="khay", help="khay = khu khay ra món, ngoai = khu phía khách")

    p = sub.add_parser("test", help="chạy trên thư mục ảnh")
    p.add_argument("folder")

    p = sub.add_parser("collect", help="thu thập ảnh ứng viên để gán nhãn")
    p.add_argument("--source")
    p.add_argument("--every", type=float, default=3.0, help="giây giữa 2 lần lưu")

    p = sub.add_parser("train", help="huấn luyện lại bộ phân loại")
    p.add_argument("--epochs", type=int, default=40)

    args = ap.parse_args()
    cfg = load_config(args.config)
    {"run": cmd_run, "roi": cmd_roi, "test": cmd_test, "collect": cmd_collect, "train": cmd_train}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()

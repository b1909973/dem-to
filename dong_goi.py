"""Đóng gói chương trình thành DEMTO_dong_goi.zip (đường dẫn dùng '/', giải nén đúng trên cả Windows và Linux)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ["dem_to.py", "config.json", "requirements.txt", "README.md",
         "cai_dat.bat", "chay_dem_to.bat", "ve_vung_dem.bat", "dong_goi.bat", "dong_goi.py"]
FOLDERS = ["models", "dataset", "linux"]

out = ROOT / "DEMTO_dong_goi.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES + ["config.local.json"]:  # config.local.json: địa chỉ camera (chỉ trong file zip riêng, không lên GitHub)
        if (ROOT / f).exists():
            z.write(ROOT / f, f)
    for d in FOLDERS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(ROOT).as_posix())
print(f"Xong: {out} ({out.stat().st_size / 1e6:.1f} MB)")

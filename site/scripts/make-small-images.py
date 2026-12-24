"""替大圖做 800 寬的手機版（檔名加 -s.webp）。用法：python3 scripts/make-small-images.py <資料夾或檔案>…"""
import sys
from pathlib import Path
from PIL import Image

files = []
for arg in sys.argv[1:]:
    p = Path(arg)
    files += sorted(p.glob('*.webp')) if p.is_dir() else [p]
for f in files:
    if f.stem.endswith('-s'):
        continue
    img = Image.open(f)
    if img.width > 800:
        img = img.resize((800, round(img.height * 800 / img.width)), Image.LANCZOS)
    img.save(f.with_name(f.stem + '-s.webp'), quality=70, method=6)

"""Xuất CARPK test (bản trên Activeloop mà test_carpk.py của CountGD++ dùng) ra file ảnh và số đếm.

  pip install "deeplake<4"
  python scripts/dump_carpk.py --out $DATA_ROOT/carpk/test
Kết quả: images/<i>.jpg và counts.json {tên ảnh: số xe}. Số xe = số hộp nhãn, giống test_carpk.py.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()

import deeplake  # noqa: E402
from PIL import Image  # noqa: E402

out = Path(args.out)
(out / "images").mkdir(parents=True, exist_ok=True)
ds = deeplake.load("hub://activeloop/carpk-test", read_only=True)
counts = {}
for i in range(len(ds)):
    name = f"{i:04d}.jpg"
    if not (out / "images" / name).exists():
        Image.fromarray(ds.images[i].numpy()).save(out / "images" / name, quality=95)
    counts[name] = int(ds.labels[i].numpy().reshape(-1).shape[0])
(out / "counts.json").write_text(json.dumps(counts, indent=0))
print(f"Đã xuất {len(counts)} ảnh vào {out}")

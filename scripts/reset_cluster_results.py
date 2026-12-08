"""Sao lưu rồi xoá các kết quả phụ thuộc bước gom cụm (M1, M2, M4) để chạy lại sau khi đổi cách gom cụm.

  python scripts/reset_cluster_results.py --backup results_v1_cos
Giữ nguyên: cache lượt 1 (cache/), lượt 2 của B2 (cache2/*/b2), kết quả B1, B2, B3 và tiến độ của run_baselines.
Các bộ dữ liệu khác (PairTally, ...) ghi mọi phương pháp trong cùng một dòng tiến độ nên xoá cả thư mục.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoneg.paths import results_dir  # noqa: E402

KEEP_FSC = {"b1", "b2", "b3", "b3_crop", "baselines_summary.txt"}
DATASETS = ("pairtally", "bloodcell", "omnicount_fruits", "shanghaitech_a", "shanghaitech_b", "carpk")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", required=True, help="tên thư mục sao lưu, cạnh thư mục results")
    args = ap.parse_args()
    root = results_dir()
    bak = root.parent / args.backup

    for split in ("val", "test"):
        d = root / f"fsc147_{split}"
        if d.exists():
            shutil.copytree(d, bak / d.name, dirs_exist_ok=True)
            for p in d.iterdir():
                if p.name in KEEP_FSC or p.name.startswith("progress_") or p.name == "progress.jsonl":
                    continue
                shutil.rmtree(p) if p.is_dir() else p.unlink()
                print("xoá", p)
        c2 = root / "cache2" / f"fsc147_{split}"
        if c2.exists():
            for p in c2.iterdir():
                if p.name != "b2":
                    shutil.rmtree(p)
                    print("xoá", p)
    for name in DATASETS:
        d = root / name
        if d.exists():
            shutil.copytree(d, bak / name, dirs_exist_ok=True)
            shutil.rmtree(d)
            print("xoá", d)
    print("Đã sao lưu vào", bak)


if __name__ == "__main__":
    main()

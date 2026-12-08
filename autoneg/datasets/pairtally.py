"""[B – Bi Anh] Adapter pairtally.  PLAN: S1.

Đọc giao thức từ github.com/bbvisual/PairTally_Benchmark. Mỗi ảnh 2 lớp → 2 CountSample, distractor_texts = [lớp còn lại].
"""
from __future__ import annotations

import argparse


def load(root=None, annotations="pairtally_annotations_simple.json"):
    """Mỗi ảnh có 2 loại vật giống nhau -> 2 mẫu: đếm loại này, loại kia là vật gây nhầm.
    root mặc định $DATA_ROOT/pairtally (annotations/ và images/ như repo PairTally_Benchmark)."""
    import json
    import os
    from pathlib import Path

    import numpy as np

    from ..paths import data_root

    root = Path(root or data_root() / "pairtally")
    data = json.loads((root / "annotations" / annotations).read_text(encoding="utf-8"))
    files = {}
    for d, _, fs in os.walk(root / "images"):
        for f in fs:
            files.setdefault(f, str(Path(d) / f))

    def pts(v):
        v = json.loads(v) if isinstance(v, str) else v
        return np.asarray(v, float).reshape(-1, 2)

    samples = []
    for name, a in data.items():
        p, n = pts(a["points"]), pts(a["negative_points"])
        for k, (text, mine, other, other_text) in enumerate(
                ((a["positive_prompt"], p, n, a["negative_prompt"]), (a["negative_prompt"], n, p, a["positive_prompt"]))):
            samples.append(dict(
                image_path=files.get(name, str(root / "images" / name)), image_id=f"{Path(name).stem}_{k}",
                text=text, gt_count=int(len(mine)), gt_points=mine, gt_boxes=None, distractor_texts=[other_text],
                meta=dict(file_name=name, distractor_points=other),
            ))
    return samples


def check(samples) -> None:
    """In số mẫu, 3 mẫu ngẫu nhiên (seed 42), phân bố gt_count."""
    import random
    import statistics
    print("số mẫu:", len(samples))
    for s in random.Random(42).sample(list(samples), min(3, len(samples))):
        print(" ", s["image_id"], s["text"], s["gt_count"])
    counts = [s["gt_count"] for s in samples]
    if counts:
        print("gt_count: min", min(counts), "median", statistics.median(counts), "max", max(counts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a, rest = ap.parse_known_args()
    check(load())

"""[A – Minh] Adapter shanghaitech.  PLAN: P4.2 / S1.

Prompt "people". GT từ .mat: image_info[0,0]['number'] (giống test_shanghai_tech.py).
"""
from __future__ import annotations

import argparse


def load(part: str = "A", split: str = "test", root=None, text: str = "human"):
    """GT là số người trong file GT_<ảnh>.mat (image_info[0,0]['number']), giống test_shanghai_tech.py.
    Chữ mặc định "human" như script của tác giả CountGD++."""
    from pathlib import Path

    from scipy.io import loadmat

    from ..paths import data_root

    base = Path(root or data_root() / "ShanghaiTech") / f"part_{part}" / f"{split}_data"
    samples = []
    for img in sorted((base / "images").glob("*.jpg")):
        info = loadmat(base / "ground-truth" / f"GT_{img.stem}.mat")["image_info"][0, 0]
        samples.append(dict(image_path=str(img), image_id=img.stem, text=text,
                            gt_count=int(info["number"][0, 0].item()), gt_points=None, gt_boxes=None,
                            distractor_texts=[], meta=dict(part=part, split=split)))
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

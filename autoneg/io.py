"""Đọc/ghi CSV kết quả theo cột chuẩn PER_IMAGE_COLUMNS."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .types import PER_IMAGE_COLUMNS


def make_row(image_id, text, gt_count, pred_count, n_cand=0, time_s=0.0, **extra) -> Dict[str, Any]:
    err = int(pred_count) - int(gt_count)
    return dict(image_id=str(image_id), text=text, gt_count=int(gt_count), pred_count=int(pred_count),
                abs_err=abs(err), signed_err=err, n_cand=int(n_cand), time_s=round(float(time_s), 4),
                extra_json=json.dumps(extra, ensure_ascii=False))


def write_per_image(rows: Iterable[Dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PER_IMAGE_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in PER_IMAGE_COLUMNS})
    return path


def read_per_image(path: str | Path) -> List[Dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("gt_count", "pred_count", "abs_err", "signed_err", "n_cand"):
            r[k] = int(r[k])
        r["time_s"] = float(r["time_s"])
    return rows


# ---------------------------------------------------------------- chạy chia phần (shard) trên nhiều máy

def add_shard_args(ap) -> None:
    ap.add_argument("--shard", type=int, default=0, help="phần thứ mấy (0..num_shards-1)")
    ap.add_argument("--num_shards", type=int, default=1, help="chia tập ảnh thành bao nhiêu phần chạy song song")


def shard_select(samples: list, args) -> list:
    """Phần ảnh của máy này. Không chia thì trả nguyên danh sách."""
    if getattr(args, "num_shards", 1) > 1:
        return samples[args.shard::args.num_shards]
    return samples


def is_partial(args) -> bool:
    """Đang chạy một phần: chỉ ghi tiến độ, không gộp kết quả (bước gộp chạy sau khi mọi phần xong)."""
    return getattr(args, "num_shards", 1) > 1


def progress_file(work: str | Path, args) -> Path:
    """Mỗi phần ghi một file tiến độ riêng để các máy không ghi đè lên nhau."""
    work = Path(work)
    if is_partial(args):
        return work / f"progress_{args.shard}of{args.num_shards}.jsonl"
    return work / "progress.jsonl"


def load_progress(work: str | Path) -> Dict[str, Dict[str, Any]]:
    """Gộp mọi file tiến độ trong thư mục (bản chạy thường và các phần). Dòng sau ghi đè dòng trước."""
    done: Dict[str, Dict[str, Any]] = {}
    work = Path(work)
    files = sorted(work.glob("progress*.jsonl"), key=lambda p: (p.name != "progress.jsonl", p.name))
    for p in files:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[str(r["image_id"])] = {**done.get(str(r["image_id"]), {}), **r}
    return done

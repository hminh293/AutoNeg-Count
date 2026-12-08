"""[A - Minh] Baseline B3: chạy CountSE (ICCV 2025) trên FSC-147, ghi per_image.csv cùng định dạng.  PLAN: P3.2.

Script gọi main_inference.py của CountSE trong một tiến trình con với thư mục làm việc là repo CountSE
(CountSE và CountGD++ trùng tên package models/datasets/util nên không chạy chung một tiến trình).
Sau đó đọc log để lấy số đếm từng ảnh.

Chạy tiếp được khi bị ngắt: tập ảnh được chia thành nhiều phần (mặc định 200 ảnh/phần), mỗi phần
xong thì lưu ngay thành chunks/part_XXX.csv. Chạy lại lệnh cũ sẽ bỏ qua các phần đã xong, chỉ mất
phần đang dở (tối đa khoảng 200 ảnh).

Mặc định chạy ở chế độ chỉ chữ, KHÔNG --crop: bản có crop dùng kích thước hộp exemplar thật để cắt ảnh,
không còn là zero-shot thuần. Muốn tái lập đúng lệnh trong README CountSE thì thêm --crop.

Cần sẵn:
  checkpoints/countse/checkpoint_best_regular.pth   (link Drive trong README CountSE)
  checkpoints/bert-base-uncased
  ảnh FSC-147 ở $FSC147_ROOT/images_384_VarV2

Ví dụ:
  python scripts/run_countse_eval.py --split val --limit 20
  python scripts/run_countse_eval.py --split val
  python scripts/run_countse_eval.py --split test
Kết quả: results/fsc147_<split>/b3/per_image.csv (hoặc b3_crop khi có --crop), log từng phần ở chunks/
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from autoneg import metrics                                       # noqa: E402
from autoneg.io import make_row, write_per_image                  # noqa: E402
from autoneg.paths import ckpt_dir, countse_root, fsc147_root, results_dir  # noqa: E402

RE_PATH = re.compile(r"image path:\s+(.+)")
RE_COUNT = re.compile(r"Pred Count:\s*([-\d.eE]+),\s*GT Count:\s*(\d+)")
FALLBACK_OLD = "if torch.cuda.is_available() and value.is_cuda:"
FALLBACK_NEW = "if torch.cuda.is_available() and value.is_cuda and '_C' in globals():"
PART_FIELDS = ["image_id", "text", "gt", "pred"]


def patch_ms_deform(cse_root: Path) -> None:
    """Không build được CUDA op thì dùng bản PyTorch (giống patch 00 của CountGD++)."""
    for sub in ("models", "models_inference"):
        p = cse_root / sub / "GroundingDINO" / "ms_deform_attn.py"
        if p.exists():
            s = p.read_text(encoding="utf-8")
            if FALLBACK_OLD in s:
                p.write_text(s.replace(FALLBACK_OLD, FALLBACK_NEW), encoding="utf-8")
                print("Đã vá", p)


def write_subset(data: dict, image_ids: set, out_path: Path) -> Path:
    sub = dict(data)
    sub["images"] = [im for im in data["images"] if im["id"] in image_ids]
    sub["annotations"] = [a for a in data["annotations"] if a["image_id"] in image_ids]
    out_path.write_text(json.dumps(sub), encoding="utf-8")
    return out_path


def run_part(cmd_base, cse, coco_json: Path, image_root: Path, part_dir: Path,
             id_by_file, text_by_img, done_before, n_total, t0):
    """Chạy CountSE trên một phần ảnh, trả list dict(image_id, text, gt, pred)."""
    ds_json = part_dir / "datasets.json"
    ds_json.write_text(json.dumps({"train": [], "val": [{
        "root": str(image_root.resolve()), "anno": str(coco_json.resolve()),
        "label_map": None, "dataset_mode": "coco"}]}, indent=2), encoding="utf-8")
    cmd = cmd_base + ["--datasets", str(ds_json.resolve()), "--output_dir", str((part_dir / "raw").resolve())]

    rows, cur_path = [], None
    with open(part_dir / "run.log", "w", encoding="utf-8") as log, \
            subprocess.Popen(cmd, cwd=cse, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            log.write(line)
            m = RE_PATH.search(line)
            if m:
                cur_path = m.group(1).strip().strip("'\"[]")
                continue
            m = RE_COUNT.search(line)
            if m and cur_path:
                fname = Path(cur_path).name
                image_id = id_by_file.get(fname, Path(fname).stem)
                pred, gt = float(m.group(1)), int(m.group(2))
                rows.append(dict(image_id=image_id, text=text_by_img.get(image_id, ""), gt=gt, pred=pred))
                cur_path = None
                k = done_before + len(rows)
                if k % 20 == 0 or k == n_total:
                    rate = (time.time() - t0) / max(len(rows), 1)
                    print(f"  {k}/{n_total}  {rate:.2f}s/ảnh  còn khoảng {rate * (n_total - k) / 60:.0f} phút"
                          f"  | {image_id}: GT {gt}, B3 {pred:g}", flush=True)
            elif line.startswith("Traceback") or "Error" in line:
                print(line.rstrip(), flush=True)
        proc.wait()

    if proc.returncode != 0:
        raise SystemExit(f"CountSE lỗi (mã {proc.returncode}). Xem cuối file {part_dir / 'run.log'}")
    if not rows:
        raise SystemExit(f"Không đọc được số đếm nào từ log. Xem {part_dir / 'run.log'}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ảnh đầu (để thử)")
    ap.add_argument("--chunk", type=int, default=200, help="số ảnh mỗi phần (lưu sau mỗi phần)")
    ap.add_argument("--crop", action="store_true", help="bật crop như README CountSE (không còn zero-shot thuần)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    cse = countse_root().resolve()
    ckpt = Path(args.ckpt) if args.ckpt else ckpt_dir() / "countse" / "checkpoint_best_regular.pth"
    bert = ckpt_dir() / "bert-base-uncased"
    image_root = fsc147_root() / "images_384_VarV2"
    for p, what in [(ckpt, "checkpoint CountSE"), (bert, "BERT"), (image_root, "ảnh FSC-147")]:
        if not Path(p).exists():
            raise SystemExit(f"Không thấy {what}: {p}")

    method = "b3_crop" if args.crop else "b3"
    out_dir = results_dir() / f"fsc147_{args.split}" / method
    chunk_dir = out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    full_json = cse / "data" / "fsc147_gdino" / "fsc147_coco" / f"coco_{args.split}_exemplars.json"
    data = json.loads(full_json.read_text(encoding="utf-8"))
    images = data["images"][: args.limit] if args.limit else data["images"]
    id_by_file = {im["file_name"]: str(im["id"]) for im in images}
    cat_by_id = {c["id"]: c["name"] for c in data["categories"]}
    text_by_img = {}
    for a in data["annotations"]:
        text_by_img.setdefault(str(a["image_id"]), cat_by_id[a["category_id"]])

    parts = [images[i: i + args.chunk] for i in range(0, len(images), args.chunk)]
    tag = f"n{len(images)}_c{args.chunk}"     # đổi --limit/--chunk thì không dùng lại phần cũ
    n_total = len(images)

    patch_ms_deform(cse)
    cmd_base = [sys.executable, "-u", "main_inference.py", "--eval",
                "-c", f"config/cfg_fsc147_{args.split}.py",
                "--pretrain_model_path", str(ckpt.resolve()),
                "--gpuid", "0", "--annotation_mode", "fsc147", "--seed", "215",
                "--num_workers", str(args.num_workers),
                "--options", f"text_encoder_type={bert.resolve()}"]
    if args.crop:
        cmd_base += ["--crop", "--remove_bad_exemplar"]

    all_rows = []
    for i, part in enumerate(parts):
        part_csv = chunk_dir / f"part_{tag}_{i:03d}.csv"
        if part_csv.exists():
            with open(part_csv, newline="", encoding="utf-8") as f:
                rows = [dict(r, gt=int(r["gt"]), pred=float(r["pred"])) for r in csv.DictReader(f)]
            all_rows += rows
            print(f"Phần {i + 1}/{len(parts)}: đã xong từ trước ({len(rows)} ảnh), bỏ qua")
            continue

        print(f"Phần {i + 1}/{len(parts)}: {len(part)} ảnh")
        part_dir = chunk_dir / f"work_{i:03d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        coco_part = write_subset(data, {im["id"] for im in part}, part_dir / "coco_part.json")
        rows = run_part(cmd_base, cse, coco_part, image_root, part_dir,
                        id_by_file, text_by_img, len(all_rows), n_total, time.time())

        tmp = part_csv.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=PART_FIELDS)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(part_csv)          # chỉ coi là xong khi đã ghi trọn file
        all_rows += rows

    csv_rows = [make_row(r["image_id"], r["text"], r["gt"], int(round(r["pred"])), pred_float=r["pred"])
                for r in all_rows]
    write_per_image(csv_rows, out_dir / "per_image.csv")

    gt = np.array([r["gt"] for r in all_rows], float)
    pred = np.array([r["pred"] for r in all_rows], float)
    s = metrics.summary(pred, gt)
    text = (f"{method.upper()} trên FSC-147 {args.split}: {len(all_rows)} ảnh\n"
            f"MAE {s['MAE']:.2f}  RMSE {s['RMSE']:.2f}  NAE {s['NAE']:.3f}  SRE {s['SRE']:.3f}"
            f"  Bias {s['Bias']:+.2f}  Over {100 * s['Over']:.1f}%")
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text + "\nĐã lưu vào", out_dir)


if __name__ == "__main__":
    main()

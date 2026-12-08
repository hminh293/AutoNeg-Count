"""Tái lập kết quả bài báo CountGD++ bằng chính code của tác giả (không sửa gì).  Cần GPU.

Script chỉ gọi các lệnh trong README của CountGD++ (thư mục làm việc là repo CountGD++), lưu log và đọc số
ra bảng. Repo gốc thiếu test_fscd147.py nên số đếm FSCD-147 lấy từ dòng "Pred Count / GT Count" mà
engine_inference.py in cho từng ảnh (đó cũng là cách main_inference tự tính "Total MAE").

Các tác vụ:
  fscd147_text        chỉ chữ: mẫu tổng hợp + pseudo-exemplar + cắt ảnh thích nghi (thiết lập zero-shot của bài)
  fscd147_exemplar    chỉ 3 mẫu thật, cắt ảnh, chuẩn hoá bằng SAM
  fscd147_multimodal  chữ + 3 mẫu thật, cắt ảnh, SAM, bỏ mẫu sai
  fscd147_text_m1, fscd147_text_m3, fscd147_text_m1m3
                      như fscd147_text nhưng gắn M1 / M3 của nhóm (scripts/paper_autoneg_patch.py)
  bloodcell           6 thiết lập của test_dataset.py (4 trong README, thêm chỉ chữ và chữ + chữ âm)
  omnicount           như trên với OmniCount trái cây
  shanghaitech_a/b    chữ + pseudo-exemplar
  carpk               chữ + pseudo-exemplar (dữ liệu lấy qua thư viện hub của Activeloop)

Kết quả: $RESULTS_DIR/paper/<tác vụ>/<thiết lập>/{run.log, per_image.csv, summary.json}

  python scripts/run_paper_countgdpp.py --task fscd147_text --limit 5
  python scripts/run_paper_countgdpp.py --task bloodcell
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from autoneg.paths import countgd_root, results_dir  # noqa: E402

PY = sys.executable
CKPT = "checkpoints/countgd_plusplus.pth"

FSCD_FLAGS = {
    "fscd147_text": ["--num_exemplars", "0", "--use_synth_exemplars", "--crop"],
    "fscd147_exemplar": ["--no_text", "--num_exemplars", "3", "--crop", "--sam_tt_norm"],
    "fscd147_multimodal": ["--num_exemplars", "3", "--crop", "--sam_tt_norm", "--remove_bad_exemplar"],
}
# cùng thiết lập chỉ chữ của bài báo nhưng thay chọn pseudo-exemplar (M1) và/hoặc ngưỡng (M3), xem paper_autoneg_patch.py
AUTONEG_MODES = {"fscd147_text_m1": "m1", "fscd147_text_m3": "m3", "fscd147_text_m1m3": "m1m3"}
FSCD_FLAGS.update({t: FSCD_FLAGS["fscd147_text"] for t in AUTONEG_MODES})

# (tên, cờ, có trong README hay không)
DATASET_SETTINGS = [
    ("text", ["--pos_text"], False),
    ("text_negtext", ["--pos_text", "--neg_text"], False),
    ("text_posint", ["--pos_text", "--num_pos_exemp", "1"], True),
    ("text_posext", ["--pos_text", "--num_pos_exemp", "1", "--use_ext_pos_exemp"], True),
    ("text_posint_neg", ["--pos_text", "--num_pos_exemp", "1", "--neg_text", "--num_neg_exemp", "1"], True),
    ("text_posext_negext", ["--pos_text", "--num_pos_exemp", "1", "--use_ext_pos_exemp", "--neg_text",
                            "--num_neg_exemp", "1", "--use_ext_neg_exemp"], True),
]
DATASET_FOLDER = {"bloodcell": "blood_cell_detection", "omnicount": "omnicount_fruits_test"}

PRED_RE = re.compile(r"Pred Count: (\d+), GT Count: (\d+)")


def run(cmd, log_path: Path, cwd: Path) -> str:
    """Chạy lệnh, vừa in vừa ghi log. Trả toàn bộ output."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(map(str, cmd)), flush=True)
    lines = []
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n")
        proc = subprocess.Popen(list(map(str, cmd)), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONUNBUFFERED="1"))
        for line in proc.stdout:
            f.write(line)
            lines.append(line)
            if "Pred Count" not in line and "input_captions" not in line and not line.strip().endswith(".jpg"):
                print(line, end="", flush=True)
        proc.wait()
    if proc.returncode:
        tail = "".join(lines[-30:])
        raise SystemExit(f"Lệnh lỗi (mã {proc.returncode}). Cuối log {log_path}:\n{tail}")
    return "".join(lines)


def mae_rmse(pairs):
    import numpy as np
    if not pairs:
        return dict(n=0)
    pred = np.array([p for p, _ in pairs], float)
    gt = np.array([g for _, g in pairs], float)
    err = pred - gt
    return dict(n=len(pairs), MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err ** 2).mean())),
                Bias=float(err.mean()), NAE=float((np.abs(err) / np.maximum(gt, 1)).mean()))


def write_summary(out: Path, rows, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    s = mae_rmse([(r["pred_count"], r["gt_count"]) for r in rows]) if rows else {}
    s.update(extra or {})
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"==> {out.name}: {json.dumps(s, ensure_ascii=False)}", flush=True)
    return s


# ---------------------------------------------------------------- FSCD-147

def fscd147(task, cgd: Path, out_root: Path, limit=None, split="test"):
    out = out_root / task
    out.mkdir(parents=True, exist_ok=True)
    anno = cgd / "data" / "fscd147" / f"countgd_{split}_fscd147.json"
    if limit:
        data = json.loads(anno.read_text())
        keep = {im["id"] for im in data["images"][:limit]}
        data["images"] = data["images"][:limit]
        data["annotations"] = [a for a in data["annotations"] if a["image_id"] in keep]
        anno = out / "subset.json"
        anno.write_text(json.dumps(data))
    ds = dict(train=[dict(root="", anno="", label_map="", dataset_mode="odvg")],
              val=[dict(root=str(cgd / "data/fscd147/FSC147_384_V2/images_384_VarV2"), anno=str(anno),
                        label_map=None, dataset_mode="coco")])
    ds_path = out / "datasets.json"
    ds_path.write_text(json.dumps(ds, indent=2))

    entry = ["main_inference.py"]
    if task in AUTONEG_MODES:
        entry = [REPO / "scripts" / "paper_autoneg_patch.py", "--autoneg", AUTONEG_MODES[task]]
        log = out / "autoneg.jsonl"
        log.unlink(missing_ok=True)
        os.environ["AUTONEG_LOG"] = str(log)
    cmd = [PY, "-u", *entry, "--output_dir", out / "raw", "-c", "config/cfg_fscd147_test.py",
           "--eval", "--datasets", ds_path, "--pretrain_model_path", CKPT,
           "--options", "text_encoder_type=checkpoints/bert-base-uncased",
           "--coco_output_file", out / "detections.json",
           "--fscd_gt_file", f"data/fscd147/instances_{split}.json", "--num_workers", "4"] + FSCD_FLAGS[task]
    t0 = time.time()
    text = run(cmd, out / "run.log", cgd)

    # mỗi ảnh: dòng tên file "1234.jpg" rồi tới dòng "Pred Count: x, GT Count: y"
    rows, name, crops = [], None, 0
    for line in text.splitlines():
        s = line.strip()
        if re.fullmatch(r"\d+\.jpg", s):
            name = s
        elif s.startswith("Detected high number"):
            crops += 1
        else:
            m = PRED_RE.search(s)
            if m:
                rows.append(dict(image=name, pred_count=int(m.group(1)), gt_count=int(m.group(2))))
    total = re.search(r"Total MAE: ([\d.]+), Total RMSE: ([\d.]+)", text)
    extra = dict(task=task, split=split, minutes=round((time.time() - t0) / 60, 1), n_cropped=crops,
                 flags=" ".join(FSCD_FLAGS[task]))
    if total:
        extra.update(author_MAE=float(total.group(1)), author_RMSE=float(total.group(2)))
    return write_summary(out, rows, extra)


# ---------------------------------------------------------------- tế bào máu, OmniCount

def subset_folder(src: Path, dst: Path, limit: int) -> Path:
    """Thư mục tạm: liên kết mọi file của src (cả ảnh dùng làm mẫu ngoài) nhưng nhãn chỉ giữ limit ảnh đầu."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name != "_annotations.coco.json" and not (dst / f.name).exists():
            (dst / f.name).symlink_to(f.resolve())
    data = json.loads((src / "_annotations.coco.json").read_text())
    data["images"] = data["images"][:limit]
    keep = {im["id"] for im in data["images"]}
    data["annotations"] = [a for a in data["annotations"] if a["image_id"] in keep]
    (dst / "_annotations.coco.json").write_text(json.dumps(data))
    return dst


def coco_dataset(task, cgd: Path, out_root: Path, limit=None, settings=None):
    folder = cgd / "data" / DATASET_FOLDER[task]
    if limit:
        folder = subset_folder(folder, out_root / task / "_subset", limit)
    gt_json = folder / "_annotations.coco.json"
    gt = json.loads(gt_json.read_text())
    names = {c["id"]: c["name"] for c in gt["categories"]}
    img_name = {im["id"]: im["file_name"] for im in gt["images"]}
    gt_count = {}
    for a in gt["annotations"]:
        k = (a["image_id"], a["category_id"])
        gt_count[k] = gt_count.get(k, 0) + 1

    results = {}
    for name, flags, in_readme in DATASET_SETTINGS:
        if settings and name not in settings:
            continue
        out = out_root / task / name
        t0 = time.time()
        run([PY, "-u", "test_dataset.py", "--dataset_folder", folder, "--pretrain_model_path", CKPT,
             "--out_dir", out / "raw"] + flags, out / "run.log", cgd)
        pred_json = out / "raw" / "coco_predictions.json"
        ev = run([PY, "evaluate_coco_metrics.py", "--gt", gt_json, "--pred", pred_json], out / "coco_eval.log", cgd)

        preds = json.loads(pred_json.read_text())
        pc = {}
        for d in preds:
            k = (d["image_id"], d["category_id"])
            pc[k] = pc.get(k, 0) + 1
        rows = [dict(image=img_name[i], text=names[c], pred_count=pc.get((i, c), 0), gt_count=n)
                for (i, c), n in sorted(gt_count.items())]
        extra = dict(task=task, setting=name, in_readme=in_readme, flags=" ".join(flags),
                     minutes=round((time.time() - t0) / 60, 1))
        for key, pat in (("AP", r"AP @\[\.50:\.95\]:\s*([\d.]+)"), ("AP50", r"AP @0\.50:\s*([\d.]+)"),
                         ("author_MAE", r"\(MAE\): ([\d.]+)"), ("author_RMSE", r"\(RMSE\): ([\d.]+)")):
            m = re.search(pat, ev)
            if m:
                extra[key] = float(m.group(1))
        results[name] = write_summary(out, rows, extra)
    return results


# ---------------------------------------------------------------- ShanghaiTech, CARPK

def shanghaitech(part, cgd: Path, out_root: Path, limit=None):
    out = out_root / f"shanghaitech_{part.lower()}"
    base = cgd / "data" / "ShanghaiTech" / f"part_{part}" / "test_data"
    images = base / "images"
    if limit:
        sub = out / "_subset"
        sub.mkdir(parents=True, exist_ok=True)
        for f in sorted(images.glob("*.jpg"))[:limit]:
            if not (sub / f.name).exists():
                (sub / f.name).symlink_to(f.resolve())
        images = sub
    t0 = time.time()
    text = run([PY, "-u", "test_shanghai_tech.py", "--pretrain_model_path", CKPT,
                "--image_folder", str(images) + "/", "--gt_folder", str(base / "ground-truth") + "/"],
               out / "run.log", cgd)
    rows = [dict(pred_count=int(p), gt_count=int(g)) for p, g in PRED_RE.findall(text)]
    return write_summary(out, rows, dict(task=f"shanghaitech_{part}", minutes=round((time.time() - t0) / 60, 1)))


def carpk(cgd: Path, out_root: Path, limit=None):
    out = out_root / "carpk"
    t0 = time.time()
    text = run([PY, "-u", "test_carpk.py", "--pretrain_model_path", CKPT], out / "run.log", cgd)
    rows = [dict(pred_count=int(p), gt_count=int(g)) for p, g in PRED_RE.findall(text)]
    return write_summary(out, rows, dict(task="carpk", minutes=round((time.time() - t0) / 60, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(FSCD_FLAGS) + ["bloodcell", "omnicount",
                                                                         "shanghaitech_a", "shanghaitech_b", "carpk"])
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ảnh đầu (để thử)")
    ap.add_argument("--settings", nargs="*", default=None, help="chỉ chạy một số thiết lập của bloodcell/omnicount")
    args = ap.parse_args()

    cgd = countgd_root().resolve()
    out_root = results_dir() / "paper"
    if args.task in FSCD_FLAGS:
        fscd147(args.task, cgd, out_root, args.limit)
    elif args.task in DATASET_FOLDER:
        coco_dataset(args.task, cgd, out_root, args.limit, args.settings)
    elif args.task.startswith("shanghaitech"):
        shanghaitech(args.task[-1].upper(), cgd, out_root, args.limit)
    else:
        carpk(cgd, out_root, args.limit)


if __name__ == "__main__":
    main()

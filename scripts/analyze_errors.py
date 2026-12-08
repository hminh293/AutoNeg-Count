"""[A - Minh] Phân tích lỗi theo mật độ vật trong ảnh.  Chạy trên CPU, đọc per_image.csv đã có.

Trả lời 3 câu hỏi:
  1. Mỗi phương pháp sai nhiều ở ảnh thưa hay ảnh đông?
  2. Ở mỗi nhóm mật độ, lỗi chủ yếu là đếm dư hay đếm thiếu?
  3. Những ảnh nào bị đếm dư nặng nhất (để xem lỗi đếm nhầm cụ thể)?

  python scripts/analyze_errors.py --split val
Kết quả:
  results/fsc147_<split>/analysis/errors_by_density.md
  results/fsc147_<split>/analysis/errors_by_density.png
  results/fsc147_<split>/analysis/top_overcount_<method>.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoneg import metrics                    # noqa: E402
from autoneg.io import read_per_image          # noqa: E402
from autoneg.paths import results_dir          # noqa: E402

METHODS = [("b1", "B1"), ("b2", "B2"), ("b3", "B3"),
           ("b1_m3", "B1+M3"), ("b2_m3", "B2+M3"), ("m1", "M1"), ("m1_m3", "M1+M3"),
           ("m1m2", "M1+M2"), ("m1m2_m3", "AutoNeg")]
BINS = [(0, 20), (20, 50), (50, 100), (100, 200), (200, 500), (500, 10 ** 9)]
SPARSE_MAX = 200     # ngưỡng chia "ảnh thưa / vừa" và "ảnh đông"


def bin_name(lo, hi):
    return f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi - 1}"


def load(base: Path):
    preds = {}
    for key, name in METHODS:
        p = base / key / "per_image.csv"
        if p.exists():
            preds[key] = {r["image_id"]: r for r in read_per_image(p)}
    if not preds:
        raise SystemExit(f"Chưa có per_image.csv nào trong {base}")
    n_max = max(len(v) for v in preds.values())
    preds = {k: v for k, v in preds.items() if len(v) >= 0.9 * n_max}
    common = sorted(set.intersection(*(set(v) for v in preds.values())))
    first = next(iter(preds.values()))
    gt = np.array([first[i]["gt_count"] for i in common], float)
    text = [first[i]["text"] for i in common]
    arr = {k: np.array([preds[k][i]["pred_count"] for i in common], float) for k in preds}
    return common, text, gt, arr


def stats(pred, gt):
    if len(gt) == 0:
        return None
    s = metrics.summary(pred, gt)
    s["Under"] = float(np.mean(pred < gt))
    s["n"] = len(gt)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    base = results_dir() / f"fsc147_{args.split}"
    out = base / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    ids, text, gt, arr = load(base)
    names = dict(METHODS)
    keys = [k for k, _ in METHODS if k in arr]

    L = [f"# Phân tích lỗi FSC-147 {args.split} ({len(ids)} ảnh)", ""]

    # 1. Theo nhóm mật độ
    L += ["## 1. MAE và hướng lỗi theo số vật thật (GT)", "",
          "Mỗi ô: MAE / Bias / % ảnh đếm dư / % ảnh đếm thiếu.", ""]
    header = "| Nhóm GT | Số ảnh | " + " | ".join(names[k] for k in keys) + " |"
    L += [header, "|" + "---|" * (len(keys) + 2)]
    for lo, hi in BINS:
        m = (gt >= lo) & (gt < hi)
        if not m.any():
            continue
        cells = []
        for k in keys:
            s = stats(arr[k][m], gt[m])
            cells.append(f"{s['MAE']:.1f} / {s['Bias']:+.1f} / {100 * s['Over']:.0f}% / {100 * s['Under']:.0f}%")
        L.append(f"| {bin_name(lo, hi)} | {int(m.sum())} | " + " | ".join(cells) + " |")

    # 2. Tách ảnh thưa / đông
    L += ["", f"## 2. Ảnh thưa và vừa (GT < {SPARSE_MAX}) so với ảnh đông (GT >= {SPARSE_MAX})", "",
          "| Phương pháp | MAE thưa | Bias thưa | Đếm dư % thưa | MAE đông | Bias đông | Đếm thiếu % đông |",
          "|---|---|---|---|---|---|---|"]
    sp = gt < SPARSE_MAX
    for k in keys:
        a, b = stats(arr[k][sp], gt[sp]), stats(arr[k][~sp], gt[~sp])
        row = f"| {names[k]} | {a['MAE']:.2f} | {a['Bias']:+.2f} | {100 * a['Over']:.1f} |"
        row += f" {b['MAE']:.2f} | {b['Bias']:+.2f} | {100 * b['Under']:.1f} |" if b else " - | - | - |"
        L.append(row)
    if (~sp).any():
        share = {k: float(np.abs(arr[k][~sp] - gt[~sp]).sum() / max(np.abs(arr[k] - gt).sum(), 1e-9)) for k in keys}
        L += ["", f"Ảnh đông chiếm {100 * (~sp).mean():.1f}% số ảnh, phần tổng sai số đến từ nhóm này: "
              + ", ".join(f"{names[k]} {100 * v:.0f}%" for k, v in share.items()) + "."]
    if (gt > 900).any():
        L.append(f"Có {int((gt > 900).sum())} ảnh GT > 900, vượt số query của CountGD++ (900), "
                 "nên B1/B2/M1 chắc chắn đếm thiếu ở các ảnh này.")

    # 3. Ảnh đếm dư nặng nhất
    L += ["", "## 3. Ảnh bị đếm dư nặng nhất", ""]
    for k in [k for k in ("b2", "b1") if k in arr]:
        over = arr[k] - gt
        order = np.argsort(-over)[: args.top]
        rows = [dict(image_id=ids[i], text=text[i], gt=int(gt[i]), pred=int(arr[k][i]), over=int(over[i]),
                     **{names[o]: int(arr[o][i]) for o in keys if o != k}) for i in order if over[i] > 0]
        if not rows:
            continue
        with open(out / f"top_overcount_{k}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        L += [f"### {names[k]} (top {len(rows)})", "", "| Ảnh | Lớp | GT | " + names[k] + " | Dư |",
              "|---|---|---|---|---|"]
        L += [f"| {r['image_id']} | {r['text']} | {r['gt']} | {r['pred']} | +{r['over']} |" for r in rows]
        L.append("")

    text_md = "\n".join(L)
    (out / "errors_by_density.md").write_text(text_md, encoding="utf-8")
    print(text_md)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    labels = [bin_name(lo, hi) for lo, hi in BINS if ((gt >= lo) & (gt < hi)).any()]
    x = np.arange(len(labels))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        vals = [np.mean(np.abs(arr[k] - gt)[(gt >= lo) & (gt < hi)]) for lo, hi in BINS if ((gt >= lo) & (gt < hi)).any()]
        axes[0].bar(x + j * w - 0.4 + w / 2, vals, w, label=names[k])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Số vật thật (GT)")
    axes[0].set_ylabel("MAE (thang log)")
    axes[0].set_title("MAE theo mật độ")
    axes[0].legend()

    for k in keys[:3]:
        axes[1].scatter(gt, np.maximum(arr[k], 0.5), s=6, alpha=0.5, label=names[k])
    lim = [1, gt.max() * 1.2]
    axes[1].plot(lim, lim, "k--", lw=1, label="đếm đúng")
    axes[1].axhline(900, color="gray", lw=0.8, ls=":")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("GT")
    axes[1].set_ylabel("Dự đoán")
    axes[1].set_title("Dự đoán so với GT (trên đường chéo: đếm dư)")
    axes[1].legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(out / "errors_by_density.png", dpi=140)
    print("\nĐã lưu vào", out)


if __name__ == "__main__":
    main()

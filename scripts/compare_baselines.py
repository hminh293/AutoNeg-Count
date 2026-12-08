"""Gộp B1, B2, B3 (và M1, M3 nếu đã chạy) trên cùng tập ảnh thành một bảng, kèm bootstrap cặp.  Chạy trên CPU.

  python scripts/compare_baselines.py --split val
Kết quả in ra màn hình và lưu results/fsc147_<split>/baselines_table.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoneg import metrics                    # noqa: E402
from autoneg.io import read_per_image          # noqa: E402
from autoneg.paths import results_dir          # noqa: E402
from autoneg.threshold import m3_gate          # noqa: E402

METHODS = [("b1", "B1 CountGD++ chỉ chữ"), ("b2", "B2 CountGD++ + pseudo-exemplar"),
           ("b3", "B3 CountSE chỉ chữ"), ("b3_crop", "B3 CountSE có crop (tham khảo)"),
           ("b1_m3", "B1 + M3 (Otsu)"), ("b2_m3", "B2 + M3 (Otsu)"),
           ("m1", "M1 (nhóm)"), ("m1_m3", "M1 + M3 (nhóm)"),
           ("m1_m3safe", "M1 + M3 + cổng M3 (nhóm)"),
           ("b2m2", "B2 + M2 (nhóm)"), ("m1m2", "M1 + M2 (nhóm)"),
           ("m1m2_m3", "AutoNeg-Count: M1 + M2 + M3 (nhóm)"),
           ("m1m2_m3_gate", "M1 + M2 + M3 + cổng an toàn"),
           ("m1m2_neg_text_confuser_llm_m3", "M1 + M2 + M3, tên lớp âm do LLM gợi ý"),
           ("m1m2_neg_text_clip_m3", "M1 + M2 + M3 + M4 (CLIP đặt tên)"),
           ("m1m2_neg_text_clip_noveto_m3", "M1 + M2 + M3 + M4 không veto"),
           ("m1m2_neg_text_clip_m3_gate", "AutoNeg-Count đầy đủ: M1 + M2 + M3 + M4 + cổng"),
           ("full_m3safe", "AutoNeg-Count đầy đủ + cổng M3")]
# tính từ số đếm đã có: kết quả có M3 cắt quá 30% số đếm M1 thì dùng M1 (autoneg.threshold.m3_gate)
DERIVED = {"m1_m3safe": "m1_m3", "full_m3safe": "m1m2_neg_text_clip_m3_gate"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()
    base = results_dir() / f"fsc147_{args.split}"

    preds = {}
    for key, _ in METHODS:
        p = base / key / "per_image.csv"
        if p.exists():
            preds[key] = {r["image_id"]: r for r in read_per_image(p)}
    if not preds:
        raise SystemExit(f"Chưa có kết quả nào trong {base}")
    from autoneg.io import make_row, write_per_image
    for key, src in DERIVED.items():
        if "m1" in preds and src in preds:
            m1 = preds["m1"]
            rows = {i: dict(r, pred_count=int(m3_gate(m1[i]["pred_count"], r["pred_count"])))
                    for i, r in preds[src].items() if i in m1}
            preds[key] = rows
            write_per_image([make_row(i, r["text"], r["gt_count"], r["pred_count"]) for i, r in rows.items()],
                            base / key / "per_image.csv")

    # chỉ so trên các ảnh mà mọi phương pháp đều đã chạy (bỏ qua phương pháp mới chạy thử vài ảnh)
    n_max = max(len(v) for v in preds.values())
    preds = {k: v for k, v in preds.items() if len(v) >= 0.9 * n_max}
    common = sorted(set.intersection(*(set(v) for v in preds.values())))
    gt = np.array([next(iter(preds.values()))[i]["gt_count"] for i in common], float)

    lines = [f"FSC-147 {args.split}, {len(common)} ảnh chung", "",
             "| Phương pháp | MAE | RMSE | NAE | SRE | Bias | Đếm dư % |", "|---|---|---|---|---|---|---|"]
    arrays = {}
    for key, name in METHODS:
        if key not in preds:
            continue
        pred = np.array([preds[key][i]["pred_count"] for i in common], float)
        arrays[key] = pred
        s = metrics.summary(pred, gt)
        lines.append(f"| {name} | {s['MAE']:.2f} | {s['RMSE']:.2f} | {s['NAE']:.3f} | {s['SRE']:.3f}"
                     f" | {s['Bias']:+.2f} | {100 * s['Over']:.1f} |")

    lines.append("")
    for a, b in [("b2", "b1"), ("b3", "b2"), ("b3", "b1"),
                 ("m1", "b2"), ("m1_m3", "b2"), ("b2_m3", "b2"), ("m1_m3", "m1"), ("m1_m3", "b3"),
                 ("b2m2", "b2"), ("m1m2", "m1"), ("m1m2_m3", "m1_m3"), ("m1m2_m3", "b2"), ("m1m2_m3", "b3"),
                 ("m1m2_m3_gate", "m1m2_m3"), ("m1m2_neg_text_clip_m3", "m1m2_m3"),
                 ("m1m2_neg_text_clip_m3_gate", "m1m2_m3"), ("m1m2_neg_text_clip_m3_gate", "m1_m3"),
                 ("m1m2_neg_text_clip_m3_gate", "b2"), ("m1m2_neg_text_clip_m3_gate", "b3"),
                 ("m1_m3safe", "m1_m3"), ("m1_m3safe", "b2"), ("full_m3safe", "b2"), ("full_m3safe", "b3")]:
        if a in arrays and b in arrays:
            c = metrics.paired_bootstrap(arrays[a], arrays[b], gt, B=5000)
            lines.append(f"- MAE({a.upper()}) - MAE({b.upper()}) = {c['diff']:+.2f}, CI95 [{c['lo']:+.2f}, {c['hi']:+.2f}]"
                         f", {'có ý nghĩa' if c['significant'] else 'chưa có ý nghĩa'}")

    text = "\n".join(lines)
    (base / "baselines_table.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

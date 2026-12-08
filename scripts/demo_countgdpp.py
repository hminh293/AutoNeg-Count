"""Demo tiến độ: chạy CountGD++ thật và so các cách chọn mẫu dương.  Cần GPU (Colab T4 là đủ).

Các cột so sánh:
  B1      CountGD++ chỉ dùng chữ, 1 lượt, ngưỡng 0.23
  B2      B1 + pseudo-exemplar top-3 theo điểm, 2 lượt (cách gốc của CountGD++)
  M1      lượt 1 -> gom cụm ứng viên -> lấy mẫu dương trong cụm tốt nhất -> lượt 2
  M1+M3   như M1 nhưng thay ngưỡng 0.23 bằng ngưỡng Otsu trên điểm lượt 2
  NEG     B1 + một lớp âm gõ tay (chỉ ở chế độ --builtin). Đây là "nếu biết trước vật gây nhầm",
          dùng để minh hoạ cho M2: M2 sẽ tự tìm lớp âm thay vì gõ tay.

Ghi chú: bản demo dùng embedding query của decoder làm đặc trưng để gom cụm (lấy bằng hook).
Bản chính thức theo kế hoạch sẽ dùng embedding RoI Align trong forward_utils (phần của Bi Anh).

Chạy (từ thư mục gốc repo):
  python scripts/demo_countgdpp.py --builtin
  python scripts/demo_countgdpp.py --fsc147 30
Kết quả: results/demo/<chế độ>/per_image.csv, summary.txt, vis_*.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from autoneg import metrics                         # noqa: E402
from autoneg.config import Cfg                      # noqa: E402
from autoneg.cpe import select_positive             # noqa: E402
from autoneg.paths import countgd_root, results_dir  # noqa: E402
from autoneg.threshold import otsu                  # noqa: E402

TAU = 0.23          # ngưỡng mặc định của CountGD++
TAU_LOW = 0.15      # ngưỡng lọc ứng viên cho M1
N_CAND = 30

CPE_CFG = Cfg(N=N_CAND, m=3, alpha=0.5, cluster="spectral", criterion="score_size", exemplar_mode="topm")

# (ảnh trong third_party/CountGDPlusPlus/img, lớp cần đếm, lớp âm gõ tay)
BUILTIN_CASES = [
    ("336.jpg", "strawberry", "blueberry"),
    ("336.jpg", "blueberry", "strawberry"),
    ("black_and_white_marbles.jpg", "black marble", "white marble"),
    ("black_and_white_marbles.jpg", "white marble", "black marble"),
    ("utensils.jpg", "fork", "spoon"),
    ("FOO_INTER_BEA2_PEP1_101_089_b3e939.jpg", "yellow soybean", "brown peppercorn"),
    ("cars.jpg", "yellow car", "red car"),
]


from autoneg.countgd import CountGD             # noqa: E402,F401  (giữ tên cũ cho các script khác)


def count_with(out, tau):
    keep = out["pos"] > tau
    if out["neg"] is not None:
        keep &= out["pos"] > out["neg"]
    return int(keep.sum()), keep


def run_one(cg: CountGD, pil_image, text, neg_text=None):
    img_t = cg.load_image(pil_image)
    t0 = time.time()
    res = {}

    # B1: lượt 1, chỉ chữ
    p1 = cg.forward(img_t, text)
    res["B1"], keep_b1 = count_with(p1, TAU)

    # B2: top-3 hộp điểm cao nhất của lượt 1 làm mẫu dương
    order = np.argsort(-p1["pos"])
    top = [i for i in order[:3] if p1["pos"][i] > TAU]
    p2_b2 = cg.forward(img_t, text, cg.boxes_to_pixels(p1["boxes"][top], img_t))
    res["B2"], _ = count_with(p2_b2, TAU)

    # M1: gom cụm ứng viên rồi chọn mẫu dương trong cụm tốt nhất
    cand_idx = [i for i in order[:N_CAND] if p1["pos"][i] > TAU_LOW]
    cands = dict(boxes_xyxy=p1["boxes"][cand_idx], scores=p1["pos"][cand_idx], emb=p1["emb"][cand_idx])
    sel = select_positive(cands, CPE_CFG)
    pos_q = [cand_idx[i] for i in sel["pos_idx"]]
    p2_m1 = cg.forward(img_t, text, cg.boxes_to_pixels(p1["boxes"][pos_q], img_t))
    res["M1"], keep_m1 = count_with(p2_m1, TAU)

    # M1 + M3: ngưỡng Otsu trên điểm lượt 2
    tau_otsu = otsu(p2_m1["pos"])
    res["M1+M3"], _ = count_with(p2_m1, tau_otsu)

    # NEG: B1 + lớp âm gõ tay
    if neg_text:
        p_neg = cg.forward(img_t, text, neg_texts=[neg_text])
        res["NEG"], _ = count_with(p_neg, TAU)

    debug = dict(
        n_cand=len(cand_idx),
        n_clusters=int(len(set(sel["labels"].tolist()))) if len(cand_idx) else 0,
        quality={int(k): round(float(v), 3) for k, v in sel["quality"].items()},
        tau_otsu=round(tau_otsu, 3),
        time_s=round(time.time() - t0, 2),
    )
    vis = dict(b1_boxes=p1["boxes"][keep_b1], m1_boxes=p2_m1["boxes"][keep_m1],
               b2_ex=p1["boxes"][top], m1_ex=p1["boxes"][pos_q])
    return res, debug, vis


def draw(pil_image, vis, title_left, title_right, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    w, h = pil_image.size
    fig, axes = plt.subplots(1, 2, figsize=(14, 7 * h / w + 0.6))
    for ax, boxes, ex, title in [(axes[0], vis["b1_boxes"], vis["b2_ex"], title_left),
                                 (axes[1], vis["m1_boxes"], vis["m1_ex"], title_right)]:
        ax.imshow(pil_image)
        if len(boxes):
            ax.scatter(boxes[:, 0] * w, boxes[:, 1] * h, s=14, c="red")
        for cx, cy, bw, bh in ex:
            ax.add_patch(patches.Rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h), bw * w, bh * h,
                                           fill=False, edgecolor="yellow", linewidth=2))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def load_cases(args):
    """Trả list dict(image_path, image_id, text, gt_count, neg_text)."""
    if args.builtin:
        img_dir = countgd_root() / "img"
        return [dict(image_path=str(img_dir / f), image_id=f"{Path(f).stem}:{t}", text=t, gt_count=None, neg_text=n)
                for f, t, n in BUILTIN_CASES]

    from autoneg.datasets import fsc147
    samples = fsc147.load(args.split)
    samples = [s for s in samples if s["gt_count"] <= args.max_gt and Path(s["image_path"]).exists()]
    if not samples:
        raise SystemExit("Không tìm thấy ảnh FSC-147. Kiểm tra biến FSC147_ROOT (thư mục chứa images_384_VarV2).")
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(samples), size=min(args.fsc147, len(samples)), replace=False)
    return [dict(image_path=samples[i]["image_path"], image_id=samples[i]["image_id"], text=samples[i]["text"],
                 gt_count=samples[i]["gt_count"], neg_text=None) for i in sorted(pick)]


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--builtin", action="store_true", help="dùng ảnh mẫu có sẵn trong repo CountGD++")
    mode.add_argument("--fsc147", type=int, metavar="N", help="lấy ngẫu nhiên N ảnh FSC-147")
    ap.add_argument("--split", default="val")
    ap.add_argument("--max_gt", type=int, default=150, help="bỏ ảnh quá đông để chạy nhanh và dễ nhìn")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_vis", type=int, default=6)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    from PIL import Image
    from autoneg.model_io import load_countgdpp

    t0 = time.time()
    model, transform = load_countgdpp(ckpt=args.ckpt)
    cg = CountGD(model, transform)
    print(f"Nạp model xong sau {time.time() - t0:.1f}s")

    cases = load_cases(args)
    out_dir = results_dir() / "demo" / ("builtin" if args.builtin else f"fsc147_{args.split}_{len(cases)}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, vis_cache = [], []
    for k, c in enumerate(cases, 1):
        pil = Image.open(c["image_path"]).convert("RGB")
        res, debug, vis = run_one(cg, pil, c["text"], c["neg_text"])
        row = dict(image_id=c["image_id"], text=c["text"], gt_count=c["gt_count"], **res, **debug)
        rows.append(row)
        vis_cache.append((c, pil, res, vis))
        counts = "  ".join(f"{m}={v}" for m, v in res.items())
        print(f"[{k}/{len(cases)}] {c['image_id']:<28} {c['text']:<16} GT={c['gt_count']}  {counts}  ({debug['time_s']}s)")

    import pandas as pd
    df = pd.DataFrame(rows)
    df.drop(columns=["quality"]).to_csv(out_dir / "per_image.csv", index=False)
    (out_dir / "per_image.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in rows), encoding="utf-8")

    methods = [m for m in ["B1", "B2", "M1", "M1+M3", "NEG"] if m in df.columns]
    lines = []
    if df["gt_count"].notna().all():
        gt = df["gt_count"].to_numpy(float)
        lines.append(f"{'Phương pháp':<10}{'MAE':>8}{'RMSE':>8}{'NAE':>8}{'Bias':>8}{'Over%':>8}")
        for m in methods:
            s = metrics.summary(df[m].to_numpy(float), gt)
            lines.append(f"{m:<10}{s['MAE']:>8.2f}{s['RMSE']:>8.2f}{s['NAE']:>8.3f}{s['Bias']:>8.2f}{100 * s['Over']:>8.1f}")
        cmp = metrics.paired_bootstrap(df["M1"], df["B2"], gt, B=2000)
        lines.append(f"\nM1 - B2 (MAE): {cmp['diff']:+.2f}, CI95 [{cmp['lo']:+.2f}, {cmp['hi']:+.2f}]"
                     f" -> {'có ý nghĩa' if cmp['significant'] else 'chưa có ý nghĩa thống kê (mẫu nhỏ)'}")
        order = np.argsort(-np.abs(df["B1"].to_numpy(float) - gt))       # vẽ các ca B1 sai nhiều nhất
    else:
        lines.append(df[["image_id", "text"] + methods].to_string(index=False))
        order = np.arange(len(df))
    summary = "\n".join(lines)
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")

    for rank, i in enumerate(order[: args.n_vis], 1):
        c, pil, res, vis = vis_cache[i]
        gt_txt = f" | GT {c['gt_count']}" if c["gt_count"] is not None else ""
        name = f"vis_{rank:02d}_{str(c['image_id']).replace(':', '_').replace(' ', '_')}.jpg"
        draw(pil, vis, f"B1: {res['B1']} | B2: {res['B2']}{gt_txt}  (khung vàng: mẫu B2)",
             f"M1: {res['M1']} | M1+M3: {res['M1+M3']}{gt_txt}  (khung vàng: mẫu M1)", out_dir / name)
    print("Đã lưu kết quả vào", out_dir)


if __name__ == "__main__":
    main()

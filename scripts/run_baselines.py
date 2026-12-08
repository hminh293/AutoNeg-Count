"""[A - Minh] Chạy baseline B1 và B2 của CountGD++ trên toàn bộ FSC-147 val/test.  PLAN: P3.2.  Cần GPU.

  B1  CountGD++ chỉ dùng chữ, 1 lượt, đếm query có điểm > 0.23
  B2  B1 + pseudo-exemplar: 3 hộp điểm cao nhất (> 0.23) của lượt 1 làm mẫu, chạy lượt 2

Cách tính điểm theo đúng test_shanghai_tech.py của CountGD++:
  - chọn pseudo-exemplar theo điểm trên token tên lớp
  - đếm theo điểm lớn nhất trên mọi token
B2 ở đây KHÔNG dùng synthetic exemplar và adaptive crop như bảng trong paper CountGD++,
vì nhóm so sánh ở chế độ zero-shot thuần (chỉ có tên lớp). Ghi rõ điều này khi đưa số vào báo cáo.

Lượt 1 dùng chung cho B1 và B2. Khi bật --save_cache, ứng viên lượt 1 (top 50) được lưu thành .npz
để sau này thử M1/M3 mà không phải chạy lại lượt 1.

Chạy được tiếp nếu bị ngắt: mỗi ảnh xong được ghi ngay vào progress.jsonl, chạy lại lệnh cũ sẽ bỏ qua ảnh đã xong.
Muốn lưu thẳng vào Google Drive thì đặt RESULTS_DIR trỏ vào thư mục trên Drive.

Ví dụ:
  python scripts/run_baselines.py --split val --limit 20     # thử nhanh
  python scripts/run_baselines.py --split val
  python scripts/run_baselines.py --split test
Kết quả:
  results/fsc147_<split>/b1/per_image.csv
  results/fsc147_<split>/b2/per_image.csv
  results/fsc147_<split>/baselines_summary.txt
  results/cache/fsc147_<split>/<image_id>.npz   (nếu --save_cache)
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
sys.path.insert(0, str(REPO / "scripts"))

from autoneg import metrics                                    # noqa: E402
from autoneg.io import (add_shard_args, is_partial, load_progress, make_row, progress_file,  # noqa: E402
                        shard_select, write_per_image)
from autoneg.paths import results_dir                          # noqa: E402

TAU = 0.23
N_EXEMPLARS = 3
N_CACHE = 50


def load_done(progress_path: Path) -> dict:
    done = {}
    if progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["image_id"]] = r
    return done


def run_image(cg, pil_image, text):
    img_t = cg.load_image(pil_image)
    t0 = time.time()

    p1 = cg.forward(img_t, text)
    b1 = int((p1["all"] > TAU).sum())
    t_b1 = time.time() - t0

    order = np.argsort(-p1["cls"])
    ex_idx = [int(i) for i in order[:N_EXEMPLARS] if p1["cls"][i] > TAU]
    if ex_idx:
        p2 = cg.forward(img_t, text, cg.boxes_to_pixels(p1["boxes"][ex_idx], img_t))
        b2 = int((p2["all"] > TAU).sum())
    else:
        # không có hộp nào qua ngưỡng thì lượt 2 giống hệt lượt 1
        b2 = b1
    t_b2 = time.time() - t0

    top = order[:N_CACHE]
    cache = dict(
        topN_idx=top.astype(np.int16),
        boxes=p1["boxes"][top].astype(np.float32),          # cxcywh chuẩn hoá
        score_cls=p1["cls"][top].astype(np.float32),
        score_all=p1["all"][top].astype(np.float32),
        emb_query=p1["emb"][top].astype(np.float16),        # embedding query decoder, không phải RoI Align
        score_all_900=p1["all"].astype(np.float16),         # để thử ngưỡng M3 trên toàn bộ 900 query
        image_hw=np.array(img_t.shape[-2:], dtype=np.int32),
        ex_idx=np.array(ex_idx, dtype=np.int16),
    )
    return dict(b1=b1, b2=b2, t_b1=round(t_b1, 3), t_b2=round(t_b2, 3), n_ex=len(ex_idx)), cache


def summarize(rows, out_dir: Path) -> str:
    gt = np.array([r["gt_count"] for r in rows], float)
    lines = [f"Số ảnh: {len(rows)}",
             f"{'Phương pháp':<8}{'MAE':>9}{'RMSE':>9}{'NAE':>8}{'SRE':>8}{'Bias':>9}{'Over%':>8}{'s/ảnh':>8}"]
    for m in ("b1", "b2"):
        pred = np.array([r[m] for r in rows], float)
        s = metrics.summary(pred, gt)
        t = np.mean([r[f"t_{m}"] for r in rows])
        lines.append(f"{m.upper():<8}{s['MAE']:>9.2f}{s['RMSE']:>9.2f}{s['NAE']:>8.3f}{s['SRE']:>8.3f}"
                     f"{s['Bias']:>9.2f}{100 * s['Over']:>8.1f}{t:>8.2f}")
    mae_ci = metrics.bootstrap_ci(np.abs(np.array([r["b2"] for r in rows]) - gt), B=2000)
    lines.append(f"\nMAE B2, CI95: [{mae_ci[1]:.2f}, {mae_ci[2]:.2f}]")
    cmp = metrics.paired_bootstrap([r["b2"] for r in rows], [r["b1"] for r in rows], gt, B=2000)
    lines.append(f"B2 - B1 (MAE): {cmp['diff']:+.2f}, CI95 [{cmp['lo']:+.2f}, {cmp['hi']:+.2f}]"
                 f" -> {'có ý nghĩa' if cmp['significant'] else 'chưa có ý nghĩa'}")
    text = "\n".join(lines)
    (out_dir / "baselines_summary.txt").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ảnh đầu (để thử)")
    ap.add_argument("--save_cache", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ckpt", default=None)
    add_shard_args(ap)
    args = ap.parse_args()

    from PIL import Image
    from autoneg.datasets import fsc147
    from autoneg.model_io import load_countgdpp
    from demo_countgdpp import CountGD

    samples = fsc147.load(args.split)
    missing = [s for s in samples if not Path(s["image_path"]).exists()]
    if missing:
        raise SystemExit(f"Thiếu {len(missing)} ảnh, ví dụ {missing[0]['image_path']}. Kiểm tra FSC147_ROOT.")
    if args.limit:
        samples = samples[: args.limit]

    out_dir = results_dir() / f"fsc147_{args.split}"
    cache_dir = results_dir() / "cache" / f"fsc147_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
    progress_path = progress_file(out_dir, args)
    done = load_progress(out_dir)
    todo = [s for s in shard_select(samples, args) if s["image_id"] not in done]
    print(f"FSC-147 {args.split}: {len(samples)} ảnh, đã xong {len(samples) - len(todo)}, còn {len(todo)}")

    if todo:
        t0 = time.time()
        model, transform = load_countgdpp(ckpt=args.ckpt)
        cg = CountGD(model, transform)
        print(f"Nạp model xong sau {time.time() - t0:.1f}s")

        t_start = time.time()
        with open(progress_path, "a", encoding="utf-8") as fp:
            for k, s in enumerate(todo, 1):
                pil = Image.open(s["image_path"]).convert("RGB")
                res, cache = run_image(cg, pil, s["text"])
                row = dict(image_id=s["image_id"], text=s["text"], gt_count=s["gt_count"], **res)
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                fp.flush()
                done[s["image_id"]] = row
                if args.save_cache:
                    np.savez_compressed(cache_dir / f"{s['image_id']}.npz", **cache)
                if k % 20 == 0 or k == len(todo):
                    rate = (time.time() - t_start) / k
                    print(f"  {k}/{len(todo)}  {rate:.2f}s/ảnh  còn khoảng {rate * (len(todo) - k) / 60:.0f} phút"
                          f"  | {s['image_id']} {s['text']}: GT {s['gt_count']}, B1 {res['b1']}, B2 {res['b2']}")

    if is_partial(args):
        print(f"Xong phần {args.shard}/{args.num_shards}. Chạy lại không có --num_shards để gộp kết quả.")
        return
    rows = [done[s["image_id"]] for s in samples]
    for m in ("b1", "b2"):
        csv_rows = [make_row(r["image_id"], r["text"], r["gt_count"], r[m], n_cand=r["n_ex"],
                             time_s=r[f"t_{m}"]) for r in rows]
        write_per_image(csv_rows, out_dir / m / "per_image.csv")
    print("\n" + summarize(rows, out_dir))
    print("Đã lưu vào", out_dir)


if __name__ == "__main__":
    main()

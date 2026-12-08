"""[A - Minh] P5/P6: chạy M1 và M3 trên FSC-147, dùng cache lượt 1 của run_baselines.py.  Cần GPU cho lượt 2.

Các phương pháp ghi ra (mỗi cái một thư mục results/fsc147_<split>/<tên>/per_image.csv):
  b1_m3   B1 + M3: ngưỡng Otsu trên điểm lượt 1                  (chỉ cần CPU, đọc cache)
  m1      M1: lượt 1 -> gom cụm -> mẫu dương trong cụm tốt nhất -> lượt 2, ngưỡng 0.23
  m1_m3   M1 + M3: như M1 nhưng ngưỡng Otsu trên điểm lượt 2
  b2_m3   B2 + M3: lượt 2 với mẫu top-3 của B2, ngưỡng Otsu     (chỉ khi có --with_b2)

Điểm lượt 2 (900 query) được lưu vào cache2 để sau này thử ngưỡng khác trên CPU, không cần GPU.
Nếu M1 chọn đúng 3 hộp giống B2 thì lượt 2 giống hệt B2; cột same_as_b2 cho biết M1 đổi mẫu ở bao nhiêu ảnh.

Cấu hình M1 mặc định lấy từ configs/base.yaml (cpe): spectral, score_size, alpha 0.5, m 3, N 30, tau_low 0.15.
Đổi cấu hình để làm ablation, mỗi cấu hình tự có tên thư mục riêng:
  python scripts/run_m1_m3.py --split val --alpha 1.0
  python scripts/run_m1_m3.py --split val --criterion size_only      (đối chứng kiểu CountZES)
  python scripts/run_m1_m3.py --split val --cluster kmeans_cos

Chạy tiếp được khi bị ngắt (progress.jsonl, giống run_baselines.py).

Ví dụ:
  python scripts/run_m1_m3.py --split val --limit 20
  python scripts/run_m1_m3.py --split val --with_b2
  python scripts/run_m1_m3.py --split test --with_b2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

# spectral clustering hay cảnh báo "Graph is not fully connected" khi có cụm tách hẳn, không ảnh hưởng kết quả
warnings.filterwarnings("ignore", message="Graph is not fully connected")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from autoneg import metrics                                    # noqa: E402
from autoneg.config import Cfg                                 # noqa: E402
from autoneg.cpe import select_positive                        # noqa: E402
from autoneg.io import (add_shard_args, is_partial, load_progress, make_row, progress_file,  # noqa: E402
                        read_per_image, shard_select, write_per_image)
from autoneg.paths import results_dir                          # noqa: E402
from autoneg.threshold import otsu                             # noqa: E402

TAU = 0.23


def m1_config(args) -> Cfg:
    return Cfg(N=args.N, m=3, alpha=args.alpha, cluster=args.cluster,
               criterion=args.criterion, exemplar_mode="topm", tau_low=args.tau_low)


def m1_tag(cfg: Cfg) -> str:
    """Tên thư mục cho cấu hình M1; cấu hình mặc định giữ tên gọn 'm1'."""
    default = (cfg.cluster == "spectral" and cfg.criterion == "score_size" and cfg.alpha == 0.5
               and cfg.N == 30 and cfg.tau_low == 0.15)
    if default:
        return "m1"
    return f"m1_{cfg.cluster}_{cfg.criterion}_a{cfg.alpha:g}_n{cfg.N}_t{cfg.tau_low:g}"


def select_from_cache(cache, cfg: Cfg):
    """M1 trên cache lượt 1. Trả (query_ids của mẫu dương, thông tin debug)."""
    scores = cache["score_cls"].astype(float)          # đã sắp giảm dần
    keep = [i for i in range(min(cfg.N, len(scores))) if scores[i] > cfg.tau_low]
    cands = dict(boxes_xyxy=cache["boxes"][keep], scores=scores[keep],
                 emb=cache["emb_query"][keep].astype(np.float32))
    sel = select_positive(cands, cfg)
    pos = [int(cache["topN_idx"][keep[i]]) for i in sel["pos_idx"]]
    info = dict(n_cand=len(keep), n_clusters=int(len(set(np.asarray(sel["labels"]).tolist()))) if keep else 0,
                quality={int(k): round(float(v), 3) for k, v in sel["quality"].items()})
    return pos, [keep[i] for i in sel["pos_idx"]], info


def count(scores, tau):
    return int((np.asarray(scores) > tau).sum())


def load_done(p: Path) -> dict:
    done = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["image_id"]] = r
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--with_b2", action="store_true", help="chạy thêm lượt 2 của B2 để có B2+M3")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--criterion", default="score_size", choices=["score_size", "size_only"])
    ap.add_argument("--cluster", default="spectral", choices=["spectral", "kmeans_cos", "none"])
    ap.add_argument("--N", type=int, default=30)
    ap.add_argument("--tau_low", type=float, default=0.15)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--cache_root", default=None, help="thư mục chứa cache/ lượt 1 (mặc định RESULTS_DIR)")
    add_shard_args(ap)
    args = ap.parse_args()

    from autoneg.datasets import fsc147

    cfg = m1_config(args)
    tag = m1_tag(cfg)
    base = results_dir() / f"fsc147_{args.split}"
    cache_root = Path(args.cache_root) if args.cache_root else results_dir()
    cache_dir = cache_root / "cache" / f"fsc147_{args.split}"
    cache2_dir = results_dir() / "cache2" / f"fsc147_{args.split}"
    work = base / f"_{tag}"
    work.mkdir(parents=True, exist_ok=True)
    (cache2_dir / tag).mkdir(parents=True, exist_ok=True)
    if args.with_b2:
        (cache2_dir / "b2").mkdir(parents=True, exist_ok=True)

    samples = fsc147.load(args.split)
    if args.limit:
        samples = samples[: args.limit]
    no_cache = [s for s in shard_select(samples, args) if not (cache_dir / f"{s['image_id']}.npz").exists()]
    if no_cache:
        raise SystemExit(f"{len(no_cache)} ảnh chưa có cache lượt 1 trong {cache_dir}. "
                         f"Chạy run_baselines.py --split {args.split} trước.")

    progress = progress_file(work, args)
    done = load_progress(work)
    todo = [s for s in shard_select(samples, args)
            if s["image_id"] not in done or (args.with_b2 and "b2_m3" not in done[s["image_id"]])]
    print(f"{tag} trên FSC-147 {args.split}: {len(samples)} ảnh, còn {len(todo)}. Cấu hình: {dict(cfg)}")

    if todo:
        from PIL import Image
        from autoneg.model_io import load_countgdpp
        from demo_countgdpp import CountGD

        t0 = time.time()
        model, transform = load_countgdpp(ckpt=args.ckpt)
        cg = CountGD(model, transform)
        print(f"Nạp model xong sau {time.time() - t0:.1f}s")

        t_start = time.time()
        with open(progress, "a", encoding="utf-8") as fp:
            for k, s in enumerate(todo, 1):
                iid = s["image_id"]
                cache = dict(np.load(cache_dir / f"{iid}.npz"))
                t_img = time.time()
                row = dict(done.get(iid, {}), image_id=iid, text=s["text"], gt_count=s["gt_count"])

                # B1 + M3: chỉ cần điểm lượt 1 đã lưu
                s1 = cache["score_all_900"].astype(float)
                row["b1_m3"] = count(s1, otsu(s1))

                img_t = None
                if "m1" not in row:
                    pos_q, pos_rank, info = select_from_cache(cache, cfg)
                    b2_q = sorted(int(q) for q in cache["ex_idx"])
                    row["same_as_b2"] = sorted(pos_q) == b2_q
                    img_t = cg.load_image(Image.open(s["image_path"]).convert("RGB"))
                    if pos_rank:
                        ex = cg.boxes_to_pixels(cache["boxes"][pos_rank], img_t)
                        s2 = cg.forward(img_t, s["text"], ex)["all"]
                    else:
                        s2 = s1
                    tau2 = otsu(s2)
                    row.update(m1=count(s2, TAU), m1_m3=count(s2, tau2), tau_m1=round(tau2, 3), **info)
                    np.savez_compressed(cache2_dir / tag / f"{iid}.npz", score_all_900=s2.astype(np.float16),
                                        pos_query=np.array(pos_q, dtype=np.int16))

                if args.with_b2 and "b2_m3" not in row:
                    if img_t is None:
                        img_t = cg.load_image(Image.open(s["image_path"]).convert("RGB"))
                    ex_q = [int(q) for q in cache["ex_idx"]]
                    rank = [int(np.where(cache["topN_idx"] == q)[0][0]) for q in ex_q]
                    if rank:
                        s2b = cg.forward(img_t, s["text"], cg.boxes_to_pixels(cache["boxes"][rank], img_t))["all"]
                    else:
                        s2b = s1
                    row["b2_check"] = count(s2b, TAU)      # phải bằng B2 đã chạy
                    row["b2_m3"] = count(s2b, otsu(s2b))
                    np.savez_compressed(cache2_dir / "b2" / f"{iid}.npz", score_all_900=s2b.astype(np.float16))

                row["time_s"] = round(time.time() - t_img, 3)
                fp.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                fp.flush()
                done[iid] = row
                if k % 20 == 0 or k == len(todo):
                    rate = (time.time() - t_start) / k
                    print(f"  {k}/{len(todo)}  {rate:.2f}s/ảnh  còn khoảng {rate * (len(todo) - k) / 60:.0f} phút"
                          f"  | {iid} {s['text']}: GT {s['gt_count']}, M1 {row['m1']}, M1+M3 {row['m1_m3']}", flush=True)

    if is_partial(args):
        print(f"Xong phần {args.shard}/{args.num_shards}. Chạy lại không có --num_shards để gộp kết quả.")
        return
    rows = [done[s["image_id"]] for s in samples]
    outputs = {tag: "m1", f"{tag}_m3": "m1_m3", "b1_m3": "b1_m3"}
    if args.with_b2:
        outputs["b2_m3"] = "b2_m3"
    for folder, key in outputs.items():
        csv_rows = [make_row(r["image_id"], r["text"], r["gt_count"], r[key], n_cand=r.get("n_cand", 0),
                             time_s=r.get("time_s", 0)) for r in rows]
        write_per_image(csv_rows, base / folder / "per_image.csv")

    gt = np.array([r["gt_count"] for r in rows], float)
    lines = [f"{tag} trên FSC-147 {args.split}: {len(rows)} ảnh",
             f"M1 đổi mẫu so với B2 ở {100 * np.mean([not r['same_as_b2'] for r in rows]):.1f}% ảnh", ""]
    for folder, key in outputs.items():
        s = metrics.summary(np.array([r[key] for r in rows], float), gt)
        lines.append(f"{folder:<28} MAE {s['MAE']:7.2f}  RMSE {s['RMSE']:7.2f}  Bias {s['Bias']:+7.2f}"
                     f"  Đếm dư {100 * s['Over']:5.1f}%")
    b2_csv = base / "b2" / "per_image.csv"
    if args.with_b2 and b2_csv.exists():
        # lượt 2 của B2 chạy lại phải cho đúng số đã có; lệch nhiều nghĩa là cache hoặc code có vấn đề
        from autoneg.io import read_per_image
        ref = {r["image_id"]: r["pred_count"] for r in read_per_image(b2_csv)}
        diff = [abs(r["b2_check"] - ref[r["image_id"]]) for r in rows if r["image_id"] in ref]
        lines.append(f"\nKiểm tra B2 chạy lại: khớp {100 * np.mean([d == 0 for d in diff]):.1f}% ảnh, "
                     f"lệch trung bình {np.mean(diff):.2f}")
    text = "\n".join(lines)
    (base / f"summary_{tag}.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()

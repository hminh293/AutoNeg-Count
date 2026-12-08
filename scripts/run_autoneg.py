"""[AB] Chạy AutoNeg-Count đầy đủ (M1 + M2, có và không có M3) trên FSC-147, dùng cache lượt 1.  Cần GPU.

Các phương pháp ghi ra results/fsc147_<split>/<tên>/per_image.csv:
  m1m2      M1 + M2: mẫu dương từ cụm tốt nhất, cụm bị loại làm lớp âm, ngưỡng 0.23
  m1m2_m3   M1 + M2 + M3: như trên, ngưỡng Otsu. Đây là AutoNeg-Count đầy đủ.

Ảnh nào M2 không tìm được lớp âm thì lượt 2 giống hệt M1, nên script lấy lại điểm đã lưu trong
cache2/fsc147_<split>/m1 (nếu đã chạy run_m1_m3.py) thay vì chạy lại model.
Đếm khi có lớp âm: điểm dương > ngưỡng và điểm dương > điểm âm (giống app.py của CountGD++).

Mỗi cấu hình ghi thêm <tên>_m3_gate: như <tên>_m3 nhưng có cổng an toàn (lớp âm loại quá --gate_rmax số hộp
qua ngưỡng thì quay về số đếm của M1+M3). Bảng quét gate_rmax in trong summary (không tốn thêm lượt chạy model).

  --neg_text clip                         M4: CLIP đặt tên lớp âm và bỏ lớp âm giống lớp dương (cần GPU)
  --neg_text confuser_llm                 tên vật dễ nhầm soạn sẵn trong configs/confusers.json

Ablation phía M2 (mỗi cấu hình một thư mục riêng):
  --no_cpe              mẫu dương top-3 như B2, chỉ thêm M2    -> b2m2
  --K_neg 1 / --delta 0.2 / --neg_score_min 0.3 / --m_neg 3
  --neg_text placeholder                  lớp âm có chữ "object"
  --neg_text oracle                       tên lớp gây nhầm thật (chỉ có ở bộ có nhãn, làm cận trên)

Chạy tiếp được khi bị ngắt (progress.jsonl).
  python scripts/run_autoneg.py --split val --limit 20
  python scripts/run_autoneg.py --split val
  python scripts/run_autoneg.py --split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from autoneg import metrics                                    # noqa: E402
from autoneg.candidates import candidates_from_cache           # noqa: E402
from autoneg.countgd import cxcywh_to_xyxy                     # noqa: E402
from autoneg.forward_utils import gate_count, removal_ratio, two_stage_keep  # noqa: E402
from autoneg.io import (add_shard_args, is_partial, load_progress, make_row, progress_file,  # noqa: E402
                        shard_select, write_per_image)
from autoneg.paths import results_dir                          # noqa: E402
from autoneg.predict import pipeline_config, select_pos_and_negs  # noqa: E402
from autoneg.threshold import otsu                             # noqa: E402

TAU = 0.23
DEFAULT_ANM = dict(K_neg=2, m_neg=2, min_cluster=2, neg_score_min=0.20, delta=0.30, neg_text="empty")
GATE_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)


def make_cfg(args):
    anm = dict(K_neg=args.K_neg, m_neg=args.m_neg, min_cluster=args.min_cluster,
               neg_score_min=args.neg_score_min, delta=args.delta, neg_text=args.neg_text)
    cfg = pipeline_config(cpe=not args.no_cpe, anm=True, ast=False)
    cfg["anm"].update(anm)
    return cfg, anm


def make_tag(args, anm) -> str:
    tag = "b2m2" if args.no_cpe else "m1m2"
    diff = [f"{k}{v:g}" if isinstance(v, (int, float)) else f"{k}_{v}" for k, v in anm.items() if DEFAULT_ANM[k] != v]
    return tag + ("_" + "_".join(diff) if diff else "")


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
    ap.add_argument("--no_cpe", action="store_true", help="mẫu dương top-3 như B2 (ablation chỉ có M2)")
    ap.add_argument("--K_neg", type=int, default=2)
    ap.add_argument("--m_neg", type=int, default=2)
    ap.add_argument("--min_cluster", type=int, default=2)
    ap.add_argument("--neg_score_min", type=float, default=0.20)
    ap.add_argument("--delta", type=float, default=0.30)
    ap.add_argument("--neg_text", default="empty", choices=["empty", "placeholder", "confuser_llm", "oracle", "clip"])
    ap.add_argument("--gate_rmax", type=float, default=0.5, help="cổng an toàn: tỉ lệ hộp bị loại tối đa")
    ap.add_argument("--no_veto", action="store_true", help="M4 không bỏ lớp âm mà CLIP cho là giống lớp dương")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--cache_root", default=None, help="thư mục chứa cache/ lượt 1 (mặc định RESULTS_DIR)")
    add_shard_args(ap)
    args = ap.parse_args()

    from autoneg.datasets import fsc147

    cfg, anm = make_cfg(args)
    tag = make_tag(args, anm) + ("_noveto" if args.no_veto else "")
    if args.neg_text == "clip":
        cfg["anm"]["neg_text"] = "empty"          # tên do M4 gán sau, M2 để rỗng
    base = results_dir() / f"fsc147_{args.split}"
    cache_root = Path(args.cache_root) if args.cache_root else results_dir()
    cache_dir = cache_root / "cache" / f"fsc147_{args.split}"
    m1_cache2 = cache_root / "cache2" / f"fsc147_{args.split}" / ("b2" if args.no_cpe else "m1")
    my_cache2 = results_dir() / "cache2" / f"fsc147_{args.split}" / tag
    my_cache2.mkdir(parents=True, exist_ok=True)
    work = base / f"_{tag}"
    work.mkdir(parents=True, exist_ok=True)

    confusers = {}
    if args.neg_text == "confuser_llm":
        confusers = json.loads((REPO / "configs" / "confusers.json").read_text(encoding="utf-8"))

    samples = fsc147.load(args.split)
    if args.limit:
        samples = samples[: args.limit]
    no_cache = [s for s in shard_select(samples, args) if not (cache_dir / f"{s['image_id']}.npz").exists()]
    if no_cache:
        raise SystemExit(f"{len(no_cache)} ảnh chưa có cache lượt 1 trong {cache_dir}. "
                         f"Chạy run_baselines.py --split {args.split} trước.")

    progress = progress_file(work, args)
    done = load_progress(work)
    todo = [s for s in shard_select(samples, args) if s["image_id"] not in done]
    print(f"{tag} trên FSC-147 {args.split}: {len(samples)} ảnh, còn {len(todo)}. M2: {anm}")

    cg = None
    namer = None
    t_start = time.time()
    n_forward = 0
    with open(progress, "a", encoding="utf-8") as fp:
        for k, s in enumerate(todo, 1):
            iid = s["image_id"]
            t_img = time.time()
            cache = dict(np.load(cache_dir / f"{iid}.npz"))
            cands = candidates_from_cache(cache, cfg["pass1"]["tau_low"], cfg["pass1"]["N"])
            distractors = s.get("distractor_texts") or []
            sel, negs = select_pos_and_negs(cands, cfg, s["text"],
                                            confusers=distractors if args.neg_text == "oracle" else confusers)
            pos_rank = [int(cands["rank"][i]) for i in sel["pos_idx"]]
            n_mined = len(negs)
            if args.neg_text == "clip" and negs:
                from PIL import Image

                from autoneg.naming import ClipNamer, name_negatives
                if namer is None:
                    local = Path(os.environ.get("CKPT_DIR", "checkpoints")) / "clip-vit-base-patch16"
                    namer = ClipNamer(local if local.exists() else None)
                pil = Image.open(s["image_path"]).convert("RGB")
                boxes_norm = cxcywh_to_xyxy(cache["boxes"][cands["rank"]], (1, 1))
                negs = name_negatives(negs, namer, pil, boxes_norm, s["text"], veto=not args.no_veto)

            row = dict(image_id=iid, text=s["text"], gt_count=s["gt_count"], n_cand=len(cands["scores"]),
                       n_neg=len(negs), n_vetoed=n_mined - len(negs), neg_text=[n["text"] for n in negs],
                       neg_dist=[n["dist"] for n in negs], neg_score=[n["score"] for n in negs])

            reuse = m1_cache2 / f"{iid}.npz"
            if not negs and reuse.exists():
                s2 = np.load(reuse)["score_all_900"].astype(float)
                pos2, neg2 = s2, None
            elif not negs and not pos_rank:
                pos2, neg2 = cache["score_all_900"].astype(float), None
            else:
                if cg is None:
                    from autoneg.countgd import CountGD
                    from autoneg.model_io import load_countgdpp
                    t0 = time.time()
                    model, transform = load_countgdpp(ckpt=args.ckpt)
                    cg = CountGD(model, transform)
                    print(f"Nạp model xong sau {time.time() - t0:.1f}s")
                from PIL import Image
                img_t = cg.load_image(Image.open(s["image_path"]).convert("RGB"))
                to_px = lambda ranks: cg.boxes_to_pixels(cache["boxes"][ranks], img_t)  # noqa: E731
                neg_classes = [dict(text=n["text"], boxes=to_px([int(cands["rank"][i]) for i in n["idx"]]))
                               for n in negs]
                out = cg.forward(img_t, s["text"], to_px(pos_rank) if pos_rank else None, neg_classes=neg_classes)
                n_forward += 1
                if negs:
                    pos2, neg2 = out["pos"].astype(float), out["neg"].astype(float)
                else:
                    pos2, neg2 = out["all"].astype(float), None
                np.savez_compressed(my_cache2 / f"{iid}.npz", pos=pos2.astype(np.float16),
                                    neg=(neg2 if neg2 is not None else np.zeros(0)).astype(np.float16))

            tau2 = otsu(pos2)
            keep_fixed = two_stage_keep(pos2, neg2, TAU)
            # số đếm M1+M3 để cổng an toàn quay về khi lớp âm loại quá nhiều
            m1_m3 = None
            if neg2 is not None:
                fb = np.load(reuse)["score_all_900"].astype(float) if reuse.exists() else cache["score_all_900"].astype(float)
                m1_m3 = int((fb > otsu(fb)).sum())
            row.update(m=int(keep_fixed.sum()), m_m3=int(two_stage_keep(pos2, neg2, tau2).sum()),
                       tau_m3=round(float(tau2), 3), m1_m3_fallback=m1_m3,
                       removed_ratio_m3=round(removal_ratio(pos2, neg2, tau2), 4),
                       removed=int(((pos2 > TAU) & ~keep_fixed).sum()) if neg2 is not None else 0,
                       time_s=round(time.time() - t_img, 3))
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            fp.flush()
            done[iid] = row
            if k % 20 == 0 or k == len(todo):
                rate = (time.time() - t_start) / k
                print(f"  {k}/{len(todo)}  {rate:.2f}s/ảnh  còn khoảng {rate * (len(todo) - k) / 60:.0f} phút"
                      f"  | {iid} {s['text']}: GT {s['gt_count']}, {tag} {row['m']}, +M3 {row['m_m3']},"
                      f" lớp âm {row['n_neg']}", flush=True)

    if is_partial(args):
        print(f"Xong phần {args.shard}/{args.num_shards}. Chạy lại không có --num_shards để gộp kết quả.")
        return
    rows = [done[s["image_id"]] for s in samples]

    def gated(r, r_max):
        if r.get("m1_m3_fallback") is None or r["removed_ratio_m3"] <= r_max:
            return r["m_m3"]
        return r["m1_m3_fallback"]

    for r in rows:
        r["m_m3_gate"] = gated(r, args.gate_rmax)
    outputs = {tag: "m", f"{tag}_m3": "m_m3", f"{tag}_m3_gate": "m_m3_gate"}
    for folder, key in outputs.items():
        csv_rows = [make_row(r["image_id"], r["text"], r["gt_count"], r[key], n_cand=r["n_cand"],
                             time_s=r["time_s"], n_neg=r["n_neg"], removed=r["removed"]) for r in rows]
        write_per_image(csv_rows, base / folder / "per_image.csv")

    gt = np.array([r["gt_count"] for r in rows], float)
    has_neg = np.array([r["n_neg"] > 0 for r in rows])
    lines = [f"{tag} trên FSC-147 {args.split}: {len(rows)} ảnh",
             f"M2 tìm được lớp âm ở {100 * has_neg.mean():.1f}% ảnh, trung bình {np.mean([r['n_neg'] for r in rows]):.2f}"
             f" lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình"
             f" {np.mean([r['removed'] for r in rows if r['n_neg']]):.1f} hộp"
             if has_neg.any() else "M2 không tìm được lớp âm ở ảnh nào", ""]
    for folder, key in outputs.items():
        pred = np.array([r[key] for r in rows], float)
        s = metrics.summary(pred, gt)
        lines.append(f"{folder:<24} MAE {s['MAE']:7.2f}  RMSE {s['RMSE']:7.2f}  Bias {s['Bias']:+7.2f}"
                     f"  Đếm dư {100 * s['Over']:5.1f}%")
        if has_neg.any():
            s_n = metrics.summary(pred[has_neg], gt[has_neg])
            lines.append(f"{'':<24} riêng {int(has_neg.sum())} ảnh có lớp âm: MAE {s_n['MAE']:.2f}, Bias {s_n['Bias']:+.2f}")
    lines += ["", f"Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của {tag}_m3 có cổng:"]
    for r_max in GATE_GRID:
        pred = np.array([gated(r, r_max) for r in rows], float)
        n_off = sum(1 for r in rows if r.get("m1_m3_fallback") is not None and r["removed_ratio_m3"] > r_max)
        lines.append(f"  r_max {r_max:.1f}: MAE {metrics.mae(pred, gt):.2f}, tắt lớp âm ở {n_off} ảnh")
    if args.neg_text == "clip":
        vet = sum(r.get("n_vetoed", 0) for r in rows)
        lines.append(f"M4 bỏ {vet} lớp âm vì CLIP cho là giống lớp cần đếm")
    text = "\n".join(lines)
    (base / f"summary_{tag}.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    if n_forward:
        print(f"Đã chạy model {n_forward}/{len(todo)} ảnh, các ảnh còn lại dùng lại điểm của M1.")


if __name__ == "__main__":
    main()

"""[AB] Đánh giá AutoNeg-Count trên các bộ ngoài FSC-147.  Cần GPU.

Bộ dữ liệu:
  pairtally          681 ảnh, mỗi ảnh 2 loại vật giống nhau (1362 mẫu) - đúng bài toán đếm nhầm
  bloodcell          tế bào máu, hồng cầu / bạch cầu (197 mẫu)
  omnicount_fruits   OmniCount trái cây, 8 loại quả (1226 mẫu)
  shanghaitech_a/b   đám đông, một lớp "human" (182 / 316 ảnh)
  carpk              bãi xe, một lớp "car" (459 ảnh)

Mỗi mẫu đếm bằng:
  b1            CountGD++ chỉ chữ
  b2            + pseudo-exemplar top-3 (cách gốc của CountGD++)
  m1, m1_m3     mẫu dương từ cụm tốt nhất, ngưỡng 0.23 / Otsu
  m1m2, m1m2_m3 M1 + M2 (mẫu âm tự động, chữ rỗng)
  m4_m3         M1 + M2 + M4 (CLIP đặt tên lớp âm, bỏ lớp âm giống lớp dương) + M3
  full          m4_m3 + cổng an toàn: AutoNeg-Count đầy đủ
  neg_tay       B2 + tên các lớp khác cho sẵn làm chữ âm. Biết trước trong ảnh có gì, chỉ để tham chiếu.

Ngoài MAE còn đo "đếm nhầm": số dự đoán rơi vào vật của lớp khác. Bộ có hộp nhãn (tế bào máu, OmniCount):
tâm hộp dự đoán nằm trong hộp lớp khác mà không nằm trong hộp lớp cần đếm. Bộ chỉ có điểm (PairTally):
điểm nhãn gần tâm hộp dự đoán nhất thuộc lớp khác. Bộ một lớp không có cột này.

Chạy chia phần: --shard i --num_shards k trên nhiều máy, sau đó chạy lại không có --num_shards để gộp.
  python scripts/run_dataset.py --dataset pairtally --limit 5
  python scripts/run_dataset.py --dataset pairtally --shard 0 --num_shards 4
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

from autoneg import metrics                                      # noqa: E402
from autoneg.countgd import cxcywh_to_xyxy                       # noqa: E402
from autoneg.datasets import get_dataset                         # noqa: E402
from autoneg.forward_utils import gate_count, two_stage_keep     # noqa: E402
from autoneg.io import (add_shard_args, is_partial, load_progress, make_row, progress_file,  # noqa: E402
                        shard_select, write_per_image)
from autoneg.paths import results_dir                            # noqa: E402
from autoneg.predict import make_candidates, pipeline_config, select_pos_and_negs  # noqa: E402
from autoneg.threshold import m3_gate, otsu                      # noqa: E402

METHODS = [("b1", "B1 chỉ chữ"), ("b2", "B2 + pseudo-exemplar"), ("m1", "M1"), ("m1_m3", "M1 + M3"),
           ("m1m2", "M1 + M2"), ("m1m2_m3", "M1 + M2 + M3"), ("m4_m3", "M1 + M2 + M4 + M3"),
           ("full", "AutoNeg-Count đầy đủ (M1-M4 + cổng an toàn)"),
           ("neg_tay", "B2 + tên lớp âm cho sẵn (tham chiếu)")]
# tính từ số đếm đã có, không chạy model: cổng M3 (cắt quá 30% số đếm M1 thì dùng M1)
DERIVED = [("m1_m3safe", "M1 + M3 + cổng M3", "m1_m3"),
           ("full_m3safe", "AutoNeg-Count đầy đủ + cổng M3", "full")]
ALL_METHODS = METHODS[:4] + [DERIVED[0][:2]] + METHODS[4:8] + [DERIVED[1][:2]] + METHODS[8:]


def add_derived(r: dict) -> dict:
    for key, _, src in DERIVED:
        r[key] = int(m3_gate(r["m1"], r[src]))
        r[key + "_conf"] = r.get(("m1" if r[key] == r["m1"] else src) + "_conf")
    return r
TAU = 0.23
GATE_RMAX = 0.5


# ---------------------------------------------------------------- đo đếm nhầm

def centers_in(points, boxes) -> np.ndarray:
    p = np.asarray(points, float).reshape(-1, 2)
    b = np.asarray(boxes, float).reshape(-1, 4)
    if not len(p) or not len(b):
        return np.zeros(len(p), bool)
    x, y = p[:, None, 0], p[:, None, 1]
    return ((x >= b[:, 0]) & (x <= b[:, 2]) & (y >= b[:, 1]) & (y <= b[:, 3])).any(axis=1)


def count_confused(pred_cxcywh, sample, wh=None):
    """Số dự đoán rơi vào vật của lớp khác. pred chuẩn hoá 0..1. Trả None nếu bộ dữ liệu không có nhãn lớp khác."""
    meta = sample["meta"]
    pts = np.asarray(pred_cxcywh, float).reshape(-1, 4)[:, :2]
    if "distractor_boxes" in meta:
        w, h = meta["width"], meta["height"]

        def to_xyxy(xywh):
            b = np.asarray(xywh, float).reshape(-1, 4).copy()
            b[:, 2:] += b[:, :2]
            return b / [w, h, w, h]

        wrong = centers_in(pts, to_xyxy(meta["distractor_boxes"]))
        right = centers_in(pts, to_xyxy(sample["gt_boxes"]))
        return int((wrong & ~right).sum())
    if "distractor_points" in meta and wh is not None and len(pts):
        own = np.asarray(sample["gt_points"], float).reshape(-1, 2)
        other = np.asarray(meta["distractor_points"], float).reshape(-1, 2)
        if not len(other):
            return 0
        allp = np.concatenate([own, other]) / np.asarray(wh, float)
        is_other = np.r_[np.zeros(len(own), bool), np.ones(len(other), bool)]
        d = ((pts[:, None, :] - allp[None]) ** 2).sum(-1)
        return int(is_other[d.argmin(axis=1)].sum())
    return None


# ---------------------------------------------------------------- một mẫu

def run_sample(engine, img_t, sample, pil=None, namer=None) -> tuple:
    """Trả ({phương pháp: hộp cxcywh được đếm}, thông tin phụ)."""
    text = sample["text"]
    cfg = pipeline_config(cpe=True, anm=True, ast=False)
    p1 = engine.forward(img_t, text)
    out = {"b1": p1["boxes"][p1["all"] > TAU]}

    order = np.argsort(-p1["cls"])
    q = [int(i) for i in order[:3] if p1["cls"][i] > TAU]
    ex = engine.boxes_to_pixels(p1["boxes"][q], img_t) if q else None
    p2 = engine.forward(img_t, text, ex) if q else p1
    out["b2"] = p2["boxes"][p2["all"] > TAU]
    if sample["distractor_texts"]:
        pn = engine.forward(img_t, text, ex, neg_texts=sample["distractor_texts"])
        out["neg_tay"] = pn["boxes"][two_stage_keep(pn["pos"], pn["neg"], TAU)]
    else:
        out["neg_tay"] = out["b2"]

    cands = make_candidates(p1, img_t.shape[-2:], cfg["pass1"]["tau_low"], cfg["pass1"]["N"])
    sel, negs = select_pos_and_negs(cands, cfg, text)
    pos_boxes = cands["boxes_xyxy"][list(sel["pos_idx"])]
    pm = engine.forward(img_t, text, pos_boxes) if len(pos_boxes) else p1
    t_m1 = otsu(pm["all"])
    out["m1"] = pm["boxes"][pm["all"] > TAU]
    out["m1_m3"] = pm["boxes"][pm["all"] > t_m1]

    def with_negs(neg_list):
        if not neg_list:
            return pm, None
        nc = [dict(text=n["text"], boxes=cands["boxes_xyxy"][n["idx"]]) for n in neg_list]
        o = engine.forward(img_t, text, pos_boxes, neg_classes=nc)
        return o, o["neg"]

    pe, ne = with_negs(negs)
    score_e = pe["pos"] if ne is not None else pe["all"]
    out["m1m2"] = pe["boxes"][two_stage_keep(score_e, ne, TAU)]
    out["m1m2_m3"] = pe["boxes"][two_stage_keep(score_e, ne, otsu(score_e))]

    info = dict(n_neg=len(negs), n_vetoed=0, neg_text=[])
    negs4 = negs
    if namer is not None and negs and pil is not None:
        from autoneg.naming import name_negatives
        hw = np.array(img_t.shape[-2:], float)
        boxes_norm = cands["boxes_xyxy"] / np.array([hw[1], hw[0], hw[1], hw[0]])
        negs4 = name_negatives(negs, namer, pil, boxes_norm, text, veto=True)
        info.update(n_vetoed=len(negs) - len(negs4), neg_text=[n["text"] for n in negs4])
    if negs4 is negs:
        p4, n4 = pe, ne
    else:
        p4, n4 = with_negs(negs4)
    score4 = p4["pos"] if n4 is not None else p4["all"]
    t4 = otsu(score4)
    out["m4_m3"] = p4["boxes"][two_stage_keep(score4, n4, t4)]

    # cổng an toàn: lớp âm loại quá nhiều hộp thì quay về M1 + M3
    _, used = gate_count(score4, n4, t4, len(out["m1_m3"]), GATE_RMAX)
    out["full"] = out["m4_m3"] if used or n4 is None else out["m1_m3"]
    info["gate_off"] = bool(n4 is not None and not used)
    return out, info


# ---------------------------------------------------------------- ảnh minh hoạ, bảng

def draw_pair(sample, boxes_b2, boxes_ours, path: Path, neg_text=None):
    from PIL import Image, ImageDraw

    img = Image.open(sample["image_path"]).convert("RGB")
    img.thumbnail((640, 640))
    canvas = Image.new("RGB", (img.width * 2 + 12, img.height + 24), "white")
    for k, (name, boxes) in enumerate((("B2", boxes_b2), ("AutoNeg-Count", boxes_ours))):
        im = img.copy()
        d = ImageDraw.Draw(im)
        for x0, y0, x1, y1 in cxcywh_to_xyxy(np.asarray(boxes).reshape(-1, 4), (im.height, im.width)):
            d.rectangle([x0, y0, x1, y1], outline=(255, 210, 0), width=2)
        canvas.paste(im, (k * (img.width + 12), 24))
        label = f"{name}: {len(boxes)} (GT {sample['gt_count']}) {sample['text']}"
        if k == 1 and neg_text:
            label += f" | lớp âm: {', '.join(t for t in neg_text if t)}"
        ImageDraw.Draw(canvas).text((k * (img.width + 12) + 4, 6), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def summarize(rows, name) -> str:
    gt = np.array([r["gt_count"] for r in rows], float)
    has_conf = all(r.get("b1_conf") is not None for r in rows)
    has_dist = any(r.get("has_distractor") for r in rows)
    head = "| Phương pháp | MAE | RMSE | NAE | Bias |" + (" Đếm nhầm/mẫu |" if has_conf else "")
    lines = [f"### {name}: {len(rows)} mẫu", "", head, "|---|---|---|---|---|" + ("---|" if has_conf else "")]
    for key, label in ALL_METHODS:
        if key == "neg_tay" and not has_dist:
            continue
        pred = np.array([r[key] for r in rows], float)
        s = metrics.summary(pred, gt)
        line = f"| {label} | {s['MAE']:.2f} | {s['RMSE']:.2f} | {s['NAE']:.3f} | {s['Bias']:+.2f} |"
        if has_conf:
            line += f" {np.mean([r[key + '_conf'] for r in rows]):.2f} |"
        lines.append(line)
    lines.append("")
    for a, b in (("full", "b2"), ("full", "m1_m3"), ("m4_m3", "m1m2_m3"), ("m1m2_m3", "m1_m3"),
                 ("full_m3safe", "b2"), ("full_m3safe", "full"), ("m1_m3safe", "m1_m3")):
        c = metrics.paired_bootstrap([r[a] for r in rows], [r[b] for r in rows], gt)
        lines.append(f"- MAE({a}) - MAE({b}) = {c['diff']:+.2f}, CI95 [{c['lo']:+.2f}, {c['hi']:+.2f}]"
                     f" -> {'có ý nghĩa' if c['significant'] else 'chưa có ý nghĩa'}")
    n_neg = sum(1 for r in rows if r["n_neg"])
    lines += [f"- M2 tìm được lớp âm ở {n_neg}/{len(rows)} mẫu; M4 bỏ {sum(r['n_vetoed'] for r in rows)} lớp âm;"
              f" cổng an toàn tắt lớp âm ở {sum(r['gate_off'] for r in rows)} mẫu"]
    if n_neg:
        sub = [r for r in rows if r["n_neg"]]
        g = np.array([r["gt_count"] for r in sub], float)
        lines.append("- Riêng các mẫu có lớp âm: " + ", ".join(
            f"{k} MAE {metrics.mae(np.array([r[k] for r in sub], float), g):.2f}" for k in ("b2", "m1_m3", "m1m2_m3",
                                                                                         "m4_m3", "full")))
    return "\n".join(lines)


def write_csvs(rows, out_dir: Path) -> None:
    for key, _ in ALL_METHODS:
        if all(key in r for r in rows):
            write_per_image([make_row(r["image_id"], r["text"], r["gt_count"], r[key], confused=r.get(key + "_conf"))
                             for r in rows], out_dir / key / "per_image.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["pairtally", "bloodcell", "omnicount_fruits", "shanghaitech_a", "shanghaitech_b", "carpk"])
    ap.add_argument("--images", default=None, help="thư mục ảnh (bloodcell, omnicount); bộ khác đọc theo DATA_ROOT")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n_vis", type=int, default=12, help="số ảnh so sánh B2 / AutoNeg-Count lưu lại")
    ap.add_argument("--no_m4", action="store_true", help="không chạy CLIP (M4)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--summary_only", action="store_true",
                    help="chỉ viết lại CSV và summary.md từ progress*.jsonl (không cần ảnh, không chạy model)")
    add_shard_args(ap)
    args = ap.parse_args()

    if args.summary_only:
        out_dir = results_dir() / args.dataset
        rows = [add_derived(r) for _, r in sorted(load_progress(out_dir).items())]
        write_csvs(rows, out_dir)
        text = summarize(rows, args.dataset)
        (out_dir / "summary.md").write_text(text, encoding="utf-8")
        print(text)
        return

    kw = {"root": args.images} if args.images else {}
    samples = get_dataset(args.dataset, **kw)
    if args.limit:
        samples = samples[: args.limit]
    missing = [s for s in samples if not Path(s["image_path"]).exists()]
    if missing:
        raise SystemExit(f"Thiếu ảnh cho {len(missing)} mẫu, ví dụ {missing[0]['image_path']}.")

    out_dir = results_dir() / args.dataset
    box_dir = out_dir / "boxes"
    box_dir.mkdir(parents=True, exist_ok=True)
    progress = progress_file(out_dir, args)
    # dòng tiến độ của bản script cũ (thiếu cột phương pháp mới) coi như chưa chạy
    done = {k: r for k, r in load_progress(out_dir).items() if all(m in r for m, _ in METHODS)}
    todo = [s for s in shard_select(samples, args) if s["image_id"] not in done]
    print(f"{args.dataset}: {len(samples)} mẫu, phần này còn {len(todo)}", flush=True)

    if todo:
        from PIL import Image

        from autoneg.countgd import CountGD
        from autoneg.model_io import load_countgdpp
        engine = CountGD(*load_countgdpp(ckpt=args.ckpt))
        namer = None
        if not args.no_m4:
            from autoneg.naming import ClipNamer
            local = Path(os.environ.get("CKPT_DIR", "checkpoints")) / "clip-vit-base-patch16"
            namer = ClipNamer(local if local.exists() else None)
        t_start = time.time()
        with open(progress, "a", encoding="utf-8") as fp:
            for k, s in enumerate(todo, 1):
                t0 = time.time()
                pil = Image.open(s["image_path"]).convert("RGB")
                img_t = engine.load_image(pil)
                out, info = run_sample(engine, img_t, s, pil, namer)
                row = dict(image_id=s["image_id"], text=s["text"], gt_count=s["gt_count"],
                           has_distractor=bool(s["distractor_texts"]), **info)
                for key, _ in METHODS:
                    row[key] = len(out[key])
                    row[key + "_conf"] = count_confused(out[key], s, pil.size)
                row["time_s"] = round(time.time() - t0, 2)
                np.savez_compressed(box_dir / f"{s['image_id']}.npz", b2=out["b2"], full=out["full"])
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                fp.flush()
                done[s["image_id"]] = row
                if k % 20 == 0 or k == len(todo):
                    rate = (time.time() - t_start) / k
                    print(f"  {k}/{len(todo)} {rate:.2f}s/mẫu, còn khoảng {rate * (len(todo) - k) / 60:.0f} phút |"
                          f" {s['text']}: GT {s['gt_count']}, B2 {row['b2']}, AutoNeg {row['full']}", flush=True)

    if is_partial(args):
        print(f"Xong phần {args.shard}/{args.num_shards}. Chạy lại không có --num_shards để gộp kết quả.")
        return
    rows = [add_derived(dict(done[s["image_id"]])) for s in samples]
    write_csvs(rows, out_dir)

    def gain(s):
        r = done[s["image_id"]]
        err = abs(r["b2"] - r["gt_count"]) - abs(r["full"] - r["gt_count"])
        return err + (r["b2_conf"] or 0) - (r["full_conf"] or 0)

    for s in sorted(samples, key=gain, reverse=True)[: args.n_vis]:
        npz = box_dir / f"{s['image_id']}.npz"
        if gain(s) > 0 and npz.exists():
            b = np.load(npz)
            draw_pair(s, b["b2"], b["full"], out_dir / "vis" / f"{s['image_id']}.png", done[s["image_id"]]["neg_text"])

    text = summarize(rows, args.dataset)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\nĐã lưu vào {out_dir}")


if __name__ == "__main__":
    main()

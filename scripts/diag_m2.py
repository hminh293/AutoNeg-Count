"""Xem vì sao M2 nhận hay không nhận lớp âm: thống kê cụm trên cache lượt 1.  Chạy trên CPU, không chạy model.

  python scripts/diag_m2.py --split val
Với mỗi cách dựng đồ thị (cos thô hiện tại, self-tuning) và ngưỡng eigengap: phân bố số cụm mỗi ảnh,
phân bố (kích thước, điểm TB, khoảng cách cos tới prototype dương) của các cụm không phải cụm dương,
và số ảnh có >= 1 lớp âm theo từng cặp (neg_score_min, delta).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from autoneg.anm import _unit                            # noqa: E402
from autoneg.candidates import candidates_from_cache     # noqa: E402
from autoneg.cluster import cluster                      # noqa: E402
from autoneg.cpe import cluster_quality                  # noqa: E402
from autoneg.paths import results_dir                    # noqa: E402
from autoneg.predict import pipeline_config              # noqa: E402

DELTAS = (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3)


def analyse(cands_list, affinity, gap_thr):
    per_img, ks = [], []
    for cands in cands_list:
        n = len(cands["scores"])
        if n <= 3:
            per_img.append([])
            ks.append(1)
            continue
        emb = _unit(cands["emb"])
        labels = cluster(emb, "spectral", affinity=affinity, gap_thr=gap_thr)
        ks.append(len(np.unique(labels)))
        q = cluster_quality(np.asarray(cands["scores"]), labels, "score_size", 0.5)
        best = max(q, key=q.get)
        members = [i for i in range(n) if labels[i] == best]
        pos = members[:3]
        proto = _unit(emb[pos].mean(0))
        rows = []
        for c in np.unique(labels):
            if int(c) == int(best):
                continue
            mem = [int(i) for i in np.where(labels == c)[0]]
            rows.append((len(mem), float(np.mean(cands["scores"][mem])), float(1 - _unit(emb[mem].mean(0)) @ proto)))
        per_img.append(rows)
    return per_img, ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from autoneg.datasets import fsc147
    cfg = pipeline_config(cpe=True, anm=True, ast=False)
    cache_dir = results_dir() / "cache" / f"fsc147_{args.split}"
    cands_list, cos_off = [], []
    for s in fsc147.load(args.split)[: args.limit]:
        p = cache_dir / f"{s['image_id']}.npz"
        if p.exists():
            c = candidates_from_cache(dict(np.load(p)), cfg["pass1"]["tau_low"], cfg["pass1"]["N"])
            cands_list.append(c)
            if len(c["scores"]) >= 3:
                e = _unit(c["emb"])
                S = e @ e.T
                cos_off.append(S[np.triu_indices(len(S), 1)])
    co = np.concatenate(cos_off)
    print(f"{len(cands_list)} ảnh. cos giữa các ứng viên: p5 {np.percentile(co, 5):.3f}  p25 {np.percentile(co, 25):.3f}"
          f"  p50 {np.median(co):.3f}  p75 {np.percentile(co, 75):.3f}")

    for affinity, gap in (("cos", 0.1), ("selftune", 0.1), ("selftune", 0.2), ("selftune", 0.3)):
        per_img, ks = analyse(cands_list, affinity, gap)
        allc = np.array([r for rows in per_img for r in rows]) if any(per_img) else np.zeros((0, 3))
        print(f"\n== affinity {affinity}, gap_thr {gap}: số cụm mỗi ảnh {np.bincount(ks).tolist()}, "
              f"{len(allc)} cụm không phải cụm dương")
        if len(allc):
            for j, name in enumerate(("kích thước", "điểm TB", "kc cos")):
                q = np.percentile(allc[:, j], [5, 25, 50, 75, 95])
                print(f"  {name:<11}" + "  ".join(f"{v:.3f}" for v in q) + "   (p5 p25 p50 p75 p95)")
        print("  score_min " + "".join(f"{d:>7}" for d in DELTAS))
        for sm in (0.15, 0.2, 0.25, 0.3):
            cnt = [sum(any(sz >= 2 and sc >= sm and di >= d for sz, sc, di in rows) for rows in per_img)
                   for d in DELTAS]
            print(f"  {sm:>9} " + "".join(f"{c:>7}" for c in cnt))


if __name__ == "__main__":
    main()

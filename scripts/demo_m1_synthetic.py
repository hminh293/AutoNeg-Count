"""Demo M1 + M3 trên dữ liệu giả, chạy trên CPU (không cần model).

Tình huống: ảnh có 6 vật thật (điểm ~0.6) và 12 vật gây nhầm (đông hơn, điểm ~0.3,
nhưng có 2 cái điểm rất cao ~0.8 - kiểu "quả cam giống quả táo").
- B2 lấy top-3 theo điểm nên dính 2 vật gây nhầm vào mẫu dương.
- Cách chọn cụm đông nhất (CountSE/CountZES) chọn nhầm cả cụm vật gây nhầm.
- M1 của nhóm (điểm trung bình x size^alpha) chọn đúng cụm vật thật.
- M3: so ngưỡng cố định 0.23 với ngưỡng Otsu trên phân bố điểm.

Chạy:  python scripts/demo_m1_synthetic.py
Kết quả: results/demo/m1_synthetic.png
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")   # tắt cảnh báo joblib trên Windows
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoneg.config import Cfg                      # noqa: E402
from autoneg.cpe import select_positive             # noqa: E402
from autoneg.paths import results_dir               # noqa: E402
from autoneg.threshold import fixed, otsu           # noqa: E402


def make_scene(n_true=6, n_distractor=12, d=256, seed=42):
    rng = np.random.default_rng(seed)
    c_true, c_dis = rng.normal(size=d), rng.normal(size=d)
    emb = np.vstack([c_true + 0.15 * rng.normal(size=(n_true, d)),
                     c_dis + 0.15 * rng.normal(size=(n_distractor, d))])
    dis_scores = rng.normal(0.30, 0.04, n_distractor)
    dis_scores[:2] = [0.82, 0.78]          # 2 vật gây nhầm rất giống vật thật
    scores = np.r_[rng.normal(0.60, 0.04, n_true), dis_scores].clip(0, 1)
    is_true = np.r_[np.ones(n_true, bool), np.zeros(n_distractor, bool)]

    order = np.argsort(-scores)
    boxes = np.zeros((len(scores), 4))
    cands = dict(boxes_xyxy=boxes, scores=scores[order], emb=emb[order])
    return cands, is_true[order]


def background_scores(n=300, seed=0):
    # điểm của các query nền (không phải vật) để minh hoạ M3
    rng = np.random.default_rng(seed)
    return rng.normal(0.08, 0.04, n).clip(0, 1)


def main():
    cands, is_true = make_scene()
    base = dict(N=30, m=3, alpha=0.5, cluster="spectral", exemplar_mode="topm")

    sel_b2 = select_positive(cands, Cfg(base, cluster="none"))
    sel_size = select_positive(cands, Cfg(base, criterion="size_only"))
    sel_m1 = select_positive(cands, Cfg(base, criterion="score_size"))

    def describe(name, sel):
        ok = all(is_true[i] for i in sel["pos_idx"])
        q = {k: round(v, 2) for k, v in sel["quality"].items()}
        print(f"{name:<28} pos_idx={sel['pos_idx']}  chất lượng cụm={q}  -> {'ĐÚNG' if ok else 'SAI'}")
        return ok

    print("Ứng viên: 6 vật thật (điểm ~0.60) + 12 vật gây nhầm (điểm ~0.30, 2 cái ~0.80)")
    describe("B2 top-3 theo điểm", sel_b2)
    describe("Chọn cụm đông nhất", sel_size)
    describe("M1 (score x size^0.5)", sel_m1)

    all_scores = np.r_[cands["scores"], background_scores()]
    t_fixed, t_otsu = fixed(), otsu(all_scores)
    n_true = int(is_true.sum())
    print(f"\nM3: ngưỡng cố định = {t_fixed:.2f} -> đếm {int((cands['scores'] > t_fixed).sum())}"
          f" | Otsu = {t_otsu:.2f} -> đếm {int((cands['scores'] > t_otsu).sum())} (GT = {n_true})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Không có matplotlib, bỏ qua phần vẽ hình.")
        return

    E = cands["emb"] / np.linalg.norm(cands["emb"], axis=1, keepdims=True)
    E = E - E.mean(0)
    _, _, vt = np.linalg.svd(E, full_matrices=False)
    xy = E @ vt[:2].T

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, (title, sel) in zip(axes, [("B2: top-3 theo điểm", sel_b2),
                                       ("Chọn cụm đông nhất (CountSE/CountZES)", sel_size),
                                       ("M1: điểm x size^0.5 (nhóm)", sel_m1)]):
        ax.scatter(xy[is_true, 0], xy[is_true, 1], c="tab:green", s=60, label="vật thật")
        ax.scatter(xy[~is_true, 0], xy[~is_true, 1], c="tab:gray", s=60, label="vật gây nhầm")
        p = sel["pos_idx"]
        ax.scatter(xy[p, 0], xy[p, 1], facecolors="none", edgecolors="red", s=220, linewidths=2,
                   label="mẫu dương được chọn")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=8)

    ax = axes[3]
    ax.hist(all_scores, bins=40, color="tab:blue", alpha=0.7)
    ax.axvline(t_fixed, color="black", linestyle="--", label=f"cố định {t_fixed:.2f}")
    ax.axvline(t_otsu, color="red", label=f"Otsu {t_otsu:.2f}")
    ax.set_title("M3: phân bố điểm và ngưỡng")
    ax.set_xlabel("điểm")
    ax.legend()

    out = results_dir() / "demo"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "m1_synthetic.png", dpi=150)
    print("Đã lưu", out / "m1_synthetic.png")


if __name__ == "__main__":
    main()

"""[A - Minh] M1 - Clean Pseudo-Exemplar.  PLAN: P1.3 / S5.

Ý tưởng: thay vì lấy thẳng top-3 hộp điểm cao nhất làm mẫu dương (B2), ta gom các ứng viên
thành cụm theo embedding, chấm điểm từng cụm rồi lấy mẫu dương trong cụm tốt nhất.

- criterion="score_size": q(c) = mean_score(c) * size(c) ** alpha   (đề xuất của nhóm)
- criterion="size_only" : q(c) = size(c), chọn cụm đông nhất (cách CountSE/CountZES), để đối chứng.
- cluster="none" hoặc N <= m: lấy top-m theo điểm, tức là baseline B2.
"""
from __future__ import annotations

import numpy as np

from .cluster import cluster as run_cluster
from .types import Candidates, PosSelection


def cluster_quality(scores: np.ndarray, labels: np.ndarray, criterion: str, alpha: float) -> dict[int, float]:
    quality = {}
    for c in np.unique(labels):
        mask = labels == c
        size = float(mask.sum())
        if criterion == "size_only":
            quality[int(c)] = size
        else:
            quality[int(c)] = float(scores[mask].mean()) * size ** alpha
    return quality


def select_positive(cands: Candidates, cfg) -> PosSelection:
    scores = np.asarray(cands["scores"], dtype=float)
    n = len(scores)
    m = int(cfg.m)

    if n <= m or cfg.cluster == "none":
        return PosSelection(
            pos_idx=list(range(min(n, m))),
            labels=np.zeros(n, dtype=int),
            best_cluster=0,
            quality={0: 1.0},
        )

    labels = run_cluster(cands["emb"], method=cfg.cluster)
    quality = cluster_quality(scores, labels, cfg.get("criterion", "score_size"), float(cfg.alpha))
    best = max(quality, key=quality.get)

    # ứng viên đã sắp giảm theo điểm nên m phần tử đầu trong cụm là m hộp điểm cao nhất của cụm
    members = [i for i in range(n) if labels[i] == best]
    return PosSelection(pos_idx=members[:m], labels=labels, best_cluster=best, quality=quality)

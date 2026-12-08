"""[AB] Pass1Output (cache) → Candidates cho M1/M2.  PLAN: S7 build_candidates."""
from __future__ import annotations

import numpy as np

from .types import Candidates, Pass1Output


def cxcywh_norm_to_xyxy_pixel(boxes: np.ndarray, hw) -> np.ndarray:
    """Hộp cxcywh chuẩn hoá → xyxy pixel theo (H,W) ảnh sau resize, có clamp (giống get_pseudo_exemplars)."""
    H, W = float(hw[0]), float(hw[1])
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    cx, cy, w, h = b[:, 0] * W, b[:, 1] * H, b[:, 2] * W, b[:, 3] * H
    out = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, W)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, H)
    return out


def build_candidates(p1: Pass1Output, tau_low: float = 0.15, N: int = 30) -> Candidates:
    """Lọc điểm > tau_low trong topN_idx, giữ tối đa N, sắp giảm theo điểm.
    Kết quả có thêm khoá "query_idx": chỉ số query (0..899) của từng ứng viên."""
    scores_all = np.asarray(p1["probs_text"], dtype=float)
    if scores_all.ndim == 2:
        scores_all = scores_all.max(axis=1)
    top = np.asarray(p1["topN_idx"], dtype=int)
    emb = np.asarray(p1["emb"])
    order = np.argsort(-scores_all[top], kind="stable")
    keep = [k for k in order if scores_all[top[k]] > tau_low][:N]
    q = top[keep]
    return Candidates(boxes_xyxy=cxcywh_norm_to_xyxy_pixel(np.asarray(p1["boxes"])[q], p1["image_hw"]),
                      scores=scores_all[q], emb=emb[keep], query_idx=q)


def candidates_from_cache(cache: dict, tau_low: float = 0.15, N: int = 30) -> Candidates:
    """Cache .npz của run_baselines.py (topN_idx, boxes, score_cls, emb_query, image_hw) -> Candidates.
    Cache đã sắp giảm theo score_cls."""
    scores = np.asarray(cache["score_cls"], dtype=float)
    keep = [i for i in range(min(N, len(scores))) if scores[i] > tau_low]
    return Candidates(boxes_xyxy=cxcywh_norm_to_xyxy_pixel(np.asarray(cache["boxes"])[keep], cache["image_hw"]),
                      scores=scores[keep], emb=np.asarray(cache["emb_query"])[keep].astype(np.float32),
                      query_idx=np.asarray(cache["topN_idx"])[keep].astype(int), rank=np.array(keep, dtype=int))

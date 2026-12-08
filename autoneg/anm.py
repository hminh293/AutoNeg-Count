"""[B - Bi Anh] M2 - Automatic Negative Mining (ANM).  PLAN: S6.

Ý tưởng: sau khi M1 chọn cụm tốt nhất làm mẫu dương, các cụm còn lại thường là vật giống nhưng
không phải thứ cần đếm (blueberry khi đếm strawberry, thìa khi đếm nĩa). Thay vì để người dùng gõ tay
lớp âm, ta lấy luôn các cụm bị loại đó làm mẫu âm cho lượt 2. CountGD++ khi có lớp âm sẽ chỉ giữ hộp
có điểm dương lớn hơn điểm âm, nên các vật giống bị loại ra.

Một cụm được nhận làm lớp âm khi thoả cả 4 điều kiện:
  - không phải cụm tốt nhất của M1
  - có ít nhất min_cluster phần tử (bỏ nhiễu lẻ tẻ)
  - điểm trung bình >= neg_score_min (model thật sự đã nhầm nó với lớp cần đếm, không phải nền)
  - khoảng cách cos tới prototype dương >= delta (đủ khác vật cần đếm, tránh lấy nhầm chính vật thật)
Các cụm đạt được sắp theo điểm giảm dần, lấy tối đa K_neg cụm, mỗi cụm lấy m_neg hộp điểm cao nhất.

neg_text quyết định chữ đi kèm lớp âm:
  empty         ""             chỉ dùng hộp mẫu, không có chữ (mặc định, zero-shot thuần)
  placeholder   "object"
  confuser_llm  tên vật dễ nhầm sinh sẵn trong configs/confusers.json, không có thì về ""
  oracle        tên lớp gây nhầm thật của bộ dữ liệu (chỉ để làm cận trên, không phải zero-shot)
"""
from __future__ import annotations

import numpy as np

from .types import Candidates, NegClass, PosSelection

PLACEHOLDER = "object"


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _get(cfg, key, default):
    try:
        v = cfg.get(key, default)
    except AttributeError:
        v = getattr(cfg, key, default)
    return default if v is None else v


def positive_prototype(emb: np.ndarray, pos: PosSelection) -> np.ndarray:
    """Vector đại diện cho vật cần đếm: trung bình embedding (đã chuẩn hoá) của mẫu dương."""
    idx = list(pos.get("pos_idx", []))
    if not idx:
        labels = np.asarray(pos["labels"])
        idx = list(np.where(labels == pos["best_cluster"])[0])
    return _unit(_unit(emb[idx]).mean(axis=0))


def mine_negatives(cands: Candidates, pos: PosSelection, cfg, confusers=None,
                   positive_text: str = "") -> list[NegClass]:
    K = int(_get(cfg, "K_neg", 2))
    n = len(cands["scores"])
    if K <= 0 or n == 0 or "labels" not in pos:
        return []

    m_neg = int(_get(cfg, "m_neg", 2))
    min_cluster = int(_get(cfg, "min_cluster", 2))
    score_min = float(_get(cfg, "neg_score_min", 0.20))
    delta = float(_get(cfg, "delta", 0.30))

    labels = np.asarray(pos["labels"])
    scores = np.asarray(cands["scores"], dtype=float)
    emb = _unit(cands["emb"])
    proto = positive_prototype(emb, pos)
    pos_set = set(int(i) for i in pos.get("pos_idx", []))

    found = []
    for c in np.unique(labels):
        if int(c) == int(pos["best_cluster"]):
            continue
        members = [int(i) for i in np.where(labels == c)[0] if int(i) not in pos_set]
        if len(members) < min_cluster:
            continue
        mean_score = float(scores[members].mean())
        if mean_score < score_min:
            continue
        dist = float(1.0 - _unit(emb[members].mean(axis=0)) @ proto)
        if dist < delta:
            continue
        # ứng viên đã sắp giảm theo điểm, nên m_neg phần tử đầu là m_neg hộp điểm cao nhất của cụm
        members.sort(key=lambda i: -scores[i])
        found.append(dict(idx=members[:m_neg], score=mean_score, dist=dist, cluster=int(c)))

    found.sort(key=lambda d: -d["score"])
    negs = []
    for rank, d in enumerate(found[:K]):
        neg = NegClass(text="", idx=d["idx"], score=round(d["score"], 4), dist=round(d["dist"], 4))
        neg["text"] = pick_negative_text(neg, cfg, confusers, positive_text, rank=rank)
        negs.append(neg)
    return negs


def pick_negative_text(neg: NegClass, cfg, confusers=None, positive_text: str = "", rank: int = 0) -> str:
    """confusers: dict {tên lớp dương: [tên vật dễ nhầm]} cho confuser_llm, hoặc list tên lớp cho oracle."""
    mode = _get(cfg, "neg_text", "empty")
    if mode in ("empty", "clip"):          # clip: tên do M4 (autoneg.naming) gán sau
        return ""
    if mode == "placeholder":
        return PLACEHOLDER
    if mode == "confuser_llm":
        names = (confusers or {}).get(positive_text.strip().lower(), []) if isinstance(confusers, dict) else []
        return names[rank] if rank < len(names) else ""
    if mode == "oracle":
        names = list(confusers or [])
        return names[rank] if rank < len(names) else ""
    raise ValueError(f"neg_text không hợp lệ: {mode}")

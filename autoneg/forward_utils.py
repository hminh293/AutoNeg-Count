"""[B - Bi Anh] Gọi model lượt 1 / lượt 2 (có mẫu dương, mẫu âm) và lọc hai tầng.  PLAN: S2, S4, S6.

forward_once, run_pass1 cần GPU (đi qua autoneg.countgd.CountGD).
two_stage_keep, filter_two_stage chạy được trên CPU (numpy), có test riêng.

Lưu ý đã xác minh trong code CountGD++: exemplar âm thứ i chèn vào CỤM THỨ i+1 của caption
nên mỗi lớp âm phải có một cụm text riêng ("" vẫn tạo cụm " . ").
"""
from __future__ import annotations

import numpy as np

from .types import Pass1Output


def two_stage_keep(pos, neg, tau) -> np.ndarray:
    """Tầng 1: điểm dương > tau.  Tầng 2 (chỉ khi có lớp âm): điểm dương > điểm âm."""
    pos = np.asarray(pos, dtype=float)
    keep = pos > float(tau)
    if neg is not None:
        keep &= pos > np.asarray(neg, dtype=float)
    return keep


def removal_ratio(pos, neg, tau) -> float:
    """Tỉ lệ hộp qua ngưỡng bị lớp âm loại. Dùng cho cổng an toàn: loại quá nhiều thì nghi M1/M2 chọn nhầm."""
    if neg is None:
        return 0.0
    above = np.asarray(pos, dtype=float) > float(tau)
    if not above.any():
        return 0.0
    return float((above & ~two_stage_keep(pos, neg, tau)).sum() / above.sum())


def gate_count(pos, neg, tau, fallback_count: int, r_max: float = 0.5):
    """Cổng an toàn cho M2: nếu lớp âm loại quá r_max số hộp qua ngưỡng thì bỏ kết quả có lớp âm và
    lấy fallback_count (số đếm của M1, không có lớp âm). Trả (số đếm, có dùng lớp âm hay không)."""
    if neg is None:
        return int(two_stage_keep(pos, None, tau).sum()), False
    if removal_ratio(pos, neg, tau) > r_max:
        return int(fallback_count), False
    return int(two_stage_keep(pos, neg, tau).sum()), True


def filter_two_stage(out, tau):
    """Theo đúng app.py::get_boxes_from_prediction.  out: dict của CountGD.forward (numpy).
    Trả (boxes cxcywh chuẩn hoá, scores)."""
    keep = two_stage_keep(out["pos"], out.get("neg"), tau)
    return np.asarray(out["boxes"])[keep], np.asarray(out["pos"])[keep]


def forward_once(engine, img_t, text, pos_boxes=None, neg_classes=None, return_feats=False):
    """engine: autoneg.countgd.CountGD.  pos_boxes xyxy pixel; neg_classes list[dict(text, boxes xyxy pixel)].
    Trả (out, caption)."""
    out = engine.forward(img_t, text, pos_boxes, neg_classes=neg_classes)
    if not return_feats:
        out = {k: v for k, v in out.items() if k != "emb"}
    return out, out.get("caption", "")


def run_pass1(engine, img_t, text, n_top=50, min_score=0.10) -> Pass1Output:
    """Lượt 1 chỉ chữ, giữ n_top query điểm cao nhất (điểm trên token tên lớp) làm ứng viên."""
    out = engine.forward(img_t, text)
    order = np.argsort(-out["cls"])
    top = np.array([i for i in order[:n_top] if out["cls"][i] >= min_score], dtype=int)
    return Pass1Output(boxes=out["boxes"], probs_text=out["cls"][:, None], image_hw=np.array(img_t.shape[-2:]),
                       topN_idx=top, emb=out["emb"][top])

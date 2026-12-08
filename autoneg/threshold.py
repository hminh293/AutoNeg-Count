"""[A - Minh] M3 - Ngưỡng thích nghi.  PLAN: P1.4 / S8.

- fixed(tau=0.23): ngưỡng cố định của CountGD++.
- otsu(scores): Otsu 1-D trên các điểm > lo, kết quả kẹp trong clip.
- valley(scores): chỗ tụt điểm lớn nhất trong dãy điểm sắp giảm.
- pick_threshold(scores, cfg): chọn theo cfg.mode; mảng rỗng thì quay về fixed.
"""
from __future__ import annotations

import numpy as np

DEFAULT_TAU = 0.23


def fixed(tau: float = DEFAULT_TAU) -> float:
    return float(tau)


def otsu(scores: np.ndarray, bins: int = 64, lo: float = 0.05, clip=(0.15, 0.5), tie: str = "left") -> float:
    """tie="mid": nhiều bin cùng đạt cực đại (khoảng trống giữa hai nhóm) thì lấy giữa khoảng trống,
    "left" (mặc định, bản đã chạy ra số liệu báo cáo) lấy bin đầu tiên."""
    s = np.asarray(scores, dtype=float)
    s = s[s > lo]
    if len(s) < 2:
        return float(np.clip(DEFAULT_TAU, *clip))

    hist, edges = np.histogram(s, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    p = hist / hist.sum()

    w0 = np.cumsum(p)                 # tỉ lệ phần nằm dưới ngưỡng
    mu = np.cumsum(p * centers)       # trung bình tích luỹ
    mu_total = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between_var = (mu_total * w0 - mu) ** 2 / (w0 * (1 - w0))
    between_var = np.nan_to_num(between_var)

    if tie == "mid":
        top = np.flatnonzero(between_var >= between_var.max() - 1e-12)
        t = (edges[top[0] + 1] + edges[top[-1] + 1]) / 2
    else:
        t = centers[int(np.argmax(between_var))]
    return float(np.clip(t, *clip))


def valley(scores: np.ndarray, clip=(0.15, 0.5)) -> float:
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    if len(s) < 2:
        return float(np.clip(DEFAULT_TAU, *clip))
    drops = s[:-1] - s[1:]
    i = int(np.argmax(drops))
    return float(np.clip((s[i] + s[i + 1]) / 2, *clip))


def pick_threshold(scores: np.ndarray, cfg) -> float:
    tau = float(cfg.get("tau", DEFAULT_TAU))
    if cfg.mode == "fixed" or len(scores) == 0:
        return tau
    if cfg.mode == "otsu":
        return otsu(scores, tie=cfg.get("otsu_tie", "left"))
    if cfg.mode == "valley":
        return valley(scores)
    raise ValueError(f"mode không hợp lệ: {cfg.mode}")


M3_GATE_R = 0.3   # chọn trên FSC-147 val (quét 0.2..0.7), không nhìn tập test


def m3_gate(count_m1, count_final, r_max: float = M3_GATE_R):
    """Cổng cho M3. Otsu có lợi ở ảnh thưa và vừa (cắt hộp đếm dư) nhưng ở ảnh rất đông lại nâng ngưỡng quá cao
    và cắt cả vật thật. Nếu kết quả cuối (có M3) ít hơn số đếm M1 ở ngưỡng cố định quá r_max (tỉ lệ), dùng số M1.
    Chạy được trên số đếm hoặc mảng số đếm."""
    a = np.asarray(count_m1, float)
    b = np.asarray(count_final, float)
    cut = (a - b) / np.maximum(a, 1.0)
    out = np.where(cut > r_max, a, b)
    return out if out.ndim else float(out)

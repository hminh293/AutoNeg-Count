"""[A - Minh] Chỉ số đếm + bootstrap.  PLAN: P1.5 / S10.

Ví dụ kiểm tra (Tài liệu 3): GT=[10,20,30,40], Pred=[12,18,36,40] ->
MAE 2.5, RMSE 3.317, NAE 0.125, SRE 0.671, Bias +1.5.
"""
from __future__ import annotations

import numpy as np


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def mae(pred, gt) -> float:
    return float(np.mean(np.abs(_arr(pred) - _arr(gt))))


def rmse(pred, gt) -> float:
    return float(np.sqrt(np.mean((_arr(pred) - _arr(gt)) ** 2)))


def nae(pred, gt) -> float:
    gt = _arr(gt)
    return float(np.mean(np.abs(_arr(pred) - gt) / gt))


def sre(pred, gt) -> float:
    gt = _arr(gt)
    return float(np.sqrt(np.mean((_arr(pred) - gt) ** 2 / gt)))


def bias(pred, gt) -> float:
    """Dương nghĩa là đếm dư nhiều hơn đếm thiếu."""
    return float(np.mean(_arr(pred) - _arr(gt)))


def overcount_rate(pred, gt) -> float:
    return float(np.mean(_arr(pred) > _arr(gt)))


def summary(pred, gt) -> dict:
    return dict(MAE=mae(pred, gt), RMSE=rmse(pred, gt), NAE=nae(pred, gt),
                SRE=sre(pred, gt), Bias=bias(pred, gt), Over=overcount_rate(pred, gt))


def bootstrap_ci(values, B: int = 10000, alpha: float = 0.05, seed: int = 42, stat=np.mean):
    """Trả (stat, lo, hi) với CI (1-alpha) bằng bootstrap theo ảnh."""
    v = _arr(values)
    rng = np.random.default_rng(seed)
    n = len(v)
    boot = np.array([stat(v[rng.integers(0, n, n)]) for _ in range(B)])
    return float(stat(v)), float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def paired_bootstrap(pred_a, pred_b, gt, B: int = 10000, seed: int = 42):
    """CI 95% của MAE(a) - MAE(b) trên CÙNG ảnh. Trả dict(diff, lo, hi, significant)."""
    gt = _arr(gt)
    d = np.abs(_arr(pred_a) - gt) - np.abs(_arr(pred_b) - gt)
    diff, lo, hi = bootstrap_ci(d, B=B, seed=seed)
    return dict(diff=diff, lo=lo, hi=hi, significant=bool(lo > 0 or hi < 0))

"""[A - Minh] Phân cụm embedding ứng viên.  PLAN: P1.2 / S5.

- cos_sim(E): ma trận tương đồng cosine, giá trị âm đưa về 0 (dùng làm đồ thị cho spectral).
- eigengap_k(S): đoán số cụm từ khoảng cách lớn nhất giữa các trị riêng của Laplacian chuẩn hoá.
  Dùng np.linalg.eigvalsh (trị riêng đã sắp tăng dần) thay cho LA.eig như CountSE.
- cluster(E, method): trả nhãn cụm cho từng ứng viên.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import csgraph

# spectral báo "Graph is not fully connected" khi có cụm tách hẳn nhau, đó lại đúng là trường hợp ta muốn
warnings.filterwarnings("ignore", message="Graph is not fully connected")


def _l2_normalize(E: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.maximum(norms, 1e-12)


def cos_sim(E: np.ndarray) -> np.ndarray:
    """E đã L2-normalize. Trả S = E E^T, cắt phần âm về 0."""
    S = E @ E.T
    return np.clip(S, 0.0, None)


def selftune_affinity(E: np.ndarray, knn: int = 7) -> np.ndarray:
    """Đồ thị tự chỉnh độ rộng (Zelnik-Manor & Perona 2004): A_ij = exp(-d_ij^2 / (s_i s_j)), d = 1 - cos,
    s_i = khoảng cách tới láng giềng thứ knn. Embedding query của CountGD++ có cos với nhau đều cao, nên đồ thị
    cos thô gần như đầy đủ và eigengap luôn ra 1 cụm; đồ thị này giữ được cấu trúc cụm cục bộ."""
    d = np.clip(1.0 - E @ E.T, 0.0, None)
    n = len(d)
    kk = min(knn, max(2, n // 4), n - 1)      # ít ứng viên thì láng giềng thứ 7 dễ rơi sang cụm khác
    s = np.sort(d, axis=1)[:, kk]
    s = np.maximum(s, 1e-6)
    A = np.exp(-(d ** 2) / (s[:, None] * s[None, :]))
    np.fill_diagonal(A, 0.0)
    return A


def eigengap_k(S: np.ndarray, kmax: int = 4, gap_thr: float = 0.1) -> int:
    """Số cụm k trong [1, kmax]. Nếu không có khoảng trống nào đủ lớn thì coi là 1 cụm."""
    n = len(S)
    if n < 3:
        return 1
    L = csgraph.laplacian(S, normed=True)
    eigvals = np.linalg.eigvalsh(L)               # tăng dần
    top = min(kmax, n - 1)
    gaps = np.diff(eigvals[: top + 1])
    i = int(np.argmax(gaps))
    if gaps[i] <= gap_thr:
        return 1
    return i + 1


def cluster(E: np.ndarray, method: str = "spectral", k: int | None = None, seed: int = 0,
            affinity: str = "selftune", gap_thr: float = 0.1) -> np.ndarray:
    """Nhãn cụm [N]. method: "none" | "spectral" | "kmeans_cos". affinity: "cos" | "selftune"."""
    n = len(E)
    if method == "none" or n < 3:
        return np.zeros(n, dtype=int)

    E = _l2_normalize(np.asarray(E, dtype=float))
    S = selftune_affinity(E) if affinity == "selftune" else cos_sim(E)
    if k is None:
        k = eigengap_k(S, gap_thr=gap_thr)
    k = min(k, n - 1)
    if k <= 1:
        return np.zeros(n, dtype=int)

    if method == "spectral":
        from sklearn.cluster import SpectralClustering
        model = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=seed)
        return model.fit_predict(S)
    if method == "kmeans_cos":
        # k-means trên vector đã chuẩn hoá xấp xỉ k-means theo cosine
        from sklearn.cluster import KMeans
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(E)
    raise ValueError(f"method không hợp lệ: {method}")

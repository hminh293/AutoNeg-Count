"""Các tùy chọn của kế hoạch fix_bug (Giai đoạn 1). Mặc định tắt, demo bật."""
import numpy as np

from autoneg.config import Cfg
from autoneg.predict import count_from_pass2, make_candidates, pipeline_config, select_pos_and_negs
from autoneg.threshold import otsu


def test_otsu_mid_sits_inside_gap():
    s = np.r_[np.full(20, 0.18), np.full(10, 0.42)]
    t_left, t_mid = otsu(s), otsu(s, tie="mid")
    assert 0.18 < t_mid < 0.42
    assert t_mid >= t_left


def test_m3_gate_skipped_on_sparse_image():
    # 6 hộp qua 0.23, Otsu chỉ giữ 2 -> cắt 67%: cổng cũ quay về 0.23, có m3_min_n=30 thì giữ Otsu
    s = np.r_[np.full(4, 0.26), np.full(2, 0.6), np.full(50, 0.02)]
    p2 = dict(all=s, pos=s, neg=None)
    thr = dict(mode="otsu", tau=0.23)
    _, _, _, gated = count_from_pass2(p2, False, thr, m3_gate_r=0.3)
    assert gated
    keep, _, _, gated = count_from_pass2(p2, False, dict(thr, m3_min_n=30), m3_gate_r=0.3)
    assert not gated and keep.sum() == 2


def test_pos_rel_drops_weak_exemplars():
    cands = dict(scores=np.array([0.8, 0.75, 0.3]), emb=np.eye(3, 8), boxes_xyxy=np.zeros((3, 4)))
    cfg = pipeline_config(anm=False)
    cfg["cpe"]["pos_rel"] = 0.7
    sel, _ = select_pos_and_negs(cands, cfg)
    assert sel["pos_idx"] == [0, 1]


def test_emb_source_roi_falls_back_to_hs():
    p1 = dict(cls=np.array([0.5, 0.4]), boxes=np.full((2, 4), 0.5), emb=np.ones((2, 4)), emb_roi=None)
    c = make_candidates(p1, (100, 100), 0.15, 30, emb_source="roi")
    assert c["emb"].shape == (2, 4)
    p1["emb_roi"] = np.zeros((2, 4))
    assert make_candidates(p1, (100, 100), 0.15, 30, emb_source="roi")["emb"].sum() == 0

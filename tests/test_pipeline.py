"""Spec S7: pipeline đầy đủ (M1 + M2 + M3) với engine giả, chạy trên CPU.

Ảnh giả có 2 loại vật: 6 vật thật (embedding quanh tâm A) và 5 vật giống (quanh tâm B).
Lượt 1 chỉ chữ cho cả hai loại điểm cao, nên B1 đếm 11. Engine giả mô phỏng CountGD++:
  - có mẫu âm giống loại B thì query loại B có điểm âm cao hơn điểm dương
  - có mẫu dương loại A thì điểm vật thật tăng lên một chút
"""
import numpy as np

from autoneg.anm import pick_negative_text
from autoneg.config import Cfg
from autoneg.forward_utils import filter_two_stage, two_stage_keep
from autoneg.predict import pipeline_config, run_pipeline

D = 64


class FakeImg:
    shape = (3, 100, 200)


class FakeEngine:
    def __init__(self, n_true=6, n_conf=5, seed=0):
        rng = np.random.default_rng(seed)
        a, b = rng.normal(size=D), rng.normal(size=D)
        n = 900
        self.kind = np.full(n, -1)                    # -1 nền, 0 vật thật, 1 vật giống
        self.kind[:n_true] = 0
        self.kind[n_true:n_true + n_conf] = 1
        self.emb = 0.3 * rng.normal(size=(n, D))
        self.emb[self.kind == 0] += a
        self.emb[self.kind == 1] += b
        self.base = np.where(self.kind == 0, 0.55, np.where(self.kind == 1, 0.50, 0.03))
        self.base = self.base + 0.02 * rng.random(n)
        self.boxes = np.tile([0.5, 0.5, 0.05, 0.05], (n, 1))
        self.boxes[:, 0] = rng.random(n) * 0.8 + 0.1
        self.calls = []

    def _kinds_of(self, boxes_px):
        """Đoán loại của hộp mẫu bằng cách so tâm hộp với tâm các query (đủ cho engine giả)."""
        b = np.asarray(boxes_px, float).reshape(-1, 4)
        cx = (b[:, 0] + b[:, 2]) / 2 / 200
        idx = [int(np.argmin(np.abs(self.boxes[:, 0] - x) + 10 * (self.kind < 0))) for x in cx]
        return set(self.kind[idx].tolist())

    def forward(self, img_t, text, pos_exemplars=None, neg_texts=(), neg_classes=None):
        self.calls.append(dict(pos=None if pos_exemplars is None else len(pos_exemplars),
                               neg=len(neg_classes or [])))
        pos = self.base.copy()
        neg = None
        if pos_exemplars is not None and len(pos_exemplars):
            kinds = self._kinds_of(pos_exemplars)
            for k in kinds:
                pos[self.kind == k] += 0.1
        if neg_classes:
            neg = np.full(len(pos), 0.02)
            for c in neg_classes:
                for k in self._kinds_of(c["boxes"]):
                    neg[self.kind == k] = 0.9
        return dict(boxes=self.boxes, pos=pos, neg=neg, all=np.maximum(pos, 0 if neg is None else neg),
                    cls=pos, emb=self.emb)

    def boxes_to_pixels(self, boxes, img_t):
        from autoneg.countgd import cxcywh_to_xyxy
        return cxcywh_to_xyxy(boxes, img_t.shape[-2:])


def test_two_stage_keep():
    keep = two_stage_keep([0.5, 0.5, 0.1], [0.3, 0.7, 0.0], 0.23)
    assert keep.tolist() == [True, False, False]
    assert two_stage_keep([0.5, 0.1], None, 0.23).tolist() == [True, False]
    boxes, scores = filter_two_stage(dict(boxes=np.eye(3, 4), pos=np.array([0.5, 0.5, 0.1]),
                                          neg=np.array([0.3, 0.7, 0.0])), 0.23)
    assert len(boxes) == 1 and scores[0] == 0.5


def test_baselines_count_confusers():
    res = run_pipeline(FakeEngine(), FakeImg(), "x", pipeline_config(cpe=False, anm=False, ast=False))
    assert res["baselines"]["B1"]["count"] == 11
    assert res["count"] == res["baselines"]["B2"]["count"] == 11


def test_full_pipeline_removes_confusers():
    eng = FakeEngine()
    res = run_pipeline(eng, FakeImg(), "x", pipeline_config(cpe=True, anm=True, ast=False))
    assert len(res["negs"]) == 1
    assert res["count"] == 6
    assert len(res["removed_by_neg"]) == 5
    assert eng.calls[-1]["neg"] == 1


def test_anm_off_keeps_confusers():
    res = run_pipeline(FakeEngine(), FakeImg(), "x", pipeline_config(cpe=True, anm=False, ast=False))
    assert res["negs"] == [] and res["count"] == 11


def test_no_candidates_falls_back_to_b1():
    eng = FakeEngine(n_true=0, n_conf=0)
    res = run_pipeline(eng, FakeImg(), "x", pipeline_config())
    assert res["count"] == res["baselines"]["B1"]["count"] == 0
    assert res["n_cand"] == 0


def test_negative_text_modes():
    neg = dict(text="", idx=[1], score=0.4, dist=0.8)
    assert pick_negative_text(neg, Cfg(neg_text="empty")) == ""
    assert pick_negative_text(neg, Cfg(neg_text="placeholder")) == "object"
    assert pick_negative_text(neg, Cfg(neg_text="confuser_llm"), {"fork": ["spoon"]}, "Fork") == "spoon"
    assert pick_negative_text(neg, Cfg(neg_text="oracle"), ["blueberry"], rank=0) == "blueberry"
    assert pick_negative_text(neg, Cfg(neg_text="oracle"), ["blueberry"], rank=1) == ""


def test_m3_gate_falls_back_to_fixed_threshold():
    from autoneg.predict import count_from_pass2
    thr = dict(mode="otsu", tau=0.23)
    # nửa số hộp ở 0.3, nửa ở 0.6: Otsu cắt 50% so với 0.23 -> cổng M3 giữ 0.23
    half = dict(all=np.r_[np.full(50, 0.3), np.full(50, 0.6)])
    keep, tau, _, gated = count_from_pass2(half, False, thr, m3_gate_r=0.3)
    assert gated and tau == 0.23 and keep.sum() == 100
    keep, tau, _, gated = count_from_pass2(half, False, thr, m3_gate_r=None)
    assert not gated and keep.sum() == 50
    # chỉ 10% ở mức thấp: Otsu cắt ít, giữ ngưỡng Otsu
    few = dict(all=np.r_[np.full(10, 0.3), np.full(90, 0.6)])
    keep, tau, _, gated = count_from_pass2(few, False, thr, m3_gate_r=0.3)
    assert not gated and tau > 0.3 and keep.sum() == 90


def test_anm_gate_drops_negative_class_that_removes_too_much():
    eng = FakeEngine()
    cfg = pipeline_config(cpe=True, anm=True, ast=False)
    cfg["gates"]["anm_r"] = 0.3            # lớp âm loại 5/11 hộp, quá 30% -> bỏ lớp âm
    res = run_pipeline(eng, FakeImg(), "x", cfg)
    assert res["anm_gated"] and res["count"] == 11
    assert eng.calls[-1]["neg"] == 0
    res = run_pipeline(FakeEngine(), FakeImg(), "x", pipeline_config(cpe=True, anm=True, ast=False))
    assert not res["anm_gated"] and res["count"] == 6


class _Namer:
    def __init__(self, positive):
        self.positive = positive

    def name(self, pil, boxes, positive_text):
        return dict(text="look-alike", score=0.3, pos_score=0.4 if self.positive else 0.1,
                    is_positive=self.positive)


def test_m4_names_negatives_and_vetoes_positive_lookalike():
    cfg = pipeline_config(cpe=True, anm=True, ast=False)
    res = run_pipeline(FakeEngine(), FakeImg(), "x", cfg, namer=_Namer(False), pil=object())
    assert res["negs"] and res["negs"][0]["text"] == "look-alike" and res["count"] == 6
    res = run_pipeline(FakeEngine(), FakeImg(), "x", cfg, namer=_Namer(True), pil=object())
    assert not res["negs"] and res["m4_vetoed"] and res["count"] == 11


def test_anm_gate_hides_negative_boxes_from_output():
    cfg = pipeline_config(cpe=True, anm=True, ast=False)
    cfg["gates"]["anm_r"] = 0.3
    res = run_pipeline(FakeEngine(), FakeImg(), "x", cfg)
    assert res["anm_gated"] and res["negs"] == [] and res["negs_gated"]

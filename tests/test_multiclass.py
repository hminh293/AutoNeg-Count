"""Đánh giá ngoài FSC-147: đọc nhãn, đo đếm nhầm, chạy một mẫu bằng engine giả, cổng an toàn, M4."""
import sys
from pathlib import Path

import numpy as np
import pytest

from autoneg.datasets import get_dataset
from autoneg.forward_utils import gate_count, removal_ratio
from autoneg.naming import crop_boxes, name_negatives, too_close
from test_pipeline import FakeEngine, FakeImg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_dataset import METHODS, add_derived, count_confused, run_sample, summarize  # noqa: E402


@pytest.mark.parametrize("name,n", [("bloodcell", 197), ("omnicount_fruits", 1226)])
def test_load_coco_multiclass(name, n):
    from autoneg.paths import countgd_root
    if not (countgd_root() / "data").exists():
        pytest.skip("chưa có submodule CountGD++")
    samples = get_dataset(name)
    assert len(samples) == n
    assert all(s["gt_count"] == len(s["gt_boxes"]) and s["text"] not in s["distractor_texts"] for s in samples)


def test_count_confused_boxes():
    sample = dict(gt_boxes=[[0, 0, 10, 10]], meta=dict(width=100, height=100, distractor_boxes=[[50, 50, 10, 10]]))
    pred = [[0.05, 0.05, 0.1, 0.1], [0.55, 0.55, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1]]
    assert count_confused(pred, sample) == 1


def test_count_confused_points():
    sample = dict(gt_points=[[10, 10], [20, 10]], meta=dict(distractor_points=[[80, 80]]))
    pred = [[0.1, 0.1, 0.05, 0.05], [0.75, 0.75, 0.05, 0.05]]
    assert count_confused(pred, sample, (100, 100)) == 1
    assert count_confused(pred, dict(meta={})) is None


def test_gate():
    pos, neg = np.array([0.5, 0.5, 0.5, 0.5]), np.array([0.9, 0.9, 0.9, 0.1])
    assert removal_ratio(pos, neg, 0.23) == 0.75
    assert gate_count(pos, neg, 0.23, fallback_count=4, r_max=0.5) == (4, False)
    assert gate_count(pos, neg, 0.23, fallback_count=4, r_max=0.8) == (1, True)
    assert gate_count(pos, None, 0.23, fallback_count=9) == (4, False)


def test_too_close_and_crop():
    assert too_close("strawberries", "strawberry") and too_close("shell", "sea shell")
    assert not too_close("raspberry", "strawberry")
    from PIL import Image
    crops = crop_boxes(Image.new("RGB", (100, 100)), [[0.1, 0.1, 0.5, 0.5], [0.0, 0.0, 0.01, 0.01]])
    assert len(crops) == 1


class FakeNamer:
    def __init__(self, positive):
        self.positive = positive

    def name(self, pil, boxes, text):
        return dict(text="blueberry", score=0.3, pos_score=0.4 if self.positive else 0.1, is_positive=self.positive)


def test_name_negatives_veto():
    negs = [dict(text="", idx=[0, 1], score=0.4, dist=0.5)]
    boxes = np.array([[0, 0, .1, .1], [.2, .2, .3, .3]])
    assert name_negatives(negs, FakeNamer(False), None, boxes, "x")[0]["text"] == "blueberry"
    assert name_negatives(negs, FakeNamer(True), None, boxes, "x") == []


def test_run_sample_and_summary():
    out, info = run_sample(FakeEngine(), FakeImg(), dict(text="x", distractor_texts=[]))
    assert info["n_neg"] == 1 and len(out["b2"]) == 11 and len(out["m1m2"]) == 6
    assert len(out["full"]) == len(out["m4_m3"])
    row = dict(gt_count=6, has_distractor=False, **info)
    for key, _ in METHODS:
        row[key], row[key + "_conf"] = len(out[key]), None
    row = add_derived(row)
    assert "cổng M3" in summarize([row, row], "thử")

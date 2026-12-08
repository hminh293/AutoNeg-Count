"""Bước thử nghiệm CLIP kiểm tra từng hộp: phần không cần CLIP."""
import numpy as np

from autoneg.verify import best_split, color_variants


def test_best_split_separates_two_groups():
    s = np.array([0.30, 0.31, 0.29, 0.22, 0.21])
    t = best_split(s)
    assert 0.22 < t < 0.29


def test_color_variants_only_for_color_prefix():
    v = color_variants("red car")
    assert "white car" in v and "red car" not in v
    assert color_variants("car") == [] and color_variants("strawberry") == []

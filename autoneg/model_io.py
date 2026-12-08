"""[A - Minh] Nạp CountGD++ (bản groundingdino_app) + transform.  Cần GPU.  PLAN: P2.3 / S2.

Không import module này trong test CPU. Chạy trong MÔI TRƯỜNG CountGD++ (không chung tiến trình với CountSE).
Cách nạp model giống build_model_and_transforms trong app.py / test_shanghai_tech.py của CountGD++.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from .paths import ckpt_dir, countgd_root

# Các tham số mà parser của app.py khai báo; builder có thể đọc một vài cái trong số này.
_APP_ARG_DEFAULTS = dict(
    options=None, remove_difficult=False, fix_size=False, note="", resume="",
    finetune_ignore=None, start_epoch=0, eval=True, num_workers=2, test=False, debug=False,
    find_unused_params=False, save_results=False, save_log=False, world_size=1,
    dist_url="env://", rank=0, local_rank=None, amp=False,
)


def _add_countgd_to_path(cgd_root: Path) -> None:
    root = str(cgd_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def load_countgdpp(ckpt: str | Path | None = None, cgd_root: str | Path | None = None, device: str = "cuda"):
    """Trả (model.eval() trên device, transform)."""
    import numpy as np
    import torch

    cgd_root = Path(cgd_root or countgd_root()).resolve()
    ckpt = Path(ckpt or ckpt_dir() / "countgd_plusplus.pth")
    bert_dir = ckpt.parent / "bert-base-uncased"
    if not ckpt.exists():
        raise FileNotFoundError(f"Không thấy checkpoint: {ckpt}")
    if not bert_dir.exists():
        raise FileNotFoundError(f"Không thấy thư mục BERT: {bert_dir}")

    _add_countgd_to_path(cgd_root)
    import datasets.transforms_app as T                       # của CountGD++
    from util.slconfig import SLConfig
    from models.GroundingDINO import groundingdino_app

    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
    ])

    cfg = SLConfig.fromfile(str(cgd_root / "cfg_app.py"))
    cfg.merge_from_dict({"text_encoder_type": str(bert_dir)})

    args = argparse.Namespace(device=device, pretrain_model_path=str(ckpt), **_APP_ARG_DEFAULTS)
    for k, v in cfg._cfg_dict.to_dict().items():
        if not hasattr(args, k):
            setattr(args, k, v)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    model, _, _ = groundingdino_app.build_groundingdino(args)
    # weights_only=False vì torch >= 2.6 đổi mặc định và checkpoint gốc có lưu cả object khác
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    return model, transform


def preprocess(transform, pil_image):
    """Trả img_t [3,H,W] (ảnh đã resize cạnh ngắn 800 và chuẩn hoá)."""
    import torch
    img_t, _ = transform(pil_image.convert("RGB"), {"exemplars": torch.tensor([])})
    return img_t

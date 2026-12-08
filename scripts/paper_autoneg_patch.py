"""[A - Minh] Gắn M1 / M3 vào đúng pipeline zero-shot của CountGD++ (mẫu tổng hợp + pseudo-exemplar + cắt ảnh).  Cần GPU.

Không sửa file nào của tác giả. Script này thay hai hàm trong engine_inference rồi chạy main_inference.py y như
lệnh gốc, nên phần mẫu tổng hợp, cắt ảnh siêu phân giải và cách đếm giữ nguyên như bài báo:

  get_pseudo_exemplars  (M1)  lượt 1 -> ứng viên điểm > 0.15 (tối đa 30) -> gom cụm spectral trên embedding
                              decoder -> 3 hộp điểm cao nhất của cụm tốt nhất (thay cho top-3 điểm > 0.23)
  get_count_errs        (M3)  ngưỡng Otsu trên điểm lượt 2 thay cho 0.23, có cổng: nếu Otsu cắt quá 30% số hộp
                              so với 0.23 thì giữ 0.23. Ảnh đông tới mức kích hoạt cắt ảnh (>= 800 hộp ở 0.23)
                              thì giữ nguyên 0.23 để nhánh cắt ảnh chạy y như bài báo.

Chạy với thư mục làm việc là repo CountGD++ (run_paper_countgdpp.py lo phần này):
  python <repo>/scripts/paper_autoneg_patch.py --autoneg m1m3 <các tham số của main_inference.py>

Mỗi ảnh ghi một dòng vào $AUTONEG_LOG (jsonl): ngưỡng đã dùng, số hộp ở 0.23 và ở Otsu, M1 có đổi mẫu không.
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Graph is not fully connected")

REPO = Path(__file__).resolve().parents[1]

mode = "m1m3"
if "--autoneg" in sys.argv:
    i = sys.argv.index("--autoneg")
    mode = sys.argv[i + 1]
    del sys.argv[i:i + 2]
assert mode in ("m1", "m3", "m1m3"), mode
USE_M1 = "m1" in mode
USE_M3 = mode.endswith("m3")

sys.path.insert(0, os.getcwd())          # repo CountGD++
sys.path.insert(1, str(REPO))

import numpy as np                        # noqa: E402
import torch                              # noqa: E402

import engine_inference as ei             # noqa: E402
from autoneg.config import Cfg            # noqa: E402
from autoneg.cpe import select_positive   # noqa: E402
from autoneg.threshold import M3_GATE_R, otsu  # noqa: E402

TAU = 0.23
M1_CFG = Cfg(N=30, m=3, alpha=0.5, cluster="spectral", criterion="score_size", exemplar_mode="topm", tau_low=0.15)
LOG = os.environ.get("AUTONEG_LOG")

state = dict(hs=None, info={})


def grab_hs(_module, _inp, output):
    state["hs"] = output[0][-1].detach()     # lớp decoder cuối, [bs, 900, 256]


_orig_evaluate = ei.evaluate
_orig_pseudo = ei.get_pseudo_exemplars
_orig_count = ei.get_count_errs


def evaluate(model, model_without_ddp, *a, **kw):
    net = getattr(model_without_ddp, "transformer", None) or model.transformer
    handle = net.register_forward_hook(grab_hs)
    try:
        return _orig_evaluate(model, model_without_ddp, *a, **kw)
    finally:
        handle.remove()


def to_xyxy(boxes, size):
    img_h, img_w = size[0], size[1]
    cx, cy, w, h = img_w * boxes[:, 0], img_h * boxes[:, 1], img_w * boxes[:, 2], img_h * boxes[:, 3]
    return torch.stack([torch.clamp(cx - w / 2, min=0, max=img_w), torch.clamp(cy - h / 2, min=0, max=img_h),
                        torch.clamp(cx + w / 2, min=0, max=img_w), torch.clamp(cy + h / 2, min=0, max=img_h)], dim=-1)


def get_pseudo_exemplars(outputs, image_sizes, labels_uncropped, cat_list, captions, box_threshold, num_exemplars=3):
    """M1: chọn mẫu dương trong cụm tốt nhất thay vì top-3 theo điểm."""
    state["info"] = {}
    if not USE_M1 or state["hs"] is None:
        return _orig_pseudo(outputs, image_sizes, labels_uncropped, cat_list, captions, box_threshold, num_exemplars)

    scores_all = outputs["pred_logits"].sigmoid().max(dim=-1).values
    boxes_all = outputs["pred_boxes"]
    result = []
    for b in range(len(captions)):
        s = scores_all[b]
        order = torch.argsort(s, descending=True)[:M1_CFG.N]
        order = order[s[order] > M1_CFG.tau_low]
        if len(order) == 0:
            # không có ứng viên nào: để hàm gốc xử lý như bài báo
            return _orig_pseudo(outputs, image_sizes, labels_uncropped, cat_list, captions, box_threshold, num_exemplars)
        cands = dict(boxes_xyxy=boxes_all[b, order].float().cpu().numpy(), scores=s[order].float().cpu().numpy(),
                     emb=state["hs"][b, order].float().cpu().numpy())
        sel = select_positive(cands, M1_CFG)
        pick = order[sel["pos_idx"][:num_exemplars]]
        top = order[:num_exemplars][s[order[:num_exemplars]] > box_threshold]
        state["info"] = dict(n_cand=int(len(order)), m1_changed=sorted(pick.tolist()) != sorted(top.tolist()))
        result.append(to_xyxy(boxes_all[b, pick], image_sizes[b]))

    k = min(e.shape[0] for e in result)
    return [e[:k] for e in result]


def get_count_errs(model, args, samples, exemplars, outputs, box_threshold, *rest, **kw):
    """M3: ngưỡng Otsu trên điểm lượt 2, có cổng; ảnh rất đông giữ 0.23 để nhánh cắt ảnh như cũ."""
    thr = box_threshold
    info = dict(state["info"])
    if USE_M3:
        s = outputs["pred_logits"].sigmoid().max(dim=-1).values[0].float().cpu().numpy()
        n_fix = int((s > box_threshold).sum())
        t = otsu(s)
        n_otsu = int((s > t).sum())
        crop_case = args.crop and n_fix >= args.num_select - 100
        gated = (n_fix - n_otsu) / max(n_fix, 1) > M3_GATE_R
        if not crop_case and not gated:
            thr = t
        info.update(n_fix=n_fix, otsu=round(t, 4), n_otsu=n_otsu, crop_case=bool(crop_case), gated=bool(gated))
    info["thr"] = round(float(thr), 4)
    errs = _orig_count(model, args, samples, exemplars, outputs, thr, *rest, **kw)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(info) + "\n")
    return errs


ei.evaluate = evaluate
ei.get_pseudo_exemplars = get_pseudo_exemplars
ei.get_count_errs = get_count_errs

print(f"AutoNeg patch: mode={mode} (M1={USE_M1}, M3={USE_M3})", flush=True)
sys.argv[0] = "main_inference.py"
runpy.run_path("main_inference.py", run_name="__main__")

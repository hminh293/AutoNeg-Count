"""[AB] Pipeline đầy đủ của AutoNeg-Count.  PLAN: S7.

  ảnh + tên lớp
    -> lượt 1 chỉ chữ (CountGD++)               p1
    -> ứng viên: top-N query có điểm > tau_low   cands
    -> M1 (CPE): gom cụm, lấy mẫu dương ở cụm tốt nhất
    -> M2 (ANM): cụm bị loại, đủ khác cụm dương -> lớp âm có hộp mẫu
    -> M4 (tuỳ chọn): CLIP đặt tên cho từng lớp âm, bỏ lớp âm mà CLIP thấy giống chính lớp cần đếm
    -> lượt 2 với mẫu dương + lớp âm             p2
    -> M3 (AST): ngưỡng Otsu trên điểm lượt 2
    -> đếm: điểm dương > ngưỡng, và điểm dương > điểm âm nếu có lớp âm
    -> cổng an toàn của M2: lớp âm loại quá 50% số hộp qua ngưỡng thì bỏ lớp âm, chạy lại lượt 2 chỉ với mẫu dương
    -> cổng M3: Otsu cắt quá 30% số hộp so với ngưỡng 0.23 thì quay về 0.23 (ảnh rất đông)
Không có ứng viên nào thì quay về đếm lượt 1 (B1).

run_pipeline nhận một "engine" có forward(img_t, text, pos_exemplars, neg_classes=...) và boxes_to_pixels,
nên test CPU dùng được engine giả. Bản thật là autoneg.countgd.CountGD.
Module này không import torch ở đầu file.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import yaml

from .anm import mine_negatives
from .cluster import cluster as run_cluster
from .config import Cfg, deep_update
from .countgd import cxcywh_to_xyxy
from .cpe import select_positive
from .forward_utils import removal_ratio, two_stage_keep
from .paths import REPO_ROOT
from .threshold import M3_GATE_R, pick_threshold


ANM_GATE_R = 0.5   # cổng an toàn của M2, giống run_autoneg.py --gate_rmax


def pipeline_config(cpe=True, anm=True, ast=True, gates=True, **override) -> Cfg:
    """Config đầy đủ lấy từ configs/base.yaml, bật/tắt 3 thành phần và hai cổng, ghi đè thêm nếu cần.
    Ví dụ: pipeline_config(anm=False, cpe={"alpha": 1.0})."""
    with open(REPO_ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["cpe"]["enabled"] = bool(cpe)
    cfg["anm"]["enabled"] = bool(anm)
    cfg["thr"]["mode"] = "otsu" if ast else "fixed"
    cfg["anm"]["neg_text"] = "empty"
    cfg["gates"] = dict(m3=bool(gates), m3_r=M3_GATE_R, anm=bool(gates), anm_r=ANM_GATE_R)
    return Cfg(deep_update(cfg, override))


def _cpe_cfg(cfg) -> Cfg:
    c, p = cfg["cpe"], cfg["pass1"]
    return Cfg(N=p["N"], m=c["m"], alpha=c["alpha"], cluster=c["cluster"], criterion=c["criterion"],
               exemplar_mode=c.get("exemplar_mode", "topm"))


def make_candidates(p1: dict, hw, tau_low: float, N: int, emb_source: str = "hs") -> dict:
    """Ứng viên từ đầu ra lượt 1 của engine (điểm trên token tên lớp, giống cách CountGD++ chọn pseudo-exemplar)."""
    order = np.argsort(-p1["cls"], kind="stable")
    q = np.array([i for i in order[:N] if p1["cls"][i] > tau_low], dtype=int)
    src = p1["emb_roi"] if emb_source == "roi" and p1.get("emb_roi") is not None else p1["emb"]
    return dict(boxes_xyxy=cxcywh_to_xyxy(p1["boxes"][q], hw), scores=np.asarray(p1["cls"], float)[q],
                emb=np.asarray(src, np.float32)[q], query_idx=q)


def select_pos_and_negs(cands: dict, cfg, text: str = "", confusers=None):
    """M1 + M2 trên ứng viên.  Trả (sel, negs).

    CPE tắt: mẫu dương là top-m theo điểm, chỉ lấy hộp > tau (giống B2).
    ANM bật mà CPE tắt: vẫn gom cụm để có nhãn, cụm dương là cụm chứa nhiều mẫu top-m nhất."""
    n = len(cands["scores"])
    tau = float(cfg["thr"]["tau"])
    m = int(cfg["cpe"]["m"])
    if cfg["cpe"]["enabled"]:
        sel = select_positive(cands, _cpe_cfg(cfg))
        # ít ứng viên (n <= m) thì select_positive lấy hết, kể cả hộp điểm thấp. min_pos_score (demo đặt 0.23,
        # giống B2) bỏ các hộp đó. Mặc định None để giữ đúng cấu hình đã chạy ra các số trong báo cáo.
        mps = cfg["cpe"].get("min_pos_score")
        if mps is not None:
            sel["pos_idx"] = [k for k in sel["pos_idx"] if cands["scores"][k] > float(mps)]
        # pos_rel (kế hoạch fix_bug 1.2): mẫu dương phải có điểm >= pos_rel * điểm cao nhất
        rel = cfg["cpe"].get("pos_rel")
        if rel is not None and n:
            top = float(np.max(cands["scores"]))
            sel["pos_idx"] = [k for k in sel["pos_idx"] if cands["scores"][k] >= float(rel) * top]
    else:
        pos_idx = [k for k in range(min(m, n)) if cands["scores"][k] > tau]
        labels = np.zeros(n, dtype=int)
        if cfg["anm"]["enabled"] and n >= 3:
            labels = run_cluster(cands["emb"], method=cfg["cpe"]["cluster"])
        best = int(np.bincount(labels[pos_idx]).argmax()) if pos_idx else 0
        sel = dict(pos_idx=pos_idx, labels=labels, best_cluster=best, quality={})

    negs = []
    if cfg["anm"]["enabled"] and n:
        negs = mine_negatives(cands, sel, Cfg(cfg["anm"]), confusers=confusers, positive_text=text)
    return sel, negs


def count_from_pass2(p2: dict, has_neg: bool, thr_cfg, m3_gate_r=None):
    """Điểm dùng để đếm: không có lớp âm thì lấy max mọi token (giống B1/B2), có lớp âm thì lấy điểm dương
    và lọc thêm tầng 2.  m3_gate_r: bật cổng M3 (chỉ có tác dụng khi ngưỡng là Otsu).
    Trả (keep, tau, score, m3_gated)."""
    score = p2["pos"] if has_neg else p2["all"]
    neg = p2["neg"] if has_neg else None
    tau = float(pick_threshold(np.asarray(score, float), Cfg(thr_cfg)))
    keep = two_stage_keep(score, neg, tau)
    tau0 = float(thr_cfg["tau"])
    if m3_gate_r is not None and thr_cfg["mode"] != "fixed" and tau != tau0:
        keep_fix = two_stage_keep(score, neg, tau0)
        n_fix, n_thr = int(keep_fix.sum()), int(keep.sum())
        # m3_min_n (kế hoạch fix_bug 1.4): chỉ bật cổng ở ảnh đông, ảnh vài vật vẫn dùng Otsu
        dense = n_fix >= int(thr_cfg.get("m3_min_n") or 0)
        if dense and (n_fix - n_thr) / max(n_fix, 1) > m3_gate_r:
            return keep_fix, tau0, score, True
    return keep, tau, score, False


def run_pipeline(engine, img_t, text, cfg, p1=None, with_baselines=True, confusers=None,
                 namer=None, pil=None, verifier=None) -> dict:
    """Chạy toàn bộ AutoNeg-Count trên một ảnh.  Hộp trả về ở dạng xyxy chuẩn hoá 0..1 để vẽ.
    namer + pil: bật M4 (autoneg.naming.ClipNamer và ảnh PIL gốc).
    verifier + pil: bước THỬ NGHIỆM, CLIP kiểm tra lại từng hộp đã đếm (autoneg.verify.ClipVerifier)."""
    t0 = time.time()
    hw = tuple(int(v) for v in img_t.shape[-2:])
    tau0 = float(cfg["thr"]["tau"])
    norm = np.array([hw[1], hw[0], hw[1], hw[0]], float)

    def to_norm(xyxy_px):
        return np.asarray(xyxy_px, float).reshape(-1, 4) / norm

    def det_norm(boxes_cxcywh):
        return cxcywh_to_xyxy(boxes_cxcywh, (1, 1))

    if p1 is None:
        p1 = engine.forward(img_t, text)
    out = dict(text=text, image_hw=hw, baselines={})

    # B1
    keep_b1 = np.asarray(p1["all"]) > tau0
    if with_baselines:
        out["baselines"]["B1"] = dict(count=int(keep_b1.sum()), boxes=det_norm(p1["boxes"][keep_b1]))

    cands = make_candidates(p1, hw, cfg["pass1"]["tau_low"], cfg["pass1"]["N"], cfg["pass1"].get("emb_source", "hs"))
    sel, negs = select_pos_and_negs(cands, cfg, text, confusers)
    pos_idx = list(sel["pos_idx"])

    # M4: CLIP đặt tên lớp âm; lớp âm mà CLIP thấy giống lớp cần đếm nhất thì bỏ
    vetoed = []
    if namer is not None and pil is not None and negs:
        from .naming import name_negatives
        named = name_negatives(negs, namer, pil, to_norm(cands["boxes_xyxy"]), text, veto=False)
        vetoed = [n for n in named if n["vetoed"]]
        negs = [n for n in named if not n["vetoed"]]

    # B2: top-3 theo điểm token tên lớp, > 0.23 (cách gốc của CountGD++)
    if with_baselines:
        order = np.argsort(-p1["cls"])
        b2_q = [int(i) for i in order[:3] if p1["cls"][i] > tau0]
        if b2_q:
            p2b = engine.forward(img_t, text, engine.boxes_to_pixels(p1["boxes"][b2_q], img_t))
            keep_b2 = np.asarray(p2b["all"]) > tau0
            out["baselines"]["B2"] = dict(count=int(keep_b2.sum()), boxes=det_norm(p2b["boxes"][keep_b2]),
                                          exemplars=det_norm(p1["boxes"][b2_q]))
        else:
            out["baselines"]["B2"] = dict(out["baselines"]["B1"], exemplars=np.zeros((0, 4)))

    # lượt 2 của phương pháp
    gates = cfg.get("gates") or {}
    m3_r = gates.get("m3_r") if gates.get("m3") else None
    neg_classes = [dict(text=n["text"], boxes=cands["boxes_xyxy"][n["idx"]]) for n in negs]
    if pos_idx or neg_classes:
        p2 = engine.forward(img_t, text, cands["boxes_xyxy"][pos_idx], neg_classes=neg_classes)
    else:
        p2 = p1
    keep, tau, score, m3_gated = count_from_pass2(p2, bool(neg_classes), cfg["thr"], m3_r)

    # cổng an toàn của M2: lớp âm loại quá nhiều thì nhiều khả năng nó chính là vật thật -> bỏ lớp âm
    anm_gated = False
    if neg_classes and gates.get("anm") and removal_ratio(score, p2["neg"], tau) > gates["anm_r"]:
        anm_gated = True
        neg_classes = []
        p2 = engine.forward(img_t, text, cands["boxes_xyxy"][pos_idx]) if pos_idx else p1
        keep, tau, score, m3_gated = count_from_pass2(p2, False, cfg["thr"], m3_r)

    # để giải thích: các hộp bị lớp âm loại (qua ngưỡng nhưng điểm âm cao hơn)
    removed = np.zeros(len(score), bool)
    if neg_classes:
        removed = (np.asarray(score) > tau) & ~keep

    # thử nghiệm: CLIP kiểm tra lại từng hộp đã đếm, bỏ hộp mà CLIP thấy là vật khác
    clip_check, clip_dropped = None, []
    if verifier is not None and pil is not None and keep.any():
        kidx = np.where(keep)[0]
        vkeep, clip_check = verifier(pil, det_norm(p2["boxes"][kidx]), text)
        clip_dropped = [dict(text=name, box=det_norm(p2["boxes"][kidx[j]:kidx[j] + 1])[0])
                        for j, name in clip_check["dropped"]]
        keep = keep.copy()
        keep[kidx[~vkeep]] = False

    out.update(
        count=int(keep.sum()),
        tau=tau,
        boxes=det_norm(p2["boxes"][keep]),
        scores=np.asarray(score)[keep],
        removed_by_neg=det_norm(p2["boxes"][removed]),
        pos_boxes=to_norm(cands["boxes_xyxy"][pos_idx]),
        negs_gated=[dict(text=n["text"], score=n["score"], dist=n["dist"],
                         boxes=to_norm(cands["boxes_xyxy"][n["idx"]])) for n in negs] if anm_gated else [],
        negs=[] if anm_gated else [dict(text=n["text"], score=n["score"], dist=n["dist"], clip_score=n.get("clip_score"),
                   boxes=to_norm(cands["boxes_xyxy"][n["idx"]])) for n in negs],
        m4_vetoed=[dict(text=n["text"], clip_score=n["clip_score"], clip_pos=n["clip_pos"],
                        boxes=to_norm(cands["boxes_xyxy"][n["idx"]])) for n in vetoed],
        cands=dict(boxes=to_norm(cands["boxes_xyxy"]), scores=cands["scores"],
                   labels=np.asarray(sel["labels"]), best_cluster=int(sel["best_cluster"]),
                   quality={int(k): round(float(v), 3) for k, v in sel.get("quality", {}).items()}),
        n_cand=int(len(cands["scores"])),
        m3_gated=bool(m3_gated),
        clip_check=clip_check,
        clip_dropped=clip_dropped,
        anm_gated=bool(anm_gated),
        time_s=round(time.time() - t0, 3),
    )
    return out


def predict(model, transform, sample, cfg, cache=None, device="cuda"):
    """Giao diện theo kế hoạch S7: một CountSample -> Prediction."""
    from PIL import Image

    from .countgd import CountGD
    from .types import Prediction

    engine = predict.__dict__.get("_engine")
    if engine is None or engine.model is not model:
        engine = CountGD(model, transform, device=device)
        predict._engine = engine
    img_t = engine.load_image(Image.open(sample["image_path"]).convert("RGB"))
    res = run_pipeline(engine, img_t, sample["text"], cfg, with_baselines=False,
                       confusers=sample.get("distractor_texts") if cfg["anm"].get("neg_text") == "oracle" else None)
    return Prediction(count=res["count"], boxes=res["boxes"], scores=res["scores"], pos_boxes=res["pos_boxes"],
                      negs=copy.deepcopy(res["negs"]), tau=res["tau"],
                      debug=dict(n_cand=res["n_cand"], quality=res["cands"]["quality"], time_s=res["time_s"]))

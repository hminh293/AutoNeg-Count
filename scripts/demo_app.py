"""[B - Bi Anh] Web demo AutoNeg-Count (Gradio).  PLAN: S11.

Người dùng đưa ảnh + tên vật cần đếm, bật/tắt từng thành phần M1 (CPE), M2 (ANM), M3 (AST), M4 (CLIP đặt tên
lớp âm) và hai cổng an toàn.
Web hiện song song 3 kết quả: B1 (CountGD++ chỉ chữ), B2 (CountGD++ + pseudo-exemplar top-3)
và AutoNeg-Count, kèm ảnh ứng viên lượt 1 tô màu theo cụm để thấy M1 chọn cụm nào, M2 lấy cụm nào làm lớp âm.

Chạy trên Colab (cần GPU, link công khai hết hạn sau 72 giờ):
  python scripts/demo_app.py --share
Chạy trên Modal, link cố định (xem modal_demo.py):
  modal deploy modal_demo.py
Chạy thử giao diện trên máy không có GPU (model giả, số đếm không có ý nghĩa):
  python scripts/demo_app.py --mock
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from autoneg.paths import countgd_root      # noqa: E402
from autoneg.predict import pipeline_config, run_pipeline   # noqa: E402

# màu theo cụm; cụm dương luôn vẽ màu xanh lá, lớp âm vẽ màu đỏ
CLUSTER_COLORS = [(31, 119, 180), (255, 127, 14), (148, 103, 189), (140, 86, 75), (227, 119, 194),
                  (127, 127, 127), (188, 189, 34), (23, 190, 207)]
GREEN, RED, YELLOW, DOT, GRAY = (0, 200, 83), (229, 57, 53), (255, 214, 0), (255, 23, 68), (160, 160, 160)

# (ảnh, tên vật, số lượng thật hoặc None, delta, điểm tối thiểu của cụm âm)
# Hai dòng cuối nới tham số M2 (delta 0.2, điểm 0.15) để thấy M2 + M4 chạy; tham số mặc định 0.3 / 0.2 là bộ
# đã dùng để chấm điểm, với nó M2 hiếm khi tìm được lớp âm.
EXAMPLES = [
    ("336.jpg", "strawberry", None, 0.3, 0.2),
    ("336.jpg", "blueberry", None, 0.3, 0.2),
    ("utensils.jpg", "fork", 7, 0.3, 0.2),
    ("black_and_white_marbles.jpg", "black marble", None, 0.3, 0.2),
    ("FOO_INTER_BEA2_PEP1_101_089_b3e939.jpg", "yellow soybean", None, 0.3, 0.2),
    ("birds_943.jpg", "bird", 100, 0.3, 0.2),
    ("birds_972.jpg", "bird", 488, 0.3, 0.2),
    ("utensils.jpg", "fork", 7, 0.2, 0.15),
    ("cars.jpg", "yellow car", None, 0.2, 0.15),
]

# ---------- vẽ ----------

def _scale(boxes, size):
    w, h = size
    return np.asarray(boxes, float).reshape(-1, 4) * [w, h, w, h]


def _font(size):
    from PIL import ImageFont
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _banner(img, text):
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    f = _font(max(16, img.size[0] // 28))
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
    pad = 8
    d.rectangle([0, 0, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad], fill=(0, 0, 0))
    d.text((pad - x0, pad - y0), text, fill=(255, 255, 255), font=f)


def draw_result(pil, title, dets, pos_ex=(), neg_ex=(), removed=(), neg_names=()):
    from PIL import ImageDraw
    img = pil.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    lw = max(2, img.size[0] // 300)
    r = max(3, img.size[0] // 160)
    for x0, y0, x1, y1 in _scale(removed, img.size):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        d.line([cx - r, cy - r, cx + r, cy + r], fill=GRAY, width=lw)
        d.line([cx - r, cy + r, cx + r, cy - r], fill=GRAY, width=lw)
    for x0, y0, x1, y1 in _scale(dets, img.size):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=DOT, outline=(255, 255, 255))
    for box in _scale(pos_ex, img.size):
        d.rectangle(list(box), outline=YELLOW, width=lw + 1)
    for box in _scale(neg_ex, img.size):
        d.rectangle(list(box), outline=RED, width=lw + 1)
    f = _font(max(12, img.size[0] // 45))
    for name, box in neg_names:                    # tên lớp âm do M4 đặt, ghi trên hộp đầu tiên của lớp
        if name:
            x0, y0 = _scale(box, img.size)[0][:2]
            tb = d.textbbox((x0, y0), name, font=f)
            ty = max(0, y0 - (tb[3] - tb[1]) - 6)
            d.rectangle([x0, ty, x0 + tb[2] - tb[0] + 6, ty + tb[3] - tb[1] + 6], fill=RED)
            d.text((x0 + 3 - (tb[0] - x0), ty + 3 - (tb[1] - y0)), name, fill=(255, 255, 255), font=f)
    _banner(img, title)
    return img


def draw_clusters(pil, res):
    """Ứng viên lượt 1, tô màu theo cụm: xanh lá là cụm dương, đỏ là cụm thành lớp âm."""
    from PIL import ImageDraw
    img = pil.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    c = res["cands"]
    if len(c["scores"]) == 0:
        _banner(img, "Không có ứng viên nào ở lượt 1")
        return img
    neg_boxes = [tuple(np.round(b, 5)) for n in res["negs"] for b in n["boxes"]]
    neg_labels = {int(lab) for lab, b in zip(c["labels"], c["boxes"]) if tuple(np.round(b, 5)) in neg_boxes}
    lw = max(2, img.size[0] // 350)
    f = _font(max(12, img.size[0] // 50))
    others = sorted({int(x) for x in c["labels"]} - {c["best_cluster"]} - neg_labels)
    color = {c["best_cluster"]: GREEN, **{k: RED for k in neg_labels},
             **{k: CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i, k in enumerate(others)}}
    for box, lab, s in zip(_scale(c["boxes"], img.size), c["labels"], c["scores"]):
        col = color[int(lab)]
        d.rectangle(list(box), outline=col, width=lw)
        d.text((box[0] + 2, box[1] + 1), f"{s:.2f}", fill=col, font=f)
    _banner(img, f"{len(c['scores'])} ứng viên lượt 1, {len(set(c['labels'].tolist()))} cụm")
    return img


# ---------- phân tích ----------

def describe(res, cfg, gt=None) -> str:
    """Giải thích từng bước bên trong pipeline (markdown)."""
    c = res["cands"]
    thr = "Otsu" if cfg["thr"]["mode"] == "otsu" else "cố định"
    L = [f"**Lượt 1.** CountGD++ chỉ nhận chữ, cho **{res['n_cand']}** ứng viên có điểm > {cfg['pass1']['tau_low']}."]
    if c["quality"] and cfg["cpe"]["enabled"]:
        q = ", ".join(f"cụm {k}: {v}" for k, v in sorted(c["quality"].items(), key=lambda kv: -kv[1]))
        L.append(f"**M1 - CPE.** Gom thành {len(c['quality'])} cụm, điểm cụm = điểm TB x số lượng^{cfg['cpe']['alpha']} "
                 f"({q}). Chọn **cụm {c['best_cluster']}**, lấy {len(res['pos_boxes'])} mẫu dương.")
    else:
        L.append(f"**M1 tắt.** Mẫu dương là {len(res['pos_boxes'])} hộp điểm cao nhất, giống B2.")
    if cfg["anm"]["enabled"]:
        shown = res["negs"] or res.get("negs_gated", [])
        if shown:
            for i, n in enumerate(shown, 1):
                name = f" CLIP đặt tên **{n['text']}**." if n.get("text") else ""
                L.append(f"**M2 - ANM, lớp âm {i}.** {len(n['boxes'])} mẫu, điểm TB {n['score']:.2f}, "
                         f"khác cụm dương {n['dist']:.2f} (ngưỡng {cfg['anm']['delta']}).{name}")
            if res.get("anm_gated"):
                L.append("**Cổng an toàn.** Lớp âm loại quá nửa số hộp nên bị bỏ, lượt 2 chạy lại chỉ với mẫu dương.")
            elif len(res["removed_by_neg"]):
                L.append(f"Lớp âm loại **{len(res['removed_by_neg'])}** hộp có điểm âm cao hơn điểm dương.")
            else:
                L.append("Lớp âm không trực tiếp loại hộp nào; số đếm đổi vì khi có lớp âm, model chấm lại điểm "
                         "dương và vật giống tụt xuống dưới ngưỡng.")
        elif not res.get("m4_vetoed"):
            L.append("**M2 - ANM.** Không có cụm nào đủ điều kiện làm lớp âm, lượt 2 chỉ dùng mẫu dương.")
        for n in res.get("m4_vetoed", []):
            L.append(f"**M4 - CLIP chặn một lớp âm.** Cụm {len(n['boxes'])} hộp được CLIP gọi là \"{n['text']}\" "
                     f"({n['clip_score']:.2f}) nhưng lại giống \"{res['text']}\" hơn ({n['clip_pos']:.2f}), "
                     "nên không dùng làm lớp âm.")
    else:
        L.append("**M2 tắt.** Lượt 2 không có lớp âm.")
    if res.get("m3_gated"):
        L.append(f"**M3 - AST, cổng M3.** Otsu cắt quá {int(cfg['gates']['m3_r'] * 100)}% số hộp so với 0.23 "
                 f"(thường gặp ở ảnh rất đông), nên giữ ngưỡng {res['tau']:.2f}.")
    else:
        L.append(f"**{'M3 - AST' if thr == 'Otsu' else 'M3 tắt'}.** Ngưỡng đếm {res['tau']:.3f} ({thr}).")
    if cfg.get("m4") and (res["negs"] or res.get("m4_vetoed")):
        L.append("**M4 - CLIP.** Lớp âm mang tên CLIP chọn trong danh sách tên vật (LVIS + FSC-147 train) "
                 "thay cho chuỗi rỗng.")
    elif cfg.get("m4"):
        L.append("**M4 - CLIP.** Bật nhưng không có lớp âm nào để đặt tên.")
    L.append(f"Thời gian {res['time_s']:.2f} s, gồm cả B1 và B2 để so sánh.")
    return "\n\n".join(L)


def count_cards(res, cfg, gt=None) -> str:
    """3 thẻ số đếm B1, B2, AutoNeg-Count (HTML)."""
    def badge(v):
        if gt is None:
            return ""
        e = v - gt
        cls = "ok" if e == 0 else ("over" if e > 0 else "under")
        word = "đúng" if e == 0 else ("dư" if e > 0 else "thiếu")
        return f'<span class="an-badge an-{cls}">{e:+d} ({word})</span>'

    on = [n for n, k in (("M1", cfg["cpe"]["enabled"]), ("M2", cfg["anm"]["enabled"]),
                         ("M3", cfg["thr"]["mode"] == "otsu"), ("M4", cfg.get("m4"))) if k]
    cards = [("B1", "CountGD++ chỉ chữ", res["baselines"]["B1"]["count"], ""),
             ("B2", "CountGD++ + mẫu top-3", res["baselines"]["B2"]["count"], ""),
             ("AutoNeg-Count", " + ".join(on) if on else "tắt hết thành phần", res["count"], " an-main")]
    html = ['<div class="an-cards">']
    for name, sub, v, extra in cards:
        html.append(f'<div class="an-card{extra}"><div class="an-name">{name}</div>'
                    f'<div class="an-num">{v}</div><div class="an-sub">{sub}</div>{badge(v)}</div>')
    html.append("</div>")
    if gt is not None:
        html.append(f'<div class="an-gt">Số lượng thật: <b>{gt}</b></div>')
    return "".join(html)


def analyze(engine, pil, text, use_cpe=True, use_anm=True, use_ast=True,
            alpha=0.5, delta=0.30, k_neg=2, neg_score_min=0.20, gt=None, use_m4=False, use_gates=True,
            namer=None):
    """Trả (thẻ số đếm HTML, ảnh B1, ảnh B2, ảnh AutoNeg-Count, ảnh cụm, giải thích markdown)."""
    if pil is None or not (text or "").strip():
        raise ValueError("Cần ảnh và tên vật cần đếm.")
    text = text.strip()
    cfg = pipeline_config(cpe=use_cpe, anm=use_anm, ast=use_ast, gates=use_gates)
    use_m4 = bool(use_m4 and use_anm and namer is not None)
    cfg["m4"] = use_m4
    cfg["cpe"]["alpha"] = float(alpha)
    cfg["anm"].update(delta=float(delta), K_neg=int(k_neg), neg_score_min=float(neg_score_min))
    img_t = engine.load_image(pil.convert("RGB"))
    res = run_pipeline(engine, img_t, text, cfg, namer=namer if use_m4 else None, pil=pil.convert("RGB"))

    gt = int(gt) if gt not in (None, "") and float(gt) > 0 else None
    b1, b2 = res["baselines"]["B1"], res["baselines"]["B2"]
    return (
        count_cards(res, cfg, gt),
        draw_result(pil, f"B1: {b1['count']}", b1["boxes"]),
        draw_result(pil, f"B2: {b2['count']}", b2["boxes"], b2["exemplars"]),
        draw_result(pil, f"AutoNeg-Count: {res['count']}", res["boxes"], res["pos_boxes"],
                    [b for n in res["negs"] for b in n["boxes"]], res["removed_by_neg"],
                    [(n["text"], n["boxes"][:1]) for n in res["negs"] if len(n["boxes"])]),
        draw_clusters(pil, res),
        describe(res, cfg, gt),
    )


# ---------- model ----------

class MockEngine:
    """Model giả để thử giao diện khi không có GPU: 2 nhóm vật xếp lưới, nhóm sau là vật giống."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        n, d = 900, 64
        self.kind = np.full(n, -1)
        self.kind[:12], self.kind[12:20] = 0, 1
        a, b = rng.normal(size=d), rng.normal(size=d)
        self.emb = 0.3 * rng.normal(size=(n, d))
        self.emb[self.kind == 0] += a
        self.emb[self.kind == 1] += b
        self.base = np.where(self.kind == 0, 0.55, np.where(self.kind == 1, 0.48, 0.03)) + 0.03 * rng.random(n)
        self.boxes = np.tile([0.5, 0.5, 0.07, 0.07], (n, 1)).astype(float)
        for i in range(20):
            self.boxes[i, :2] = [0.12 + 0.15 * (i % 6), 0.2 + 0.2 * (i // 6)]

    def load_image(self, pil):
        w, h = pil.size
        s = 800 / min(w, h)
        return np.zeros((3, int(h * s), int(w * s)))

    def boxes_to_pixels(self, boxes, img_t):
        from autoneg.countgd import cxcywh_to_xyxy
        return cxcywh_to_xyxy(boxes, img_t.shape[-2:])

    def _kinds(self, boxes_px, hw):
        b = np.asarray(boxes_px, float).reshape(-1, 4)
        c = np.stack([(b[:, 0] + b[:, 2]) / 2 / hw[1], (b[:, 1] + b[:, 3]) / 2 / hw[0]], 1)
        d = np.abs(self.boxes[:20, None, :2] - c[None]).sum(-1)
        return set(self.kind[d.argmin(0)].tolist())

    def forward(self, img_t, text, pos_exemplars=None, neg_texts=(), neg_classes=None):
        hw = img_t.shape[-2:]
        pos, neg = self.base.copy(), None
        if pos_exemplars is not None and len(pos_exemplars):
            for k in self._kinds(pos_exemplars, hw):
                pos[self.kind == k] += 0.08
        if neg_classes:
            neg = np.full(len(pos), 0.02)
            for c in neg_classes:
                for k in self._kinds(c["boxes"], hw):
                    neg[self.kind == k] = 0.9
        return dict(boxes=self.boxes, pos=pos, neg=neg, all=pos if neg is None else np.maximum(pos, neg),
                    cls=pos, emb=self.emb)


class MockNamer:
    """M4 giả: luôn đặt tên lớp âm là "look-alike"."""

    def name(self, pil, boxes, positive_text):
        return dict(text="look-alike", score=0.3, pos_score=0.2, is_positive=False)


def load_namer(mock=False):
    """CLIP cho M4. Ưu tiên bản đã tải sẵn trong CKPT_DIR/clip-vit-base-patch16."""
    if mock:
        return MockNamer()
    import os

    from autoneg.naming import ClipNamer
    from autoneg.paths import ckpt_dir
    if os.environ.get("AUTONEG_NAMER", "clip") == "siglip":     # SigLIP-SO400M (autoneg/siglip.py)
        from autoneg.siglip import SiglipNamer
        local = ckpt_dir() / "siglip-so400m-patch14-384"
        return SiglipNamer(local if (local / "config.json").exists() else None)
    local = ckpt_dir() / "clip-vit-base-patch16"
    return ClipNamer(local if (local / "config.json").exists() else None)


def make_namer(mock=False, disabled=False):
    """Nạp CLIP cho M4; lỗi (không có mạng, thiếu gói) thì demo vẫn chạy, chỉ tắt M4."""
    if disabled:
        return None
    try:
        return load_namer(mock)
    except Exception as e:                      # noqa: BLE001
        print(f"Không nạp được CLIP, tắt M4: {e}")
        return None


def load_engine(mock=False, ckpt=None):
    if mock:
        return MockEngine()
    from autoneg.countgd import CountGD
    from autoneg.model_io import load_countgdpp
    model, transform = load_countgdpp(ckpt=ckpt)
    return CountGD(model, transform)


# ---------- giao diện ----------

CSS = """
.gradio-container {max-width: 1280px !important; min-width: 0 !important; width: 100% !important; margin: 0 auto !important;}
main.app {min-width: 0 !important;}
#an-header {padding: 22px 26px; border-radius: 16px; background: #0f172a; color: #f8fafc; margin-bottom: 4px;}
#an-header h1 {margin: 0; font-size: 30px; letter-spacing: -0.5px; color: #f8fafc;}
#an-header p {margin: 6px 0 12px; color: #cbd5e1; font-size: 15px; max-width: 820px;}
.an-tags span {display: inline-block; font-size: 12px; padding: 3px 10px; margin: 0 6px 4px 0; border-radius: 999px;
  background: #1e293b; color: #a5b4fc; border: 1px solid #334155;}
.an-steps {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 10px 0 4px;}
.an-step {padding: 12px 14px; border-radius: 12px; border: 1px solid var(--border-color-primary);
  background: var(--block-background-fill);}
.an-step b {color: var(--color-accent); font-size: 13px;}
.an-step div {font-size: 13px; color: var(--body-text-color-subdued); margin-top: 3px; line-height: 1.4;}
.an-cards {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;}
.an-card {padding: 14px 16px; border-radius: 14px; border: 1px solid var(--border-color-primary);
  background: var(--block-background-fill);}
.an-card.an-main {border: 2px solid var(--color-accent); background: var(--color-accent-soft);}
.an-name {font-size: 13px; font-weight: 600; color: var(--body-text-color-subdued); text-transform: uppercase; letter-spacing: .4px;}
.an-num {font-size: 40px; font-weight: 700; line-height: 1.1; margin: 4px 0; color: var(--body-text-color);}
.an-sub {font-size: 12px; color: var(--body-text-color-subdued);}
.an-badge {display: inline-block; margin-top: 8px; font-size: 12px; font-weight: 600; padding: 2px 9px; border-radius: 999px;}
.an-ok {background: #dcfce7; color: #166534;} .an-over {background: #fee2e2; color: #991b1b;}
.an-under {background: #fef3c7; color: #92400e;}
.an-gt {margin-top: 8px; font-size: 13px; color: var(--body-text-color-subdued);}
.an-empty {padding: 28px; text-align: center; border: 1px dashed var(--border-color-primary); border-radius: 14px;
  color: var(--body-text-color-subdued); font-size: 14px;}
.an-legend {display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--body-text-color-subdued); margin: 2px 0;}
.an-legend i {display: inline-block; width: 14px; height: 14px; margin-right: 6px; vertical-align: -2px; border-radius: 3px;}
@media (max-width: 1000px) {.an-steps {grid-template-columns: repeat(2, 1fr);}}
@media (max-width: 760px) {.an-steps, .an-cards {grid-template-columns: 1fr;} .an-num {font-size: 32px;}}
"""

HEADER = """
<div id="an-header">
  <h1>AutoNeg-Count</h1>
  <p>Đếm vật thể zero-shot chỉ từ ảnh và tên vật, giảm lỗi đếm nhầm sang vật trông giống.
  Xây trên CountGD++, không huấn luyện thêm.</p>
  <div class="an-tags"><span>Zero-shot</span><span>Không cần huấn luyện</span><span>CountGD++ (Swin-B)</span>
  <span>CS331 - Thị giác máy tính nâng cao</span></div>
</div>
<div class="an-steps">
  <div class="an-step"><b>M1 - CPE</b><div>Gom ứng viên lượt 1 thành cụm, lấy mẫu dương ở cụm tốt nhất thay vì top-3 theo điểm.</div></div>
  <div class="an-step"><b>M2 - ANM</b><div>Cụm bị loại mà đủ khác cụm dương trở thành lớp âm, model tự gạt vật giống ra.</div></div>
  <div class="an-step"><b>M3 - AST</b><div>Ngưỡng Otsu tính riêng cho từng ảnh thay cho ngưỡng cố định 0.23, có cổng cho ảnh rất đông.</div></div>
  <div class="an-step"><b>M4 - CLIP</b><div>Đặt tên cho lớp âm và chặn lớp âm mà thực ra chính là vật cần đếm.</div></div>
</div>
"""

LEGEND = """
<div class="an-legend">
  <span><i style="background:#ff1744;border-radius:50%"></i>vật được đếm</span>
  <span><i style="border:3px solid #ffd600"></i>mẫu dương</span>
  <span><i style="border:3px solid #e53935"></i>mẫu âm do M2 tìm</span>
  <span><i style="background:#a0a0a0"></i>bị lớp âm loại (dấu x)</span>
  <span><i style="border:3px solid #00c853"></i>cụm dương (tab Cụm)</span>
</div>
"""

RESULTS = """
| FSC-147 test (1190 ảnh) | MAE | |
| --- | --- | --- |
| CountGD++ chỉ chữ (B1) | 16.55 | zero-shot thuần |
| CountGD++ + mẫu top-3 (B2) | 13.98 | zero-shot thuần |
| AutoNeg-Count M1 + M3 | **12.14** | zero-shot thuần, bootstrap có ý nghĩa |
| Code gốc CountGD++, thiết lập đầy đủ | 8.30 | mẫu tổng hợp + cắt ảnh |
| + M1 + M3 | **7.58** | -0.73 [-1.32, -0.13] |

Web này chạy chế độ zero-shot thuần (dòng 1 đến 3). M2 và M4 chạy đúng nhưng chưa làm giảm MAE trên toàn tập;
phần giảm sai số đến từ M1 và M3.
"""

EMPTY = '<div class="an-empty">Chọn một ảnh mẫu hoặc tải ảnh lên, gõ tên vật rồi bấm <b>Đếm</b>.</div>'


def _example_path(name):
    for d in (REPO / "demo_images", countgd_root() / "img"):
        if (d / name).exists():
            return d / name
    return None


def build_ui(engine, mock=False, namer=None):
    import gradio as gr

    namer_ok = namer is not None
    examples = [[str(_example_path(f)), t, g, d, n] for f, t, g, d, n in EXAMPLES if _example_path(f)]

    def run(pil, text, use_cpe, use_anm, use_ast, use_m4, use_gates, alpha, delta, k_neg, neg_score_min, gt):
        try:
            return analyze(engine, pil, text, use_cpe, use_anm, use_ast, alpha, delta, k_neg, neg_score_min, gt,
                           use_m4=use_m4, use_gates=use_gates, namer=namer)
        except ValueError as e:
            raise gr.Error(str(e))

    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate",
                           font=[gr.themes.GoogleFont("Be Vietnam Pro"), "system-ui", "sans-serif"])
    with gr.Blocks(title="AutoNeg-Count", theme=theme, css=CSS) as demo:
        gr.HTML(HEADER)
        if mock:
            gr.Markdown("> Đang chạy **model giả** để thử giao diện, số đếm không có ý nghĩa.")
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=280):
                with gr.Group():
                    inp = gr.Image(type="pil", label="Ảnh", height=300)
                    text = gr.Textbox(label="Tên vật cần đếm (tiếng Anh)", placeholder="ví dụ: strawberry", lines=1, max_lines=1)
                    gt = gr.Number(label="Số lượng thật, nếu biết (để 0 nếu không biết)", value=None, precision=0)
                with gr.Group():
                    with gr.Row():
                        use_cpe = gr.Checkbox(value=True, label="M1 - CPE")
                        use_anm = gr.Checkbox(value=True, label="M2 - ANM")
                        use_ast = gr.Checkbox(value=True, label="M3 - AST")
                    with gr.Row():
                        use_m4 = gr.Checkbox(value=namer_ok, interactive=namer_ok,
                                             label="M4 - CLIP đặt tên lớp âm" + ("" if namer_ok else " (không nạp được CLIP)"))
                        use_gates = gr.Checkbox(value=True, label="Cổng an toàn (M2, M3)")
                with gr.Accordion("Tham số nâng cao", open=False):
                    alpha = gr.Slider(0, 1, value=0.5, step=0.1, label="alpha (M1): mức ưu tiên cụm đông")
                    delta = gr.Slider(0, 1, value=0.3, step=0.05, label="delta (M2): độ khác tối thiểu của lớp âm")
                    k_neg = gr.Slider(0, 3, value=2, step=1, label="K_neg (M2): số lớp âm tối đa")
                    nsm = gr.Slider(0.1, 0.5, value=0.2, step=0.05, label="Điểm tối thiểu của cụm âm (M2)")
                with gr.Row():
                    clear = gr.ClearButton(value="Xoá")
                    btn = gr.Button("Đếm", variant="primary", scale=2)
                if examples:
                    gr.Examples(examples, inputs=[inp, text, gt, delta, nsm], label="Ảnh mẫu (bấm để nạp)",
                                examples_per_page=9)
            with gr.Column(scale=7, min_width=280):
                cards = gr.HTML(EMPTY)
                gr.HTML(LEGEND)
                with gr.Tabs():
                    with gr.Tab("So sánh B2 và AutoNeg-Count"):
                        with gr.Row():
                            o_b2 = gr.Image(label="B2", type="pil", show_label=False)
                            o_ours = gr.Image(label="AutoNeg-Count", type="pil", show_label=False)
                    with gr.Tab("B1: chỉ chữ"):
                        o_b1 = gr.Image(label="B1", type="pil", show_label=False)
                    with gr.Tab("Cụm ứng viên"):
                        o_cl = gr.Image(label="Ứng viên lượt 1 theo cụm", type="pil", show_label=False)
                with gr.Accordion("Bên trong pipeline", open=True):
                    o_md = gr.Markdown("Kết quả từng bước sẽ hiện ở đây.")
                with gr.Accordion("Kết quả của nhóm trên FSC-147", open=False):
                    gr.Markdown(RESULTS)
        gr.Markdown("<center><small>AutoNeg-Count - đồ án CS331. Mốc so sánh: CountGD++ (CVPR 2026).</small></center>")

        ins = [inp, text, use_cpe, use_anm, use_ast, use_m4, use_gates, alpha, delta, k_neg, nsm, gt]
        outs = [cards, o_b1, o_b2, o_ours, o_cl, o_md]
        btn.click(run, ins, outs)
        text.submit(run, ins, outs)
        clear.add([inp, text, gt, o_b1, o_b2, o_ours, o_cl])
        clear.click(lambda: (EMPTY, "Kết quả từng bước sẽ hiện ở đây."), None, [cards, o_md])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="Web demo AutoNeg-Count")
    ap.add_argument("--share", action="store_true", help="tạo link công khai (dùng trên Colab)")
    ap.add_argument("--mock", action="store_true", help="model giả, để thử giao diện không cần GPU")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--no_m4", action="store_true", help="không nạp CLIP (tắt hẳn M4)")
    a = ap.parse_args()

    print("Đang nạp model..." if not a.mock else "Chế độ model giả")
    engine = load_engine(a.mock, a.ckpt)
    demo = build_ui(engine, mock=a.mock, namer=make_namer(a.mock, a.no_m4))
    demo.queue().launch(share=a.share, server_name="0.0.0.0", server_port=a.port, show_api=False)


if __name__ == "__main__":
    main()

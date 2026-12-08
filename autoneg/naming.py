"""[AB] M4 - đặt tên cho lớp âm bằng CLIP (không huấn luyện).

M2 tìm được các cụm vật mà model nhầm là lớp cần đếm, nhưng chỉ đưa lại hộp mẫu, chữ đi kèm để rỗng.
CountGD++ nhận được cả tên của lớp âm, và tên giúp nó phân biệt tốt hơn. M4 cắt các hộp của cụm âm từ ảnh,
so ảnh cắt với một danh sách tên vật (configs/clip_vocab.txt: 1203 lớp LVIS và 90 lớp FSC-147 tập train,
không có lớp nào của val/test) và lấy tên khớp nhất làm chữ cho lớp âm.

M4 còn làm thêm một việc kiểm tra: nếu CLIP thấy ảnh cắt giống tên lớp cần đếm hơn mọi tên khác thì
cụm "âm" đó nhiều khả năng chính là vật thật (M1 chọn nhầm cụm hoặc cụm bị tách đôi), nên bỏ lớp âm đó đi
thay vì dùng nó để loại vật thật.

Tên quá gần tên lớp dương (trùng, chứa nhau, hoặc rất giống trong không gian chữ của CLIP) bị loại khỏi
danh sách chọn, để lớp âm không mang chính tên của thứ cần đếm.
"""
from __future__ import annotations

import numpy as np

from .paths import REPO_ROOT

PROMPT = "a photo of a {}."
DEFAULT_MODEL = "openai/clip-vit-base-patch16"


def load_vocab(path=None) -> list[str]:
    path = path or REPO_ROOT / "configs" / "clip_vocab.txt"
    words = [w.strip() for w in open(path, encoding="utf-8").read().splitlines()]
    return sorted({w for w in words if w and not w.startswith("#")})


def _stem(w: str) -> str:
    """Bỏ đuôi số nhiều tiếng Anh đơn giản: berries -> berry, boxes -> box, cars -> car."""
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ses", "xes", "zes", "ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _tokens(s: str) -> set[str]:
    return {_stem(t) for t in s.lower().replace("-", " ").split() if len(t) > 2}


def too_close(name: str, positive: str) -> bool:
    """Tên trùng hoặc chứa nhau với tên lớp dương (strawberry / strawberries, sea shell / shell)."""
    a, b = name.lower().strip(), positive.lower().strip()
    if not b:
        return False
    if a == b or _stem(a) == _stem(b) or a in b or b in a:
        return True
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta) and (ta <= tb or tb <= ta)


def crop_boxes(pil, boxes_norm_xyxy, pad=0.1, min_side=12):
    """Cắt các hộp (xyxy chuẩn hoá 0..1), nới thêm pad mỗi phía để CLIP thấy cả viền vật."""
    w, h = pil.size
    crops = []
    for x0, y0, x1, y1 in np.asarray(boxes_norm_xyxy, float).reshape(-1, 4):
        bw, bh = (x1 - x0) * w, (y1 - y0) * h
        l, t = max(0, x0 * w - pad * bw), max(0, y0 * h - pad * bh)
        r, b = min(w, x1 * w + pad * bw), min(h, y1 * h + pad * bh)
        if r - l >= min_side and b - t >= min_side:
            crops.append(pil.crop((int(l), int(t), int(r), int(b))))
    return crops


class ClipNamer:
    """Gọi name(pil, hộp, tên lớp dương) để lấy (tên, độ khớp, có phải chính lớp dương không)."""

    def __init__(self, model_dir=None, vocab=None, device=None, text_sim_max=0.92):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        src = str(model_dir or DEFAULT_MODEL)
        self.model = CLIPModel.from_pretrained(src).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(src)
        self.vocab = list(vocab or load_vocab())
        self.text_sim_max = text_sim_max
        self.vocab_emb = self._text(self.vocab)
        self._cache = {}

    def _text(self, names):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(names), 256):
                t = self.proc(text=[PROMPT.format(n) for n in names[i:i + 256]], return_tensors="pt", padding=True)
                e = self.model.get_text_features(**{k: v.to(self.device) for k, v in t.items()})
                out.append(torch.nn.functional.normalize(e.float(), dim=-1))
        return torch.cat(out)

    def _image(self, crops):
        torch = self.torch
        with torch.no_grad():
            x = self.proc(images=crops, return_tensors="pt")["pixel_values"].to(self.device)
            e = torch.nn.functional.normalize(self.model.get_image_features(pixel_values=x).float(), dim=-1)
        return torch.nn.functional.normalize(e.mean(0, keepdim=True), dim=-1)

    def _positive(self, text):
        if text not in self._cache:
            self._cache[text] = self._text([text])
        return self._cache[text]

    def name(self, pil, boxes_norm_xyxy, positive_text: str):
        crops = crop_boxes(pil, boxes_norm_xyxy)
        if not crops:
            return dict(text="", score=0.0, is_positive=False)
        img = self._image(crops)                                  # [1, d]
        pos = self._positive(positive_text)                       # [1, d]
        sims = (img @ self.vocab_emb.T)[0]                        # [V]
        text_sim = (pos @ self.vocab_emb.T)[0]
        allowed = [not too_close(n, positive_text) for n in self.vocab]
        mask = self.torch.tensor(allowed, device=sims.device) & (text_sim < self.text_sim_max)
        sims = sims.masked_fill(~mask, -1.0)
        best = int(sims.argmax())
        best_sim = float(sims[best])
        pos_sim = float((img @ pos.T)[0, 0])
        return dict(text=self.vocab[best], score=round(best_sim, 4), pos_score=round(pos_sim, 4),
                    is_positive=pos_sim >= best_sim)


def name_negatives(negs: list, namer, pil, boxes_norm_xyxy, positive_text: str, veto: bool = True) -> list:
    """Gán tên CLIP cho từng lớp âm. boxes_norm_xyxy: hộp của mọi ứng viên (chỉ số theo neg['idx']).
    veto=True: bỏ lớp âm mà CLIP cho là giống lớp dương nhất."""
    out = []
    for n in negs:
        r = namer.name(pil, np.asarray(boxes_norm_xyxy)[list(n["idx"])], positive_text)
        n = dict(n, text=r["text"], clip_score=r["score"], clip_pos=r.get("pos_score"), vetoed=r["is_positive"])
        if veto and r["is_positive"]:
            continue
        out.append(n)
    return out

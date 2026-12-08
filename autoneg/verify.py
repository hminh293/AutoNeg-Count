"""[A - Minh] THỬ NGHIỆM, chưa đánh giá trên tập dữ liệu nào: CLIP kiểm tra lại từng hộp đã đếm.

Vì sao có bước này: M1 và M2 chỉ dựa trên điểm và đặc trưng của CountGD++. Khi chính CountGD++ nhầm thì
chúng không sửa được, ví dụ "red car" (model coi như "car", đếm mọi xe) hay ảnh chỉ có một con voi và một
con hươu cao cổ ("elephant" ra 2, không đủ vật để tạo cụm âm).

Cách làm, sau khi pipeline đã đếm xong:
  1. Cắt từng hộp, CLIP chấm độ khớp s_i với "a photo of a <tên vật>".
  Tên bắt đầu bằng màu ("red car"): so thẳng từng hộp với các tên đổi màu ("white car", "gray car"...), hộp nào
  CLIP thấy giống màu khác hơn thì bỏ. Không dùng các bước 2-4. Trên ảnh bãi xe: "red car" 60 -> 7 (thật 7).
  2. Chia các hộp làm hai nhóm theo s_i (điểm chia tốt nhất, giống Otsu). Hai nhóm chênh nhau ít hơn gap_min
     thì coi như mọi hộp cùng một loại, giữ hết. Ảnh toàn chim thì dừng ở đây, không bỏ hộp nào.
  3. Đặt một tên cho cả nhóm thấp như M4 làm với lớp âm: trung bình ảnh cắt của nhóm, so với danh sách tên
     vật (bỏ tên quá gần tên cần đếm), cộng tên đổi màu nếu tên cần đếm bắt đầu bằng màu ("red car" ->
     "white car", "gray car"...). Ví dụ nhóm thấp của "elephant" được gọi là "giraffe".
  4. Hộp ở nhóm thấp chỉ bị bỏ khi CLIP thấy nó khớp tên đó (hoặc một tên đổi màu) hơn tên cần đếm.
So từng hộp với cả 1257 tên thì quá nhiễu (dâu bị gọi là "tomato", xe bị gọi là "parking meter"), nên chỉ so
với tên của nhóm. gap_min = 0.045 chọn bằng mắt trên khoảng 10 ảnh demo, CHƯA chọn trên tập val.
Hộp nhỏ hơn min_px điểm ảnh thì không xét (CLIP không nhìn rõ), luôn giữ.
"""
from __future__ import annotations

import numpy as np

from .naming import PROMPT, too_close

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "silver"]
SAME_COLOR = [{"gray", "grey", "silver"}, {"brown", "tan"}, {"pink", "magenta"}]   # không cho đấu nhau


def best_split(s: np.ndarray) -> float:
    """Ngưỡng chia mảng 1 chiều thành hai nhóm sao cho phương sai giữa hai nhóm lớn nhất."""
    v = np.sort(np.asarray(s, float))
    best, thr = -1.0, v[0]
    for k in range(1, len(v)):
        a, b = v[:k], v[k:]
        between = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if between > best:
            best, thr = between, (v[k - 1] + v[k]) / 2
    return float(thr)


def color_variants(text: str) -> list[str]:
    w = text.lower().split()
    if len(w) > 1 and w[0] in COLORS:
        same = next((g for g in SAME_COLOR if w[0] in g), {w[0]})
        return [" ".join([c] + w[1:]) for c in COLORS if c not in same]
    return []


class ClipVerifier:
    """Dùng chung model CLIP với M4 (autoneg.naming.ClipNamer)."""

    def __init__(self, namer, gap_min=0.045, min_px=16, pad=0.1):
        self.n = namer
        self.gap_min, self.min_px, self.pad = gap_min, min_px, pad

    def _crop_emb(self, crops):
        torch = self.n.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), 128):
                x = self.n.proc(images=crops[i:i + 128], return_tensors="pt")["pixel_values"].to(self.n.device)
                e = self.n.model.get_image_features(pixel_values=x).float()
                out.append(torch.nn.functional.normalize(e, dim=-1))
        return torch.cat(out)

    def __call__(self, pil, boxes_norm_xyxy, text):
        """Trả (keep: mảng bool, info: dict). info["dropped"] = [(chỉ số hộp, tên CLIP chọn)]."""
        boxes = np.asarray(boxes_norm_xyxy, float).reshape(-1, 4)
        keep = np.ones(len(boxes), bool)
        info = dict(checked=0, gap=0.0, dropped=[])
        w, h = pil.size
        crops, idx = [], []
        # màu vẫn nhìn được trên hộp nhỏ (xe bị cắt ở mép ảnh), nên luật màu xét cả hộp từ 4 px
        min_px = 4 if color_variants(text) else self.min_px
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            bw, bh = (x1 - x0) * w, (y1 - y0) * h
            if min(bw, bh) < min_px:
                continue
            l, t = max(0, x0 * w - self.pad * bw), max(0, y0 * h - self.pad * bh)
            r, b = min(w, x1 * w + self.pad * bw), min(h, y1 * h + self.pad * bh)
            crops.append(pil.crop((int(l), int(t), int(r), int(b))))
            idx.append(i)
        info["checked"] = len(idx)
        if len(idx) < 2:
            return keep, info

        torch = self.n.torch
        emb = self._crop_emb(crops)                                  # [k, d]
        s = (emb @ self.n._positive(text).T)[:, 0].cpu().numpy()     # độ khớp với tên cần đếm
        extra = color_variants(text)
        if extra:
            # tên có màu: CountGD++ gần như bỏ qua màu, nên hỏi CLIP thẳng từng hộp "red car" hay "white car"...
            sims = (emb @ self.n._text(extra).T)
            best = sims.max(dim=1)
            info["mode"] = "color"
            for j, k in enumerate(idx):
                if float(best.values[j]) > s[j]:
                    keep[k] = False
                    info["dropped"].append((int(k), extra[int(best.indices[j])]))
            return keep, info
        thr = best_split(s)
        lo = s < thr
        gap = float(s[~lo].mean() - s[lo].mean()) if lo.any() and (~lo).any() else 0.0
        info.update(gap=round(gap, 4), sim_hi=round(float(s[~lo].mean()), 4) if (~lo).any() else None,
                    sim_lo=round(float(s[lo].mean()), 4) if lo.any() else None)
        if gap < self.gap_min:
            return keep, info

        # bỏ tên quá gần tên cần đếm: trùng chữ, hoặc rất giống trong không gian chữ của CLIP (loài con, đồng nghĩa)
        text_sim = (self.n._positive(text) @ self.n.vocab_emb.T)[0].cpu().numpy()
        allowed = [k for k, v in enumerate(self.n.vocab)
                   if not too_close(v, text) and text_sim[k] < self.n.text_sim_max]
        names = [self.n.vocab[k] for k in allowed]
        alt = self.n.vocab_emb[allowed]
        extra = color_variants(text)
        if extra:
            names += extra
            alt = torch.cat([alt, self.n._text(extra)])
        lo_i = np.where(lo)[0]
        group = torch.nn.functional.normalize(emb[lo_i].mean(0, keepdim=True), dim=-1)
        g = int((group @ alt.T)[0].argmax())                         # tên của cả nhóm thấp
        cand = [g] + [len(names) - len(extra) + k for k in range(len(extra)) if len(names) - len(extra) + k != g]
        sims = emb[lo_i] @ alt[cand].T                               # [k_lo, số tên được so]
        best = sims.max(dim=1)
        info["group_name"] = names[g]
        for j, k in enumerate(lo_i):
            if float(best.values[j]) > s[k]:
                keep[idx[k]] = False
                info["dropped"].append((int(idx[k]), names[cand[int(best.indices[j])]]))
        return keep, info


__all__ = ["ClipVerifier", "best_split", "color_variants", "PROMPT"]

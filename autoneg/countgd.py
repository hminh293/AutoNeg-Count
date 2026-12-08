"""[AB] Bọc CountGD++ để gọi lượt 1 / lượt 2 gọn hơn và lấy thêm embedding query của decoder.  Cần GPU.

Không import torch ở đầu file, để các module CPU vẫn import được package autoneg.

Quy ước caption của CountGD++ (đã kiểm tra trong groundingdino_app.add_exemplar_tokens):
  "<lớp dương> . <lớp âm 1> . <lớp âm 2> . "
  exemplar dương chèn vào cụm 0, exemplar của lớp âm thứ i chèn vào cụm i+1.
  Lớp âm có chữ rỗng vẫn tạo được cụm riêng (" . "), exemplar âm chèn ngay trước dấu chấm của cụm đó.
Điểm dương = max logit trên các token tới dấu "." đầu tiên, điểm âm = max trên các token sau nó
(giống app.py::get_boxes_from_prediction).
"""
from __future__ import annotations

import numpy as np

DOT_TOKEN = 1012    # id của dấu "." trong BERT


class CountGD:
    """model, transform lấy từ autoneg.model_io.load_countgdpp."""

    def __init__(self, model, transform, device="cuda"):
        import torch
        self.torch = torch
        self.model = model
        self.transform = transform
        self.device = device
        self._hs = None
        self._fmap = None
        model.transformer.register_forward_hook(self._grab_hs)
        # đặc trưng thị giác thuần Swin-B trước decoder (kiểu CountSE), lấy lần gọi đầu của mỗi forward (ảnh chính)
        model.feature_map_proj.register_forward_hook(self._grab_fmap)

        from util.misc import nested_tensor_from_tensor_list     # của CountGD++
        self.nest = nested_tensor_from_tensor_list

    def _grab_hs(self, module, inputs, output):
        self._hs = output[0][-1].detach()          # lớp decoder cuối, [bs, 900, 256]

    def _grab_fmap(self, module, inputs, output):
        if self._fmap is None:
            self._fmap = output.detach()

    def load_image(self, pil_image):
        from .model_io import preprocess
        return preprocess(self.transform, pil_image).to(self.device)

    def _as_tensor(self, boxes):
        torch = self.torch
        if boxes is None:
            return torch.zeros((0, 4), device=self.device)
        if isinstance(boxes, torch.Tensor):
            return boxes.to(self.device, torch.float32)
        return torch.tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 4), device=self.device)

    def forward(self, img_t, text, pos_exemplars=None, neg_texts=(), neg_classes=None):
        """pos_exemplars: hộp xyxy pixel ảnh sau resize (Tensor hoặc mảng [k,4]).
        neg_texts: lớp âm chỉ có chữ (cách cũ, dùng trong demo NEG).
        neg_classes: list dict(text, boxes) - lớp âm có hộp mẫu, do M2 khai thác.

        Trả dict numpy: boxes [900,4] cxcywh chuẩn hoá, pos [900], neg [900] hoặc None,
        all [900] (max mọi token), cls [900] (max token tên lớp), emb [900,256] (decoder),
        emb_roi [900,256] (roi_align trên đặc trưng Swin-B trước decoder, như CountSE)."""
        torch = self.torch
        classes = [dict(text=t, boxes=None) for t in neg_texts] + list(neg_classes or [])
        # lớp âm không có chữ lẫn hộp thì không mang thông tin gì, bỏ đi
        classes = [c for c in classes if c.get("text") or (c.get("boxes") is not None and len(c["boxes"]))]

        caption = text + " . " + "".join(c.get("text", "") + " . " for c in classes)
        sample = self.nest(img_t.unsqueeze(0))
        neg_images, neg_ex = [], []
        for c in classes:
            neg_images.append(self.nest(img_t.unsqueeze(0)))
            neg_ex.append([self._as_tensor(c.get("boxes"))])

        self._fmap = None
        with torch.no_grad():
            out = self.model(sample, sample, [self._as_tensor(pos_exemplars)], neg_images, neg_ex,
                             captions=[caption])
            emb_roi = None
            if self._fmap is not None:
                from torchvision.ops import roi_align
                h, w = img_t.shape[-2:]
                bx = self._as_tensor(cxcywh_to_xyxy(out["pred_boxes"][0].float().cpu().numpy(), (h, w)))
                emb_roi = roi_align(self._fmap.float(), [bx], output_size=(1, 1), spatial_scale=1 / 8,
                                    aligned=True).flatten(1).cpu().numpy()       # [900, 256]

        logits = out["pred_logits"][0].sigmoid()
        ids = out["input_ids"][0].tolist()
        split = ids.index(DOT_TOKEN)
        pos = logits[:, : split + 1].max(dim=-1).values
        neg = logits[:, split + 1:].max(dim=-1).values if classes else None
        all_tok = logits.max(dim=-1).values
        cls_tok = logits[:, 1:split].max(dim=-1).values if split > 1 else all_tok
        return dict(
            boxes=out["pred_boxes"][0].float().cpu().numpy(),
            pos=pos.float().cpu().numpy(),
            neg=None if neg is None else neg.float().cpu().numpy(),
            all=all_tok.float().cpu().numpy(),
            cls=cls_tok.float().cpu().numpy(),
            emb=self._hs[0].float().cpu().numpy(),
            emb_roi=emb_roi,
            caption=caption,
        )

    def boxes_to_pixels(self, boxes_cxcywh, img_t):
        """Hộp chuẩn hoá -> xyxy pixel của ảnh sau resize (định dạng exemplar của CountGD++)."""
        h, w = img_t.shape[-2:]
        return self._as_tensor(cxcywh_to_xyxy(boxes_cxcywh, (h, w)))


def cxcywh_to_xyxy(boxes_cxcywh, hw) -> np.ndarray:
    h, w = float(hw[0]), float(hw[1])
    b = np.asarray(boxes_cxcywh, dtype=np.float64).reshape(-1, 4)
    cx, cy, bw, bh = b.T
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1) * [w, h, w, h]
    return np.clip(xyxy, 0, [w, h, w, h])

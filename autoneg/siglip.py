"""[A - Minh] SigLIP-SO400M thay cho CLIP ViT-B/16 ở M4 và bước kiểm tra từng hộp (kế hoạch fix_bug, Giai đoạn 2).

SigLIP huấn luyện bằng hàm mất mát sigmoid trên cặp ảnh-chữ, bản SO400M (ảnh 384 px) nhìn chi tiết tốt hơn
CLIP B/16 (ảnh 224 px) nhiều, nhất là màu và hình dạng nhỏ. Giao diện giống ClipNamer nên M4 (naming.py) và
ClipVerifier (verify.py) dùng được mà không phải sửa: chỉ khác cách nạp model và cách mã hoá chữ
(SigLIP cần đệm chữ đủ 64 token, padding="max_length").
Không import torch ở đầu file.
"""
from __future__ import annotations

from .naming import PROMPT, ClipNamer, load_vocab

DEFAULT_SIGLIP = "google/siglip-so400m-patch14-384"


class SiglipNamer(ClipNamer):
    def __init__(self, model_dir=None, vocab=None, device=None, text_sim_max=0.92):
        import torch
        from transformers import SiglipModel, SiglipProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        src = str(model_dir or DEFAULT_SIGLIP)
        self.model = SiglipModel.from_pretrained(src).to(self.device).eval()
        self.proc = SiglipProcessor.from_pretrained(src)
        self.vocab = list(vocab or load_vocab())
        self.text_sim_max = text_sim_max
        self.vocab_emb = self._text(self.vocab)
        self._cache = {}

    def _text(self, names):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(names), 256):
                t = self.proc(text=[PROMPT.format(n) for n in names[i:i + 256]], return_tensors="pt",
                              padding="max_length", truncation=True)
                e = self.model.get_text_features(input_ids=t["input_ids"].to(self.device))
                out.append(torch.nn.functional.normalize(e.float(), dim=-1))
        return torch.cat(out)

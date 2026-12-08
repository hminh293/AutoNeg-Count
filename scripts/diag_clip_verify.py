"""[A - Minh] Chẩn đoán bước thử nghiệm CLIP kiểm tra từng hộp (autoneg/verify.py).  Cần GPU.

Chạy pipeline (M1-M4, tham số mặc định) trên vài ảnh lẻ, rồi với mỗi hộp đã đếm ghi: độ khớp CLIP với tên cần
đếm, tên khác khớp nhất và độ khớp của nó. In ra JSON để chọn luật bỏ hộp.
  modal run modal_demo.py::diag
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

CASES = [("elephant_giraffe.png", "elephant"), ("cars.jpg", "red car"), ("cars.jpg", "car"), ("utensils.jpg", "fork"),
         ("utensils.jpg", "spoon"), ("336.jpg", "strawberry"), ("336.jpg", "blueberry"),
         ("black_and_white_marbles.jpg", "black marble"), ("black_and_white_marbles.jpg", "white marble"),
         ("FOO_INTER_BEA2_PEP1_101_089_b3e939.jpg", "yellow soybean"), ("cars.jpg", "yellow car")]


def main():
    import numpy as np
    from PIL import Image

    import demo_app
    from autoneg.naming import too_close
    from autoneg.predict import pipeline_config, run_pipeline
    from autoneg.verify import ClipVerifier, color_variants

    engine = demo_app.load_engine()
    namer = demo_app.make_namer()
    v = ClipVerifier(namer)
    torch = namer.torch
    out = []
    for f, text in CASES:
        pil = Image.open(REPO / "demo_images" / f).convert("RGB")
        cfg = pipeline_config()
        cfg["m4"] = True
        res = run_pipeline(engine, engine.load_image(pil), text, cfg, namer=namer, pil=pil)
        boxes = np.asarray(res["boxes"]).reshape(-1, 4)
        w, h = pil.size
        crops, idx = [], []
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            bw, bh = (x1 - x0) * w, (y1 - y0) * h
            if min(bw, bh) < v.min_px:
                continue
            crops.append(pil.crop((int(max(0, x0 * w - .1 * bw)), int(max(0, y0 * h - .1 * bh)),
                                   int(min(w, x1 * w + .1 * bw)), int(min(h, y1 * h + .1 * bh)))))
            idx.append(i)
        rec = dict(image=f, text=text, count=res["count"], boxes=[b.round(4).tolist() for b in boxes], items=[])
        if crops:
            emb = v._crop_emb(crops)
            s = (emb @ namer._positive(text).T)[:, 0].cpu().numpy()
            allowed = [k for k, n in enumerate(namer.vocab) if not too_close(n, text)]
            names = [namer.vocab[k] for k in allowed] + color_variants(text)
            alt = namer.vocab_emb[allowed]
            if color_variants(text):
                alt = torch.cat([alt, namer._text(color_variants(text))])
            sims = (emb @ alt.T)
            top = sims.topk(3, dim=1)
            for j, i in enumerate(idx):
                rec["items"].append(dict(i=i, s=round(float(s[j]), 4),
                                         alts=[(names[int(top.indices[j, k])], round(float(top.values[j, k]), 4))
                                               for k in range(3)]))
        out.append(rec)
        print(f, text, res["count"], len(idx), flush=True)
    print("JSON_START")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()

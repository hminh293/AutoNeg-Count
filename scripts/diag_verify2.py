"""[A - Minh] So các luật CLIP kiểm tra từng hộp trên ảnh demo, với CLIP B/16 và L/14.  Cần GPU.
  modal run modal_demo.py::diag2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

CASES = [("utensils.jpg", "fork", 7), ("cars.jpg", "red car", 7), ("cars.jpg", "yellow car", 8),
         ("elephant_giraffe.png", "elephant", 1), ("336.jpg", "strawberry", None), ("336.jpg", "blueberry", None),
         ("black_and_white_marbles.jpg", "black marble", None), ("black_and_white_marbles.jpg", "white marble", None),
         ("FOO_INTER_BEA2_PEP1_101_089_b3e939.jpg", "yellow soybean", None), ("birds_943.jpg", "bird", 100),
         ("cars.jpg", "car", None)]


def rules(namer, pil, boxes, text):
    import numpy as np
    from autoneg.naming import crop_boxes, too_close
    from autoneg.verify import ClipVerifier, color_variants
    torch = namer.torch
    v = ClipVerifier(namer)
    keep0, info = v(pil, boxes, text)
    crops = [crop_boxes(pil, b[None], min_side=1)[0] for b in boxes]
    emb = v._crop_emb(crops)
    s = (emb @ namer._positive(text).T)[:, 0]
    out = dict(r0=int(keep0.sum()), group=info.get("group_name"))
    cv = color_variants(text)
    if cv:
        alt = namer._text(cv)
        out["r1_color"] = int((s > (emb @ alt.T).max(1).values).sum())
    tsim = (namer._positive(text) @ namer.vocab_emb.T)[0]
    ok = torch.tensor([not too_close(n, text) for n in namer.vocab], device=tsim.device) & (tsim < namer.text_sim_max)
    sims = (emb @ namer.vocab_emb.T).masked_fill(~ok, -1)
    best = sims.max(1)
    out["r3_vocab"] = int((s > best.values).sum())
    names = {}
    for j in range(len(boxes)):
        if s[j] <= best.values[j]:
            n = namer.vocab[int(best.indices[j])]
            names[n] = names.get(n, 0) + 1
    out["r3_drop_names"] = sorted(names.items(), key=lambda x: -x[1])[:5]
    return out


def main():
    import numpy as np
    from PIL import Image
    import demo_app
    from autoneg.naming import ClipNamer
    from autoneg.predict import pipeline_config, run_pipeline

    engine = demo_app.load_engine()
    namers = {"B16": demo_app.make_namer(), "L14": ClipNamer(model_dir="openai/clip-vit-large-patch14")}
    out = []
    for f, text, gt in CASES:
        pil = Image.open(REPO / "demo_images" / f).convert("RGB")
        cfg = pipeline_config(); cfg["m4"] = True; cfg["cpe"]["min_pos_score"] = 0.23
        res = run_pipeline(engine, engine.load_image(pil), text, cfg, namer=namers["B16"], pil=pil)
        boxes = np.asarray(res["boxes"]).reshape(-1, 4)
        rec = dict(text=text, gt=gt, count=res["count"])
        for k, n in namers.items():
            rec[k] = rules(n, pil, boxes, text)
        out.append(rec)
        print("REC", json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

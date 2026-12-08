"""[A - Minh] So CLIP ViT-B/16 với SigLIP-SO400M (M4 + bước kiểm tra từng hộp) trên ảnh demo.  Cần GPU.
  modal run modal_demo.py::diag4
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from diag_fixbug import CASES  # noqa: E402

CASES = CASES + [("black_and_white_marbles.jpg", "white marble", None)]


def demo_cfg():
    from autoneg.predict import pipeline_config
    cfg = pipeline_config(pass1={"emb_source": "roi", "N": 128}, thr={"otsu_tie": "mid", "m3_min_n": 30})
    cfg["cpe"]["pos_rel"] = 0.7
    cfg["cpe"]["min_pos_score"] = 0.23
    cfg["m4"] = True
    return cfg


def main():
    import os
    from PIL import Image
    import demo_app
    from autoneg.predict import run_pipeline
    from autoneg.verify import ClipVerifier

    engine = demo_app.load_engine()
    namers = {"clip": demo_app.make_namer()}
    os.environ["AUTONEG_NAMER"] = "siglip"
    namers["siglip"] = demo_app.load_namer()
    vers = {k: ClipVerifier(n) for k, n in namers.items()}
    for f, text, gt in CASES:
        pil = Image.open(REPO / "demo_images" / f).convert("RGB")
        img_t = engine.load_image(pil)
        p1 = engine.forward(img_t, text)
        rec = dict(text=text, img=f[:10], gt=gt)
        for k in namers:
            t0 = time.time()
            r = run_pipeline(engine, img_t, text, demo_cfg(), p1=p1, namer=namers[k], pil=pil, verifier=vers[k],
                             with_baselines=False)
            cc = r["clip_check"] or {}
            noclip = r["count"] + len(r["clip_dropped"])
            rec[k] = (f"{noclip}->{r['count']} gap={cc.get('gap')} grp={cc.get('group_name')} "
                      f"negs={[n['text'] for n in r['negs']]} t={time.time() - t0:.1f}s")
        print("REC", json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

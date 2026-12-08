"""[A - Minh] So các bộ sửa của kế hoạch fix_bug (Giai đoạn 1) trên ảnh demo.  Cần GPU.
  modal run modal_demo.py::diag3
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

CASES = [("utensils.jpg", "fork", 7), ("utensils.jpg", "spoon", 7), ("cars.jpg", "red car", 7),
         ("cars.jpg", "yellow car", 8), ("cars.jpg", "gray car", None), ("cars.jpg", "pink car", 0),
         ("elephant_giraffe.png", "elephant", 1), ("elephant_giraffe.png", "giraffe", 1),
         ("elephant_giraffe.png", "zebra", 0), ("336.jpg", "strawberry", 16), ("336.jpg", "blueberry", None),
         ("black_and_white_marbles.jpg", "black marble", None), ("black_and_white_marbles.jpg", "white marble", None),
         ("FOO_INTER_BEA2_PEP1_101_089_b3e939.jpg", "yellow soybean", None), ("birds_943.jpg", "bird", 100),
         ("birds_972.jpg", "bird", 488)]

VARIANTS = {
    "A_cu": {},
    "B_roi": dict(pass1={"emb_source": "roi"}),
    "C_roi_fix": dict(pass1={"emb_source": "roi", "N": 128}, cpe={"pos_rel": 0.7},
                      thr={"otsu_tie": "mid", "m3_min_n": 30}),
    "D_C_mc1": dict(pass1={"emb_source": "roi", "N": 128}, cpe={"pos_rel": 0.7},
                    thr={"otsu_tie": "mid", "m3_min_n": 30}, anm={"min_cluster": 1}),
    "E_hs_fix": dict(pass1={"N": 128}, cpe={"pos_rel": 0.7}, thr={"otsu_tie": "mid", "m3_min_n": 30}),
}


def main():
    from PIL import Image
    import demo_app
    from autoneg.predict import pipeline_config, run_pipeline
    from autoneg.verify import ClipVerifier

    engine = demo_app.load_engine()
    namer = demo_app.make_namer()
    ver = ClipVerifier(namer)
    for f, text, gt in CASES:
        pil = Image.open(REPO / "demo_images" / f).convert("RGB")
        img_t = engine.load_image(pil)
        p1 = engine.forward(img_t, text)
        rec = dict(text=text, img=f[:12], gt=gt)
        for name, ov in VARIANTS.items():
            cfg = pipeline_config(**ov)
            cfg["cpe"]["min_pos_score"] = 0.23
            cfg["m4"] = True
            r = run_pipeline(engine, img_t, text, cfg, p1=p1, namer=namer, pil=pil, verifier=ver,
                             with_baselines=(name == "A_cu"))
            if name == "A_cu":
                rec["B1"], rec["B2"] = r["baselines"]["B1"]["count"], r["baselines"]["B2"]["count"]
            noclip = r["count"] + len(r["clip_dropped"])
            rec[name] = f"{noclip}/{r['count']} negs={[n['text'] for n in r['negs']]}{' G' if r['anm_gated'] else ''}"
        print("REC", json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

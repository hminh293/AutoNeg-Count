"""[A - Minh] Web demo AutoNeg-Count, bố cục theo app demo của tác giả CountGD++ (third_party/CountGDPlusPlus/app.py).

App tác giả bắt người dùng tự khoanh hộp mẫu dương (+) và mẫu âm (-). Ở đây người dùng chỉ đưa ảnh và tên vật:
M1 tự chọn mẫu dương (khung vàng), M2 tự tìm vật trông giống làm mẫu âm (khung đỏ), M4 (CLIP) đặt tên cho mẫu âm,
M3 tự chọn ngưỡng. Hộp màu cyan là vật được đếm, giống app tác giả.
Demo bật thêm bộ sửa Giai đoạn 1 trong Đồ_án/fix_bug/quy_trinh_khac_phuc_autoneg.md (chưa chạy lại benchmark,
các số trên FSC-147 trong bảng vẫn là bản cũ): emb roi_align Swin-B (kiểu CountSE), 128 ứng viên, mẫu dương phải
>= 0.7 điểm cao nhất, Otsu lấy giữa khoảng trống, cổng M3 chỉ bật khi ảnh có từ 30 vật.
Ô "Bước bổ sung: CLIP kiểm tra từng hộp" (autoneg/verify.py) mặc định bật trong demo, bỏ tích để xem riêng M1-M4.
Bước này chưa được đánh giá trên FSC-147 nên không có trong bảng kết quả. Tên có màu ("red car") thì CLIP so từng
hộp với tên đổi màu ("white car"...); tên không màu thì dùng luật chia hai nhóm. Hộp bị bỏ vẽ màu xám kèm tên CLIP chọn.

  python scripts/demo_web.py --share      Colab / máy có GPU
  python scripts/demo_web.py --mock       thử giao diện không cần GPU (model giả)
  modal deploy modal_demo.py              link cố định trên Modal
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import demo_app as base                                   # noqa: E402
from autoneg.predict import pipeline_config, run_pipeline  # noqa: E402

CYAN, YELLOW, RED, GRAY = (0, 255, 255), (255, 214, 0), (229, 57, 53), (150, 150, 150)

# ảnh, tên vật, số lượng thật (None nếu chưa đếm tay). Mọi ví dụ chạy cùng một bộ tham số mặc định
# (delta 0.3, điểm cụm âm 0.2), đúng bộ đã dùng để chấm điểm trên FSC-147, không chỉnh riêng cho ảnh nào.
EXAMPLES = [
    ("336.jpg", "strawberry", None),
    ("336.jpg", "blueberry", None),
    ("utensils.jpg", "fork", 7),
    ("black_and_white_marbles.jpg", "black marble", None),
    ("FOO_INTER_BEA2_PEP1_101_089_b3e939.jpg", "yellow soybean", None),
    ("birds_943.jpg", "bird", 100),
    ("birds_972.jpg", "bird", 488),
    ("cars.jpg", "red car", 7),
    ("elephant_giraffe.png", "elephant", 1),
]


def _label(d, f, x0, y0, name, color):
    tb = d.textbbox((0, 0), name, font=f)
    ty = max(0, y0 - (tb[3] - tb[1]) - 6)
    d.rectangle([x0, ty, x0 + tb[2] - tb[0] + 6, ty + tb[3] - tb[1] + 6], fill=color)
    d.text((x0 + 3 - tb[0], ty + 3 - tb[1]), name, fill=(255, 255, 255), font=f)


def draw(pil, dets_xyxy, pos=(), negs=(), dropped=()):
    """Vật được đếm: khung cyan như app tác giả. Mẫu dương tự chọn: vàng. Mẫu âm tự tìm: đỏ, kèm tên."""
    from PIL import ImageDraw
    img = pil.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    lw = max(2, img.size[0] // 300)
    for b in base._scale(dets_xyxy, img.size):
        d.rectangle(list(b), outline=CYAN, width=lw)
    for b in base._scale(pos, img.size):
        d.rectangle(list(b), outline=YELLOW, width=lw + 2)
    f = base._font(max(12, img.size[0] // 45))
    for name, boxes in negs:
        sb = base._scale(boxes, img.size)
        for b in sb:
            d.rectangle(list(b), outline=RED, width=lw + 2)
        if name and len(sb):
            _label(d, f, sb[0][0], sb[0][1], name, RED)
    for k, (name, box) in enumerate(dropped):       # hộp CLIP bỏ: xám, ghi tên ở tối đa 12 hộp cho đỡ rối
        b = base._scale(box, img.size)[0]
        d.rectangle(list(b), outline=GRAY, width=lw)
        if name and k < 12:
            _label(d, f, b[0], b[1], name, GRAY)
    return img


def count(engine, namer, image, text, use_cpe=True, use_anm=True, use_ast=True, use_m4=True, use_gates=True,
          delta=0.3, neg_score_min=0.2, gt=None, verifier=None, use_verify=False):
    """Trả (ảnh kết quả, số đếm, markdown giải thích)."""
    if image is None or not (text or "").strip():
        raise ValueError("Cần ảnh và tên vật cần đếm.")
    text = text.strip()
    image = image.convert("RGB")
    gt = int(gt) if gt not in (None, "") and float(gt) > 0 else None

    def err(n):
        if gt is None:
            return ""
        e = n - gt
        return f" (đúng số thật {gt})" if e == 0 else f" ({'dư' if e > 0 else 'thiếu'} {abs(e)} so với {gt})"

    # Bộ sửa Giai đoạn 1 của kế hoạch fix_bug (chọn trên ảnh demo, chưa chạy lại benchmark):
    # emb roi_align Swin-B trước decoder (kiểu CountSE), 128 ứng viên, mẫu dương >= 0.7 điểm cao nhất,
    # Otsu lấy giữa khoảng trống, cổng M3 chỉ bật khi ảnh có từ 30 vật.
    cfg = pipeline_config(cpe=use_cpe, anm=use_anm, ast=use_ast, gates=use_gates,
                          pass1={"emb_source": "roi", "N": 128}, thr={"otsu_tie": "mid", "m3_min_n": 30})
    cfg["cpe"]["pos_rel"] = 0.7
    cfg["anm"].update(delta=float(delta), neg_score_min=float(neg_score_min))
    cfg["cpe"]["min_pos_score"] = 0.23          # demo: không lấy hộp điểm thấp làm mẫu dương khi ít ứng viên
    use_m4 = bool(use_m4 and use_anm and namer is not None)
    cfg["m4"] = use_m4
    res = run_pipeline(engine, engine.load_image(image), text, cfg, namer=namer if use_m4 else None, pil=image,
                       verifier=verifier if use_verify else None)
    b1, b2 = res["baselines"]["B1"]["count"], res["baselines"]["B2"]["count"]
    md = (f"**AutoNeg-Count đếm {res['count']}**{err(res['count'])}. Cùng ảnh, cùng chữ: "
          f"CountGD++ chỉ chữ (B1) **{b1}**{err(b1)}; CountGD++ + mẫu top-3 (B2) **{b2}**{err(b2)}.\n\n"
          + base.describe(res, cfg))
    cc = res.get("clip_check")
    if cc is not None and cc.get("mode") == "color":
        n_drop = len(res["clip_dropped"])
        md += (f"\n\n**Bước bổ sung - CLIP kiểm tra màu.** CountGD++ gần như bỏ qua màu trong \"{text}\", nên CLIP "
               f"so từng hộp (xét {cc['checked']} hộp) với \"{text}\" và các tên đổi màu. Bỏ **{n_drop}** hộp CLIP thấy "
               f"giống màu khác hơn, còn {res['count']}. Bước này chưa được đánh giá trên FSC-147.")
    elif cc is not None:
        if res["clip_dropped"]:
            names = {}
            for d in res["clip_dropped"]:
                names[d["text"]] = names.get(d["text"], 0) + 1
            top = ", ".join(f"{k} ({v})" for k, v in sorted(names.items(), key=lambda kv: -kv[1])[:5])
            md += (f"\n\n**Bước bổ sung - CLIP kiểm tra từng hộp.** Xét {cc['checked']} hộp, chia hai nhóm theo độ "
                   f"khớp với \"{text}\" (chênh {cc['gap']:.3f}); CLIP gọi nhóm thấp là \"{cc.get('group_name', '')}\". "
                   f"Bỏ **{len(res['clip_dropped'])}** hộp khớp tên đó hơn \"{text}\": {top}. "
                   f"Số đếm sau bước này là {res['count']}. Bước này chưa được đánh giá trên tập dữ liệu nào.")
        else:
            md += (f"\n\n**Bước bổ sung - CLIP kiểm tra từng hộp.** Xét {cc['checked']} hộp, không bỏ hộp nào "
                   f"(độ khớp với \"{text}\" chênh giữa hai nhóm {cc['gap']:.3f}, dưới ngưỡng thì coi như cùng loại).")
    img = draw(image, res["boxes"], res["pos_boxes"], [(n["text"], n["boxes"]) for n in res["negs"]],
               [(d["text"], d["box"]) for d in res.get("clip_dropped", [])])
    return img, res["count"], md


HEADER = """
# <center>AutoNeg-Count: đếm vật thể zero-shot, tự tìm mẫu dương và mẫu âm</center>
<center><h3>Chỉ cần ảnh và tên vật, không phải khoanh hộp mẫu như app CountGD++.</h3>
<h3>Máy tự chọn mẫu dương (M1), tự tìm vật trông giống làm mẫu âm (M2), tự chọn ngưỡng cho từng ảnh (M3)
và đặt tên mẫu âm bằng CLIP (M4).</h3>
<h3>Kéo xuống dưới để thử các ảnh mẫu</h3></center>
<center>Xây trên CountGD++ (CVPR 2026), không huấn luyện thêm. Đồ án CS331 - Thị giác máy tính nâng cao.</center>
"""

LEGEND = """<div style="display:flex;flex-wrap:wrap;gap:16px;font-size:14px">
<span><span style="display:inline-block;width:14px;height:14px;border:3px solid #00ffff;vertical-align:-2px"></span> vật được đếm</span>
<span><span style="display:inline-block;width:14px;height:14px;border:3px solid #ffd600;vertical-align:-2px"></span> mẫu dương máy tự chọn (M1)</span>
<span><span style="display:inline-block;width:14px;height:14px;border:3px solid #e53935;vertical-align:-2px"></span> mẫu âm máy tự tìm (M2), tên do CLIP đặt (M4)</span>
<span><span style="display:inline-block;width:14px;height:14px;border:3px solid #969696;vertical-align:-2px"></span> hộp CLIP bỏ (thử nghiệm)</span>
</div>"""


def make_verifier(namer):
    """Bước thử nghiệm dùng chung CLIP với M4; không có CLIP thật (model giả, lỗi nạp) thì không có."""
    if namer is None or not hasattr(namer, "model"):
        return None
    from autoneg.verify import ClipVerifier
    return ClipVerifier(namer)


def build_ui(engine, namer=None, mock=False):
    import gradio as gr

    rows = [[str(base._example_path(f)), t, g] for f, t, g in EXAMPLES if base._example_path(f)]
    verifier = make_verifier(namer)

    with gr.Blocks(title="AutoNeg-Count", theme="soft",
                   head='<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=1">') as demo:
        gr.Markdown(HEADER)
        if mock:
            gr.Markdown("> Đang chạy **model giả** để thử giao diện, số đếm không có ý nghĩa.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Input Image", interactive=True,
                               value=rows[0][0] if rows else None)
                text = gr.Textbox(label="What would you like to count?", value=rows[0][1] if rows else "")
                gt = gr.Number(label="Số lượng thật, nếu biết (để trống nếu không biết)", value=None, precision=0)
                use_verify = gr.Checkbox(value=verifier is not None, interactive=verifier is not None,
                                         label="Bước bổ sung: CLIP kiểm tra từng hộp (chưa đánh giá trên FSC-147)"
                                               + ("" if verifier is not None else " - cần CLIP thật"))
                with gr.Accordion("Thành phần và tham số", open=False):
                    with gr.Row():
                        use_cpe = gr.Checkbox(value=True, label="M1 - chọn mẫu dương")
                        use_anm = gr.Checkbox(value=True, label="M2 - tìm mẫu âm")
                        use_ast = gr.Checkbox(value=True, label="M3 - ngưỡng Otsu")
                    with gr.Row():
                        use_m4 = gr.Checkbox(value=namer is not None, interactive=namer is not None,
                                             label="M4 - CLIP đặt tên mẫu âm")
                        use_gates = gr.Checkbox(value=True, label="Cổng an toàn")
                    delta = gr.Slider(0, 1, value=0.3, step=0.05, label="delta (M2): độ khác tối thiểu của mẫu âm")
                    nsm = gr.Slider(0.1, 0.5, value=0.2, step=0.05, label="Điểm tối thiểu của cụm âm (M2)")
            with gr.Column():
                out_img = gr.Image(label="Detected Instances", interactive=False)
                gr.HTML(LEGEND)
                out_n = gr.Number(label="Predicted Count")
                btn = gr.Button("Count", variant="primary")
                clear = gr.ClearButton()
                with gr.Accordion("Bên trong pipeline", open=True):
                    out_md = gr.Markdown("Bấm **Count** để xem máy làm gì ở từng bước.")
                with gr.Accordion("Kết quả của nhóm trên FSC-147", open=False):
                    gr.Markdown(base.RESULTS)
        gr.Examples(rows, inputs=[inp, text, gt],
                    label="Examples: bấm một dòng để nạp rồi bấm Count. Mọi ảnh dùng chung tham số mặc định.")

        def run(image, t, a1, a2, a3, a4, g, dl, n, gtv, v):
            try:
                return count(engine, namer, image, t, a1, a2, a3, a4, g, dl, n, gtv, verifier, v)
            except ValueError as e:
                raise gr.Error(str(e))

        ins = [inp, text, use_cpe, use_anm, use_ast, use_m4, use_gates, delta, nsm, gt, use_verify]
        btn.click(run, ins, [out_img, out_n, out_md])
        text.submit(run, ins, [out_img, out_n, out_md])
        clear.add([inp, text, gt, out_img, out_n])
    return demo


def main():
    ap = argparse.ArgumentParser(description="Web demo AutoNeg-Count (bố cục app tác giả)")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no_m4", action="store_true")
    a = ap.parse_args()
    engine = base.load_engine(a.mock)
    demo = build_ui(engine, base.make_namer(a.mock, a.no_m4), mock=a.mock)
    demo.queue().launch(share=a.share, server_name="0.0.0.0", server_port=a.port)


if __name__ == "__main__":
    main()

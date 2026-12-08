"""Web demo AutoNeg-Count (scripts/demo_web.py) trên Modal GPU, link cố định (không hết hạn như link gradio.live của Colab).

Dùng lại volume "autoneg-data" mà modal_app.py --stage prepare đã tải (trọng số CountGD++, BERT, CLIP).

  modal serve modal_demo.py     chạy thử, tắt terminal là dừng
  modal deploy modal_demo.py    triển khai, in ra link dạng https://<tài khoản>--autoneg-demo-web.modal.run

Không có ai mở web thì container tự tắt sau 5 phút, không tốn tiền GPU. Lần mở đầu tiên sau khi tắt mất khoảng
1 đến 2 phút để nạp model, nên trước buổi thuyết trình mở link sẵn và bấm thử một ảnh.
Tắt hẳn: modal app stop autoneg-demo
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

LOCAL_REPO = Path(__file__).resolve().parent
VOL = "/vol"
GPU = os.environ.get("AUTONEG_GPU", "L4")

app = modal.App("autoneg-demo")
vol = modal.Volume.from_name("autoneg-data", create_if_missing=True)

IGNORE = [
    ".git", "**/.git", "**/__pycache__", ".pytest_cache", ".venv", "results", "results_*", "checkpoints", "data",
    "*.zip", "notebooks", "third_party/CountGDPlusPlus/img", "third_party/CountSE",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "fonts-dejavu-core")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install(
        "transformers==4.39.1", "numpy==1.26.4", "timm", "addict", "yapf==0.40.1", "pycocotools",
        "opencv-python-headless<4.11", "scipy<1.15", "scikit-learn<1.7", "pandas<2.3", "pyyaml", "termcolor",
        "matplotlib<3.10", "colorlog", "filetype", "segment-anything", "pyarrow<17",
        "huggingface_hub<1", "pillow<11", "gradio>=5,<6", "fastapi", "gdown", "sentencepiece", "protobuf<5",
    )
    .env({"PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "LOKY_MAX_CPU_COUNT": "4", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(LOCAL_REPO, "/root/repo", ignore=IGNORE)
)


def setup_repo() -> Path:
    """Chép repo ra chỗ ghi được và vá deformable attention để chạy bản PyTorch thuần (không cần biên dịch CUDA)."""
    import glob
    import shutil

    repo = Path("/tmp/repo")
    if not repo.exists():
        shutil.copytree("/root/repo", repo, symlinks=True)
        old = "if torch.cuda.is_available() and value.is_cuda:"
        new = "if torch.cuda.is_available() and value.is_cuda and '_C' in globals():"
        for p in glob.glob(str(repo / "third_party/*/models*/GroundingDINO/ms_deform_attn.py")):
            s = Path(p).read_text()
            if old in s:
                Path(p).write_text(s.replace(old, new))
    os.environ.update(CKPT_DIR=f"{VOL}/checkpoints", COUNTGD_ROOT=str(repo / "third_party/CountGDPlusPlus"))
    return repo


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, cpu=4, memory=16384, timeout=3600,
              max_containers=1, scaledown_window=5 * 60)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    import sys

    import gradio as gr
    from fastapi import FastAPI

    repo = setup_repo()
    sys.path[:0] = [str(repo), str(repo / "scripts")]
    import demo_app
    import demo_web

    engine = demo_app.load_engine()
    namer = demo_app.make_namer()
    demo = demo_web.build_ui(engine, namer=namer)      # bố cục như app tác giả; bản nhiều tab cũ: demo_app.build_ui
    demo.queue(default_concurrency_limit=1)        # một GPU, xử lý lần lượt từng lượt bấm
    return gr.mount_gradio_app(app=FastAPI(), blocks=demo, path="/")


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, cpu=4, memory=16384, timeout=1800)
def diag():
    """Chẩn đoán bước CLIP kiểm tra từng hộp: modal run modal_demo.py::diag"""
    import sys
    repo = setup_repo()
    sys.path[:0] = [str(repo), str(repo / "scripts")]
    import diag_clip_verify
    diag_clip_verify.main()


@app.function(image=image, volumes={VOL: vol}, cpu=4, memory=16384, timeout=3600)
def prepare_demo():
    """Chỉ tải những gì demo cần (trọng số CountGD++, BERT, CLIP), không tải dữ liệu: modal run modal_demo.py::prepare_demo"""
    import subprocess
    v = Path(VOL) / "checkpoints"
    v.mkdir(parents=True, exist_ok=True)
    ck = v / "countgd_plusplus.pth"
    if not ck.exists():
        subprocess.run(f'gdown 1j6N22TtKu2NVcKpgfrf-sJHGeLDqs9hs -O "{ck}"', shell=True, check=False)
    vol.commit()
    bert = v / "bert-base-uncased"
    if not (bert / "config.json").exists():
        from transformers import BertModel, BertTokenizer
        BertTokenizer.from_pretrained("bert-base-uncased").save_pretrained(bert)
        BertModel.from_pretrained("bert-base-uncased").save_pretrained(bert)
    clip = v / "clip-vit-base-patch16"
    if not (clip / "config.json").exists():
        from transformers import CLIPModel, CLIPProcessor
        CLIPModel.from_pretrained("openai/clip-vit-base-patch16").save_pretrained(clip)
        CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16").save_pretrained(clip)
    sig = v / "siglip-so400m-patch14-384"
    if not (sig / "config.json").exists():
        from transformers import SiglipModel, SiglipProcessor
        SiglipModel.from_pretrained("google/siglip-so400m-patch14-384").save_pretrained(sig)
        SiglipProcessor.from_pretrained("google/siglip-so400m-patch14-384").save_pretrained(sig)
    vol.commit()
    st = {p.name: p.exists() and (p.stat().st_size if p.is_file() else True) for p in (ck, bert, clip, sig)}
    print("STATUS", st, flush=True)
    return st


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, cpu=4, memory=16384, timeout=1800)
def diag2():
    """So các luật CLIP kiểm tra hộp, CLIP B/16 và L/14: modal run modal_demo.py::diag2"""
    import sys
    os.environ["HF_HOME"] = f"{VOL}/hf"
    repo = setup_repo()
    sys.path[:0] = [str(repo), str(repo / "scripts")]
    import diag_verify2
    diag_verify2.main()
    vol.commit()


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, cpu=4, memory=16384, timeout=1800)
def diag3():
    """So các bộ sửa trong kế hoạch fix_bug: modal run modal_demo.py::diag3"""
    import sys
    repo = setup_repo()
    sys.path[:0] = [str(repo), str(repo / "scripts")]
    import diag_fixbug
    diag_fixbug.main()


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, cpu=4, memory=16384, timeout=1800)
def diag4():
    """So CLIP với SigLIP: modal run modal_demo.py::diag4"""
    import sys
    repo = setup_repo()
    sys.path[:0] = [str(repo), str(repo / "scripts")]
    import diag_siglip
    diag_siglip.main()

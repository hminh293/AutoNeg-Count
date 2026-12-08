"""Chạy toàn bộ thí nghiệm trên Modal: tái lập bài báo CountGD++ và phương pháp AutoNeg-Count của nhóm.

Phương pháp của nhóm không huấn luyện gì, "chạy hết" ở đây là suy luận và chấm điểm trên mọi bộ dữ liệu.

Thứ tự dùng (chạy từ thư mục gốc repo):

  1. Tải trọng số và dữ liệu vào volume "autoneg-data" (chỉ CPU, làm một lần):
       modal run modal_app.py --stage prepare
  2. Chạy thử vài ảnh mỗi tác vụ để bắt lỗi môi trường (khoảng 15 phút GPU):
       modal run modal_app.py --stage smoke
  3. Chạy đầy đủ phương pháp của nhóm trên mọi bộ dữ liệu, chạy nền nên tắt máy vẫn chạy tiếp:
       modal run --detach modal_app.py --stage ours
     FSC-147, PairTally, CARPK được chia thành nhiều phần chạy song song (SHARDS), rồi một bước gộp.
     Tái lập bài báo bằng code tác giả chạy riêng: --stage paper.
     Chỉ chạy vài nhóm: --only fsc147_val,pairtally
  4. Lấy kết quả về máy:
       modal volume get autoneg-data results ./results_modal

Bị ngắt giữa chừng thì chạy lại đúng lệnh cũ: các script của nhóm tự làm tiếp từ progress.jsonl,
riêng các tác vụ của tác giả sẽ chạy lại từ đầu tác vụ đó.
Log từng tác vụ: results/logs/<tác vụ>.log trong volume. Tổng hợp: results/REPORT.md.

Ước lượng (GPU L4, khoảng 0.8 USD/giờ): smoke dưới 1 USD, all khoảng 20 đến 25 giờ GPU,
chạy song song nhiều container nên mất khoảng 6 đến 8 tiếng đồng hồ.
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

LOCAL_REPO = Path(__file__).resolve().parent
VOL = "/vol"
GPU = os.environ.get("AUTONEG_GPU", "L4")

app = modal.App("autoneg-count")
vol = modal.Volume.from_name("autoneg-data", create_if_missing=True)

IGNORE = [
    ".git", "**/.git", "**/__pycache__", ".pytest_cache", ".venv", "results", "results_*", "checkpoints", "data",
    "*.zip", "third_party/CountGDPlusPlus/img", "third_party/CountSE/img",
    "third_party/CountSE/data/fsc147_gdino/fsc147_odvg", "third_party/CountSE/data/fsc147_gdino/fsc147_coco/coco_train*",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget", "unzip", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install(
        "transformers==4.39.1", "numpy==1.26.4", "timm", "addict", "yapf==0.40.1", "pycocotools",
        # ghim các gói đi cùng numpy 1.x (bản mới nhất của chúng đòi numpy 2)
        "opencv-python-headless<4.11", "scipy<1.15", "scikit-learn<1.7", "pandas<2.3", "pyarrow<17",
        "matplotlib<3.10", "pyyaml", "termcolor", "colorlog", "gdown", "tqdm", "pytest", "segment-anything",
        "huggingface_hub<1", "filetype", "pillow<11",
    )
    .env({"PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "LOKY_MAX_CPU_COUNT": "8", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(LOCAL_REPO, "/root/repo", ignore=IGNORE)
)

# ------------------------------------------------------------------ dữ liệu trong volume
GDRIVE = {
    "checkpoints/countgd_plusplus.pth": "1j6N22TtKu2NVcKpgfrf-sJHGeLDqs9hs",
    "checkpoints/countse/checkpoint_best_regular.pth": "1wJaWcrQB_z4LaQwApNChg_xN3DWvqfgP",
}
GDRIVE_ZIPS = {   # file zip -> thư mục cần có sau khi giải nén (tìm theo tên)
    "fscd147.zip": ("1m_v_hBwXH1NzcuUj_qa-ziKn-LYfUWA6", "FSC147_384_V2"),
    "super-crops.zip": ("1QyMfhPRp85La8URii8xL6wOoqcQpXhsD", "super-crops"),
    "synthetic_exemplars.zip": ("1XyE77D0bxEKDsPYvpaeD6KyXnSLye1Qg", "synthetic_exemplars"),
}
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"


def sh(cmd: str, check=True):
    import subprocess
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


def find_dir(root: Path, name: str):
    for p in sorted(root.rglob(name)):
        if p.is_dir() and "__MACOSX" not in p.parts:
            return p
    return None


@app.function(image=image, volumes={VOL: vol}, timeout=6 * 3600, cpu=4, memory=16384)
def prepare():
    """Tải mọi thứ vào volume. Chạy lại được: thứ gì đã có thì bỏ qua."""
    import json
    import shutil
    import zipfile

    v = Path(VOL)
    status = {}

    for rel, fid in GDRIVE.items():
        dst = v / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            sh(f'gdown {fid} -O "{dst}"', check=False)
        status[rel] = dst.exists()
    vol.commit()

    bert = v / "checkpoints" / "bert-base-uncased"
    if not (bert / "config.json").exists():
        from transformers import BertModel, BertTokenizer
        BertTokenizer.from_pretrained("bert-base-uncased").save_pretrained(bert)
        BertModel.from_pretrained("bert-base-uncased").save_pretrained(bert)
    status["bert"] = (bert / "config.json").exists()

    sam = v / "checkpoints" / "sam_vit_h_4b8939.pth"
    if not sam.exists():
        sh(f'wget -q "{SAM_URL}" -O "{sam}.part" && mv "{sam}.part" "{sam}"', check=False)
    status["sam"] = sam.exists()
    vol.commit()

    fscd = v / "data" / "fscd147"
    fscd.mkdir(parents=True, exist_ok=True)
    for zname, (fid, want) in GDRIVE_ZIPS.items():
        if (fscd / want).exists():
            status[want] = True
            continue
        z = Path("/tmp") / zname
        sh(f'gdown {fid} -O "{z}"', check=False)
        if z.exists():
            tmp = Path("/tmp/unz") / want
            shutil.rmtree(tmp, ignore_errors=True)
            with zipfile.ZipFile(z) as f:
                f.extractall(tmp)
            found = find_dir(tmp, want)
            if found is None and want != "FSC147_384_V2":
                found = tmp
            if found is not None:
                shutil.move(str(found), str(fscd / want))
            z.unlink()
        status[want] = (fscd / want).exists()
        vol.commit()

    imgs = v / "data" / "images"
    imgs.mkdir(parents=True, exist_ok=True)
    if not (imgs / "bloodcell").exists():
        sh(f'git clone -q --depth 1 https://github.com/draaslan/blood-cell-detection-dataset "{imgs}/bloodcell"',
           check=False)
    status["bloodcell"] = len(list((imgs / "bloodcell").rglob("*.png"))) if (imgs / "bloodcell").exists() else 0
    vol.commit()

    omni = imgs / "omnicount"
    need = {im["file_name"] for im in json.loads(Path(
        "/root/repo/third_party/CountGDPlusPlus/data/omnicount_fruits_test/_annotations.coco.json").read_text())["images"]}
    ext = json.loads(Path("/root/repo/third_party/CountGDPlusPlus/data/omnicount_fruits_test/external_exemplars.json")
                     .read_text())
    need |= {e["image"] for e in ext.values()}
    have = {p.name for p in omni.rglob("*")} if omni.exists() else set()
    if not need <= have:
        try:
            from huggingface_hub import hf_hub_download
            z = hf_hub_download("cvssp/OmniCount-191", "OmniCount-191.zip", repo_type="dataset", local_dir="/tmp/hf")
            omni.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z) as f:
                for m in f.namelist():
                    if Path(m).name in need and "__MACOSX" not in m:
                        (omni / Path(m).name).write_bytes(f.read(m))
        except Exception as e:  # noqa: BLE001
            print("Không tải được OmniCount:", e)
    status["omnicount"] = f"{len(need & {p.name for p in omni.rglob('*')}) if omni.exists() else 0}/{len(need)}"
    vol.commit()

    # ShanghaiTech: repo gốc chỉ có link Dropbox/Baidu, dùng bản parquet trên Hugging Face
    # (KTAEHWA/shanghaitech-crowd-counting, 182 + 316 ảnh test như bản gốc). Số đếm ghi lại thành .mat
    # đúng cấu trúc mà test_shanghai_tech.py đọc: image_info[0,0]['number'][0,0].
    st = v / "data" / "ShanghaiTech"
    for part in ("A", "B"):
        d = st / f"part_{part}" / "test_data"
        if (d / "images").exists() and any((d / "images").glob("*.jpg")):
            continue
        try:
            import numpy as np
            import pandas as pd
            import scipy.io as sio
            from huggingface_hub import hf_hub_download, list_repo_files
            repo_id = "KTAEHWA/shanghaitech-crowd-counting"
            fname = next(x for x in list_repo_files(repo_id, repo_type="dataset")
                         if x.startswith(f"data/part_{part}_test_data") and x.endswith(".parquet"))
            f = hf_hub_download(repo_id, fname, repo_type="dataset", local_dir="/tmp/hf_sht")
            df = pd.read_parquet(f)
            (d / "images").mkdir(parents=True, exist_ok=True)
            (d / "ground-truth").mkdir(parents=True, exist_ok=True)
            for _, r in df.iterrows():
                name = Path(r["file_name"]).name
                (d / "images" / name).write_bytes(r["image"]["bytes"])
                info = np.empty((1, 1), dtype=[("location", "O"), ("number", "O")])
                info[0, 0]["location"] = np.zeros((0, 2))
                info[0, 0]["number"] = np.array([[int(r["count"])]])
                cell = np.empty((1, 1), dtype=object)
                cell[0, 0] = info
                sio.savemat(d / "ground-truth" / f"GT_{Path(name).stem}.mat", {"image_info": cell})
        except Exception as e:  # noqa: BLE001
            print(f"Không tải được ShanghaiTech part {part}:", e)
    for part in ("A", "B"):
        d = st / f"part_{part}" / "test_data" / "images"
        status[f"shanghaitech_{part}"] = len(list(d.glob("*.jpg"))) if d.exists() else 0

    # PairTally: nhãn trong repo GitHub, ảnh trên Google Drive (theo README của repo)
    pt = v / "data" / "pairtally"
    if not (pt / "annotations" / "pairtally_annotations_simple.json").exists():
        sh('rm -rf /tmp/pt && git clone -q --depth 1 https://github.com/bbvisual/PairTally_Benchmark /tmp/pt',
           check=False)
        found = next(iter(Path("/tmp/pt").rglob("pairtally_annotations_simple.json")), None)
        if found is not None:
            (pt / "annotations").mkdir(parents=True, exist_ok=True)
            for f in found.parent.glob("*.json"):
                shutil.copy(f, pt / "annotations" / f.name)
    n_img = len([p for p in (pt / "images").rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]) \
        if (pt / "images").exists() else 0
    if n_img < 600:
        z = Path("/tmp/pairtally.zip")
        sh(f'gdown 1TnenXS4yFicjo81NnmClfzgc8ltmmeBv -O "{z}"', check=False)
        if z.exists():
            (pt / "images").mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z) as f:
                for m in f.namelist():
                    if Path(m).suffix.lower() in (".jpg", ".jpeg", ".png") and "__MACOSX" not in m:
                        (pt / "images" / Path(m).name).write_bytes(f.read(m))
            z.unlink()
    status["pairtally_images"] = len(list((pt / "images").glob("*"))) if (pt / "images").exists() else 0
    vol.commit()

    # CLIP cho M4
    clip = v / "checkpoints" / "clip-vit-base-patch16"
    if not (clip / "config.json").exists():
        from transformers import CLIPModel, CLIPProcessor
        CLIPModel.from_pretrained("openai/clip-vit-base-patch16").save_pretrained(clip)
        CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16").save_pretrained(clip)
    status["clip"] = (clip / "config.json").exists()
    vol.commit()

    # CARPK test: chỉ có trên Activeloop (deeplake), xuất ra ảnh + counts.json. Lỗi thì bỏ qua bộ này.
    ck = v / "data" / "carpk" / "test"
    if not (ck / "counts.json").exists():
        sh('pip install -q "deeplake<4"', check=False)
        sh(f'python /root/repo/scripts/dump_carpk.py --out "{ck}"', check=False)
    status["carpk"] = len(json.loads((ck / "counts.json").read_text())) if (ck / "counts.json").exists() else 0
    vol.commit()

    d = fscd / "FSC147_384_V2" / "images_384_VarV2"
    status["fsc147_images"] = len(list(d.glob("*.jpg"))) if d.exists() else 0
    (v / "data" / "STATUS.json").write_text(json.dumps(status, indent=2, ensure_ascii=False))
    vol.commit()
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return status


# ------------------------------------------------------------------ chạy một tác vụ
def setup_workspace(results: str) -> tuple:
    """Chép repo ra chỗ ghi được, vá deformable attention như trên Colab, nối dữ liệu trong volume vào."""
    import glob
    import json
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

        v = Path(VOL)
        cgd = repo / "third_party" / "CountGDPlusPlus"

        def link(dst: Path, src: Path):
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src)

        link(cgd / "checkpoints", v / "checkpoints")
        for name in ("FSC147_384_V2", "super-crops", "synthetic_exemplars"):
            link(cgd / "data" / "fscd147" / name, v / "data" / "fscd147" / name)
        link(cgd / "data" / "ShanghaiTech", v / "data" / "ShanghaiTech")
        for folder, src in (("blood_cell_detection", "bloodcell"), ("omnicount_fruits_test", "omnicount")):
            index = {p.name: p for p in (v / "data" / "images" / src).rglob("*") if p.is_file()}
            ann = json.loads((cgd / "data" / folder / "_annotations.coco.json").read_text())
            for im in ann["images"]:
                if im["file_name"] in index:
                    link(cgd / "data" / folder / im["file_name"], index[im["file_name"]])

    env = dict(os.environ, CKPT_DIR=f"{VOL}/checkpoints", RESULTS_DIR=f"{VOL}/{results}", DATA_ROOT=f"{VOL}/data",
               FSC147_ROOT=f"{VOL}/data/fscd147/FSC147_384_V2", COUNTGD_ROOT=str(repo / "third_party/CountGDPlusPlus"),
               COUNTSE_ROOT=str(repo / "third_party/CountSE"))
    return repo, env


def _run_job(name: str, cmds: list, results: str) -> dict:
    import subprocess
    import threading
    import time

    try:                                  # container dùng lại có thể còn bản volume cũ, chưa thấy file máy khác ghi
        vol.reload()
    except Exception as e:  # noqa: BLE001
        print("reload lỗi:", e)
    repo, env = setup_workspace(results)
    log =Path(VOL) / results / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def autosave():                       # lưu volume định kỳ để không mất tiến độ nếu container chết
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print("commit lỗi:", e)

    threading.Thread(target=autosave, daemon=True).start()
    t0 = time.time()
    status = dict(name=name, ok=True, failed=None)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {name}\n")
        for cmd in cmds:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            print(f"[{name}] $", " ".join(cmd), flush=True)
            proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                f.write(line)
                print(f"[{name}] {line}", end="", flush=True)
            proc.wait()
            if proc.returncode:
                status.update(ok=False, failed=" ".join(cmd), code=proc.returncode)
                f.write(f"!!! lỗi mã {proc.returncode}\n")
                break
    stop.set()
    status["minutes"] = round((time.time() - t0) / 60, 1)
    vol.commit()
    print(f"[{name}] xong: {status}", flush=True)
    return status


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, timeout=20 * 3600, cpu=8, memory=32768)
def run_gpu(name: str, cmds: list, results: str) -> dict:
    return _run_job(name, cmds, results)


@app.function(image=image, volumes={VOL: vol}, timeout=2 * 3600, cpu=4, memory=16384)
def run_cpu(name: str, cmds: list, results: str) -> dict:
    return _run_job(name, cmds, results)


# ------------------------------------------------------------------ danh sách tác vụ
def plan(limit: int = 0, shards: dict | None = None):
    """Trả (tác vụ tái lập bài báo, các nhóm tác vụ của nhóm, bước viết báo cáo)."""
    shards = shards or SHARDS
    lim = ["--limit", str(limit)] if limit else []
    py = ["python", "-u"]
    paper = {
        f"paper_{t}": [py + ["scripts/run_paper_countgdpp.py", "--task", t] + lim]
        for t in ("fscd147_text", "fscd147_exemplar", "fscd147_multimodal", "bloodcell", "omnicount",
                  "fscd147_text_m1", "fscd147_text_m3", "fscd147_text_m1m3")
    }
    paper["paper_crowd"] = [py + ["scripts/run_paper_countgdpp.py", "--task", t] + lim
                            for t in ("shanghaitech_a", "shanghaitech_b")]
    paper["paper_carpk"] = [["pip", "install", "-q", "deeplake[torch]<4"],
                            ["env", "PYTHONPATH=/tmp/repo/scripts/compat"] + py
                            + ["scripts/run_paper_countgdpp.py", "--task", "carpk"] + lim]

    # Phương pháp của nhóm: mỗi nhóm = (các phần chạy song song, bước gộp, tác vụ chạy sau khi gộp xong).
    # Mỗi phần chạy cả chuỗi B1/B2 -> M1+M3 -> M1+M2+M3 -> thêm M4 cho phần ảnh của nó (các bước sau chỉ cần
    # cache của chính ảnh đó). Bước gộp chạy lại chuỗi không chia phần: ảnh nào xong rồi thì bỏ qua, chỉ ghi CSV.
    def fsc_chain(split, shard=None, k=1):
        sh_ = ["--shard", str(shard), "--num_shards", str(k)] if shard is not None and k > 1 else []
        return [py + ["scripts/run_baselines.py", "--split", split] + lim + sh_,
                py + ["scripts/run_m1_m3.py", "--split", split, "--with_b2"] + lim + sh_,
                py + ["scripts/run_autoneg.py", "--split", split] + lim + sh_,
                py + ["scripts/run_autoneg.py", "--split", split, "--neg_text", "clip"] + lim + sh_]

    def ds_cmd(name, shard=None, k=1):
        sh_ = ["--shard", str(shard), "--num_shards", str(k)] if shard is not None and k > 1 else []
        images = {"bloodcell": f"{VOL}/data/images/bloodcell", "omnicount_fruits": f"{VOL}/data/images/omnicount"}
        extra = ["--images", images[name]] if name in images else []
        return [py + ["scripts/run_dataset.py", "--dataset", name] + extra + lim + sh_]

    groups = {}
    for split in ("val", "test"):
        k = shards["fsc147"]
        groups[f"fsc147_{split}"] = dict(
            parts={f"fsc147_{split}_p{i}": fsc_chain(split, i, k) for i in range(k)} if k > 1 else {},
            merge=fsc_chain(split), after={})
        groups[f"b3_{split}"] = dict(parts={}, merge=[py + ["scripts/run_countse_eval.py", "--split", split] + lim],
                                     after={})
    for name in ("pairtally", "bloodcell", "omnicount_fruits", "shanghaitech_a", "shanghaitech_b", "carpk"):
        k = shards.get(name, 1)
        groups[name] = dict(parts={f"{name}_p{i}": ds_cmd(name, i, k) for i in range(k)} if k > 1 else {},
                            merge=ds_cmd(name), after={})

    # ablation và các biến thể chỉ chạy trên val (chọn cấu hình trên val, test chạy một lần)
    abl = {}
    for extra in (["--criterion", "size_only"], ["--alpha", "1.0"], ["--alpha", "0"], ["--cluster", "kmeans_cos"]):
        abl["abl_m1_" + "_".join(extra).replace("--", "")] = [
            py + ["scripts/run_m1_m3.py", "--split", "val"] + extra + lim]
    for extra in (["--no_cpe"], ["--delta", "0.05"], ["--delta", "0.1"], ["--delta", "0.15"], ["--delta", "0.2"],
                  ["--delta", "0.4"], ["--K_neg", "1"],
                  ["--neg_text", "placeholder"], ["--neg_text", "confuser_llm"], ["--neg_text", "clip", "--no_veto"]):
        abl["abl_m2_" + "_".join(extra).replace("--", "")] = [
            py + ["scripts/run_autoneg.py", "--split", "val"] + extra + lim]
    groups["fsc147_val"]["after"] = abl

    # phần nào chưa có kết quả thì bỏ qua, vẫn viết REPORT.md
    final = [["bash", "-c", "; ".join(f"python -u scripts/{s} --split {sp}" for s in ("compare_baselines.py",
                                      "analyze_errors.py") for sp in ("val", "test"))
              + "; python -u scripts/make_report.py"]]
    return paper, groups, final


SHARDS = {"fsc147": 4, "pairtally": 4, "carpk": 2}


@app.function(image=image, volumes={VOL: vol}, timeout=24 * 3600, cpu=1, memory=2048)
def orchestrate(stage: str = "all", limit: int = 0, results: str = "results", only: str = "") -> list:
    """Chạy trên Modal để tắt máy vẫn chạy tiếp. Các nhóm chạy song song, trong nhóm: các phần -> gộp -> tác vụ sau.
    stage: ours (mặc định của nhóm), paper (code tác giả, phần của Bi Anh), smoke (vài ảnh, chia 2 phần để thử)."""
    from concurrent.futures import ThreadPoolExecutor

    shards = {k: 2 for k in SHARDS} if stage == "smoke" else SHARDS
    paper, groups, final = plan(limit, shards)
    if stage == "paper":
        groups = {n: dict(parts={}, merge=c, after={}) for n, c in paper.items()}
    elif stage == "smoke":
        groups["tests"] = dict(parts={}, merge=[["python", "-m", "pytest", "-q", "tests"]], after={})
    if only:                                   # chỉ chạy các nhóm có tên trong danh sách
        groups = {n: g for n, g in groups.items() if n in set(only.split(","))}

    def safe_get(name, call):
        try:
            return call.get()
        except Exception as e:  # noqa: BLE001
            return dict(name=name, ok=False, failed=repr(e))

    def run_group(gname, g):
        out = []
        calls = {n: run_gpu.spawn(n, c, results) for n, c in g["parts"].items()}
        out += [safe_get(n, c) for n, c in calls.items()]
        # vẫn gộp khi có phần lỗi: bước gộp tự chạy nốt các ảnh còn thiếu
        st = safe_get(gname, run_gpu.spawn(gname + ("_merge" if g["parts"] else ""), g["merge"], results))
        out.append(st)
        if st.get("ok") and g["after"]:
            print(f"{gname} xong, khởi chạy:", ", ".join(g["after"]), flush=True)
            calls = {n: run_gpu.spawn(n, c, results) for n, c in g["after"].items()}
            out += [safe_get(n, c) for n, c in calls.items()]
        return out

    print("Các nhóm:", ", ".join(groups), flush=True)
    done = []
    with ThreadPoolExecutor(max_workers=max(1, len(groups))) as ex:
        for res in ex.map(lambda kv: run_group(*kv), groups.items()):
            done += res
    if stage != "paper":
        done.append(run_cpu.remote("report", final, results))

    print("\nTổng kết:")
    for st in done:
        print(f"  {'OK ' if st.get('ok') else 'LỖI'} {st['name']:<34} {st.get('minutes', '-')} phút"
              + ("" if st.get("ok") else f"  <- {st.get('failed')}"))
    return done


@app.local_entrypoint()
def main(stage: str = "smoke", limit: int = 0, only: str = ""):
    """stage: prepare | smoke | paper | ours | all | report.  --only ten1,ten2 để chạy riêng vài tác vụ."""
    if stage == "prepare":
        prepare.remote()
    elif stage == "smoke":
        orchestrate.remote("smoke", limit or 3, "results_smoke", only)
    elif stage == "reset":                     # sao lưu rồi xoá kết quả phụ thuộc gom cụm
        print(run_cpu.remote("reset", [["python", "-u", "scripts/reset_cluster_results.py",
                                        "--backup", "results_v1_cos"]], "results"))
    elif stage == "diag":                      # thống kê cụm của M2 trên cache, chỉ CPU
        print(run_cpu.remote("diag_m2", [["python", "-u", "scripts/diag_m2.py", "--split", "val"]
                                         + (["--limit", str(limit)] if limit else [])], "results"))
    elif stage == "report":
        print(run_cpu.remote("report", plan()[2], "results"))
    elif stage in ("ours", "all"):
        orchestrate.remote("ours", limit, "results", only)
    elif stage == "paper":
        orchestrate.remote("paper", limit, "results", only)
    else:
        raise SystemExit(f"stage không hợp lệ: {stage}")

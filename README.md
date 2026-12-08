# AutoNeg-Count — giảm đếm nhầm trong zero-shot counting

[![tests](https://github.com/hminh293/AutoNeg-Count/actions/workflows/tests.yml/badge.svg)](https://github.com/hminh293/AutoNeg-Count/actions/workflows/tests.yml)

Đồ án môn **CS331 – Thị giác máy tính nâng cao**: *hạn chế đếm nhầm trong đếm vật zero-shot*.

Ý tưởng (tên tạm **AutoNeg-Count**): chạy trên nền **CountGD++** lúc suy luận, không huấn luyện lại mô hình lớn:

1. **Lượt 1** – CountGD++ chỉ với chữ (ví dụ `"strawberry"`) → các hộp ứng viên.
2. **M1 – CPE** (*Clean Pseudo-Exemplar*): phân cụm embedding ứng viên, lấy mẫu dương từ cụm tốt nhất (điểm × kích thước).
3. **M2 – ANM** (*Auto-Negative Mining*): cụm bị loại → mẫu âm tự động.
4. **Lượt 2** – CountGD++ với mẫu dương + âm, lọc 2 tầng (`pos > τ` và `pos > neg`); **M3** chọn τ theo từng ảnh (Otsu).
5. (Tuỳ chọn) **Verifier** GBDT kiểm tra lại từng hộp.

Đối chứng: **B1** (CountGD++ chỉ chữ), **B2** (+ pseudo-exemplar top-3), **B3** (CountSE).

---

## Cấu trúc

```
AutoNeg-Count/
├── autoneg/                 # thư viện chính (import autoneg)
│   ├── types.py             # HỢP ĐỒNG dữ liệu giữa các module (CountSample, Candidates, PosSelection…)
│   ├── paths.py config.py io.py
│   ├── model_io.py          # [A] nạp CountGD++                (GPU)
│   ├── forward_utils.py     # [B] gọi model lượt 1 / lượt 2    (GPU)
│   ├── candidates.py        # [AB] cache lượt 1 → Candidates
│   ├── cluster.py cpe.py    # [A] M1
│   ├── anm.py               # [B] M2
│   ├── threshold.py         # [A] M3
│   ├── predict.py           # [AB] pipeline đầy đủ
│   ├── metrics.py           # [A] MAE/RMSE/NAE/SRE/Bias + bootstrap
│   └── datasets/            # [A] fsc147 carpk shanghaitech · [B] pairtally omnicount bloodcell
├── scripts/                 # run_baselines, run_m1_m3, run_autoneg, run_dataset, compare_baselines, make_report,
│                            # run_paper_countgdpp, paper_autoneg_patch, demo_app (modal_demo.py ở gốc)
├── configs/                 # YAML thí nghiệm (base.yaml + từng phương pháp)
├── tests/                   # pytest (CPU); test GPU đánh dấu @pytest.mark.gpu
├── third_party/             # submodule CountGDPlusPlus, CountSE (KHÔNG sửa trực tiếp)
├── patches/                 # mọi thay đổi vào third_party dưới dạng .patch
├── environment/             # requirements + script cài Colab/Kaggle
├── docs/                    # INTERFACES, CONTRIBUTING, kế hoạch
├── modal_app.py             # chạy trên Modal
└── results/                 # (không commit file nặng)
```

`[A]` = Minh · `[B]` = Bi Anh · `[AB]` = làm chung. Chi tiết: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).

---

## Cài đặt

### Máy cá nhân (không GPU) — viết code M1/M2/M3, chạy test
```bash
git clone --recurse-submodules <url-repo>
cd AutoNeg-Count
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r environment/requirements_cpu.txt
pip install -e .
pytest -q
```
Test của module chưa cài sẽ hiện **SKIPPED (Chưa cài: …)** thay vì lỗi — cài xong là tự chạy.

### Colab / Kaggle (GPU)
```bash
bash environment/setup_colab.sh      # hoặc setup_kaggle.sh
pytest -q -m gpu
```
Chi tiết, bẫy cài đặt và fallback deformable attention: [environment/README.md](environment/README.md).

### Biến môi trường
| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `COUNTGD_ROOT` | `third_party/CountGDPlusPlus` | mã CountGD++ |
| `COUNTSE_ROOT` | `third_party/CountSE` | mã CountSE |
| `DATA_ROOT` | `data/` | thư mục dữ liệu |
| `FSC147_ROOT` | `$DATA_ROOT/FSC147_384_V2` | ảnh FSC-147 |
| `CKPT_DIR` | `checkpoints/` | trọng số |
| `RESULTS_DIR` | `results/` | đầu ra |

---

## Chạy

Thứ tự chạy trên FSC-147 (mỗi bước đọc kết quả của bước trước, đều chạy tiếp được khi bị ngắt):

```bash
python scripts/run_baselines.py --split val        # B1, B2 + cache lượt 1
python scripts/run_countse_eval.py --split val     # B3 CountSE
python scripts/run_m1_m3.py --split val --with_b2  # M1, M1+M3, B1+M3, B2+M3
python scripts/run_autoneg.py --split val          # M1+M2, AutoNeg-Count đầy đủ (M1+M2+M3)
python scripts/compare_baselines.py --split val    # bảng so sánh + bootstrap cặp
python scripts/analyze_errors.py --split val       # lỗi theo mật độ
```

Notebook Colab tương ứng: `chay_full_baseline_colab`, `chay_m1_m3_colab`, `chay_autoneg_full_colab`.

Ảnh có nhiều lớp dễ nhầm (tế bào máu, OmniCount trái cây), notebook `chay_da_lop_colab`:

```bash
python scripts/run_multiclass.py --dataset bloodcell --images <thư mục ảnh>
```

Web demo (Gradio), đủ M1 đến M4 và hai cổng an toàn:

- Link cố định trên Modal GPU: `modal deploy modal_demo.py`, chạy `scripts/demo_web.py` (bố cục như app CountGD++ của
  tác giả nhưng chỉ cần ảnh + tên vật; dùng volume `autoneg-data`).
  Không ai dùng thì container tự tắt sau 5 phút. Tắt hẳn: `modal app stop autoneg-demo`.
- Colab: `python scripts/demo_web.py --share` (bản nhiều tab cũ: `scripts/demo_app.py`), hoặc mở `notebooks/web_demo_colab.ipynb`.
- Ảnh mẫu nằm trong `demo_images/`. Mọi ví dụ dùng chung tham số mặc định, là bộ đã dùng để chấm điểm.
  Tài khoản mới chưa có volume: `modal run modal_demo.py::prepare_demo` (chỉ tải trọng số, không tải dữ liệu).

Thử giao diện trên máy không có GPU: `python scripts/demo_app.py --mock`.

### Chạy tất cả trên Modal

`modal_app.py` chạy cả hai phần trên GPU của Modal, nhiều tác vụ song song:

- tái lập bài báo CountGD++ bằng code gốc của tác giả (`scripts/run_paper_countgdpp.py`): FSCD-147 ba thiết lập, tế bào máu, OmniCount, ShanghaiTech, CARPK;
- AutoNeg-Count và các baseline trên FSC-147 val/test, ablation trên val, ảnh nhiều lớp.

```bash
modal run modal_app.py --stage prepare          # tải trọng số và dữ liệu vào volume autoneg-data (một lần)
modal run modal_app.py --stage smoke            # 3 ảnh mỗi tác vụ, bắt lỗi môi trường
modal run --detach modal_app.py --stage all     # chạy đầy đủ, tắt máy vẫn chạy
modal volume get autoneg-data results ./results_modal
```

Tổng hợp nằm ở `results/REPORT.md` trong volume (`scripts/make_report.py`).

### M1 + M3 trên pipeline đầy đủ của bài báo

`scripts/paper_autoneg_patch.py` gắn M1 và M3 vào chính code của tác giả (mẫu tổng hợp + pseudo-exemplar + cắt ảnh
thích nghi) mà không sửa file gốc: thay hàm chọn pseudo-exemplar bằng M1 và ngưỡng 0.23 bằng Otsu có cổng M3.

```bash
modal run modal_app.py --stage paper --only paper_fscd147_text,paper_fscd147_text_m1,paper_fscd147_text_m3,paper_fscd147_text_m1m3
```

FSC-147 test (1190 ảnh): code gốc 8.30 MAE (bài báo ghi 8.39), thêm M1 + M3 còn 7.58. Kết quả từng ảnh ở `results_modal/paper/`.

## Quy tắc (tóm tắt — đầy đủ ở docs/CONTRIBUTING.md)
1. Không sửa `third_party/` trực tiếp; thay đổi lưu thành `patches/*.patch`.
2. CountGD++ và CountSE trùng tên gói → **không import chung một tiến trình**.
3. Không bịa số liệu. Seed 42. Mỗi kết quả truy vết được tới CSV + config + commit.
4. Mặc định (mọi module tắt) phải cho kết quả **giống hệt** CountGD++ gốc (test hồi quy).
5. `main` chỉ nhận code qua Pull Request, CI (pytest CPU) phải xanh.

## Nguồn
- CountGD++ — https://github.com/niki-amini-naieni/CountGDPlusPlus
- CountSE — https://github.com/pppppz22/CountSE
- Giấy phép: mã trong `third_party/` thuộc tác giả gốc, theo giấy phép của từng repo.

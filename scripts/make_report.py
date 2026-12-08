"""Gom mọi kết quả đã chạy thành một file results/REPORT.md.  Chạy trên CPU.

  python scripts/make_report.py
Chỉ đọc file kết quả, phần nào chưa chạy thì ghi "chưa có".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from autoneg.paths import results_dir  # noqa: E402

FSCD_NAMES = {"fscd147_text": "Chỉ chữ (mẫu tổng hợp + pseudo-exemplar + cắt ảnh)",
              "fscd147_exemplar": "Chỉ 3 mẫu thật (+ cắt ảnh, SAM)",
              "fscd147_multimodal": "Chữ + 3 mẫu thật (+ cắt ảnh, SAM)"}


def read(p: Path):
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def fmt(v, nd=2):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"


def paper_section(root: Path) -> list:
    lines = ["## 1. Tái lập bài báo CountGD++ (code gốc của tác giả, không sửa)", ""]
    p = root / "paper"
    if not p.exists():
        return lines + ["Chưa có.", ""]

    lines += ["### FSCD-147 test", "", "| Thiết lập | Số ảnh | MAE | RMSE | Số ảnh bị cắt | Phút |", "|---|---|---|---|---|---|"]
    for key, name in FSCD_NAMES.items():
        s = json.loads(read(p / key / "summary.json") or "{}")
        lines.append(f"| {name} | {s.get('n', '-')} | {fmt(s.get('MAE'))} | {fmt(s.get('RMSE'))}"
                     f" | {s.get('n_cropped', '-')} | {s.get('minutes', '-')} |")

    for ds, title in (("bloodcell", "Tế bào máu"), ("omnicount", "OmniCount trái cây")):
        lines += ["", f"### {title} (mỗi cặp ảnh, lớp là một mẫu)", "",
                  "| Thiết lập | Trong README | MAE | RMSE | AP | AP50 |", "|---|---|---|---|---|---|"]
        for f in sorted((p / ds).glob("*/summary.json")):
            s = json.loads(f.read_text(encoding="utf-8"))
            lines.append(f"| {s.get('setting')} | {'có' if s.get('in_readme') else 'thêm'} | {fmt(s.get('MAE'))}"
                         f" | {fmt(s.get('RMSE'))} | {fmt(s.get('AP'), 3)} | {fmt(s.get('AP50'), 3)} |")

    lines += ["", "### Đếm đám đông, xe", "", "| Bộ | Số ảnh | MAE | RMSE |", "|---|---|---|---|"]
    for key in ("shanghaitech_a", "shanghaitech_b", "carpk"):
        s = json.loads(read(p / key / "summary.json") or "{}")
        lines.append(f"| {key} | {s.get('n', '-')} | {fmt(s.get('MAE'))} | {fmt(s.get('RMSE'))} |")
    lines += ["", "Ghi chú: text = chỉ chữ, negtext = thêm tên lớp khác làm chữ âm, posint/posext = 1 mẫu dương lấy "
              "trong ảnh / ở ảnh khác, neg = 1 mẫu âm cho mỗi lớp khác. Hai thiết lập 'thêm' không có trong README "
              "nhưng dùng đúng script của tác giả, để so với phương pháp của nhóm.", ""]
    return lines


def ours_section(root: Path) -> list:
    lines = ["## 2. AutoNeg-Count trên FSC-147 (cùng giao thức cho mọi phương pháp)", ""]
    for split in ("val", "test"):
        t = read(root / f"fsc147_{split}" / "baselines_table.md")
        lines += [f"### FSC-147 {split}", "", t or "Chưa có.", ""]
        e = read(root / f"fsc147_{split}" / "analysis" / "errors_by_density.md")
        if e:
            lines += [f"#### Sai số theo mật độ ({split})", "", e, ""]
        for f in sorted((root / f"fsc147_{split}").glob("summary_*.txt")):
            lines += [f"#### {f.stem}", "", "```", f.read_text(encoding="utf-8").strip(), "```", ""]
    return lines


def multiclass_section(root: Path) -> list:
    lines = ["## 3. Bộ dữ liệu khác (script của nhóm, cùng giao thức)", ""]
    for ds, title in (("pairtally", "PairTally (2 loại vật giống nhau trong mỗi ảnh)"),
                      ("bloodcell", "Tế bào máu"), ("omnicount_fruits", "OmniCount trái cây"),
                      ("shanghaitech_a", "ShanghaiTech A (đám đông dày)"),
                      ("shanghaitech_b", "ShanghaiTech B (đám đông thưa)"), ("carpk", "CARPK (xe trong bãi)")):
        lines += [f"### {title}", "", read(root / ds / "summary.md") or "Chưa có.", ""]
    return lines


def main():
    root = results_dir()
    lines = ["# Kết quả AutoNeg-Count", "",
             "Phần 1 là số tự chạy lại bằng code của tác giả CountGD++. Phần 2 và 3 là phương pháp của nhóm và các "
             "baseline chạy cùng một giao thức (không cắt ảnh, không mẫu tổng hợp), nên chỉ so trong cùng phần.", ""]
    lines += paper_section(root) + ours_section(root) + multiclass_section(root)
    out = root / "REPORT.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nĐã ghi {out}")


if __name__ == "__main__":
    main()

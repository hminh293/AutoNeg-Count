"""Tên cũ của scripts/run_dataset.py (giữ để notebook chay_da_lop_colab vẫn chạy)."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("run_dataset.py")), run_name="__main__")

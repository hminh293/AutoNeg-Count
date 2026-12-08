"""test_carpk.py của CountGD++ gọi `import hub; hub.load("hub://activeloop/carpk-test")`.
Gói `hub` cũ đã đổi tên thành `deeplake` (bản 3.x vẫn đọc được dataset hub:// công khai), nên file này chỉ
chuyển lời gọi sang deeplake. Chỉ đưa vào PYTHONPATH khi chạy tác vụ CARPK.
"""
from deeplake import load  # noqa: F401

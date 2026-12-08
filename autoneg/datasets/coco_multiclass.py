"""[B] Bộ dữ liệu đa lớp dạng COCO đi kèm CountGD++ (tế bào máu, OmniCount trái cây).

Mỗi cặp (ảnh, lớp) là một mẫu. Các lớp còn lại trong cùng ảnh là lớp gây nhầm.
File nhãn có sẵn trong third_party/CountGDPlusPlus/data/<bộ>/, ảnh phải tải riêng và được tìm theo tên file
ở mọi thư mục con của image_root.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path


def load_coco(folder, image_root=None) -> list:
    from ..paths import countgd_root

    ann_dir = countgd_root() / "data" / folder
    data = json.loads((ann_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in data["categories"]}

    files = {}
    for d, _, fs in os.walk(image_root or ann_dir):
        for f in fs:
            files.setdefault(f, str(Path(d) / f))

    per_image = defaultdict(lambda: defaultdict(list))
    for a in data["annotations"]:
        per_image[a["image_id"]][names[a["category_id"]]].append(a["bbox"])

    samples = []
    for im in data["images"]:
        classes = per_image.get(im["id"], {})
        for k, text in enumerate(sorted(classes)):
            samples.append(dict(
                image_path=files.get(im["file_name"], str(ann_dir / im["file_name"])),
                image_id=f"{im['id']}_{k}",
                text=text,
                gt_count=len(classes[text]),
                gt_points=None,
                gt_boxes=[list(map(float, b)) for b in classes[text]],
                distractor_texts=[c for c in sorted(classes) if c != text],
                meta=dict(file_name=im["file_name"], width=im["width"], height=im["height"],
                          distractor_boxes=[list(map(float, b)) for c, bs in classes.items() if c != text for b in bs]),
            ))
    return samples

"""Prepare a tiny COCO-layout fixture from local COCO128 and val2017 archives for CPU tests."""
from pathlib import Path
from zipfile import ZipFile
import json
import cv2
import numpy as np


def build(root, train_zip, val_zip, val_json):
    root = Path(root)
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    val = json.loads(Path(val_json).read_bytes())
    cats = sorted(val["categories"], key=lambda x: x["id"])
    val_images = sorted(val["images"], key=lambda x: x["id"])[:8]
    val_ids = {im["id"] for im in val_images}
    with ZipFile(train_zip) as train, ZipFile(val_zip) as zval:
        for split in ["train2017", "val2017"]:
            path = root / split
            path.mkdir(exist_ok=True)
            images, anns = [], []
            if split == "val2017":
                images = val_images
                for item in images:
                    (path / item["file_name"]).write_bytes(zval.read(split + "/" + item["file_name"]))
                anns = [a for a in val["annotations"] if a["image_id"] in val_ids]
            else:
                names = sorted(n for n in train.namelist() if n.endswith(".jpg"))[:8]
                for f in names:
                    raw = train.read(f)
                    h, w = cv2.imdecode(np.frombuffer(raw, np.uint8), 1).shape[:2]
                    name, idx = Path(f).name, int(Path(f).stem)
                    (path / name).write_bytes(raw)
                    images.append(dict(id=idx, file_name=name, width=w, height=h))
                    label = f.replace("/images/", "/labels/").replace(".jpg", ".txt")
                    if label not in train.namelist():
                        continue
                    for line in train.read(label).decode().splitlines():
                        c, x, y, a, b = map(float, line.split())
                        xywh = [(x - a / 2) * w, (y - b / 2) * h, a * w, b * h]
                        anns.append(
                            dict(
                                id=len(anns) + 1,
                                image_id=idx,
                                iscrowd=0,
                                area=a * b * w * h,
                                bbox=xywh,
                                category_id=cats[int(c)]["id"],
                            )
                        )
            data = dict(info={}, categories=cats, images=images, annotations=anns)
            (root / "annotations" / f"instances_{split}.json").write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    import sys

    build(*sys.argv[1:])

"""Small local COCO fixture for offline smoke tests. Always excluded from formal runs."""
import json
import cv2
import numpy as np

from .data import CATEGORY_IDS


def synthetic(root, names=None):
    (root / "annotations").mkdir(parents=True)
    for offset, split in [(0, "train2017"), (50, "val2017")]:
        (root / split).mkdir()
        images, anns = [], []
        for i in range(1, 6):
            ix = offset + i
            name = f"{ix:012d}.jpg"
            img = np.zeros((64, 128, 3), np.uint8)
            img[8:40, 16:48, 1] = i * 45
            if not cv2.imwrite(str(root / split / name), img):
                raise OSError("Failed to create an image in the smoke-test folder")
            images.append(dict(id=ix, file_name=name, height=64, width=128))
            if i == 5:
                continue
            anns.append(
                dict(
                    image_id=ix,
                    id=i,
                    bbox=[16, 8, 32, 32],
                    area=1024,
                    iscrowd=int(i == 4),
                    category_id=(90 if i != 3 else 13),
                )
            )
        cats = [dict(id=c, name=names[j] if names else f"c{c}") for j, c in enumerate(CATEGORY_IDS)]
        (root / "annotations" / f"instances_{split}.json").write_text(
            json.dumps(dict(images=images, categories=cats, annotations=anns, info={})), encoding="utf-8"
        )

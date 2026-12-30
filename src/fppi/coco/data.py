"""Read-only COCO 2017 input and single-device bbox evaluation for FPPI.

All derived files go under work. Only smoke=True permits partial datasets.
"""
from __future__ import annotations

from array import array
from collections import Counter
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
import math
import mmap
from pathlib import Path
import random
import re

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from ultralytics.data.augment import (
    Compose,
    Format,
    LetterBox,
    Mosaic,
    RandomFlip,
    RandomHSV,
    RandomPerspective,
)
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.nms import non_max_suppression


def check_nms(device):
    """Exercise compiled NMS on the requested device before loading a dataset.

    In this Ultralytics fork, importing torchvision *before* calling
    non_max_suppression also selects torchvision's optimized dispatch.
    """
    import torchvision

    boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 2.0, 2.0]], device=device)
    scores = torch.tensor([0.8, 0.7], device=device)
    if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
        raise RuntimeError("Unexpected torchvision NMS result")


SHA = {
    "train2017": "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d",
    "val2017": "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
}
CATEGORY_IDS = tuple(i for i in range(1, 91) if i not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83))
POSTPROCESS = dict(conf_thres=0.001, iou_thres=0.70, multi_label=True, max_det=300, nc=80)


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _rows(path, section):
    """Decode one object at a time from a known instances JSON array, including nested polygons."""
    with path.open("rb") as source:
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            start = re.search(rb'"' + section.encode() + rb'"\s*:\s*\[', mm)
            if start is None:
                raise ValueError(f"Missing {section} in {path}")
            source.seek(start.end())
        decoder = json.JSONDecoder()
        with io.TextIOWrapper(source, encoding="utf8") as f:
            remaining = ""
            while True:
                chunk = f.read(1 << 18)
                text = remaining + chunk
                offset = 0
                while True:
                    while offset < len(text) and text[offset] in ", \r\n\t":
                        offset += 1
                    if offset == len(text):
                        break
                    if text[offset] == "]":
                        return
                    try:
                        row, offset = decoder.raw_decode(text, offset)
                    except json.JSONDecodeError:
                        if not chunk:
                            raise
                        break
                    yield row
                if not chunk:
                    raise ValueError(f"Unterminated {section} array in {path}")
                remaining = text[offset:]


def _read(path, hw):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None or im.shape[:2] != hw:
        raise ValueError(f"Unreadable image or inconsistent dimensions: {path}, expected {hw}")
    return im


class _Train(YOLODataset):
    """Reuse detection transforms and collation. Never inspect or create YOLO caches."""

    def __init__(self, labels, names, size, batch, close_mosaic):
        self.labels = labels
        self.imgsz, self.data = size, {"names": names, "nc": len(names)}
        self.augment, self.rect, self.cache = True, False, None
        self.use_obb = self.use_keypoints = self.use_segments = False
        self.buffer, self.recent = [], {}
        self.capacity = max(1, min(len(labels), batch * 8, 1000) - 1)
        # Build only the declared Ultralytics transforms, independent of optional
        # Albumentations installations, network checks and per-host defaults.
        self.transforms = Compose(
            [
                Mosaic(self, imgsz=size, p=0.0 if close_mosaic else 1.0),
                RandomPerspective(
                    degrees=0.0,
                    translate=0.1,
                    scale=0.5,
                    shear=0.0,
                    perspective=0.0,
                    pre_transform=LetterBox(new_shape=(size, size)),
                ),
                RandomHSV(hgain=0.015, sgain=0.7, vgain=0.4),
                RandomFlip(direction="horizontal", p=0.5),
                Format(bbox_format="xywh", normalize=True, batch_idx=True, bgr=0.0),
            ]
        )

    def load_image(self, i, rect_mode=True):
        if i not in self.recent:
            row = self.labels[i]
            h, w = row["shape"]
            im = _read(row["im_file"], (h, w))
            r = self.imgsz / max(h, w)
            if r != 1:
                size = tuple(min(self.imgsz, math.ceil(x * r)) for x in (w, h))
                im = cv2.resize(im, size, interpolation=cv2.INTER_LINEAR)
            self.buffer.append(i)
            self.recent[i] = im
            if len(self.buffer) > self.capacity:
                del self.recent[self.buffer.pop(0)]
        im = self.recent[i]
        return im.copy(), self.labels[i]["shape"], im.shape[:2]


def _worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)


def _letterbox(path, hw, size):
    h, w = hw
    r = size / max(h, w)
    rh, rw = max(round(h * r), 1), max(round(w * r), 1)
    y, x = (size - rh) // 2, (size - rw) // 2
    im = cv2.resize(_read(path, hw), (rw, rh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[y : y + rh, x : x + rw] = im[:, :, ::-1]
    return canvas, (x, y, rw / w, rh / h)


def _project(det, image_id, hw, transform, ids):
    h, w = hw
    x, y, rx, ry = transform
    a = det.detach().cpu().numpy().copy()
    a[:, [0, 2]] = ((a[:, [0, 2]] - x) / rx).clip(0, w)
    a[:, [1, 3]] = ((a[:, [1, 3]] - y) / ry).clip(0, h)
    a[:, 2:4] -= a[:, :2]
    for l, t, width, height, score, c in a.tolist():
        if width > 0 and height > 0:
            yield dict(image_id=image_id, category_id=ids[int(c)], bbox=[l, t, width, height], score=score)


def _official_ap(truth, groups):
    """Compute official bbox AP at area=all and maxDets=100.

    The COCOeval precision tensor has independent category slices. Evaluate small
    category groups, then concatenate *before* averaging over valid entries. Avoid
    retaining 80 x 5000 per-image match lists and full detection dicts at once.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    chunks = []
    cats = sorted(groups)
    with redirect_stdout(io.StringIO()):
        for k in range(0, len(cats), 5):
            ids = cats[k : k + 5]
            results = []
            for category in ids:
                a = np.frombuffer(groups[category], dtype=np.float32).reshape(-1, 6)
                for im, l, t, w, h, s in a:
                    results.append(
                        dict(
                            image_id=int(im),
                            category_id=category,
                            score=float(s),
                            bbox=[float(l), float(t), float(w), float(h)],
                        )
                    )
            if results:
                dt = truth.loadRes(results)
            else:
                dt = COCO()
                dt.dataset = dict(
                    images=truth.dataset["images"], annotations=[], categories=truth.dataset["categories"]
                )
                dt.createIndex()
            evaluator = COCOeval(truth, dt, "bbox")
            p = evaluator.params
            p.catIds = ids
            p.areaRng, p.areaRngLbl, p.maxDets = [p.areaRng[0]], ["all"], [100]
            evaluator.evaluate()
            evaluator.accumulate()
            chunks.append(evaluator.eval["precision"][:, :, :, 0, 0].copy())
            del evaluator, dt, results
    values = np.concatenate(chunks, axis=2)
    if not np.any(values >= 0):
        raise ValueError("No evaluable ground truth in the selected validation images")
    return {
        name: float(v[v >= 0].mean())
        for name, v in (("ap", values), ("ap50", values[0]), ("ap75", values[5]))
    }


class COCOData:
    def __init__(self, root, work, imgsz=640, batch=16, workers=2, smoke=False):
        self.root, self.work = Path(root).resolve(), Path(work).resolve()
        if self.work == self.root or self.root in self.work.parents:
            raise ValueError("Use an output directory outside the COCO dataset")
        self.work.mkdir(exist_ok=True, parents=True)
        self.imgsz, self.batch, self.workers, self.smoke = imgsz, batch, workers, smoke
        self.files, self.images = {}, {}
        self._labels = self._truth = None
        self.ids = CATEGORY_IDS
        self.inv = {c: i for i, c in enumerate(self.ids)}
        meta = dict(
            smoke=bool(smoke),
            splits={},
            postprocess=POSTPROCESS,
            coco_max_dets=100,
            category_ids=self.ids,
            contiguous_indices=self.inv,
            albumentations=False,
        )
        for split, n in (("val2017", 5000), ("train2017", 118287)):
            f = self.files[split] = self.root / "annotations" / f"instances_{split}.json"
            digest = _digest(f)
            if not smoke and digest != SHA[split]:
                raise ValueError(f"Unverified formal annotations {f} {digest}")
            cats = sorted(_rows(f, "categories"), key=lambda c: c["id"])
            if tuple(c["id"] for c in cats) != self.ids:
                raise ValueError(f"Incorrect COCO category IDs in {f}")
            names = {i: c["name"] for i, c in enumerate(cats)}
            if getattr(self, "names", names) != names:
                raise ValueError("COCO category names disagree across splits")
            self.names, self.cats = names, cats
            rows = {}
            for im in _rows(f, "images"):
                i = im["id"]
                if (
                    i in rows
                    or not 0 < i < 2**24
                    or im["file_name"] != f"{i:012d}.jpg"
                    or min(im["height"], im["width"]) < 1
                ):
                    raise ValueError(f"Malformed or repeated image {i} in {f}")
                rows[i] = (im["height"], im["width"])
            if not rows or (not smoke and len(rows) != n):
                raise ValueError(f"Wrong image count in {f}")
            ordered = sorted(rows)
            if smoke:
                ordered = ordered[:8]
            images = self.images[split] = {i: rows[i] for i in ordered}
            folder = self.root / split
            if not smoke:
                actual = {p.name for p in folder.glob("*.jpg")}
                if actual != {f"{i:012d}.jpg" for i in images}:
                    raise ValueError(f"Image/annotation mismatch in {folder}")
            elif not all((folder / f"{i:012d}.jpg").is_file() for i in images):
                raise ValueError(f"Missing smoke images in {folder}")
            meta["splits"][split] = dict(sha256=digest, count=len(images), image_ids=ordered)
        if self.images["val2017"].keys() & self.images["train2017"].keys():
            raise ValueError("COCO train and validation IDs overlap")
        meta["names"] = self.names
        _write(self.work / "coco_manifest.json", meta)

    def _boxes(self):
        images = self.images["train2017"]
        boxes = {i: [] for i in images}
        counts = Counter({c: 0 for c in self.ids})
        crowd = invalid = 0
        for a in _rows(self.files["train2017"], "annotations"):
            idx, cat = a["image_id"], a["category_id"]
            if self.smoke and idx not in images:
                continue
            h, w = images[idx]
            if a.get("iscrowd", 0):
                crowd += 1
                continue
            x, y, bw, bh = a["bbox"]
            if not all(math.isfinite(t) for t in (x, y, bw, bh)):
                raise ValueError(f"Non-finite training bbox {a['id']}")
            l, t, r, b = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
            if r <= l or b <= t:
                invalid += 1
                continue
            boxes[idx].append((self.inv[cat], (r + l) / (2 * w), (b + t) / (2 * h), (r - l) / w, (b - t) / h))
            counts[cat] += 1
        labels = []
        for i, hw in images.items():
            arr = np.asarray(boxes.pop(i), np.float32).reshape(-1, 5)
            labels.append(
                dict(
                    im_file=str(self.root / "train2017" / f"{i:012d}.jpg"),
                    shape=hw,
                    cls=arr[:, :1],
                    bboxes=arr[:, 1:],
                    normalized=True,
                    bbox_format="xywh",
                )
            )
        _write(
            self.work / "train_counts.json",
            dict(
                crowd_filtered=crowd,
                invalid_filtered=invalid,
                class_counts=counts,
                empty_retained=sum(len(r["cls"]) == 0 for r in labels),
            ),
        )
        return labels

    def train_loader(self, seed, epoch, close_mosaic):
        if self._labels is None:
            self._labels = self._boxes()
        value = 6148914691236517205 + int(seed) - 1 + 1000003 * int(epoch)
        if not self.workers:
            random.seed(value)
            np.random.seed(value % (2**32))
        dataset = _Train(self._labels, self.names, self.imgsz, self.batch, close_mosaic)
        # A fresh finite loader also resets Mosaic's recent-image buffer on resume.
        return DataLoader(
            dataset,
            batch_size=self.batch,
            shuffle=True,
            drop_last=False,
            num_workers=self.workers,
            collate_fn=dataset.collate_fn,
            generator=torch.Generator().manual_seed(value),
            worker_init_fn=_worker,
            prefetch_factor=2 if self.workers else None,
        )

    def _ground_truth(self):
        from pycocotools.coco import COCO

        gt = COCO()
        images = self.images["val2017"]
        val = self.files["val2017"]
        records = [a for a in _rows(val, "annotations") if a["image_id"] in images]
        gt.dataset = dict(
            info={},
            images=[i for i in _rows(val, "images") if i["id"] in images],
            categories=self.cats,
            annotations=records,
        )
        with redirect_stdout(io.StringIO()):
            gt.createIndex()
        counts = Counter({c: 0 for c in self.ids})
        counts.update(a["category_id"] for a in records)
        _write(
            self.work / "val_counts.json",
            dict(class_counts=counts, crowd_retained=sum(a.get("iscrowd", 0) for a in records)),
        )
        return gt

    @torch.inference_mode()
    def evaluate(self, model, device):
        check_nms(device)
        if self._truth is None:
            self._truth = self._ground_truth()
        images = self.images["val2017"]
        indices = list(images)
        groups = {c: array("f") for c in self.ids}
        count = 0
        temporary = self.work / "predictions.json.gz.tmp"
        output = self.work / "predictions.json.gz"
        flags = [(m, m.training) for m in model.modules()]
        try:
            model.eval()
            with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as file:
                file.write("[")
                for first in range(0, len(indices), self.batch):
                    ids = indices[first : first + self.batch]
                    frames, transforms = zip(
                        *[
                            _letterbox(self.root / "val2017" / f"{i:012d}.jpg", images[i], self.imgsz)
                            for i in ids
                        ]
                    )
                    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
                    preds = model(x.to(device, dtype=torch.float32).div_(255))
                    pred = preds[0] if isinstance(preds, tuple) else preds
                    if pred.ndim != 3 or pred.shape[:2] != (len(ids), 84) or not torch.isfinite(pred).all():
                        raise ValueError("Expected finite decoded COCO detections [N,84,A]")
                    # Do not let a wall-time budget silently skip images during validation.
                    det = non_max_suppression(pred, max_time_img=float("inf"), **POSTPROCESS)
                    if len(det) != len(ids):
                        raise RuntimeError("NMS returned an incomplete validation batch")
                    for i, matrix, rows in zip(ids, transforms, det):
                        for result in _project(rows, i, images[i], matrix, self.ids):
                            groups[result["category_id"]].extend([i, *result["bbox"], result["score"]])
                            if count:
                                file.write(",")
                            file.write(json.dumps(result, separators=(",", ":"), allow_nan=False))
                            count += 1
                    del x, preds, pred, det
                file.write("]\n")
            metrics = _official_ap(self._truth, groups)
            temporary.replace(output)
            self.last_eval = dict(
                **metrics,
                images=len(indices),
                detections=count,
                sha256=_digest(output),
                smoke=bool(self.smoke),
            )
            _write(self.work / "latest_eval.json", self.last_eval)
            return metrics
        finally:
            for module, was_training in flags:
                module.training = was_training

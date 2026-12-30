"""Explicit data staging. Formal runners never download or repair datasets."""
import hashlib
import math
import os
import re
import shutil
import zipfile
from pathlib import Path
from . import ROOT, atomic, read, sha, digest

COUNTS = {"train": 5984, "val": 1497}
CLASSES = ("Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram")
INSTANCES = {"train": [22853,2344,867,3571,183,1319,416], "val": [5889,570,227,916,39,308,95]}


def _publish(source, target):
    """Never replace existing inputs or follow a symlink on extraction."""
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    try:
        with target.open("xb") as f:
            shutil.copyfileobj(source, f, 1024 * 1024)
    except FileExistsError:
        raise
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def unpack_coco(source, root):
    """Extract only referenced train/val images and instance annotations from local zips."""
    source, root = Path(source).resolve(), Path(root).resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    archives = [source / (s + ".zip") for s in ("train2017", "val2017", "annotations_trainval2017")]
    for path in archives:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in archives:
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                name = member.filename
                if not re.fullmatch(r"(?:(?:train|val)2017/[0-9]{12}\.jpg|annotations/instances_(?:train|val)2017\.json)", name):
                    continue
                target = root / name
                if not target.resolve().is_relative_to(root) or target.is_symlink():
                    raise ValueError("Output redirected outside dataset")
                if target.is_file():
                    if target.stat().st_size != member.file_size:
                        raise ValueError(f"Conflict with existing input: {target}")
                    import zlib
                    crc = 0
                    with target.open("rb") as h:
                        for chunk in iter(lambda: h.read(1048576), b""):
                            crc = zlib.crc32(chunk, crc)
                    if crc != member.CRC:
                        raise ValueError(f"CRC mismatch: {target}")
                    continue
                with z.open(member) as stream:
                    _publish(stream, target)


def inspect_coco(root):
    spec = read(ROOT/"configs/protocols/coco.json")
    for split, count in spec["images"].items():
        annotation = root / "annotations" / f"instances_{split}.json"
        if sha(annotation) != spec["annotation_sha256"][split]:
            raise ValueError(f"COCO annotations differ: {annotation}")
        n = sum(1 for file in (root/split).glob("*.jpg")
                if re.fullmatch(r"[0-9]{12}", file.stem) and file.stat().st_size)
        if n != count:
            raise ValueError(f"{split}: {n} images, expected {count}")
    return digest(spec)


def split_ids(path):
    ids = [Path(s.strip()).stem for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(set(ids)) != len(ids) or not all(re.fullmatch("[0-9]{6}", s) for s in ids):
        raise ValueError("Expected unique six-digit KITTI training IDs")
    return ids


def convert_kitti(source, root, splits):
    """Convert KITTI object/training using an explicit split, never generate a new random split."""
    from PIL import Image
    import io
    source, root = Path(source), Path(root).resolve()
    if (source / "training").is_dir():
        source = source / "training"
    ids = {s: split_ids(Path(splits)/(s+".txt")) for s in COUNTS}
    if set(ids["train"]) & set(ids["val"]) or {s:len(v) for s,v in ids.items()} != COUNTS:
        raise ValueError("Expected disjoint train/val lists of 5984 and 1497 IDs")
    if any((root/d).exists() for d in ("images", "labels")):
        raise ValueError("KITTI conversion needs a fresh destination. For existing YOLO data omit --source.")
    for split, indices in ids.items():
        for idx in indices:
            png = source/"image_2"/(idx+".png")
            with Image.open(png) as img:
                w,h = img.size
            rows = []
            for line in (source/"label_2"/(idx+".txt")).read_text().splitlines():
                tokens = line.split()
                if not tokens or tokens[0] not in CLASSES:
                    continue
                x1,y1,x2,y2 = map(float,tokens[4:8])
                if not all(map(math.isfinite, (x1,y1,x2,y2))):
                    raise ValueError(f"Nonfinite box: {idx}")
                x1,y1,x2,y2 = max(x1,0),max(y1,0),min(x2,w),min(y2,h)
                if x2<=x1 or y2<=y1:
                    raise ValueError(f"Invalid box: {idx}")
                box = ((x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h)
                rows.append(str(CLASSES.index(tokens[0])) + " " + " ".join(f"{u:.8f}" for u in box))
            with png.open("rb") as stream:
                _publish(stream,root/"images"/split/png.name)
            with io.BytesIO("".join(r+"\n" for r in rows).encode()) as labels:
                _publish(labels,root/"labels"/split/(idx+".txt"))


def inspect_kitti(root, *, caches=True):
    """Check class order, split membership and actual labels, not local directory names."""
    import yaml
    name = root/"fppi_kitti.yaml" if (root/"fppi_kitti.yaml").is_file() else root/"kitti.yaml"
    if name.is_file():
        spec = yaml.safe_load(name.read_text(encoding="utf-8-sig"))
        names = spec["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if (tuple(names)!=CLASSES or Path(spec["path"]).resolve()!=root or
                any(spec[k] != "images/" + k for k in COUNTS) or "download" in spec):
            raise ValueError(f"Invalid KITTI config: {name}. Use the local seven-class YAML.")
    elif caches:
        raise FileNotFoundError(name)
    signature = hashlib.sha256()
    previous = set()
    for split, count in COUNTS.items():
        images = sorted(p for p in (root/"images"/split).iterdir() if p.suffix==".png")
        if len(images) != count:
            raise ValueError(f"KITTI {split}: expected {count} images, found {len(images)}")
        hist = [0]*7
        for image in images:
            if image.stem in previous or not image.stat().st_size:
                raise ValueError(f"Duplicate ID / empty input: {image}")
            previous.add(image.stem)
            label = root/"labels"/split/(image.stem+".txt")
            payload = label.read_bytes() if label.is_file() else b""
            for line in payload.decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                cat,*coords = line.split()
                values = list(map(float, coords))
                if (cat not in set("0123456") or len(values)!=4 or not all(0<=u<=1 for u in values)
                        or min(values[2:])<=0):
                    raise ValueError(f"Invalid YOLO label: {label}")
                hist[int(cat)] += 1
            signature.update(f"{split}/{image.name}:{image.stat().st_size}:".encode())
            signature.update(hashlib.sha256(payload).digest())
        if hist != INSTANCES[split]:
            raise ValueError(f"Class counts differ from the archived KITTI split: {split} {hist}")
        if caches and not (root/"labels"/(split+".cache")).is_file():
            raise ValueError(f"Missing {split}.cache. Run fppi prepare --dataset KITTI")
    return signature.hexdigest()


def prepare(cfg, dataset, source=None, splits=None):
    root = Path(cfg[dataset.lower()+"_root"]).resolve()
    if dataset == "COCO":
        if source:
            unpack_coco(source, root)
        fingerprint = inspect_coco(root)
    else:
        if source and not splits:
            raise ValueError("KITTI raw conversion requires --splits with train.txt and val.txt")
        if source:
            convert_kitti(source, root, splits)
        yml = root/"fppi_kitti.yaml"
        import yaml
        spec = yaml.safe_load((ROOT/"configs/datasets/kitti.yaml").read_text(encoding="utf-8"))
        spec["path"] = str(root)
        prior = {}
        if yml.exists():
            prior = yaml.safe_load(yml.read_text(encoding="utf-8-sig"))
            if not isinstance(prior,dict) or {**prior,"path":str(root)} != spec:
                raise ValueError(f"Refusing to replace an unrecognized YAML: {yml}")
        if prior.get("path") != str(root):
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as f:
                yaml.safe_dump(spec, f, sort_keys=False)
            os.replace(f.name, yml)
        inspect_kitti(root, caches=False)
        os.environ["YOLO_OFFLINE"]="true"
        os.environ["CUDA_VISIBLE_DEVICES"]=""
        from ultralytics.data.dataset import YOLODataset
        for split in COUNTS:
            ds = YOLODataset(img_path=str(root/"images"/split), data=spec,
                             imgsz=640, batch_size=16, augment=False, cache=False)
            if len(ds)!=COUNTS[split]:
                raise ValueError("KITTI cache has dropped training examples")
        fingerprint = inspect_kitti(root)
    return dict(dataset=dataset, root=str(root), fingerprint=fingerprint)

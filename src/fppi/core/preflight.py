"""Read-only checks by dataset. Neither the planner nor preflight imports CUDA."""
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform
import os
import sys
from . import ROOT, sha, read, digest
from .config import verify_lock
from .datasets import inspect_kitti, inspect_coco


def assets_for(jobs):
    files = set()
    for j in jobs:
        if j["dataset"] == "COCO":
            files.add("assets/teachers/yolov8n.pt")
            if j["stage"] != "eval":
                files.add(f"assets/starts/coco/{j['arch']}_random80.pt")
            continue
        base = "assets/starts/" + j["arch"] + "/starts/"
        files.update(("assets/teachers/kitti_teacher7.pt", base+"trained7.pt",base+"manifest.json"))
        if j["arm"] in ("C_default", "random7_matched_bn"):
            files.add(base+"random_matched7.pt")
        if j["source"] != "random":
            files.add("assets/partial/{arch}_{source}_partial.pth".format(**j))
    return sorted(files)


def inspect_assets(jobs):
    specs = read(ROOT / "configs/protocols/weights.json")
    errors, verified = [], []
    for key in assets_for(jobs):
        path = ROOT/key
        try:
            if not path.is_file():
                errors.append("Missing " + key)
            elif key.endswith("/manifest.json"):
                m = read(path)
                arch = key.split("/")[2]
                if (m["architecture"]!=arch or m["files"]["trained7"]!=specs[key.replace("manifest.json","trained7.pt")]
                        or m["inputs"]["teacher_sha256"]!=specs["assets/teachers/kitti_teacher7.pt"]
                        or not m["backbone_hashes"]["trained7"]):
                    raise ValueError("Wrong KITTI start metadata")
                random = key.replace("manifest.json","random_matched7.pt")
                if random in assets_for(jobs) and m["files"]["random_matched7"]!=specs[random]:
                    raise ValueError("Wrong matched BN provenance")
                verified.append(key)
            elif sha(path) != specs[key]:
                errors.append("Digest mismatch " + key)
            else:
                verified.append(key)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            errors.append(f"{key}: {exc}")
    return dict(verified=verified, errors=errors)


def versions(coco):
    values, errors = {}, []
    if platform.system() != "Linux" or sys.version_info[:2] != (3, 10):
        errors.append("Formal runs require the original Linux / Python 3.10 stack")
    packages={"torch":"2.10.0","torchvision":"0.25.0","numpy":"2.2.6"}
    if coco:
        packages["pycocotools"]="2.0.10"
    for pkg,expected in packages.items():
        try:
            actual = values[pkg] = version(pkg)
            if actual.split("+")[0] != expected:
                errors.append(f"{pkg}: {actual}, expected {expected}")
        except PackageNotFoundError:
            errors.append("Missing package " + pkg)
    return values, errors


def inspect(cfg, jobs, *, assets_only=False):
    report = inspect_assets(jobs)
    errors = report["errors"]
    try:
        dirty = verify_lock()
        if dirty:
            errors.append("Release integrity mismatch: " + ", ".join(dirty[:10]))
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"Release manifest: {exc}")
    if assets_only:
        return report
    domains = {j["dataset"] for j in jobs}
    report["packages"], issues = versions("COCO" in domains)
    errors.extend(issues)
    report["data"] = {}
    for name in sorted(domains):
        try:
            root = Path(cfg[name.lower()+"_root"])
            fp = (inspect_kitti if name == "KITTI" else inspect_coco)(root)
            if name == "COCO" and cfg.get("coco_references"):
                directory = Path(cfg["coco_references"])
                entries = {p.name:sha(p) for p in directory.glob("S*_seed*_ep*.json")}
                if not entries:
                    raise ValueError("Empty historical pairing directory")
                fp = digest([fp,entries])
            report["data"][name]=fp
        except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
            errors.append(f"{name}: {exc}")
    return report


def runtime(device, cfg, coco):
    # This function runs inside the single-GPU lock. torchvision must be loaded before validation.
    import torch
    import torchvision
    import ultralytics
    from ultralytics.utils.torch_utils import ModelEMA
    if (not callable(ModelEMA) or ultralytics.__version__!="8.3.229" or not
           Path(ultralytics.__file__).resolve().is_relative_to(Path(cfg["repo"])/"ultralytics")):
        raise RuntimeError("Wrong Ultralytics fork. Install the editable project in a clean environment.")
    if device.type == "cuda":
        if (torch.cuda.device_count()!=1 or torch.cuda.current_device()!=0 or
                os.environ["CUDA_VISIBLE_DEVICES"] != cfg["gpu_uuid"] or torch.version.cuda!="12.8"):
            raise RuntimeError("Expected the pinned single CUDA 12.8 device")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    from fppi.coco.data import check_nms
    check_nms(device)
    if coco:
        import pycocotools._mask
        if not callable(pycocotools._mask.area):
            raise RuntimeError("Invalid pycocotools extension")
    return dict(torch=torch.__version__, torchvision=torchvision.__version__,
                ultralytics=ultralytics.__version__, nms="passed", device=str(device))

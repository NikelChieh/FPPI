"""Configuration paths are host metadata. Content identifies the protocol and code."""
import math
import os
from pathlib import Path
from .io import read, sha, digest
from .plan import ROOT, all_jobs

PATHS = ("coco_root", "kitti_root", "work", "coco_references")
LIMITS = ("min_disk_gib", "min_ram_gib", "min_vram_mib")


def absolute(value):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return str((ROOT / path).resolve())


def config(machine=None):
    cfg = dict(work="runs", coco_root="datasets/coco", kitti_root="datasets/kitti",
               coco_references="", gpu="auto", min_disk_gib=6, min_ram_gib=8, min_vram_mib=23800)
    path = Path(machine).resolve() if machine else ROOT / "configs/machine.yaml"
    if path.exists() or machine:
        import yaml
        overrides = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if not isinstance(overrides, dict) or set(overrides) - set(cfg):
            raise ValueError("Invalid machine YAML. Use the keys in configs/machine.example.yaml.")
        cfg.update(overrides)
    if os.getenv("FPPI_DATA_DIR"):
        for ds in ("coco", "kitti"):
            cfg[ds + "_root"] = str(Path(os.environ["FPPI_DATA_DIR"]) / ds)
    for key in PATHS:
        name = "FPPI_RUNS_DIR" if key == "work" else "FPPI_" + key.upper()
        val = os.environ.get(name, cfg[key])
        if key == "coco_references" and not val:
            continue
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Invalid path {key}")
        cfg[key] = absolute(val)
    for key in LIMITS:
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid threshold {key}")
    teacher_key = "assets/teachers/yolov8n.pt"
    specs = read(ROOT / "configs/protocols/weights.json")
    kroot = Path(cfg["kitti_root"])
    local_yaml = kroot/"fppi_kitti.yaml"
    cfg.update(repo=absolute("third_party/ultralytics_fppi"), teacher=absolute(teacher_key),
               teacher_sha256=specs[teacher_key], kitti_work=absolute("assets/starts"),
               kitti_teacher=absolute("assets/teachers/kitti_teacher7.pt"),
               kitti_yaml=str(local_yaml if local_yaml.is_file() else kroot/"kitti.yaml"),
               assets=absolute("assets/partial"), workers_coco=2, workers_kitti=8)
    work = Path(cfg["work"])
    for p in [ROOT/"src", ROOT/"third_party", ROOT/"configs", ROOT/"assets",
              ROOT/"reproduction", Path(cfg["coco_root"]), Path(cfg["kitti_root"])]:
        if work.is_relative_to(p) or p.is_relative_to(work):
            raise ValueError(f"Run directory overlaps an input: {p}")
    return cfg


def code_manifest():
    files = [ROOT / "pyproject.toml"]
    for folder in ("src/fppi", "third_party", "configs/env", "scripts"):
        files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and
                     p.suffix in {".py",".yaml",".yml",".sh",".txt",".json",".toml"})
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def protocol_manifest():
    files = (p for group in ("protocols", "jobs", "datasets")
             for p in (ROOT/"configs"/group).rglob("*") if p.is_file() and p.name != "lock_manifest.json")
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def identities(cfg):
    protocol = dict(inputs=protocol_manifest(), graph=all_jobs(),
                    workers=[cfg.get("workers_coco", 2), cfg.get("workers_kitti", 8)],
                    dataset=cfg.get("data_fingerprint"), teacher=cfg.get("teacher_sha256"))
    protocol_id = digest(protocol)
    implementation_id = digest(code_manifest())
    return dict(protocol_id=protocol_id, implementation_id=implementation_id,
                generation=digest([protocol_id, implementation_id]))


def generation(cfg):
    return identities(cfg)["generation"]


def verify_lock():
    saved = read(ROOT/"configs/protocols/lock_manifest.json")
    current = {**code_manifest(), **protocol_manifest()}
    return sorted(k for k in set(current) | set(saved["files"]) if current.get(k) != saved["files"].get(k))

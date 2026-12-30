"""Read-only resource probe and exclusive, single-card FPPI launch guard.

Call reserve in a torch-free Linux supervisor and hold it until the child exits.
The advisory locks coordinate FPPI launchers. Unrelated users can still start
work after a check, so never signal foreign processes or switch to another GPU.
"""
from __future__ import annotations

import contextlib
import csv
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess


_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_GIB = 1024 ** 3


def _query(kind, fields):
    result = subprocess.run(
        ["nvidia-smi", "--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        check=True, timeout=8, stdin=subprocess.DEVNULL,
    )
    if result.stderr.strip():
        raise RuntimeError(result.stderr.strip())
    for row in csv.reader(result.stdout.splitlines(), strict=True):
        if not row:
            continue
        if len(row) != len(fields.split(",")):
            raise ValueError("Unrecognized nvidia-smi output: " + repr(row))
        yield [value.strip() for value in row]


def _gpus():
    rows = []
    for index, uuid, total, free, util in _query("gpu", "index,uuid,memory.total,memory.free,utilization.gpu"):
        index, total, free, util = map(int, [index, total, free, util])
        if (index < 0 or not _UUID.fullmatch(uuid) or total <= 0 or
                not 0 <= free <= total or not 0 <= util <= 100):
            raise ValueError("Invalid GPU record")
        if any(row["index"] == index or row["uuid"] == uuid for row in rows):
            raise ValueError("Duplicate GPU index or UUID")
        rows.append(dict(index=index, uuid=uuid, total_mib=total, free_mib=free, utilization_pct=util))
    if not rows:
        raise ValueError("No GPUs reported")
    return rows


def _processes():
    rows = []
    for uuid, pid, used in _query("compute-apps", "gpu_uuid,pid,used_memory"):
        pid, used = int(pid), int(used)
        if not _UUID.fullmatch(uuid) or pid <= 0 or used < 0:
            raise ValueError("Invalid compute process record")
        rows.append(dict(uuid=uuid, pid=pid, used_mib=used))
    return rows


def _ram_bytes():
    raw = Path("/proc/meminfo").read_text(encoding="ascii")
    found = re.search(r"^MemAvailable:\s+(\d+)\s+kB\s*$", raw, re.MULTILINE)
    if found is None:
        raise ValueError("Missing MemAvailable")
    return int(found.group(1)) * 1024


def _disk_bytes(work):
    path = Path(work).resolve()
    while not path.exists() and path != path.parent:
        path = path.parent
    if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
        raise OSError(f"Output location unavailable: {path}")
    return shutil.disk_usage(path).free


def _validate(cfg):
    idx, uuid = cfg["gpu_index"], cfg["gpu_uuid"]
    if type(idx) is not int or idx < 0:
        raise ValueError("Specify exactly one physical nonnegative gpu_index")
    if not isinstance(uuid, str) or not _UUID.fullmatch(uuid):
        raise ValueError("Specify the full expected GPU UUID")
    for key in ("min_vram_mib", "min_ram_gib", "min_disk_gib"):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite threshold")


def status(cfg: dict, work: Path) -> dict:
    """Collect a JSON-ready snapshot without touching CUDA or writing files."""
    errors = []
    report = dict(
        checked_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        blockers=errors, gpus=[], processes=[], free_ram_gib=None, free_disk_gib=None,
    )
    try:
        _validate(cfg)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        errors.append(f"Invalid launch configuration: {exc}")
        return report
    idx, uuid = cfg["gpu_index"], cfg["gpu_uuid"]
    report.update(gpu_index=idx, gpu_uuid=uuid)

    # Never expand an inherited GPU mask or reinterpret a distributed rank.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() not in (str(idx), uuid):
        errors.append("Conflicting inherited CUDA_VISIBLE_DEVICES")
    distributed = {
        "RANK": "-1", "LOCAL_RANK": "-1", "WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1",
        "SLURM_NTASKS": "1", "OMPI_COMM_WORLD_SIZE": "1", "PMI_SIZE": "1",
    }
    if any(os.environ.get(k, default) != default for k, default in distributed.items()):
        errors.append("Distributed launches are disabled")

    try:
        devices = report["gpus"] = _gpus()
        chosen = next((g for g in devices if g["index"] == idx), None)
        if chosen is None or chosen["uuid"] != uuid:
            errors.append(f"Physical GPU {idx} absent or UUID mismatch")
        elif chosen["free_mib"] < cfg["min_vram_mib"]:
            errors.append(f"GPU {idx} free VRAM below {cfg['min_vram_mib']} MiB")
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError, RuntimeError) as exc:
        errors.append(f"GPU probe failed: {exc}")

    for name, read, key in (("ram", _ram_bytes, "min_ram_gib"),
                            ("disk", lambda: _disk_bytes(work), "min_disk_gib")):
        try:
            gib = read() / _GIB
            report["free_" + name + "_gib"] = round(gib, 3)
            if gib < cfg[key]:
                errors.append(f"Available {name} below {cfg[key]} GiB")
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            errors.append(f"{name} probe failed: {exc}")

    try:
        processes = report["processes"] = _processes()
        pids = [p["pid"] for p in processes if p["uuid"] == uuid]
        if pids:
            errors.append(f"GPU {idx} already in use by PID(s) {pids}")
        if any(p["uuid"] not in {g["uuid"] for g in report["gpus"]} for p in processes):
            errors.append("Unidentified GPU in process snapshot")
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError, RuntimeError) as exc:
        errors.append(f"Compute process probe failed: {exc}")
    return report


@contextlib.contextmanager
def _lock(path):
    """Lock a private file without following links or truncating it."""
    import fcntl
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise RuntimeError(f"Unsafe FPPI lock file: {path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another FPPI job holds {path}") from exc
        yield
    finally:
        # Never unlink the shared lock inode, including after a successful run.
        os.close(fd)


def _ready(cfg, work):
    report = status(cfg, work)
    if report["blockers"]:
        raise RuntimeError("Launch refused: " + json.dumps(report["blockers"], ensure_ascii=False))
    return report


@contextlib.contextmanager
def reserve(cfg: dict, work: Path):
    """Reject busy or unknown resources immediately; pin a single child process."""
    work = Path(work).resolve()
    _ready(cfg, work)
    uuid = cfg["gpu_uuid"]
    with contextlib.ExitStack() as stack:
        stack.enter_context(_lock(Path("/tmp") / f"fppi-{uuid}.lock"))
        work.mkdir(parents=True, exist_ok=True)
        stack.enter_context(_lock(work / f".fppi-{uuid}.lock"))
        report = _ready(cfg, work)
        env = {
            "CUDA_VISIBLE_DEVICES": uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
            "YOLO_CONFIG_DIR": str(work / ".yolo" / uuid), "MPLCONFIGDIR": str(work / ".mpl" / uuid),
            "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1", "PIP_NO_INDEX": "1",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        old = {k: os.environ.get(k) for k in env}
        try:
            os.environ.update(env)
            yield report
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def choose(cfg, requested=None):
    """Resolve a physical index / UUID without changing a user's GPU mask."""
    selector = str(requested if requested is not None else cfg["gpu"])
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is not None:
        if not inherited.strip() or "," in inherited:
            raise ValueError("A single unambiguous Visible Devices mask is required")
        if selector == "auto":
            selector = inherited.strip()
    cards = _gpus()
    candidates = [g for g in cards if selector in ("auto", str(g["index"]), g["uuid"])]
    if not candidates:
        raise ValueError("GPU selector did not match a visible physical GPU")
    errors = []
    for card in sorted(candidates, key=lambda x: x["free_mib"], reverse=True):
        selected = dict(cfg, gpu_index=card["index"], gpu_uuid=card["uuid"])
        issues = status(selected, Path(cfg["work"]))["blockers"]
        if not issues:
            return selected
        errors.extend(issues)
    raise RuntimeError("No idle GPU satisfying requested resources: " + " | ".join(errors))


@contextlib.contextmanager
def job_lock(work, job_id):
    # Separate IDs can run on two GPUs but a single output is never shared.
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    with _lock(work / (".job-" + job_id + ".lock")):
        yield

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
        return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, dir=path.parent,
                                      prefix="." + path.name + ".", suffix=".tmp")
    try:
        with tmp:
            json.dump(content, tmp, ensure_ascii=False, allow_nan=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def space(path, cfg):
    if shutil.disk_usage(path).free < cfg["min_disk_gib"] * 1024**3:
        raise RuntimeError("Output disk below configured floor. No automatic cleanup.")

"""Download and verify the FPPI v1.0.0 release assets bundle against weights.json."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

from fppi.core import ROOT, read, sha

DEFAULT_REPO = "NikelChieh/FPPI"
DEFAULT_TAG = "v1.0.0"
DEFAULT_ARCHIVE = "fppi-v1.0.0-assets.tar.gz"


def verify_assets() -> list[str]:
    """Return a list of missing or checksum-mismatched asset paths."""
    specs = read(ROOT / "configs/protocols/weights.json")
    errors: list[str] = []
    for rel, expected in specs.items():
        path = ROOT / rel
        if not path.is_file():
            errors.append(f"Missing {rel}")
        elif sha(path) != expected:
            errors.append(f"SHA-256 mismatch {rel}")
    for arch in ("effv2", "mbv2"):
        manifest = ROOT / f"assets/starts/{arch}/starts/manifest.json"
        if not manifest.is_file():
            errors.append(f"Missing assets/starts/{arch}/starts/manifest.json")
    return errors


def safe_unpack(archive: Path, expected_sha: str | None = None) -> None:
    """Safely unpack the release assets archive into ROOT/assets."""
    if expected_sha and sha(archive) != expected_sha:
        raise ValueError(f"Archive SHA-256 mismatch for {archive}")
    assets_root = (ROOT / "assets").resolve()
    assets_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe archive member path: {member.name}")
            if rel.parts and rel.parts[0] != "assets":
                raise ValueError(f"Archive member must live under assets/: {member.name}")
            dest = (ROOT / rel).resolve()
            if not dest.is_relative_to(assets_root):
                raise ValueError(f"Escaping archive path: {member.name}")
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise ValueError(f"Unable to read archive member: {member.name}")
                with src, dest.open("wb") as out:
                    out.write(src.read())
            else:
                raise ValueError(f"Unsupported archive entry type: {member.name}")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "fppi-fetch-assets/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true", help="Only verify existing assets in assets/")
    cli.add_argument("--unpack", type=Path, help="Unpack a local fppi-v1.0.0-assets.tar.gz archive")
    cli.add_argument("--download", action="store_true", help="Download archive and .sha256 from GitHub Releases")
    cli.add_argument("--repo", default=DEFAULT_REPO)
    cli.add_argument("--tag", default=DEFAULT_TAG)
    cli.add_argument("--archive", default=DEFAULT_ARCHIVE)
    args = cli.parse_args(argv)

    if args.unpack:
        safe_unpack(args.unpack)
    elif args.download:
        cache = ROOT / "outputs" / args.archive
        sha_file = ROOT / "outputs" / (args.archive + ".sha256")
        base = f"https://github.com/{args.repo}/releases/download/{args.tag}"
        _download(f"{base}/{args.archive}.sha256", sha_file)
        expected = sha_file.read_text(encoding="utf-8").strip().split()[0].lower()
        if not cache.is_file() or hashlib.sha256(cache.read_bytes()).hexdigest() != expected:
            _download(f"{base}/{args.archive}", cache)
        safe_unpack(cache, expected_sha=expected)

    errors = verify_assets()
    print(json.dumps({"verified": not errors, "errors": errors}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())

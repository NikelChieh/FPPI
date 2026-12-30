"""Verify an exported V3 work/ tree before copying KITTI trained7 and manifests."""
import argparse
from pathlib import Path
from fppi.core import ROOT, read, sha
from fppi.core.datasets import _publish


def import_files(source, arches, *, apply=False):
    specs=read(ROOT/"configs/protocols/weights.json")
    states=read(ROOT/"configs/protocols/kitti_streams.json")["states"]
    items=[]
    for arch in arches:
        ref=states[arch]
        base=source/arch/"starts"
        m=read(base/"manifest.json")
        if (m["architecture"]!=arch or m["inputs"]["teacher_sha256"]!=specs["assets/teachers/kitti_teacher7.pt"]
                or m["files"]["trained7"]!=ref["trained_sha256"]
                or m["files"]["random_matched7"]!=ref["random_sha256"]
                or m["backbone_hashes"]["trained7"]!=ref["backbone_sha256"]):
            raise ValueError(f"Invalid {arch} start metadata")
        for name in ("trained7.pt","manifest.json"):
            key=f"assets/starts/{arch}/starts/{name}"
            src, dst=base/name, ROOT/key
            value=sha(src)
            if value!=specs.get(key,value):
                raise ValueError(f"Wrong weight: {src}")
            if dst.is_symlink() or (dst.exists() and sha(dst)!=value):
                raise FileExistsError(f"Conflicting destination: {dst}")
            items.append((src,dst,value))
    for src,dst,value in items:
        if apply and not dst.exists():
            with src.open("rb") as f:
                _publish(f,dst)
            if sha(dst)!=value:
                raise ValueError(f"Unexpected change during copying: {src}")
        print("Verified:" if apply else "Preview:",dst,value)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--arch",choices=("effv2","mbv2"))
    cli.add_argument("--apply",action="store_true",help="copy only absent files")
    args=cli.parse_args()
    import_files(args.source,[args.arch] if args.arch else ["effv2","mbv2"],apply=args.apply)

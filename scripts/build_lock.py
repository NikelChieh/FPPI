"""Maintainer action only. Running experiments never recomputes their trusted baseline."""
import argparse
from fppi.core import ROOT, atomic, all_jobs, digest
from fppi.core.config import code_manifest, protocol_manifest

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reviewed", action="store_true", required=True,
                     help="I reviewed the changes to the code and protocol")
    cli.parse_args()
    target = ROOT / "configs/protocols/lock_manifest.json"
    code = code_manifest()
    atomic(target, dict(schema=1, graph_sha256=digest(all_jobs()), implementation_id=digest(code),
                        files={**code, **protocol_manifest()}))
    print(target)

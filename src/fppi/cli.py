"""One CLI for planning, validation, training and reporting."""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import ROOT, all_jobs, config, read, select
from .core.plan import SUITES


def parser():
    p = argparse.ArgumentParser(prog="fppi")
    p.add_argument("--machine", help="path to a host YAML (default: configs/machine.yaml)")
    cmds = p.add_subparsers(dest="command",required=True)
    for name in ("plan","check","run","status"):
        q = cmds.add_parser(name)
        q.add_argument("--suite",choices=SUITES)
        q.add_argument("--job")
        q.add_argument("--seed",type=int,choices=(1,2,3))
        q.add_argument("--arch",choices=("effv2","mbv2"))
        q.add_argument("--arm",help="C = historical matched BN, C_default = default BN")
        if name == "check":
            q.add_argument("--assets-only",action="store_true")
        if name == "run":
            q.add_argument("--gpu",help="one physical index, GPU UUID, or auto")
            q.add_argument("--dry-run",action="store_true")
        if name=="plan":
            q.add_argument("--list",action="store_true",help="include full job records")
            q.add_argument("--dependencies",action="store_true",help="include prerequisite jobs")
    q = cmds.add_parser("prepare")
    q.add_argument("--dataset",required=True,choices=["COCO","KITTI"],type=str.upper)
    q.add_argument("--source", type=Path,help="local directory with COCO archives or KITTI raw object data")
    q.add_argument("--splits", type=Path,help="KITTI train.txt and val.txt directory (default: configs/datasets/splits)")
    q = cmds.add_parser("calibrate",help="one real-size COCO batch for resource measurement")
    q.add_argument("--gpu")
    q.add_argument("--arch",required=True,choices=("effv2","mbv2"))
    cmds.add_parser("doctor",help="CPU runtime validation. Never opens a GPU.")
    q=cmds.add_parser("summarize")
    q.add_argument("--work",type=Path)
    q.add_argument("--out",type=Path,default=ROOT/"outputs/summary")
    q=cmds.add_parser("reproduce")
    q.add_argument("--out",type=Path,default=ROOT/"outputs/paper")
    q.add_argument("--dataset",choices=("all","kitti","coco"),default="all")
    q.add_argument("--figures",action="store_true")
    q.add_argument("--dpi",type=int,default=180)
    return p


def runtime_check(cfg):
    import torch
    from .core.preflight import runtime
    return runtime(torch.device("cpu"),cfg,True)


def stage_status(job, work):
    out=work/job["id"]
    row=dict(id=job["id"],state="not_started")
    if (out/"done.json").is_file():
        d=read(out/"done.json")
        row.update(state="committed", generation=d.get("generation"))
        if d.get("history"):
            row["last"]=d["history"][-1]
    elif out.is_dir():
        row["state"]="uncommitted"
        for name in ("progress.json","epoch_commit.json","current.json"):
            if (out/name).is_file():
                row[name]=read(out/name)
    return row


def dispatch(args):
    cmd=args.command
    cfg=config(args.machine)
    if cmd=="reproduce":
        from .reporting.api import reproduce
        return reproduce(args.out,figures=args.figures,dpi=args.dpi,dataset=args.dataset)
    if cmd=="summarize":
        from .reporting.api import summarize
        return summarize(args.work or Path(cfg["work"]),args.out)
    if cmd=="doctor":
        with TemporaryDirectory() as folder:
            os.environ.update(CUDA_VISIBLE_DEVICES="",YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",
                              YOLO_CONFIG_DIR=folder,MPLCONFIGDIR=folder)
            return runtime_check(cfg)
    if cmd=="prepare":
        from .core.datasets import prepare
        with TemporaryDirectory() as folder:
            os.environ.update(YOLO_CONFIG_DIR=folder,MPLCONFIGDIR=folder,YOLO_AUTOINSTALL="false")
            return prepare(cfg,args.dataset,args.source,args.splits)
    if cmd=="calibrate":
        from .core.execution import launch
        job=select("COCO_DEFAULT",args.arch,1)[0]
        return launch(cfg,[job],args.gpu,calibration=True)
    if cmd=="run" and not args.job and args.suite in (None,"ALL"):
        raise ValueError("Select a named --suite or individual --job for training")
    suite=args.suite or (None if args.job else "ALL")
    tasks=select(suite,args.arch,args.seed,args.arm,args.job,
                 dependencies=(cmd in ("run","check") or getattr(args,"dependencies",False)))
    if cmd=="check":
        from .core.preflight import inspect
        return inspect(cfg,tasks,assets_only=args.assets_only)
    if cmd=="plan" or (cmd=="run" and args.dry_run):
        result=dict(total=len(tasks),priority=dict(Counter(j["priority"] for j in tasks)),
                    stages=dict(Counter(j["stage"] for j in tasks)))
        if cmd=="run" or args.list:
            result["jobs"]=tasks
        return result
    if cmd=="status":
        states=[stage_status(j,Path(cfg["work"])) for j in tasks]
        return dict(work=cfg["work"],snapshot=dict(Counter(i["state"] for i in states)),
                    jobs=[i for i in states if i["state"]!="not_started"])
    from .core.execution import launch
    return launch(cfg,tasks,args.gpu)


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        report=dispatch(args)
        print(json.dumps(report,ensure_ascii=False,indent=2,default=str,allow_nan=False))
        return 2 if isinstance(report,dict) and report.get("errors") else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"FPPI {args.command}: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
